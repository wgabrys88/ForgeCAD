"""Live co-simulation driver (stdlib, no bpy). Blender calls Session.tick(geometry) from a
worker thread: the current entry positions are voxelised into the coarse grid, the previous
temperatures are mapped onto it, then one WSL call runs quasi-steady air
(chtMultiRegionSimpleFoam) and a transient solid heat-up with the air frozen
(chtMultiRegionFoam frozenFlow). Results go back into state and out/<build>/live/."""

from __future__ import annotations

import bisect
import copy
import math
import random
import subprocess
import time
from pathlib import Path

from forgecad import config
from forgecad.model import load_build, load_materials, repo_root, default_part_path
from forgecad.simulate import save_result
from forgecad.simulate.foamfiles import case_files, field_files, read_scalar_field, read_vector_field
from forgecad.simulate.thermal import RHO_AIR, Q_PER_KG_AIR, build_geometry


class Session:
    def __init__(self, build_path: str):
        self.build = load_build(build_path, default_part=default_part_path())
        self.materials = load_materials(repo_root() / "parts")
        self.build.extra["domain_mm"] = self._domain()
        self.folder = repo_root() / "out" / Path(build_path).stem / "live"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.case = f"{config.CASES}/{Path(build_path).stem}_live"
        self.sim_s = 0.0
        self.previous = None  # (centres mm, T K) of the last tick, all regions
        self.ticks = 0
        self.rng = random.Random(7)
        bed = next(e for e in self.build.boxes if e.part.shape == "granular_bed")
        self.firebox = [(bed.x, bed.x + bed.dx), (bed.y, bed.y + bed.dy), (bed.z, bed.z + 1000.0)]

    def _domain(self):
        free = [e for e in self.build.boxes if not e.props.get("anchored")]
        lo = [min((e.x, e.y, e.z)[i] for e in free) for i in range(3)]
        hi = [max((e.x + e.dx, e.y + e.dy, e.z + e.dz)[i] for e in free) for i in range(3)]
        return [lo[0] - 150, lo[1] - 150, 0.0, hi[0] - lo[0] + 300, hi[1] - lo[1] + 300, hi[2] + 400]

    def tick(self, positions: dict, lumps: list) -> dict:
        """positions: entry name -> min corner (mm); lumps: lump centres (mm)."""
        t0 = time.time()
        b = self.build
        for e in b.boxes:
            if e.name in positions:
                e.x, e.y, e.z = (round(v, 2) for v in positions[e.name])
        bed = next(e for e in b.boxes if e.part.shape == "granular_bed")
        r = bed.part.material.extra["particle_diameter_mm"] / 2
        heap = [p for p in lumps if _in(p, self.firebox)]
        if heap:
            lo = [max(min(p[i] for p in heap) - r, self.firebox[i][0]) for i in range(3)]
            hi = [min(max(p[i] for p in heap) + r, self.firebox[i][1]) for i in range(3)]
            bed.x, bed.y, bed.z = lo
            bed.dx, bed.dy, bed.dz = (hi[i] - lo[i] for i in range(3))
        geo = build_geometry(b, self.materials)
        regions = sorted({rg for _, rg, _ in geo["solids"]})
        cells = self._cells(geo, regions)
        blower = next(e for e in b.boxes if "blower" in e.props)
        flow = blower.props["blower"]["flow_m3h"] / 3600.0 if geo["inlets"] else 0.0
        q = flow * RHO_AIR * Q_PER_KG_AIR
        axis, side = (geo["inlets"][0][1], geo["inlets"][0][2]) if geo["inlets"] else (1, 0)
        tube = geo["inlets"][0][0] if geo["inlets"] else None
        velocity = flow / (math.pi / 4 * (tube.part.extra["outer_diameter_mm"] - 2 * tube.part.extra["wall_mm"]) ** 2 * 1e-6) if tube else 0.0
        files = self._files(geo, regions, cells, q, velocity, axis, side, blower)
        stage = self.folder / "case"
        for rel, text in files.items():
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
        res = self.folder / "result"
        n = config.LIVE_STEADY_ITERS
        end = n + config.LIVE_TICK_SIM_S
        win, wres = _wsl_path(stage), _wsl_path(res)
        script = " && ".join([
            f"source {config.OPENFOAM_BASHRC}", f"mkdir -p {self.case}", f"cd {self.case}",
            "rm -rf 0 0.regions constant system system.transient constant.transient [1-9]* log.*",
            f"cp -r {win}/. .",
            "blockMesh > log.blockMesh 2>&1", "topoSet > log.topoSet 2>&1",
            *(["createPatch -overwrite > log.createPatch 2>&1"] if geo["inlets"] else []),
            "splitMeshRegions -cellZones -overwrite > log.split 2>&1",
            "topoSet -region gas > log.topoSet.bed 2>&1",
            "rm -rf 0 && cp -r 0.regions 0",
            "chtMultiRegionSimpleFoam > log.steady 2>&1",
            "cp -r system.transient/. system/ && cp -r constant.transient/. constant/",
            *[f"cp 0/{rg}/T {n}/{rg}/T" for rg in regions],
            "chtMultiRegionFoam > log.solver 2>&1",
            f"last=$(ls -d [0-9]* | sort -g | tail -1) && rm -rf {wres} && mkdir -p {wres}",
            *[f"cp $last/{rg}/T {wres}/T.{rg}" for rg in ["gas", *regions]],
            f"cp $last/gas/U {wres}/U.gas && cp log.* {wres}/",
        ])
        run = subprocess.run(["wsl", "-d", config.WSL_DISTRO, "--exec", "bash", "-lc", script],
                             capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if run.returncode != 0:
            return {"error": (run.stdout + run.stderr)[-800:], "tick_s": time.time() - t0}
        temps = {}
        for rg in ["gas", *regions]:
            v = read_scalar_field((res / f"T.{rg}").read_text(encoding="utf-8"))
            temps[rg] = v if v is not None else cells["mapped"][rg]
        u = read_vector_field((res / "U.gas").read_text(encoding="utf-8"))
        self.previous = ([p for rg in ["gas", *regions] for p in cells["centres"][rg]], [t for rg in ["gas", *regions] for t in temps[rg]])
        self.sim_s += config.LIVE_TICK_SIM_S
        self.ticks += 1
        result = self._results(geo, cells, temps, u, lumps, regions)
        result.update({"sim_s": self.sim_s, "tick_s": round(time.time() - t0, 1), "blower": bool(geo["inlets"]),
                       "q_w": round(q), "cells": sum(len(c) for c in cells["centres"].values()), "ticks": self.ticks})
        b.extra["live"] = {k: result[k] for k in ("sim_s", "tick_s", "blower", "q_w", "cells", "ticks")}
        save_result(copy.deepcopy(b), self.folder)
        return result

    def _cells(self, geo, regions):
        """Cell centres per region in splitMeshRegions order, same rules as the topoSetDict."""
        axes, edges = [], []
        for planes in geo["planes"]:
            c, f = [], [planes[0]]
            for a, b2 in zip(planes, planes[1:]):
                k = max(1, math.ceil((b2 - a) / config.LIVE_CELL_MM - 1e-9))
                c.extend(a + (i + 0.5) * (b2 - a) / k for i in range(k))
                f.extend(a + (i + 1) * (b2 - a) / k for i in range(k))
            axes.append(c)
            edges.append(f)
        tube_outer = [(rg, bx) for e, rg, bx in geo["solids"] if e.part.shape == "tube"]
        sets = {rg: ([bx for _, r2, bx in geo["solids"] if r2 == rg], [bx for r2, bx in tube_outer if r2 != rg] + geo["carve"]) for rg in regions}
        centres = {rg: [] for rg in ["gas", *regions]}
        for z in axes[2]:
            for y in axes[1]:
                for x in axes[0]:
                    p = (x, y, z)
                    owner = "gas"
                    for rg in regions:
                        inc, cut = sets[rg]
                        if any(_in(p, bx) for bx in inc) and not any(_in(p, bx) for bx in cut):
                            owner = rg
                            break
                    centres[owner].append(p)
        mapped = {rg: self._map(pts) for rg, pts in centres.items()}
        return {"axes": axes, "edges": edges, "centres": centres, "mapped": mapped}

    def _map(self, pts):
        ambient = self.build.extra["ambient"]["temperature_c"] + 273.15
        if self.previous is None:
            return [ambient] * len(pts)
        old_p, old_t = self.previous
        size = config.LIVE_CELL_MM
        buckets = {}
        for p, t in zip(old_p, old_t):
            buckets.setdefault(tuple(int(v // size) for v in p), []).append((p, t))
        out = []
        for p in pts:
            key = tuple(int(v // size) for v in p)
            near = [c for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                    for c in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ())]
            out.append(min(near, key=lambda c: (c[0][0] - p[0]) ** 2 + (c[0][1] - p[1]) ** 2 + (c[0][2] - p[2]) ** 2)[1] if near else ambient)
        return out

    def _files(self, geo, regions, cells, q, velocity, axis, side, blower):
        n = config.LIVE_STEADY_ITERS
        ambient = self.build.extra["ambient"]
        files = case_files(geo, self.materials, config.LIVE_CELL_MM, n, q, ambient["pressure_pa"])
        fields = field_files(regions, axis, side, velocity, blower.props["blower"]["temperature_c"] + 273.15, ambient)
        ta = ambient["temperature_c"] + 273.15
        for rg in ["gas", *regions]:
            vals = cells["mapped"][rg]
            key = f"0.regions/{rg}/T"
            fields[key] = fields[key].replace(f"internalField uniform {ta};", f"internalField nonuniform List<scalar> {len(vals)}\n(\n" + "\n".join(f"{v:.3f}" for v in vals) + "\n);", 1)
        lin = config.LINEAR
        files["system/gas/fvSolution"] = files["system/gas/fvSolution"].split("solvers")[0] + f"""solvers
{{
    rho {{ {lin['rho']} }}
    p_rgh {{ {lin['p_rgh']} }}
    "(U|h|k|omega)" {{ {lin['transport']} }}
}}
SIMPLE {{ momentumPredictor yes; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue {ambient['pressure_pa']}; rhoMin 0.05; rhoMax 2; }}
relaxationFactors {{ fields {{ rho 1.0; p_rgh 0.7; }} equations {{ U 0.3; h 0.7; "(k|omega)" 0.7; }} }}
"""
        dt = config.LIVE_TICK_SIM_S
        tr = {
            "system.transient/controlDict": files["system/controlDict"].split("application")[0] + f"""application chtMultiRegionFoam;
startFrom latestTime; stopAt endTime; endTime {n + dt}; deltaT 0.01; adjustTimeStep yes; maxCo 500; maxDi 1e6; maxDeltaT {dt / 100:g};
writeControl adjustableRunTime; writeInterval {dt:g}; purgeWrite 0; writeFormat ascii; writePrecision 6; writeCompression off;
timeFormat general; timePrecision 6; runTimeModifiable true;
""",
            "system.transient/fvSolution": files["system/fvSolution"] + "PIMPLE { nOuterCorrectors 1; }\n",
            "system.transient/gas/fvSolution": files["system/gas/fvSolution"].split("solvers")[0] + f"""solvers
{{
    "rho.*" {{ {lin['rho']} }}
    "p_rgh.*" {{ {lin['p_rgh']} }}
    "(U|h|k|omega).*" {{ {lin['transport'].replace('relTol 0.1', 'relTol 0')} }}
}}
PIMPLE {{ frozenFlow yes; momentumPredictor no; nOuterCorrectors 1; nCorrectors 1; nNonOrthogonalCorrectors 0; rhoMin 0.05; rhoMax 2; }}
""",
        }
        for key in list(files):
            if key.endswith("fvSchemes"):
                tr[key.replace("system/", "system.transient/", 1)] = files[key].replace("default steadyState;", "default Euler;")
        for rg in regions:
            files[f"system/{rg}/fvSolution"] = f"FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}\nsolvers {{ h {{ {lin['solid_h']} }} }}\nSIMPLE {{ nNonOrthogonalCorrectors 0; }}\nrelaxationFactors {{ equations {{ h 0.7; }} }}\n"
            tr[f"system.transient/{rg}/fvSolution"] = f"FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}\nsolvers {{ \"h.*\" {{ {lin['solid_h'].replace('relTol 0.1', 'relTol 0')} }} }}\nPIMPLE {{ nNonOrthogonalCorrectors 0; }}\n"
        tr["constant.transient/gas/fvOptions"] = files["constant/gas/fvOptions"]
        return {**files, **fields, **tr}

    def _results(self, geo, cells, temps, u, lumps, regions):
        centres = cells["centres"]
        out = {"entries": {}}
        for e, rg, box in geo["solids"]:
            ids = [i for i, p in enumerate(centres[rg]) if _in(p, box)]
            if ids:
                mean = sum(temps[rg][i] for i in ids) / len(ids) - 273.15
                e.state["temperature_c"] = round(mean, 1)
                e.state["temperature_max_c"] = round(max(temps[rg][i] for i in ids) - 273.15, 1)
                out["entries"][e.name] = e.state["temperature_c"]
        gas = centres["gas"]
        edges = cells["edges"]
        index = {tuple(_slot(edges[k], p[k]) for k in range(3)): i for i, p in enumerate(gas)}

        def cell(p):
            return index.get(tuple(_slot(edges[k], p[k]) for k in range(3)))

        out["lumps"] = [round(temps["gas"][c] - 273.15, 1) if (c := cell(p)) is not None else 20.0 for p in lumps]
        d = geo["domain"]
        seeds = []
        if geo["inlets"]:
            bx = geo["inlets"][0][3]
            seeds += [[self.rng.uniform(bx[0][0] + 2, bx[0][1] - 2), d[1][0] + 5, self.rng.uniform(bx[2][0] + 2, bx[2][1] - 2)] for _ in range(config.LIVE_TRACERS // 2)]
        while len(seeds) < config.LIVE_TRACERS:
            seeds.append([self.rng.uniform(d[0][0] + 20, d[0][1] - 20), self.rng.uniform(d[1][0] + 20, d[1][1] - 20), self.rng.uniform(20, 300)])
        paths = []
        for p in seeds:
            path = []
            for _ in range(40):
                c = cell(p)
                if c is None:
                    break
                path.append([round(v, 1) for v in p] + [round(temps["gas"][c] - 273.15)])
                p = [p[k] + u[c][k] * 0.02 * 1000 for k in range(3)]
            paths.append(path)
        out["tracers"] = paths
        return out


def _in(p, box):
    return all(box[k][0] <= p[k] <= box[k][1] for k in range(3))


def _slot(edges, v):
    return bisect.bisect_right(edges, v) - 1


def _wsl_path(path: Path) -> str:
    p = str(path.resolve()).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"
