"""Live co-simulation driver (stdlib, no bpy). Blender calls Session.tick(geometry) from a
worker thread: the current entry positions are voxelised into the coarse grid, the previous
temperatures are mapped onto it, then one WSL call runs quasi-steady air
(chtMultiRegionSimpleFoam) and a transient solid heat-up with the air frozen
(chtMultiRegionFoam frozenFlow). Results go back into state and out/<build>/live/.
Air markers are engine particles (Air) moved through the latest gas field; snapshot() saves the
live state and Session(..., resume=folder) continues from it."""

from __future__ import annotations

import bisect
import copy
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path

from forgecad import config
from forgecad.model import load_build, load_materials, repo_root, default_part_path
from forgecad.simulate import save_result
from forgecad.simulate.foamfiles import case_files, field_files, read_scalar_field, read_vector_field
from forgecad.simulate.thermal import RHO_AIR, Q_PER_KG_AIR, build_geometry


class Session:
    def __init__(self, build_path: str, resume: Path | None = None, tracers: int = config.LIVE_TRACERS):
        self.build = load_build(build_path, default_part=default_part_path())
        self.materials = load_materials(repo_root() / "parts")
        self.build.extra["domain_mm"] = self._domain()
        self.root = repo_root() / "out" / Path(build_path).stem
        self.folder = self.root / "live"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.case = f"{config.CASES}/{Path(build_path).stem}_live"
        self.sim_s = 0.0
        self.previous = None  # (centres mm, T K) of the last tick, all regions
        self.ticks = 0
        self.air = Air(tracers)
        self.lumps = None  # saved lump transforms [x y z qw qx qy qz] (m) when resuming
        bed = next(e for e in self.build.boxes if e.part.shape == "granular_bed")
        self.firebox = [(bed.x, bed.x + bed.dx), (bed.y, bed.y + bed.dy), (bed.z, bed.z + 1000.0)]
        if resume:
            self._resume(resume)

    def _resume(self, folder: Path):
        """Previous temperatures from a snapshot: its own JSON rebuilds the cells in the same order as its T files."""
        old = load_build(folder / self.build.source_path.name, default_part=default_part_path())
        geo = build_geometry(old, self.materials)
        names = ["gas", *sorted({rg for _, rg, _ in geo["solids"]})]
        cells = self._cells(geo, names[1:])
        temps = {rg: read_scalar_field((folder / "result" / f"T.{rg}").read_text(encoding="utf-8")) for rg in names}
        self.previous = ([p for rg in names for p in cells["centres"][rg]], [t for rg in names for t in temps[rg]])
        self.sim_s, self.ticks = old.extra["live"]["sim_s"], old.extra["live"]["ticks"]
        u = read_vector_field((folder / "result" / "U.gas").read_text(encoding="utf-8"))
        self.air.field = Field(cells, temps["gas"], u, geo, _flow(old, geo))
        saved = folder / "lumps.json"
        self.lumps = json.loads(saved.read_text(encoding="utf-8"))["lumps"] if saved.exists() else None

    def snapshot(self, lumps: list) -> Path:
        """Dated copy of the last tick (JSON, T.*, U.gas) plus lump transforms, sim_s and ticks; never overwrites."""
        folder = self.root / time.strftime("snapshot_%Y%m%d_%H%M")
        if folder.exists():
            folder = self.root / time.strftime("snapshot_%Y%m%d_%H%M%S")
        (folder / "result").mkdir(parents=True)
        shutil.copy2(self.folder / self.build.source_path.name, folder)
        for f in (self.folder / "result").glob("[TU].*"):
            shutil.copy2(f, folder / "result")
        (folder / "lumps.json").write_text(json.dumps({"sim_s": self.sim_s, "ticks": self.ticks, "lumps": lumps}), encoding="utf-8")
        return folder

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
        flow = _flow(b, geo)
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
        field = Field(cells, temps["gas"], u, geo, flow)
        result = self._results(geo, cells, temps, field, lumps)
        self.air.field = field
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

    def _results(self, geo, cells, temps, field, lumps):
        centres = cells["centres"]
        out = {"entries": {}}
        for e, rg, box in geo["solids"]:
            ids = [i for i, p in enumerate(centres[rg]) if _in(p, box)]
            if ids:
                mean = sum(temps[rg][i] for i in ids) / len(ids) - 273.15
                e.state["temperature_c"] = round(mean, 1)
                e.state["temperature_max_c"] = round(max(temps[rg][i] for i in ids) - 273.15, 1)
                out["entries"][e.name] = e.state["temperature_c"]
        out["lumps"] = [round(temps["gas"][c] - 273.15, 1) if (c := field.cell(p)) is not None else 20.0 for p in lumps]
        return out


class Field:
    """Gas cells of one tick: U (m/s) and T (K) per cell, nearest-cell lookup by position (mm),
    and the blower inlet (axis, side, bore box mm) with its flow (m3/s)."""

    def __init__(self, cells, t, u, geo, flow):
        self.edges, self.t, self.u, self.flow = cells["edges"], t, u, flow
        self.inlet = geo["inlets"][0][1:4] if geo["inlets"] else None
        self.index = {tuple(_slot(self.edges[k], p[k]) for k in range(3)): i for i, p in enumerate(cells["centres"]["gas"])}

    def cell(self, p):
        return self.index.get(tuple(_slot(self.edges[k], p[k]) for k in range(3)))


class Air:
    """Persistent air markers (mm). Released on the inlet face of the blower tube at
    LIVE_TRACER_PER_L markers per litre of blown air (scaled with the cap), moved each step
    through the latest Field (nearest cell, RK2 midpoint), coloured by the gas T where they are,
    dropped when they leave the gas cells or pass LIVE_TRACER_AGE_S. At most cap live."""

    def __init__(self, cap: int):
        self.cap, self.field, self.points, self.due = cap, None, [], 0.0
        self.per_litre = config.LIVE_TRACER_PER_L * cap / config.LIVE_TRACERS
        self.rng = random.Random(7)

    def step(self, dt: float) -> list:
        """Advance dt simulated seconds; returns (x, y, z mm, T C) per live marker."""
        f = self.field
        if f is None:
            return []
        if f.inlet:
            axis, side, box = f.inlet
            self.due = min(self.due + f.flow * 1000.0 * dt * self.per_litre, self.cap - len(self.points))
            while self.due >= 1.0:
                self.due -= 1.0
                p = [self.rng.uniform(a + 1.0, b - 1.0) for a, b in box]
                p[axis] = box[axis][side] + (-1.0 if side else 1.0)
                self.points.append((p, 0.0))
        kept, out = [], []
        for p, age in self.points:
            c = f.cell(p)
            if c is None or age > config.LIVE_TRACER_AGE_S:
                continue
            c = f.cell([p[k] + f.u[c][k] * 500.0 * dt for k in range(3)])
            if c is None:
                continue
            q = [p[k] + f.u[c][k] * 1000.0 * dt for k in range(3)]
            if (c := f.cell(q)) is None:
                continue
            kept.append((q, age + dt))
            out.append((*q, f.t[c] - 273.15))
        self.points = kept
        return out


def _flow(build, geo):
    """Blower air flow (m3/s) when its tube forms an inlet, else 0."""
    blower = next(e for e in build.boxes if "blower" in e.props)
    return blower.props["blower"]["flow_m3h"] / 3600.0 if geo["inlets"] else 0.0


def _in(p, box):
    return all(box[k][0] <= p[k] <= box[k][1] for k in range(3))


def _slot(edges, v):
    return bisect.bisect_right(edges, v) - 1


def _wsl_path(path: Path) -> str:
    p = str(path.resolve()).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"
