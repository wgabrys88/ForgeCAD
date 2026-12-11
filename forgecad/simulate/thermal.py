"""Steady coupled airflow + coke fire + heat: chtMultiRegionSimpleFoam (OpenFOAM v2606, WSL).

Slice simplifications (all reported): rectilinear blockMesh grid, gaps <= 3 mm merged,
round sections as equal-area squares, constant material properties, no radiation."""

from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

from forgecad.model import load_materials, repo_root
from forgecad.simulate import out_dir, save_result
from forgecad.simulate.foamfiles import (
    case_files, field_files, read_scalar_field, read_vector_field,
)

GAP_MM = 3.0
RHO_AIR = 1.204
Q_PER_KG_AIR = 2.85e6
BASHRC = "/usr/lib/openfoam/openfoam2606/etc/bashrc"


def wsl(case: str, command: str) -> subprocess.CompletedProcess:
    line = f"source {BASHRC} && mkdir -p {case} && cd {case} && {command}"
    return subprocess.run(["wsl", "-d", os.environ["FORGECAD_WSL_DISTRO"], "--exec", "bash", "-lc", line],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)


def _domain(build):
    if "domain_mm" in build.extra:
        x, y, z, dx, dy, dz = build.extra["domain_mm"]
        return [(x, x + dx), (y, y + dy), (z, z + dz)]
    free = [e for e in build.boxes if not e.props.get("anchored")]
    lo = [min((e.x, e.y, e.z)[i] for e in free) for i in range(3)]
    hi = [max((e.x + e.dx, e.y + e.dy, e.z + e.dz)[i] for e in free) for i in range(3)]
    return [(lo[0] - 150, hi[0] + 150), (lo[1] - 150, hi[1] + 150), (max(0.0, lo[2] - 150), hi[2] + 400)]


def _clip(box, dom):
    out = [(max(a, d0), min(b, d1)) for (a, b), (d0, d1) in zip(box, dom)]
    return out if all(b > a for a, b in out) else None


def _bbox(e):
    return [(e.x, e.x + e.dx), (e.y, e.y + e.dy), (e.z, e.z + e.dz)]


def _square(e, side):
    axis = "xyz".index(e.props.get("axis", "z"))
    box = _bbox(e)
    for i in range(3):
        if i != axis:
            c = (box[i][0] + box[i][1]) / 2
            box[i] = (c - side / 2, c + side / 2)
    return box


def _region_of(e, materials):
    key = e.part.material.extra.get("key", e.part.material.name)
    if materials[key]["phase"] == "granular":
        return "gas"
    return key


def build_geometry(build, materials):
    dom = _domain(build)
    solids, carve, zones, inlets = [], [], [], []
    for e in build.boxes:
        region = _region_of(e, materials)
        if region == "gas":
            zones.append((e, _clip(_bbox(e), dom)))
            continue
        if e.part.shape == "tube":
            od, wall = e.part.extra["outer_diameter_mm"], e.part.extra["wall_mm"]
            bore = math.sqrt(math.pi / 4) * (od - 2 * wall)
            outer, inner = _clip(_square(e, bore + 2 * wall), dom), _clip(_square(e, bore), dom)
            if outer is None:
                continue
            solids.append((e, region, outer))
            carve.append(inner)
            axis = "xyz".index(e.props["axis"])
            for side in (0, 1):
                if _bbox(e)[axis][side] * (1 if side else -1) > dom[axis][side] * (1 if side else -1):
                    inlets.append((e, axis, side, inner, bore * bore))
            continue
        box = _clip(_bbox(e), dom)
        if box is not None:
            solids.append((e, region, box))
    planes = []
    for i in range(3):
        coords = sorted({dom[i][0], dom[i][1], *[c for _, _, b in solids for c in b[i]],
                         *[c for b in carve for c in b[i]], *[c for _, b in zones for c in b[i]]})
        clusters = [[coords[0]]]
        for c in coords[1:]:
            if c - clusters[-1][-1] <= GAP_MM:
                clusters[-1].append(c)
            else:
                clusters.append([c])
        reps = []
        for cl in clusters:
            fixed = [c for c in cl if c in dom[i]]
            reps.append((fixed[0] if fixed else sum(cl) / len(cl), cl))
        planes.append(reps)

    def snap(i, c):
        for rep, cl in planes[i]:
            if any(abs(c - v) < 1e-9 for v in cl):
                return rep
        raise ValueError(c)

    def snap_box(b):
        return [(snap(i, b[i][0]), snap(i, b[i][1])) for i in range(3)]

    return {
        "domain": dom,
        "planes": [[rep for rep, _ in p] for p in planes],
        "solids": [(e, r, snap_box(b)) for e, r, b in solids],
        "carve": [snap_box(b) for b in carve],
        "zones": [(e, snap_box(b)) for e, b in zones],
        "inlets": [(e, axis, side, snap_box(b), area) for e, axis, side, b, area in inlets],
    }


def run_thermal(build, cell_mm: float, iterations: int) -> int:
    materials = load_materials(repo_root() / "parts")
    geo = build_geometry(build, materials)
    blowers = [e for e in build.boxes if "blower" in e.props]
    flow = sum(e.props["blower"]["flow_m3h"] for e in blowers) / 3600.0
    t_in = blowers[0].props["blower"]["temperature_c"] + 273.15
    mdot = flow * RHO_AIR
    q = mdot * Q_PER_KG_AIR
    tube_e, axis, side, inlet_box, true_area_mm2 = geo["inlets"][0]
    true_area = math.pi / 4 * (tube_e.part.extra["outer_diameter_mm"] - 2 * tube_e.part.extra["wall_mm"]) ** 2
    others = [i for i in range(3) if i != axis]
    mesh_area = (inlet_box[others[0]][1] - inlet_box[others[0]][0]) * (inlet_box[others[1]][1] - inlet_box[others[1]][0])
    velocity = flow / (true_area * 1e-6)
    ambient = build.extra.get("ambient", {"temperature_c": 20, "pressure_pa": 101325})
    case = f"~/forgecad_cases/{build.source_path.stem}"
    files = case_files(geo, materials, cell_mm, iterations, q, ambient["pressure_pa"])
    folder = out_dir(build, "thermal")
    wsl(case, "rm -rf 0 0.regions constant system [1-9]*")
    stage = folder / "case"
    for rel, text in files.items():
        path = stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    regions = sorted({r for _, r, _ in geo["solids"]})
    for rel, text in field_files(regions, axis, side, velocity, t_in, ambient).items():
        path = stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    win = str(stage.resolve()).replace("\\", "/")
    src = f"$(wslpath '{win}')"
    steps = [
        f"cp -r {src}/. .",
        "blockMesh > log.blockMesh 2>&1",
        "topoSet > log.topoSet 2>&1",
        "createPatch -overwrite > log.createPatch 2>&1",
        "splitMeshRegions -cellZones -overwrite > log.split 2>&1",
        "topoSet -region gas -dict system/topoSetDict.bed > log.topoSet.bed 2>&1",
        "rm -rf 0 && cp -r 0.regions 0",
    ]
    t0 = time.time()
    for step in steps:
        r = wsl(case, step)
        if r.returncode != 0:
            print(f"FAILED: {step}\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            print(wsl(case, "tail -30 $(ls -t log.* | head -1)").stdout)
            return 1
    mesh_s = time.time() - t0
    t0 = time.time()
    r = wsl(case, "chtMultiRegionSimpleFoam > log.solver 2>&1")
    solve_s = time.time() - t0
    tail = wsl(case, "tail -40 log.solver").stdout
    if r.returncode != 0:
        print("SOLVER FAILED\n" + tail)
        return 1
    latest = wsl(case, "foamListTimes -latestTime -region gas | tail -1").stdout.strip()
    cells = {}
    for region in ["gas", *regions]:
        wsl(case, f"postProcess -region {region} -latestTime -func writeCellCentres > log.cc.{region} 2>&1 && postProcess -region {region} -latestTime -func writeCellVolumes > log.cv.{region} 2>&1")
        read = lambda name: wsl(case, f"cat {latest}/{region}/{name}").stdout
        cells[region] = {"C": read_vector_field(read("C")), "V": read_scalar_field(read("V")), "T": read_scalar_field(read("T"))}
        if region == "gas":
            cells[region]["U"] = read_vector_field(read("U"))
            cells[region]["p"] = read_scalar_field(read("p"))
    wsl(case, f"mkdir -p results && cp log.* results/")
    lines = [
        f"thermal: chtMultiRegionSimpleFoam v2606, {iterations} iterations requested, latest time {latest}",
        f"cell size max {cell_mm} mm; cells " + ", ".join(f"{r} {len(c['T'])}" for r, c in cells.items()),
        f"mesh {mesh_s:.0f} s, solve {solve_s:.0f} s",
        f"air {flow * 3600:.2f} m3/h = {mdot * 3600:.3f} kg/h; Q = {q:.1f} W; coke use {q / 28.2e6 * 3600:.3f} kg/h",
        f"inlet: true area {true_area:.1f} mm2, meshed {mesh_area:.1f} mm2 ({(mesh_area / true_area - 1) * 100:+.2f} %), velocity {velocity:.3f} m/s",
        "limits: no radiation, constant properties, uniform heat release, no chemistry, gaps <= 3 mm merged, round = equal-area square",
        "energy balance: NOT computed in this slice (UNVERIFIED)",
    ]
    by_snapped = {}
    for e, region, box in geo["solids"]:
        by_snapped[e.name] = (region, box)
    for e, box in geo["zones"]:
        by_snapped[e.name] = ("gas", box)
    for e in build.boxes:
        if e.name not in by_snapped:
            continue
        region, box = by_snapped[e.name]
        c = cells[region]
        lo = [v[0] / 1000 for v in box]
        hi = [v[1] / 1000 for v in box]
        picked = [i for i, p in enumerate(c["C"]) if all(lo[k] <= p[k] <= hi[k] for k in range(3))]
        if not picked:
            continue
        vol = sum(c["V"][i] for i in picked)
        mean = sum(c["T"][i] * c["V"][i] for i in picked) / vol - 273.15
        tmax = max(c["T"][i] for i in picked) - 273.15
        e.state["temperature_c"] = round(mean, 2)
        e.state["temperature_max_c"] = round(tmax, 2)
        limit = materials.get(e.part.material.extra.get("key", e.part.material.name), {}).get("max_service_c")
        flag = "  OVER max service" if limit and tmax > limit else ""
        lines.append(f"{e.name:10s} {region:16s} mean {mean:8.1f} C  max {tmax:8.1f} C  cells {len(picked)}{flag}")
    g = cells["gas"]
    lines.append(f"gas max {max(g['T']) - 273.15:.1f} C, max speed {max(math.sqrt(u[0]**2 + u[1]**2 + u[2]**2) for u in g['U']):.2f} m/s")
    stride = max(1, len(g["T"]) // 100)
    build.extra["gas_samples"] = [
        {"x": round(g["C"][i][0] * 1000, 1), "y": round(g["C"][i][1] * 1000, 1), "z": round(g["C"][i][2] * 1000, 1),
         "velocity_ms": [round(v, 4) for v in g["U"][i]], "temperature_c": round(g["T"][i] - 273.15, 2), "pressure_pa": round(g["p"][i], 1)}
        for i in range(0, len(g["T"]), stride)
    ]
    lines.append("solver log tail:\n" + tail)
    path = save_result(build, folder)
    (folder / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:-1]))
    print(path)
    return 0
