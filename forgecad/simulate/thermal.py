"""Steady coupled airflow + coke fire + heat: chtMultiRegionSimpleFoam (OpenFOAM v2606, native Windows build).

Slice simplifications (all reported): rectilinear blockMesh grid, gaps <= 3 mm merged,
round sections as equal-area squares, rotated parts by cell centre, constant material properties, no radiation."""

from __future__ import annotations

import math
import os
import subprocess
import time
from itertools import product
from pathlib import Path

from forgecad import config
from forgecad.model import load_materials, repo_root
from forgecad.quat import rotate
from forgecad.simulate import out_dir, save_result
from forgecad.simulate.foamfiles import (
    case_files, field_files, read_scalar_field, read_vector_field,
)

GAP_MM = 3.0
RHO_AIR = 1.204
Q_PER_KG_AIR = 2.85e6


def foam(case: str, command: str) -> subprocess.CompletedProcess:
    """One bash line in the native OpenFOAM (its MSYS2 shell, MinGW binaries) inside the case folder (posix path)."""
    root = Path(config.OPENFOAM_DIR)
    project = root / "msys64" / "home" / "ofuser" / "OpenFOAM" / f"OpenFOAM-{config.OPENFOAM_VERSION}"
    plat = project / "platforms" / config.OPENFOAM_ARCH
    paths = [plat / "bin", plat / "lib", plat / "lib" / "dummy", plat / "lib" / "mpi", root / "msys64" / "usr" / "bin"]
    env = {**os.environ, "WM_PROJECT_DIR": str(project), "FOAM_SIGFPE": "1",
           "PATH": os.pathsep.join([*map(str, paths), os.environ["PATH"]])}
    line = f"mkdir -p '{case}' && cd '{case}' && {command}"
    return subprocess.run([str(root / "msys64" / "usr" / "bin" / "bash.exe"), "-c", line], env=env,
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)


def posix(path) -> str:
    p = str(Path(path).resolve()).replace("\\", "/")
    return f"/{p[0].lower()}{p[2:]}"


def domain(build):
    if "domain_mm" in build.extra:
        x, y, z, dx, dy, dz = build.extra["domain_mm"]
        return [(x, x + dx), (y, y + dy), (z, z + dz)]
    free = [obox(e)[0] for e in build.boxes if not e.props.get("anchored")]
    lo = [min(b[i][0] for b in free) for i in range(3)]
    hi = [max(b[i][1] for b in free) for i in range(3)]
    return [(lo[0] - 150, hi[0] + 150), (lo[1] - 150, hi[1] + 150), (max(0.0, lo[2] - 150), hi[2] + 400)]


def _clip(box, dom):
    out = [(max(a, d0), min(b, d1)) for (a, b), (d0, d1) in zip(box, dom)]
    return out if all(b > a for a, b in out) else None


def obox(e, side=None):
    """Entry pose as an oriented box (mm): world AABB, centre, local axes as world unit vectors,
    half sizes. side: square cross-section of a tube about its props axis."""
    c, h = e.centre, [e.dx / 2, e.dy / 2, e.dz / 2]
    if side is not None:
        axis = "xyz".index(e.props.get("axis", "z"))
        h = [v if i == axis else side / 2 for i, v in enumerate(h)]
    r = [rotate(e.rotation, (float(k == 0), float(k == 1), float(k == 2))) for k in range(3)]
    ext = [sum(abs(r[k][i]) * h[k] for k in range(3)) for i in range(3)]
    return [(c[i] - ext[i], c[i] + ext[i]) for i in range(3)], c, r, h


def inside(p, ob):
    box, c, r, h = ob
    return all(a <= v <= b for v, (a, b) in zip(p, box)) and all(
        abs((p[0] - c[0]) * r[k][0] + (p[1] - c[1]) * r[k][1] + (p[2] - c[2]) * r[k][2]) <= h[k] + 1e-9 for k in range(3))


def _inlet(e, ob, dom):
    """Where a tube bore enters the domain from its outer end: (entry, axis, side, face box mm, inward unit axis)."""
    _, c, r, h = ob
    k = "xyz".index(e.props.get("axis", "z"))
    for s in (1, -1):
        p = [c[i] + s * h[k] * r[k][i] for i in range(3)]
        d = [-s * r[k][i] for i in range(3)]
        if all(a <= v <= b for v, (a, b) in zip(p, dom)):
            continue
        t, axis = max(((dom[i][d[i] < 0] - p[i]) / d[i], i) for i in range(3) if abs(d[i]) > 1e-12)
        x = [p[i] + t * d[i] for i in range(3)]
        if not (0 < t < 2 * h[k] and all(dom[i][0] <= x[i] <= dom[i][1] for i in range(3) if i != axis)):
            continue
        v = dom[axis][d[axis] < 0]
        corners = {sg: [c[i] + sum(sg[j] * h[j] * r[j][i] for j in range(3)) for i in range(3)] for sg in product((-1, 1), repeat=3)}
        hits = [[q[i] + (v - q[axis]) / (w[axis] - q[axis]) * (w[i] - q[i]) for i in range(3)]
                for sg, q in corners.items() for j in range(3) if sg[j] < 0
                for w in [corners[sg[:j] + (1,) + sg[j + 1:]]] if (q[axis] - v) * (w[axis] - v) < 0]
        face = [(max(min(q[i] for q in hits), dom[i][0]), min(max(q[i] for q in hits), dom[i][1])) for i in range(3)]
        face[axis] = (v - 0.1, v + 0.1)
        return e, axis, int(d[axis] < 0), face, d
    return None


def _region_of(e, materials):
    key = e.part.material.extra.get("key", e.part.material.name)
    if materials[key]["phase"] == "granular":
        return "gas"
    return key


def build_geometry(build, materials):
    """Domain, merged grid planes and every entry pose as an oriented box: solids, tube bores
    (carve), gas zones, and inlets where a tube bore crosses a domain face."""
    dom = domain(build)
    solids, carve, zones, inlets = [], [], [], []
    for e in build.boxes:
        region = _region_of(e, materials)
        tube = e.part.shape == "tube"
        if tube:
            od, wall = e.part.extra["outer_diameter_mm"], e.part.extra["wall_mm"]
            bore = math.sqrt(math.pi / 4) * (od - 2 * wall)
        ob = obox(e, bore + 2 * wall if tube else None)
        if _clip(ob[0], dom) is None:
            continue
        if region == "gas":
            zones.append((e, ob))
            continue
        solids.append((e, region, ob))
        if tube:
            carve.append(obox(e, bore))
            if inlet := _inlet(e, carve[-1], dom):
                inlets.append(inlet)
    boxes = [_clip(ob[0], dom) for ob in [*(s[2] for s in solids), *carve, *(z[1] for z in zones)]] + [i[3] for i in inlets]
    planes = []
    for i in range(3):
        coords = sorted({dom[i][0], dom[i][1], *[c for b in boxes for c in b[i] if dom[i][0] <= c <= dom[i][1]]})
        clusters = [[coords[0]]]
        for c in coords[1:]:
            if c - clusters[-1][-1] <= GAP_MM:
                clusters[-1].append(c)
            else:
                clusters.append([c])
        planes.append([next((c for c in cl if c in dom[i]), sum(cl) / len(cl)) for cl in clusters])
    return {"domain": dom, "planes": planes, "solids": solids, "carve": carve, "zones": zones, "inlets": inlets}


def voxels(geo, cell_mm):
    """Cell centres (mm) in blockMesh order (x fastest) and their owner: the first solid region
    holding the centre that no other-region tube or bore cuts, else gas; bed = gas indices in the zone."""
    axes, edges = [], []
    for planes in geo["planes"]:
        c, f = [], [planes[0]]
        for a, b in zip(planes, planes[1:]):
            k = max(1, math.ceil((b - a) / cell_mm - 1e-9))
            c.extend(a + (i + 0.5) * (b - a) / k for i in range(k))
            f.extend(a + (i + 1) * (b - a) / k for i in range(k))
        axes.append(c)
        edges.append(f)
    regions = sorted({rg for _, rg, _ in geo["solids"]})
    tubes = [(rg, ob) for e, rg, ob in geo["solids"] if e.part.shape == "tube"]
    sets = {rg: ([ob for _, r2, ob in geo["solids"] if r2 == rg], [ob for r2, ob in tubes if r2 != rg] + geo["carve"]) for rg in regions}
    owner, centres = [], {rg: [] for rg in ["gas", *regions]}
    for z in axes[2]:
        for y in axes[1]:
            for x in axes[0]:
                p = (x, y, z)
                o = next((rg for rg in regions if any(inside(p, ob) for ob in sets[rg][0]) and not any(inside(p, ob) for ob in sets[rg][1])), "gas")
                owner.append(o)
                centres[o].append(p)
    bed = [i for i, p in enumerate(centres["gas"]) if inside(p, geo["zones"][0][1])]
    return {"axes": axes, "edges": edges, "centres": centres, "owner": owner, "bed": bed}


def inlet_velocity(geo, cells, flow):
    """Inflow vector (m/s) along the tube axis that carries flow (m3/s) through the inlet faces
    opening onto gas cells, and that face area (mm2)."""
    _, axis, side, face, d = geo["inlets"][0]
    a, b = [i for i in range(3) if i != axis]
    n, ed, area = [len(v) for v in cells["axes"]], cells["edges"], 0.0
    for i, ca in enumerate(cells["axes"][a]):
        for j, cb in enumerate(cells["axes"][b]):
            ijk = [0, 0, 0]
            ijk[axis], ijk[a], ijk[b] = side * (n[axis] - 1), i, j
            if face[a][0] <= ca <= face[a][1] and face[b][0] <= cb <= face[b][1] and cells["owner"][ijk[0] + n[0] * (ijk[1] + n[1] * ijk[2])] == "gas":
                area += (ed[a][i + 1] - ed[a][i]) * (ed[b][j + 1] - ed[b][j])
    speed = flow / (area * 1e-6 * abs(d[axis]))
    return [speed * v for v in d], area


def run_thermal(build, cell_mm: float, iterations: int) -> int:
    materials = load_materials(repo_root() / "parts")
    geo = build_geometry(build, materials)
    vox = voxels(geo, cell_mm)
    blowers = [e for e in build.boxes if "blower" in e.props]
    flow = sum(e.props["blower"]["flow_m3h"] for e in blowers) / 3600.0
    t_in = blowers[0].props["blower"]["temperature_c"] + 273.15
    mdot = flow * RHO_AIR
    q = mdot * Q_PER_KG_AIR
    u, mesh_area = inlet_velocity(geo, vox, flow)
    ambient = build.extra.get("ambient", {"temperature_c": 20, "pressure_pa": 101325})
    files = case_files(geo, vox, materials, cell_mm, iterations, q, ambient["pressure_pa"])
    folder = out_dir(build, "thermal")
    case = posix(folder / "run")
    foam(case, "rm -rf 0 0.regions constant system [1-9]*")
    stage = folder / "case"
    for rel, text in files.items():
        path = stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    regions = sorted({r for _, r, _ in geo["solids"]})
    for rel, text in field_files(regions, u, t_in, ambient).items():
        path = stage / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    src = posix(stage)
    steps = [
        f"cp -r {src}/. .",
        "blockMesh > log.blockMesh 2>&1",
        "topoSet > log.topoSet 2>&1",
        "createPatch -overwrite > log.createPatch 2>&1",
        "splitMeshRegions -cellZones -overwrite > log.split 2>&1",
        "topoSet -region gas > log.topoSet.bed 2>&1",
        "rm -rf 0 && cp -r 0.regions 0",
    ]
    t0 = time.time()
    for step in steps:
        r = foam(case, step)
        if r.returncode != 0:
            print(f"FAILED: {step}\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
            print(foam(case, "tail -30 $(ls -t log.* | head -1)").stdout)
            return 1
    mesh_s = time.time() - t0
    t0 = time.time()
    r = foam(case, "chtMultiRegionSimpleFoam > log.solver 2>&1")
    solve_s = time.time() - t0
    tail = foam(case, "tail -40 log.solver").stdout
    if r.returncode != 0:
        print("SOLVER FAILED\n" + tail)
        return 1
    latest = foam(case, "ls -d [0-9]* | sort -n | tail -1").stdout.strip()
    cells = {}
    for region in ["gas", *regions]:
        foam(case, f"postProcess -region {region} -latestTime -func writeCellCentres > log.cc.{region} 2>&1 && postProcess -region {region} -latestTime -func writeCellVolumes > log.cv.{region} 2>&1")
        read = lambda name: foam(case, f"cat {latest}/{region}/{name}").stdout
        cells[region] = {"C": read_vector_field(read("C")), "V": read_scalar_field(read("V")), "T": read_scalar_field(read("T"))}
        if region == "gas":
            cells[region]["U"] = read_vector_field(read("U"))
            cells[region]["p"] = read_scalar_field(read("p"))
    foam(case, f"mkdir -p results && cp log.* results/")
    lines = [
        f"thermal: chtMultiRegionSimpleFoam v2606, {iterations} iterations requested, latest time {latest}",
        f"cell size max {cell_mm} mm; cells " + ", ".join(f"{r} {len(c['T'])}" for r, c in cells.items()),
        f"mesh {mesh_s:.0f} s, solve {solve_s:.0f} s",
        f"air {flow * 3600:.2f} m3/h = {mdot * 3600:.3f} kg/h; Q = {q:.1f} W; coke use {q / 28.2e6 * 3600:.3f} kg/h",
        f"inlet: {mesh_area:.1f} mm2 of gas faces, velocity ({u[0]:.3f} {u[1]:.3f} {u[2]:.3f}) m/s along the tube",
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
        region, ob = by_snapped[e.name]
        c = cells[region]
        picked = [i for i, p in enumerate(c["C"]) if inside([v * 1000 for v in p], ob)]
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
