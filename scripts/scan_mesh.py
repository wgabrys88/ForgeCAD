"""Place a measured mesh with a stored transform, or fit that transform once."""

import math
import os
import time
from pathlib import Path

import bpy
import numpy as np

from forgecad import config
from forgecad.quat import as_unit, rotate


def attach(build, align):
    spec = build.raw.get("scan")
    if not spec:
        return None
    started = time.perf_counter()
    mesh_path = Path(os.path.expandvars(spec["mesh"]))
    cam_path = Path(os.path.expandvars(spec["cameras"]))
    stored = spec.get("transform") or {}
    scale = float(stored.get("scale_mm") or 0.0)
    cache = _cache_path(mesh_path)
    if scale > 0.0 and not align and cache.exists():
        obj = _import_obj(cache)
        _relink(obj, mesh_path.parent)
        _place(obj, stored)
        _report(stored, mode="apply", load_s=time.perf_counter() - started, tris=len(obj.data.polygons))
        return obj
    obj = _import_obj(mesh_path)
    raw = _coords(obj)
    if scale > 0.0 and not align:
        _crop_keep(obj, _inside_box(raw, stored, _bounds(build)))
        _decimate(obj)
        _export(obj, cache, mesh_path.parent)
        _place(obj, stored)
        _report(stored, mode="apply", load_s=time.perf_counter() - started, tris=len(obj.data.polygons))
        return obj
    fitted = _fit(build, raw, _cameras(cam_path), spec["scale_part"])
    _place(obj, fitted)
    _views(build, fitted)
    if fitted["accepted"]:
        keep = _inside_box(raw, fitted, _bounds(build))
        _crop_keep(obj, keep)
        _decimate(obj)
        cache.parent.mkdir(parents=True, exist_ok=True)
        _export(obj, cache, mesh_path.parent)
        show = fitted
    else:
        print("SCAN reject=1 keep=stored", flush=True)
        bpy.data.objects.remove(obj, do_unlink=True)
        obj = _import_obj(cache)
        _relink(obj, mesh_path.parent)
        _place(obj, stored)
        show = stored
    show = dict(show)
    show["tris"] = len(obj.data.polygons)
    show["load_s"] = time.perf_counter() - started
    _report(show, mode="fit" if fitted["accepted"] else "apply")
    _entries(build, raw[:: max(1, len(raw) // config.SCAN_SAMPLES)], fitted if fitted["accepted"] else show)
    return obj


def _cache_path(mesh_path):
    stat = mesh_path.stat()
    key = f"{stat.st_size}_{stat.st_mtime_ns}_{config.SCAN_DECIMATE}"
    root = Path(os.path.expandvars("%LOCALAPPDATA%")) / "ForgeCAD" / "scan-cache" / key
    return root / "cropped.obj"


def _import_obj(path):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.obj_import(filepath=str(path), forward_axis="Y", up_axis="Z", validate_meshes=False)
    objs = list(bpy.context.selected_objects)
    win = _view()
    with win:
        bpy.context.view_layer.objects.active = objs[0]
        if len(objs) > 1:
            bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "scan"
    return obj


def _view():
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = next(item for item in area.regions if item.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def _coords(obj):
    flat = np.empty(len(obj.data.vertices) * 3, np.float64)
    obj.data.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3)


def _cameras(path):
    import json
    data = json.loads(path.read_text(encoding="utf-8"))
    return np.array([[float(v) for v in pose["pose"]["transform"]["center"]] for pose in data["poses"]])


def _fit(build, raw, cameras, part_name):
    rng = np.random.default_rng(config.RNG_SEED)
    sample = raw[rng.choice(len(raw), min(config.SCAN_SAMPLES, len(raw)), replace=False)]
    normal, point = _plane(sample, cameras.mean(0), rng)
    up = _from_to(normal, np.array([0.0, 0.0, 1.0]))
    centre = _project(cameras.mean(0), normal, point)
    flat = cameras - centre - np.outer((cameras - centre) @ normal, normal)
    radius = float(np.linalg.norm(flat, axis=1).max()) * config.SCAN_COARSE_RING
    offset = raw - centre
    coarse = raw[np.linalg.norm(offset - np.outer(offset @ normal, normal), axis=1) <= radius]
    upright = _turn(up, coarse - centre)
    low_z, high_z = np.percentile(upright[:, 2], [2, 98])
    if abs(float(low_z)) > abs(float(high_z)):
        up = _mul((0.0, 1.0, 0.0, 0.0), up)
        upright = _turn(up, coarse - centre)
    bounds = _bounds(build)
    seed, spread = _scale_guess(upright[:, 2], _part_sizes(build, part_name), bounds[1][2] - bounds[0][2])
    entries = [e for e in build.boxes if not e.dynamic and e.part]
    box_centre = (bounds[0] + bounds[1]) / 2
    tall = upright[:, 2] > config.SCAN_TALL_MM / max(seed, 1.0)
    hint = upright[tall, :2] if int(tall.sum()) > 50 else upright[:, :2]
    yaw0 = _yaw_hint(hint, bounds)
    lifted = coarse[upright[:, 2] > config.SCAN_GROUND_MM / max(seed, 1.0)]
    if len(lifted) < 50:
        lifted = coarse
    picked = lifted[:: max(1, len(lifted) // config.SCAN_SAMPLES)]
    candidates = []
    for turn in (yaw0, yaw0 + math.pi / 2, yaw0 + math.pi, yaw0 + 3 * math.pi / 2):
        candidates.append(_yaw_fit(picked, entries, up, turn, seed, centre, box_centre, bounds, spread))
    best = min(candidates, key=lambda item: item["rms_mm"])
    best["accepted"] = _passes(best)
    for item in candidates:
        print("SCAN candidate yaw=%.3f scale_mm=%.4f rms_mm=%.4f inlier_frac=%.3f coverage_x=%.3f coverage_y=%.3f accepted=%d" % (
            item["yaw"], item["scale_mm"], item["rms_mm"], item["inlier_frac"], item["coverage_x"], item["coverage_y"], int(_passes(item))), flush=True)
    return best


def _plane(sample, cameras, rng):
    best_n, best = 0, None
    tol = 0.008
    for _ in range(config.SCAN_RANSAC):
        tri = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        count = int(np.count_nonzero(np.abs((sample - tri[0]) @ normal) < tol))
        if count > best_n:
            best_n, best = count, (normal, tri[0])
    normal, origin = best
    close = np.abs((sample - origin) @ normal) < tol
    cloud = sample[close]
    centre = cloud.mean(0)
    _, _, vt = np.linalg.svd(cloud - centre, full_matrices=False)
    normal = vt[-1]
    if np.dot(normal, cameras - centre) < 0:
        normal = -normal
    return normal, centre


def _from_to(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    w = 1.0 + float(np.dot(a, b))
    if w < 1e-8:
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, axis)
        return (0.0, *(axis / np.linalg.norm(axis)))
    quat = np.array([w, *axis])
    return tuple(quat / np.linalg.norm(quat))


def _project(point, normal, origin):
    return point - normal * np.dot(point - origin, normal)


def _turn(quat, points):
    points = np.asarray(points, dtype=np.float64)
    single = points.ndim == 1
    if single:
        points = points.reshape(1, 3)
    w, x, y, z = quat
    axis = np.array([x, y, z])
    tangent = 2.0 * np.cross(axis, points)
    out = points + w * tangent + np.cross(axis, tangent)
    return out[0] if single else out


def _part_sizes(build, name):
    for entry in build.boxes:
        if entry.part and entry.part.name == name:
            return tuple(sorted(entry.part.raw["size"]))
    raise KeyError(name)


def _bounds(build):
    lows, highs = [], []
    for entry in build.boxes:
        if entry.dynamic:
            continue
        corners = np.array([[x, y, z] for x in (0, entry.dx) for y in (0, entry.dy) for z in (0, entry.dz)])
        world = np.array([rotate(entry.rotation, row) for row in corners - np.array([entry.dx, entry.dy, entry.dz]) / 2])
        world += np.array(entry.centre)
        lows.append(world.min(0))
        highs.append(world.max(0))
    return np.vstack(lows).min(0), np.vstack(highs).max(0)


def _scale_guess(heights, sizes, build_height):
    span = float(np.percentile(heights, 98) - np.percentile(heights, 2))
    seed = build_height / span
    hist, edges = np.histogram(heights, bins=64)
    peaks = np.where((hist[1:-1] > hist[:-2]) & (hist[1:-1] > hist[2:]) & (hist[1:-1] > np.median(hist)))[0] + 1
    gaps = np.diff(edges[peaks]) if len(peaks) > 2 else np.array([])
    spread = 0.0
    if len(gaps):
        ratios = seed * gaps
        nearest = [min(sizes, key=lambda size: abs(size - gap) / size) for gap in ratios]
        if min(abs(a - b) / b for a, b in zip(ratios, nearest)) < 0.15:
            seed = float(np.median([size / gap for size, gap in zip(nearest, gaps)]))
            spread = float(np.ptp(seed * gaps))
    return seed, spread


def _yaw_hint(xy, bounds):
    low, high = bounds
    build = high - low
    cloud = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
    target = np.array([1.0, 0.0]) if build[0] >= build[1] else np.array([0.0, 1.0])
    return math.atan2(target[1], target[0]) - math.atan2(cloud[1], cloud[0])


def _yaw(angle):
    half = angle / 2
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _mul(q1, q0):
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    return (w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0, w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
            w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0, w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0)


def _focus(points, quat, ground_z, seed):
    turned = _turn(quat, points)
    height = turned[:, 2] - ground_z
    tall = height > config.SCAN_TALL_MM / max(seed, 1.0)
    xy = turned[tall, :2]
    if len(xy) < 30:
        return turned.mean(0)
    hist, xedges, yedges = np.histogram2d(xy[:, 0], xy[:, 1], bins=40)
    i, j = np.unravel_index(int(hist.argmax()), hist.shape)
    x0, x1 = xedges[max(0, i - 1)], xedges[min(len(xedges) - 1, i + 2)]
    y0, y1 = yedges[max(0, j - 1)], yedges[min(len(yedges) - 1, j + 2)]
    chosen = xy[(xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)]
    centre = chosen.mean(0) if len(chosen) else xy.mean(0)
    return np.array([centre[0], centre[1], 0.0])


def _yaw_fit(points, entries, up, yaw, seed, centre, box_centre, bounds, spread):
    quat = _mul(_yaw(yaw), up)
    ground = _turn(quat, centre)
    scale = seed
    shift = box_centre[:2] - scale * _focus(points, quat, ground[2], seed)[:2]
    band = config.SCAN_INLIER_MM
    for _ in range(config.SCAN_ICP_ITERS):
        moved = _placed(points, quat, scale, shift, ground[2])
        nearest, dist = _nearest(moved, entries)
        keep = dist < band
        if int(keep.sum()) < 30:
            keep = dist < band * 4
        if int(keep.sum()) < 30:
            break
        scale, shift = _scale_xy(points[keep], nearest[keep], quat, ground[2])
        if scale <= 0:
            break
    moved = _placed(points, quat, scale, shift, ground[2])
    _, dist = _nearest(moved, entries)
    gate = _gate(moved, dist, bounds)
    translation = [float(shift[0]), float(shift[1]), float(-scale * ground[2])]
    return dict(scale_mm=float(scale), scale_hist_mm=seed, scale_icp_mm=float(scale), scale_kept="yaw",
                rotation=list(as_unit(quat)), translation_mm=translation, edge_spread_mm=spread,
                yaw=float(yaw), up=list(_turn(up, np.array([0.0, 0.0, 1.0]))), **gate)


def _placed(points, quat, scale, shift, ground_z):
    moved = scale * _turn(quat, points)
    moved = np.array(moved, copy=True)
    moved[:, 0] += shift[0]
    moved[:, 1] += shift[1]
    moved[:, 2] -= scale * ground_z
    return moved


def _scale_xy(raw, target, quat, ground_z):
    turned = _turn(quat, raw)
    count = len(raw)
    design = np.zeros((3 * count, 3))
    design[0::3, 0] = turned[:, 0]
    design[0::3, 1] = 1.0
    design[1::3, 0] = turned[:, 1]
    design[1::3, 2] = 1.0
    design[2::3, 0] = turned[:, 2] - ground_z
    solved, *_ = np.linalg.lstsq(design, target.ravel(), rcond=None)
    return float(solved[0]), solved[1:3]


def _gate(moved, dist, bounds):
    low, high = bounds
    pad = config.SCAN_INLIER_MM
    inside = np.all((moved >= low - pad) & (moved <= high + pad), axis=1)
    chosen = dist[inside]
    near = chosen < config.SCAN_INLIER_MM
    rms = float(np.sqrt(np.mean(chosen[near] ** 2))) if near.any() else float("inf")
    return dict(rms_mm=rms, inlier_frac=float(near.mean()) if len(chosen) else 0.0,
                coverage_x=_bins(moved[inside][near], low, high, 0),
                coverage_y=_bins(moved[inside][near], low, high, 1))


def _bins(points, low, high, axis):
    if len(points) == 0:
        return 0.0
    edges = np.arange(low[axis], high[axis] + config.SCAN_BIN_MM, config.SCAN_BIN_MM)
    if len(edges) < 2:
        return 0.0
    marks = np.zeros(len(edges) - 1, dtype=bool)
    index = np.digitize(points[:, axis], edges) - 1
    index = index[(index >= 0) & (index < len(marks))]
    marks[index] = True
    return float(marks.mean())


def _passes(item):
    return item["rms_mm"] <= config.SCAN_RMS_MAX_MM and item["inlier_frac"] >= config.SCAN_INLIER_FRAC and item["coverage_x"] >= config.SCAN_COVERAGE and item["coverage_y"] >= config.SCAN_COVERAGE


def _umeyama(src, dst):
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    src_c, dst_c = src - mu_s, dst - mu_d
    cov = dst_c.T @ src_c / n
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / (np.sum(src_c ** 2) / n))
    return scale, rot, mu_d - scale * rot @ mu_s


def _mat_quat(rot):
    t = float(np.trace(rot))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        quat = (0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s)
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2
        quat = ((rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s)
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2
        quat = ((rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2
        quat = ((rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s)
    return quat


def _nearest(points, entries):
    best = np.zeros_like(points)
    dist = np.full(len(points), np.inf)
    for entry in entries:
        half = np.array([entry.dx, entry.dy, entry.dz]) / 2
        quat = entry.rotation
        inverse = (quat[0], -quat[1], -quat[2], -quat[3])
        local = _turn(inverse, points - np.array(entry.centre))
        clamped = np.clip(local, -half, half)
        inside = np.all(np.abs(local) <= half, axis=1)
        if inside.any():
            room = half - np.abs(local[inside])
            axis = room.argmin(1)
            sign = np.sign(local[inside, axis])
            sign[sign == 0] = 1
            clamped[inside, axis] = sign * half[axis]
        world = _turn(quat, clamped) + np.array(entry.centre)
        gap = np.linalg.norm(world - points, axis=1)
        take = gap < dist
        dist[take] = gap[take]
        best[take] = world[take]
    return best, dist


def _inside_box(raw, transform, bounds):
    quat = tuple(transform["rotation"])
    moved = transform["scale_mm"] * _turn(quat, raw) + np.array(transform["translation_mm"])
    low, high = bounds
    pad = config.SCAN_MARGIN_MM
    return np.all((moved >= low - pad) & (moved <= high + pad), axis=1)


def _crop_keep(obj, keep):
    mesh = obj.data
    select = np.ones(len(mesh.vertices), dtype=bool)
    select[keep] = False
    mesh.vertices.foreach_set("select", select)
    with _view():
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="VERT")
        bpy.ops.object.mode_set(mode="OBJECT")


def _decimate(obj):
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = config.SCAN_DECIMATE
    with _view():
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)


def _export(obj, cache, source):
    cache.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(filepath=str(cache), export_selected_objects=True, forward_axis="Y", up_axis="Z",
                          export_uv=True, export_normals=True, export_materials=True)
    mtl = cache.with_suffix(".mtl")
    if mtl.exists():
        lines = []
        for line in mtl.read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("map_kd"):
                leaf = "texture_1002.exr" if "1002" in line else "texture_1001.exr"
                line = "map_Kd " + str((source / leaf).resolve())
            lines.append(line)
        mtl.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _relink(obj, source):
    for material in obj.data.materials:
        if not material or not material.node_tree:
            continue
        nodes = material.node_tree.nodes
        leaf = "texture_1002.exr" if "1002" in material.name else "texture_1001.exr"
        path = source / leaf
        if not path.exists():
            continue
        image = bpy.data.images.load(str(path), check_existing=True)
        image.colorspace_settings.name = "Linear Rec.709"
        node = next((item for item in nodes if item.type == "TEX_IMAGE"), None)
        if node is None:
            node = nodes.new("ShaderNodeTexImage")
            principled = next(item for item in nodes if item.type == "BSDF_PRINCIPLED")
            material.node_tree.links.new(node.outputs["Color"], principled.inputs["Base Color"])
        node.image = image
        principled = next((item for item in nodes if item.type == "BSDF_PRINCIPLED"), None)
        if principled:
            principled.inputs["Roughness"].default_value = 0.9
        if "1002" in material.name:
            mapping = nodes.new("ShaderNodeMapping")
            mapping.inputs["Location"].default_value[0] = -1.0
            texcoord = nodes.new("ShaderNodeTexCoord")
            links = material.node_tree.links
            links.new(texcoord.outputs["UV"], mapping.inputs["Vector"])
            links.new(mapping.outputs["Vector"], node.inputs["Vector"])


def _place(obj, transform):
    from mathutils import Matrix, Quaternion, Vector
    scale = transform["scale_mm"] / 1000.0
    shift = Vector(transform["translation_mm"]) / 1000.0
    obj.matrix_world = Matrix.LocRotScale(shift, Quaternion(transform["rotation"]), Vector((scale, scale, scale)))


def _report(transform, mode, load_s=None, tris=None):
    load_s = transform.get("load_s", load_s)
    tris = transform.get("tris", tris)
    quat = transform["rotation"]
    shift = transform["translation_mm"]
    print("SCAN mode=%s scale_hist_mm=%s scale_icp_mm=%s scale_kept=%s edge_spread_mm=%s rms_mm=%s inlier_frac=%s coverage_x=%s coverage_y=%s qw=%s qx=%s qy=%s qz=%s tx=%s ty=%s tz=%s tris=%s load_s=%.3f" % (
        mode, _num(transform.get("scale_hist_mm", transform["scale_mm"])), _num(transform.get("scale_icp_mm", transform["scale_mm"])),
        transform.get("scale_kept", "stored"), _num(transform.get("edge_spread_mm")), _num(transform.get("rms_mm")),
        _num(transform.get("inlier_frac")), _num(transform.get("coverage_x")), _num(transform.get("coverage_y")),
        quat[0], quat[1], quat[2], quat[3], shift[0], shift[1], shift[2], tris, load_s or 0.0), flush=True)


def _num(value):
    return "nan" if value is None else f"{float(value):.6g}"


def _views(build, fitted):
    from mathutils import Vector
    low, high = _bounds(build)
    centre = (low + high) / 2
    target = Vector(centre) / 1000
    window = bpy.context.window_manager.windows[0]
    area = next(item for item in window.screen.areas if item.type == "VIEW_3D")
    region = area.spaces.active.region_3d
    root = Path(__file__).resolve().parents[1] / "out" / "shots"
    root.mkdir(parents=True, exist_ok=True)
    for name, offset in (("a_top", (0.0, -0.05, 2.6)), ("a_side", (2.4, -0.2, 0.35))):
        eye = target + Vector(offset)
        region.view_location = target
        region.view_rotation = (target - eye).normalized().to_track_quat("-Z", "Y")
        region.view_distance = (eye - target).length
        bpy.context.view_layer.update()
        with _view():
            bpy.ops.screen.screenshot(filepath=str(root / f"{name}.png"), check_existing=False)
    print(f"SCAN views accepted={int(fitted['accepted'])}", flush=True)


def _entries(build, raw, transform):
    moved = transform["scale_mm"] * _turn(tuple(transform["rotation"]), raw) + np.array(transform["translation_mm"])
    for entry in build.boxes:
        if entry.dynamic or entry.part is None:
            continue
        _, dist = _nearest(moved, [entry])
        near = dist[dist < 30.0]
        median = float(np.median(near)) if len(near) else float("inf")
        print(f"ENTRY name={entry.name} median_mm={median:.2f} n={len(near)}", flush=True)

