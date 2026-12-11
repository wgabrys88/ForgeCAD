#!/usr/bin/env python3
"""techdraw3d v2 - semi-transparent 3D technical drawing of axis-aligned boxes.

Conventions (sources: ISO 128-2:2020 line types, ISO 5456-3:1996 axonometry,
CAD "separate colours per component group" practice):
  * parallel (axonometric) projection, Z axis vertical, parts axis-aligned
  * visible edges   -> continuous WIDE line        (ISO 128-2 type 01.2)
  * hidden edges    -> dashed NARROW line, 12d:3d  (ISO 128-2 type 02.1)
  * phantom parts   -> long-dashed double-dotted NARROW, 24:3:1:3:1:3
                       (ISO 128-2 type 05.1: adjacent / reference parts)
  * each group of parts (original, copy, floor ...) has its own face, edge
    and label colour, explained in a legend
  * hidden/visible is computed per piece of edge with exact ray-box tests,
    so an edge that is half covered is drawn half solid, half dashed

Usage: python3 techdraw3d.py spec.json out.png   (out.svg / out.pdf also work)

Spec (JSON), all lengths in mm:
{
 "title": "...", "note": "footer text with key dimensions and arithmetic",
 "units": "mm", "elev": 35, "azim": -35, "projection": "ortho",
 "alpha": 0.28,
 "groups": {"W1": {"label": "front wall", "color": "#e9a070", "edge": "#7a2e00"}, ...},
 "boxes": [{"name": "A1", "group": "W1", "x": 0, "y": 0, "z": 0,
            "dx": 114, "dy": 64, "dz": 230,
            "label_at": "front" | "top" | "none",   (optional, default front)
            "phantom": false,                         (optional)
            "color": "...", "edge": "..."}]           (optional overrides)
}
Axes: x = length, y = depth (front face at the smallest y), z = height.
"""
import sys, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

WIDE, NARROW = 1.6, 0.8                    # ISO 128-2 ratio wide:narrow = 2:1
HIDDEN = (0, (12, 3))                      # 02.1 dash 12d, gap 3d (scaled by lw)
PHANTOM = (0, (24, 3, 1, 3, 1, 3))         # 05.1
DEFAULT_GROUP = {"label": None, "color": "#e9b48a", "edge": "#000000"}
EPS = 1e-4


def bounds(b):
    return (b["x"], b["y"], b["z"], b["x"] + b["dx"], b["y"] + b["dy"], b["z"] + b["dz"])


def ray_hits_interior(p, d, bb):
    """True if ray p + t*d (t > EPS) passes through the open interior of box bb."""
    lo, hi = np.array(bb[:3], float), np.array(bb[3:], float)
    t0, t1 = EPS, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if not (lo[k] + EPS < p[k] < hi[k] - EPS):
                return False
        else:
            a, c = (lo[k] - p[k]) / d[k], (hi[k] - p[k]) / d[k]
            if a > c:
                a, c = c, a
            t0, t1 = max(t0, a), min(t1, c)
            if t1 - t0 <= EPS:
                return False
    return t1 - t0 > EPS


def overlaps(a, b):
    A, B = bounds(a), bounds(b)
    return all(min(A[k + 3], B[k + 3]) - max(A[k], B[k]) > EPS for k in range(3))


def main(spec_path, out):
    s = json.load(open(spec_path))
    boxes = s["boxes"]
    groups = s.get("groups", {})
    elev, azim = s.get("elev", 35), s.get("azim", -35)
    units, alpha = s.get("units", "mm"), s.get("alpha", 0.28)
    e, a = math.radians(elev), math.radians(azim)
    view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    solids = [bounds(b) for b in boxes if not b.get("phantom")]

    # modelling check: two solid parts must never occupy the same space
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if not boxes[i].get("phantom") and not boxes[j].get("phantom") and overlaps(boxes[i], boxes[j]):
                print(f"WARNING: {boxes[i].get('name')} overlaps {boxes[j].get('name')}")

    def visible(pt):
        q = pt + view * 1e-3
        return not any(ray_hits_interior(q, view, bb) for bb in solids)

    def style(b):
        g = dict(DEFAULT_GROUP, **groups.get(b.get("group"), {}))
        return b.get("color", g["color"]), b.get("edge", g["edge"])

    fig = plt.figure(figsize=(14, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type(s.get("projection", "ortho"))
    drawn = set()
    xs_all, ys_all, zs_all = [], [], []
    FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

    for b in boxes:
        x0, y0, z0, x1, y1, z1 = bounds(b)
        xs_all += [x0, x1]; ys_all += [y0, y1]; zs_all += [z0, z1]
        face, edge = style(b)
        ph = b.get("phantom", False)
        v = [np.array(p, float) for p in [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                           (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]]
        ax.add_collection3d(Poly3DCollection([[tuple(v[i]) for i in f] for f in FACES],
                            facecolors=face, edgecolors="none", alpha=alpha * (0.35 if ph else 1)))
        for i, j in EDGES:
            key = (tuple(v[i]), tuple(v[j])) if tuple(v[i]) < tuple(v[j]) else (tuple(v[j]), tuple(v[i]))
            if key in drawn:
                continue
            drawn.add(key)
            p, q = v[i], v[j]
            if ph:
                ax.plot(*zip(p, q), color=edge, lw=NARROW, ls=PHANTOM)
                continue
            n = max(12, int(np.linalg.norm(q - p) / 4))
            flags = [visible(p + (q - p) * (k + 0.5) / n) for k in range(n)]
            k = 0
            while k < n:                       # draw runs of equal visibility
                m = k
                while m + 1 < n and flags[m + 1] == flags[k]:
                    m += 1
                a_, b_ = p + (q - p) * k / n, p + (q - p) * (m + 1) / n
                if flags[k]:
                    ax.plot(*zip(a_, b_), color=edge, lw=WIDE, solid_capstyle="butt")
                else:
                    ax.plot(*zip(a_, b_), color=edge, lw=NARROW, ls=HIDDEN)
                k = m + 1
        where = b.get("label_at", "front")
        if b.get("name") and where != "none":
            if where == "top":
                lp = ((x0 + x1) / 2, (y0 + y1) / 2, z1 + 2)
            else:
                lp = ((x0 + x1) / 2, y0 - 3, (z0 + z1) / 2)
            ax.text(*lp, b["name"], fontsize=10.5, fontweight="bold", color=edge,
                    ha="center", va="center", zorder=100,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=edge, lw=0.6, alpha=0.88))

    # equal scale on all axes (true proportions), padded so thin objects stay readable
    X0, X1, Y0, Y1, Z0, Z1 = min(xs_all), max(xs_all), min(ys_all), max(ys_all), min(zs_all), max(zs_all)
    big = max(X1 - X0, Y1 - Y0, Z1 - Z0)
    lims = []
    for lo, hi in ((X0, X1), (Y0, Y1), (Z0, Z1)):
        span = max(hi - lo, 0.25 * big)
        c = (lo + hi) / 2 if span > hi - lo else None
        lims.append((c - span / 2, c + span / 2) if c is not None else (lo, hi))
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
    ax.set_box_aspect([l[1] - l[0] for l in lims])

    def ticks(vals, span):                     # ticks only at real part boundaries
        out_ = []
        for t in sorted(set(round(v) for v in vals)):
            if not out_ or t - out_[-1] > 0.04 * span:
                out_.append(t)
        return out_
    ax.set_xticks(ticks(xs_all, big)); ax.set_yticks(ticks(ys_all, big)); ax.set_zticks(ticks(zs_all, big))
    ax.set_xlabel(f"length [{units}]"); ax.set_ylabel(f"depth [{units}]"); ax.set_zlabel(f"height [{units}]")
    ax.view_init(elev=elev, azim=azim)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0.0)

    handles = [Line2D([], [], color="k", lw=WIDE, label="visible edge (ISO 128-2 01.2)"),
               Line2D([], [], color="k", lw=NARROW, ls=HIDDEN, label="hidden edge (ISO 128-2 02.1)")]
    if any(b.get("phantom") for b in boxes):
        handles.append(Line2D([], [], color="k", lw=NARROW, ls=PHANTOM, label="adjacent / reference part (05.1)"))
    for gid, g in groups.items():
        g = dict(DEFAULT_GROUP, **g)
        handles.append(Patch(facecolor=g["color"], edgecolor=g["edge"], label=g.get("label") or gid))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.93), fontsize=9.5, framealpha=0.9)

    fig.suptitle(s.get("title", "") + "\nsolid = visible edges, dashed = hidden edges",
                 fontsize=12, fontweight="bold")
    if s.get("note"):
        fig.text(0.5, 0.04, s["note"], ha="center", fontsize=9.5, wrap=True)
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"{out}  overall {X1-X0:g} x {Y1-Y0:g} x {Z1-Z0:g} {units} (length x depth x height)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
