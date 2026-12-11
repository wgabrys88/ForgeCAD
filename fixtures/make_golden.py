"""Golden hidden-line fixture for forge_base_v1, using techdraw3d v2 logic exactly."""
import json, math, sys
import numpy as np
sys.path.insert(0, ".")
import techdraw3d as t
s = json.load(open("forge_base_v1.json"))
boxes = s["boxes"]; elev, azim = s.get("elev", 35), s.get("azim", -35)
e, a = math.radians(elev), math.radians(azim)
view = np.array([math.cos(e)*math.cos(a), math.cos(e)*math.sin(a), math.sin(e)])
solids = [t.bounds(b) for b in boxes if not b.get("phantom")]
vis = lambda pt: not any(t.ray_hits_interior(pt + view*1e-3, view, bb) for bb in solids)
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
drawn, out = set(), []
for b in boxes:
    x0,y0,z0,x1,y1,z1 = t.bounds(b)
    v = [np.array(p,float) for p in [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]]
    for i,j in EDGES:
        key = tuple(sorted([tuple(v[i]), tuple(v[j])]))
        if key in drawn: continue
        drawn.add(key); p,q = v[i],v[j]
        n = max(12, int(np.linalg.norm(q-p)/4))
        f = [vis(p+(q-p)*(k+0.5)/n) for k in range(n)]
        k = 0
        while k < n:
            m = k
            while m+1 < n and f[m+1] == f[k]: m += 1
            A, B = p+(q-p)*k/n, p+(q-p)*(m+1)/n
            out.append({"part": b["name"], "group": b.get("group"), "from": [round(c,3) for c in A], "to": [round(c,3) for c in B], "state": "visible" if f[k] else "hidden"})
            k = m+1
overlaps = [(boxes[i]["name"], boxes[j]["name"]) for i in range(len(boxes)) for j in range(i+1,len(boxes)) if t.overlaps(boxes[i], boxes[j])]
json.dump({"view": {"elev": elev, "azim": azim, "projection": "ortho"}, "segments": out, "overlaps": overlaps,
           "overall_mm": [578, 358, 344]}, open("forge_base_v1_golden_edges.json","w"), indent=1)
print(len(out), "segments;", sum(o["state"]=="visible" for o in out), "visible;", sum(o["state"]=="hidden" for o in out), "hidden; overlaps:", overlaps, "; unique edges:", len(drawn))
