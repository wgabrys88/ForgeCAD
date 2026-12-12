"""Wind-only 3D LBM (D3Q19, regularised BGK + Smagorinsky LES) over the forge bricks. Run from the repo root: python scripts/wind_lbm.py [dx or dx:spin_ft:avg_ft ...], e.g. python scripts/wind_lbm.py 40 20:3:5"""
import json, os, sys, time, numpy as np, numba as nb
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import wind_config as C

CV = np.array([(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),(1,1,0),(-1,-1,0),(1,-1,0),(-1,1,0),
               (1,0,1),(-1,0,-1),(1,0,-1),(-1,0,1),(0,1,1),(0,-1,-1),(0,1,-1),(0,-1,1)], dtype=np.int64)
W = np.array([1/3] + [1/18]*6 + [1/36]*12)
OPP = np.array([0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17], dtype=np.int64)


def qrot(q, v):  # rotate vectors v (...,3) by unit quaternion q = w x y z
    w, r = q[0], np.array(q[1:])
    t = 2 * np.cross(r, v)
    return v + w * t + np.cross(r, t)


class Scene:
    """Bricks only, from the scene JSON: min corner + size, rotation about the box centre."""
    def __init__(self, path):
        d = json.load(open(path)); base = os.path.dirname(path)
        self.boxes = [b for b in d["boxes"] if os.path.basename(b.get("part", d["part"])) in C.BRICK_PARTS]
        lo = np.array([[b["x"], b["y"], b["z"]] for b in self.boxes]); hi = lo + [[b["dx"], b["dy"], b["dz"]] for b in self.boxes]
        self.lo, self.hi = lo.min(0), hi.max(0)

    def voxelise(self, centres):
        solid = np.zeros(centres.shape[:3], bool)
        for b in self.boxes:
            half = np.array([b["dx"], b["dy"], b["dz"]]) / 2; c = np.array([b["x"], b["y"], b["z"]]) + half
            q = np.array(b.get("rotation", [1, 0, 0, 0])); qc = q * [1, -1, -1, -1]
            solid |= (np.abs(qrot(qc, centres - c)) < half).all(-1)
        return solid


@nb.njit(parallel=True, fastmath=True, cache=True)
def step(f, g, solid, sfull, spres, tau0, cs, uin, acc, cv, w, opp):
    nq, nx, ny, nz = f.shape
    feqi = np.empty(19)
    for q in range(19):
        cu = cv[q, 0] * uin
        feqi[q] = w[q] * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * uin * uin)
    for i in nb.prange(nx):
        fl = np.empty(19); fe = np.empty(19)
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k]:
                    continue
                for q in range(19):  # pull streaming
                    a = i - cv[q, 0]; b = j - cv[q, 1]; c = k - cv[q, 2]
                    if c < 0:
                        fl[q] = f[opp[q], i, j, k]          # ground: half-way bounce-back
                    elif a < 0:
                        fl[q] = f[q, i + 1, j, k]           # outlet (downstream, x min): zero gradient
                    elif a >= nx or b < 0 or b >= ny or c >= nz:
                        fl[q] = feqi[q]                     # far field
                    elif solid[a, b, c]:
                        fl[q] = f[opp[q], i, j, k]          # brick: half-way bounce-back
                    else:
                        fl[q] = f[q, a, b, c]
                rho = 0.0; ux = 0.0; uy = 0.0; uz = 0.0
                for q in range(19):
                    rho += fl[q]; ux += cv[q, 0] * fl[q]; uy += cv[q, 1] * fl[q]; uz += cv[q, 2] * fl[q]
                ux /= rho; uy /= rho; uz /= rho
                usq = ux * ux + uy * uy + uz * uz
                pxx = 0.0; pyy = 0.0; pzz = 0.0; pxy = 0.0; pxz = 0.0; pyz = 0.0
                for q in range(19):
                    cu = cv[q, 0] * ux + cv[q, 1] * uy + cv[q, 2] * uz
                    fe[q] = w[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq)
                    d = fl[q] - fe[q]
                    pxx += cv[q, 0] * cv[q, 0] * d; pyy += cv[q, 1] * cv[q, 1] * d; pzz += cv[q, 2] * cv[q, 2] * d
                    pxy += cv[q, 0] * cv[q, 1] * d; pxz += cv[q, 0] * cv[q, 2] * d; pyz += cv[q, 1] * cv[q, 2] * d
                pn = np.sqrt(pxx * pxx + pyy * pyy + pzz * pzz + 2 * (pxy * pxy + pxz * pxz + pyz * pyz))
                tau = 0.5 * (tau0 + np.sqrt(tau0 * tau0 + 18 * np.sqrt(2.0) * cs * cs * pn / rho))
                om = 1 - 1 / tau
                sf = sfull[i, j, k]; sp = spres[i, j, k]
                for q in range(19):
                    cx = cv[q, 0]; cy = cv[q, 1]; cz = cv[q, 2]
                    f1 = 4.5 * w[q] * ((cx * cx - 1 / 3) * pxx + (cy * cy - 1 / 3) * pyy + (cz * cz - 1 / 3) * pzz
                                       + 2 * (cx * cy * pxy + cx * cz * pxz + cy * cz * pyz))
                    v = fe[q] + om * f1
                    v += sf * (feqi[q] - v) + sp * (fe[q] / rho - fe[q])
                    g[q, i, j, k] = v
                acc[0, i, j, k] += rho; acc[1, i, j, k] += rho * ux; acc[2, i, j, k] += rho * uy; acc[3, i, j, k] += rho * uz


class Wind:
    def __init__(self, scene, dx):
        self.dx = dx; m = C.MARGIN; s = C.SPONGE
        lo = scene.lo - [m["down"] + s, m["side"] + s, 0]; hi = scene.hi + [m["up"] + s, m["side"] + s, m["top"] + s]
        lo = np.floor(lo / dx) * dx; lo[2] = 0.0
        self.n = np.ceil((hi - lo) / dx).astype(int); self.origin = lo
        ax = [lo[a] + (np.arange(self.n[a]) + 0.5) * dx for a in range(3)]
        self.ax = ax
        self.solid = scene.voxelise(np.stack(np.meshgrid(*ax, indexing="ij"), -1))
        ns = s / dx; X, Y, Z = np.meshgrid(*[np.arange(k, dtype=float) for k in self.n], indexing="ij")
        nx, ny, nz = self.n
        ramp = lambda d: C.SPONGE_MAX * np.clip(1 - d / ns, 0, 1) ** 2
        self.sfull = np.maximum.reduce([ramp(nx - 1 - X), ramp(Y), ramp(ny - 1 - Y), ramp(nz - 1 - Z)])
        self.spres = ramp(X)
        dt = C.U_LB * dx / 1000 / C.WIND_MS; self.dt = dt
        self.tau0 = 0.5 + 3 * C.NU_AIR * dt / (dx / 1000) ** 2
        self.uin = -C.U_LB

    def run(self):
        nx, ny, nz = self.n
        f = np.empty((19, nx, ny, nz)); u = self.uin
        for q in range(19):
            cu = CV[q, 0] * u; f[q] = W[q] * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * u * u)
        f[:, self.solid] = 0; g = f.copy(); acc = np.zeros((4, nx, ny, nz))
        ft = int(nx / C.U_LB); spin, avg = int(C.SPIN_FT * ft), int(C.AVG_FT * ft)
        t0 = time.time()
        for t in range(spin + avg):
            if t == spin: acc[:] = 0
            step(f, g, self.solid, self.sfull, self.spres, self.tau0, C.CS, self.uin, acc, CV, W, OPP)
            f, g = g, f
            if t % ft == 0: print(f"  dx {self.dx} step {t}/{spin+avg} {time.time()-t0:.0f}s nan={np.isnan(f[0]).any()}", flush=True)
        self.secs = time.time() - t0; self.steps = spin + avg
        self.mlups = (~self.solid).sum() * self.steps / self.secs / 1e6
        rho = acc[0] / avg; self.rho = rho
        self.u = np.where(self.solid, 0, acc[1:] / np.where(self.solid, 1, acc[0])) / C.U_LB  # speed / free stream (components)
        self.nan = int(np.isnan(f).sum())

    def save(self):
        p = f"{C.OUT}/wind_mean_{self.dx}mm.npz"
        np.savez_compressed(p, u=self.u[0] * C.WIND_MS, v=self.u[1] * C.WIND_MS, w=self.u[2] * C.WIND_MS, u_over_uinf=self.u,
                            solid=self.solid, cell_mm=self.dx, origin_mm=self.origin, wind_ms=C.WIND_MS)
        return p


class Report:
    def __init__(self, wind): self.w = wind

    def idx(self, a, r): c = self.w.ax[a]; return np.where((c > r[0]) & (c < r[1]))[0]

    def mass(self, scene):  # net mass flux through a control box hugging the forge (200 mm off the bricks, ground closes the bottom)
        w = self.w; m = 200
        I, J, K = self.idx(0, (scene.lo[0] - m, scene.hi[0] + m)), self.idx(1, (scene.lo[1] - m, scene.hi[1] + m)), self.idx(2, (0, scene.hi[2] + m))
        j = w.u * w.rho
        fl = [-j[0][I[0], J][:, K].sum(), j[0][I[-1], J][:, K].sum(), -j[1][I][:, J[0], K].sum(), j[1][I][:, J[-1], K].sum(), j[2][I][:, J][:, :, K[-1]].sum()]
        fl = np.array(fl); out, inn = fl[fl > 0].sum(), -fl[fl < 0].sum()
        return inn, out, abs(out - inn) / inn

    def dead(self):
        w = self.w; P = C.PIT
        I, J, K = self.idx(0, P["x"]), self.idx(1, P["y"]), self.idx(2, P["z"])
        sp = np.sqrt((w.u ** 2).sum(0))[np.ix_(I, J, K)]; air = ~w.solid[np.ix_(I, J, K)]
        dead = (sp < C.DEAD) & air; cell_l = (w.dx / 100) ** 3
        xs, zs = w.ax[0][I], w.ax[2][K]
        r = dict(pit_air_l=air.sum() * cell_l, dead_l=dead.sum() * cell_l, dead_frac=dead.sum() / air.sum(),
                 above_bed_dead_frac=dead[:, :, zs > C.BED_TOP].sum() / air[:, :, zs > C.BED_TOP].sum(),
                 mean_speed=sp[air].mean(), median_speed=np.median(sp[air]))
        xb = np.linspace(*P["x"], 4); zb = [P["z"][0], C.BED_TOP, 300, P["z"][1]]
        r["by_x"] = {f"x {xb[a]:.0f}-{xb[a+1]:.0f}": round(float(dead[(xs > xb[a]) & (xs < xb[a+1])].sum() / air[(xs > xb[a]) & (xs < xb[a+1])].sum()), 3) for a in range(3)}
        r["by_z"] = {f"z {zb[a]}-{zb[a+1]}": round(float(dead[:, :, (zs > zb[a]) & (zs < zb[a+1])].sum() / air[:, :, (zs > zb[a]) & (zs < zb[a+1])].sum()), 3) for a in range(3)}
        r["speed_by_z"] = {f"{z:.0f}": round(float(sp[:, :, n][air[:, :, n]].mean()), 3) for n, z in enumerate(zs)}
        r["speed_by_x_low"] = {f"{x:.0f}": round(float(sp[n][:, zs < 300][air[n][:, zs < 300]].mean()), 3) for n, x in enumerate(xs)}
        return {k: (round(float(v), 4) if np.isscalar(v) else v) for k, v in r.items()}

    def plot(self, scene):
        w = self.w; sp = np.sqrt((w.u ** 2).sum(0)); x, y, z = w.ax; P = C.PIT; out = []
        win = lambda a, m: self.idx(a, (scene.lo[a] - m, scene.hi[a] + m)) if a < 2 else self.idx(2, (0, scene.hi[2] + m))
        for name, axn, val, (h, v) in [("horizontal_z164", 2, C.BED_TOP, (0, 1)), ("vertical_y179", 1, 179, (0, 2)), ("cross_x289", 0, 289, (1, 2))]:
            n = np.abs(w.ax[axn] - val).argmin(); sl = [slice(None)] * 3; sl[axn] = n; sl = tuple(sl)
            A, B = win(h, 500 if h == 0 else 350), win(v, 350 if v < 2 else 300)
            S, sol = sp[sl][np.ix_(A, B)], w.solid[sl][np.ix_(A, B)]
            U, V = w.u[h][sl][np.ix_(A, B)], w.u[v][sl][np.ix_(A, B)]
            H, Vv = w.ax[h][A], w.ax[v][B]
            fig, ax = plt.subplots(figsize=(11, 6))
            m = ax.pcolormesh(H, Vv, np.ma.array(S, mask=sol).T, cmap="viridis", vmin=0, vmax=1.6, shading="nearest")
            ax.contour(H, Vv, S.T < C.DEAD, levels=[0.5], colors="w", linewidths=0.8, linestyles="--")
            ax.contourf(H, Vv, sol.T, levels=[0.5, 1.5], colors=["#b5552b"])
            st = max(1, len(A) // 35)
            ax.quiver(H[::st], Vv[::st], np.ma.array(U, mask=sol)[::st, ::st].T, np.ma.array(V, mask=sol)[::st, ::st].T, scale=30, width=0.002)
            ax.set_aspect("equal"); ax.set_xlabel("xyz"[h] + " mm"); ax.set_ylabel("xyz"[v] + " mm")
            ax.set_title(fontsize=8, label=f"{name}: mean speed / free stream ({C.WIND_MS} m/s from +x), {w.dx} mm cells; bricks brown, white dashed = speed < {C.DEAD}")
            fig.colorbar(m, ax=ax, shrink=0.8); fig.tight_layout()
            p = f"{C.OUT}/{name}_{w.dx}mm.png"; fig.savefig(p, dpi=110); plt.close(fig); out.append(p)
        return out


if __name__ == "__main__":
    os.makedirs(C.OUT, exist_ok=True); scene = Scene(C.SCENE); summary = {}
    print(f"{len(scene.boxes)} bricks, bbox {scene.lo} - {scene.hi} mm")
    for arg in sys.argv[1:] or map(str, C.GRIDS):  # "dx" or "dx:spin_ft:avg_ft"
        dx, *ft = map(float, arg.split(":")); dx = int(dx)
        if ft: C.SPIN_FT, C.AVG_FT = ft
        w = Wind(scene, dx); print(f"dx {dx}: grid {w.n}, {w.n.prod()/1e6:.2f} M cells, tau0 {w.tau0:.7f}, dt {w.dt:.2e} s", flush=True)
        w.run(); r = Report(w)
        inn, out, err = r.mass(scene)
        summary[dx] = dict(grid=w.n.tolist(), steps=w.steps, run_s=round(w.secs, 1), mlups=round(w.mlups, 1), nan=w.nan,
                           physical_time_s=round(w.steps * w.dt, 3), mass_in=round(float(inn), 2), mass_out=round(float(out), 2),
                           mass_err=round(float(err), 5), npz=w.save(), plots=r.plot(scene), dead=r.dead())
        print(json.dumps(summary[dx], indent=1), flush=True)
        json.dump(summary, open(f"{C.OUT}/summary_{dx}mm.json", "w"), indent=1)
