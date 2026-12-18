"""One-command headless regression and benchmark runner for ForgeCAD."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
WAKE_RE = re.compile(r"Wake decay \(downwind ([0-9.]+) m = ([0-9.]+)x L\):.*\(decay ([0-9.]+)%\)")


@dataclass(frozen=True)
class Scenario:
    name: str
    mesh: str
    extra_args: tuple[str, ...]
    stop_at: int
    quick_stop_at: int
    min_gpu_fps: float
    min_sim_fps: float
    min_live_fps: float


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        name="scan-normal",
        mesh="texturedMesh-cropped.obj",
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines"),
        stop_at=65,
        quick_stop_at=24,
        min_gpu_fps=20.0,
        min_sim_fps=14.0,
        min_live_fps=9.0,
    ),
    Scenario(
        name="scan-wide",
        mesh="texturedMesh-cropped.obj",
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines", "--view-distance-scale", "2.8"),
        stop_at=65,
        quick_stop_at=24,
        min_gpu_fps=20.0,
        min_sim_fps=14.0,
        min_live_fps=9.0,
    ),
    Scenario(
        name="forge",
        mesh="forge-cuda.obj",
        extra_args=("--cell", "50", "--wind-smoke", "--wind-streamlines"),
        stop_at=60,
        quick_stop_at=24,
        min_gpu_fps=2.5,
        min_sim_fps=2.4,
        min_live_fps=1.8,
    ),
    Scenario(
        name="house",
        mesh="house.obj",
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines"),
        stop_at=50,
        quick_stop_at=20,
        min_gpu_fps=1.2,
        min_sim_fps=1.2,
        min_live_fps=0.8,
    ),
    Scenario(
        name="cube",
        mesh="MESH-CUBE.obj",
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines"),
        stop_at=50,
        quick_stop_at=20,
        min_gpu_fps=6.5,
        min_sim_fps=6.0,
        min_live_fps=4.5,
    ),
)
SCENARIO_MAP = {s.name: s for s in SCENARIOS}


def find_blender(override: str | None) -> Path:
    if override:
        p = Path(override)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Blender not found at {p}")
    if DEFAULT_BLENDER.is_file():
        return DEFAULT_BLENDER
    found = shutil.which("blender")
    if found:
        return Path(found)
    raise FileNotFoundError("Could not locate blender executable; pass --blender PATH")


def count_blender_processes() -> int:
    if os.name == "nt":
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, check=False,
        )
        return sum(1 for line in proc.stdout.splitlines() if "blender.exe" in line.lower())
    proc = subprocess.run(["pgrep", "-x", "blender"], capture_output=True, text=True, check=False)
    return len([l for l in proc.stdout.splitlines() if l.strip()])


def run_scenario(blender: Path, sc: Scenario, out_dir: Path, quick: bool, check_floors: bool) -> dict:
    shot_path = out_dir / f"{sc.name}.png"
    prof_path = out_dir / f"{sc.name}.json"
    if shot_path.exists():
        shot_path.unlink()
    if prof_path.exists():
        prof_path.unlink()

    stop_at = sc.quick_stop_at if quick else sc.stop_at
    cmd = [
        str(blender), "--background", "--python", str(ROOT / "forgecad.py"), "--",
        sc.mesh, "--start", *sc.extra_args,
        "--stop-at", str(stop_at),
        "--shot", str(shot_path.relative_to(ROOT)),
        "--profile", str(prof_path.relative_to(ROOT)),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""

    errors: list[str] = []
    if proc.returncode != 0:
        errors.append(f"exit_code={proc.returncode}")
    if "State stayed finite" not in stdout:
        errors.append("missing 'State stayed finite'")

    shot_bytes = shot_path.stat().st_size if shot_path.is_file() else 0
    if shot_bytes < 10_000:
        errors.append(f"invalid screenshot ({shot_bytes} bytes)")

    wake_match = WAKE_RE.search(stdout)
    wake_decay_pct = float(wake_match.group(3)) if wake_match else None
    wake_downwind_m = float(wake_match.group(1)) if wake_match else None
    if wake_decay_pct is None:
        errors.append("missing wake decay report")

    gpu_fps = sim_fps = live_fps = 0.0
    air_look_ms = vdb_write_ms = streamlines_mesh_ms = 0.0
    frames = 0
    if not prof_path.is_file():
        errors.append("missing profile JSON")
    else:
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        meta = prof.get("meta", {})
        stages = prof.get("stages", {})
        frames = int(meta.get("total_frames", 0))
        kc = meta.get("kernel_calibration") or {}
        g_ms = float(kc.get("graphed_frame_ms", 0.0))
        burst_s = float((stages.get("solver_burst_gpu") or {}).get("total_s", 0.0))
        slice_s = float((stages.get("solve_slice_total") or {}).get("total_s", 0.0))
        gpu_fps = (1000.0 / g_ms) if g_ms > 0 else 0.0
        sim_fps = (frames / burst_s) if burst_s > 0 else 0.0
        live_fps = (frames / slice_s) if slice_s > 0 else 0.0
        air_look_ms = float((stages.get("air_look_cpu") or {}).get("mean_ms", 0.0))
        vdb_write_ms = float((stages.get("vdb_build_write_disk") or {}).get("mean_ms", 0.0))
        streamlines_mesh_ms = float((stages.get("streamlines_mesh_build") or {}).get("mean_ms", 0.0))

        if check_floors and not quick:
            if gpu_fps < sc.min_gpu_fps:
                errors.append(f"gpu_fps {gpu_fps:.2f} < {sc.min_gpu_fps:.2f}")
            if sim_fps < sc.min_sim_fps:
                errors.append(f"sim_fps {sim_fps:.2f} < {sc.min_sim_fps:.2f}")
            if live_fps < sc.min_live_fps:
                errors.append(f"live_fps {live_fps:.2f} < {sc.min_live_fps:.2f}")

    lingering = count_blender_processes()
    if lingering > 0:
        errors.append(f"lingering_blender={lingering}")

    result = {
        "scenario": sc.name,
        "mesh": sc.mesh,
        "frames": frames,
        "wall_s": round(wall_s, 2),
        "gpu_fps": round(gpu_fps, 2),
        "sim_fps": round(sim_fps, 2),
        "live_fps": round(live_fps, 2),
        "air_look_cpu_ms": round(air_look_ms, 2),
        "vdb_write_ms": round(vdb_write_ms, 2),
        "streamlines_mesh_ms": round(streamlines_mesh_ms, 2),
        "wake_downwind_m": wake_downwind_m,
        "wake_decay_pct": wake_decay_pct,
        "shot_bytes": shot_bytes,
        "lingering_blender": lingering,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    if errors:
        tail = "\n".join((stdout + "\n" + stderr).splitlines()[-25:])
        result["log_tail"] = tail
    return result


def print_table(results: list[dict]) -> None:
    hdr = (
        f"{'Scenario':12s} | {'GPU FPS':>7s} | {'Sim FPS':>7s} | {'Live FPS':>8s} | "
        f"{'air_look':>8s} | {'vdb_wr':>7s} | {'stream_m':>8s} | {'Wake':>7s} | {'Status':6s}"
    )
    sep = "-" * len(hdr)
    print(sep)
    print(hdr)
    print(sep)
    for r in results:
        wake = f"{r['wake_decay_pct']:5.1f}%" if r["wake_decay_pct"] is not None else "   n/a"
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['scenario']:12s} | {r['gpu_fps']:7.2f} | {r['sim_fps']:7.2f} | {r['live_fps']:8.2f} | "
            f"{r['air_look_cpu_ms']:6.1f}ms | {r['vdb_write_ms']:5.1f}ms | {r['streamlines_mesh_ms']:6.1f}ms | "
            f"{wake:>7s} | {status:6s}"
        )
        if r["errors"]:
            print(f"  ERRORS: {', '.join(r['errors'])}")
    print(sep)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ForgeCAD headless regression & benchmark runner")
    p.add_argument("--scenes", nargs="+", choices=list(SCENARIO_MAP), default=None)
    p.add_argument("--quick", action="store_true", help="Run scan-normal + forge at shorter frame counts")
    p.add_argument("--json", type=Path, default=None, help="Write structured results JSON to PATH")
    p.add_argument("--out-dir", type=Path, default=ROOT / "_view" / "verify", help="Directory for shots and profiles")
    p.add_argument("--blender", default=None, help="Path to blender executable")
    p.add_argument("--no-floor-fail", action="store_true", help="Report FPS without failing on floors")
    args = p.parse_args(argv)

    blender = find_blender(args.blender)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scenes:
        chosen = [SCENARIO_MAP[name] for name in args.scenes]
    elif args.quick:
        chosen = [SCENARIO_MAP["scan-normal"], SCENARIO_MAP["forge"]]
    else:
        chosen = list(SCENARIOS)

    results = []
    for sc in chosen:
        print(f"[verify] Running {sc.name} ({sc.mesh})...", flush=True)
        res = run_scenario(blender, sc, out_dir, quick=args.quick, check_floors=not args.no_floor_fail)
        results.append(res)

    print_table(results)
    final_blender = count_blender_processes()
    print(f"Lingering blender.exe processes: {final_blender}", flush=True)

    if args.json:
        jp = args.json if args.json.is_absolute() else (ROOT / args.json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({"results": results, "lingering_blender": final_blender}, indent=2), encoding="utf-8")
        print(f"Summary JSON written to {jp}", flush=True)

    all_ok = all(r["passed"] for r in results) and final_blender == 0
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

