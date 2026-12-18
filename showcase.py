"""Cinematic showcase video recorder for ForgeCAD.

Single-scenario mode:
    python showcase.py <mesh> --out _view/out.mp4 [--frames 96] [--warmup 24]
                       [--orbit 12] [--fps 24] [--width 1280] [--height 720]
                       [--record-every 1] [-- <extra forgecad args>]

Multi-scene reel mode:
    python showcase.py --reel --out _view/forgecad_showcase.mp4
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


@dataclass(frozen=True)
class Segment:
    name: str
    mesh: str
    frames: int
    warmup: int
    orbit_deg_s: float
    extra_args: tuple[str, ...]
    record_every: int = 1


REEL_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        name="01_scan_wind",
        mesh="texturedMesh-cropped.obj",
        frames=80,
        warmup=30,
        orbit_deg_s=14.0,
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines"),
    ),
    Segment(
        name="02_forge_tuyere",
        mesh="forge-cuda.obj",
        frames=80,
        warmup=24,
        orbit_deg_s=6.0,
        extra_args=(
            "--cell", "50",
            "--wind-smoke", "--wind-streamlines",
            "--jet", "-1.65,0.0,0.95,1,0,0.05,0.09,8.0",
            "--view-azimuth", "-58",
            "--view-elevation", "75",
            "--view-distance-scale", "1.35",
        ),
    ),
    Segment(
        name="03_house_airflow",
        mesh="house.obj",
        frames=80,
        warmup=24,
        orbit_deg_s=12.0,
        extra_args=("--cell", "25", "--wind-smoke", "--wind-streamlines"),
    ),
)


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


def record_segment(
    blender: Path,
    seg: Segment,
    frame_dir: Path,
    width: int,
    height: int,
) -> list[Path]:
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    stop_at = seg.warmup + seg.frames * seg.record_every
    cmd = [
        str(blender), "--background", "--python", str(ROOT / "forgecad.py"), "--",
        seg.mesh, "--start",
        "--record-dir", str(frame_dir),
        "--record-every", str(seg.record_every),
        "--record-warmup", str(seg.warmup),
        "--record-width", str(width),
        "--record-height", str(height),
        "--orbit", f"{seg.orbit_deg_s:g}",
        "--stop-at", str(stop_at),
        *seg.extra_args,
    ]
    print(f"\n[showcase] Recording '{seg.name}' ({seg.mesh}: {seg.frames} frames @ {width}x{height}, warmup={seg.warmup}, orbit={seg.orbit_deg_s:g} deg/s)", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"Blender failed on segment '{seg.name}' (exit {proc.returncode})")
    frames = sorted(frame_dir.glob("frame_*.png"))
    if not frames:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"No frames recorded for segment '{seg.name}' in {frame_dir}")
    print(f"[showcase] Finished '{seg.name}': {len(frames)} PNGs in {dt:.1f} s ({len(frames) / max(dt, 1e-6):.2f} render FPS)", flush=True)
    return frames


def encode_ffmpeg(ffmpeg_bin: str, seg_dirs: list[Path], out_mp4: Path, fps: int) -> None:
    cmd = [ffmpeg_bin, "-y"]
    for d in seg_dirs:
        cmd += ["-framerate", str(fps), "-i", str(d / "frame_%06d.png")]
    if len(seg_dirs) > 1:
        inputs = "".join(f"[{i}:v]" for i in range(len(seg_dirs)))
        cmd += ["-filter_complex", f"{inputs}concat=n={len(seg_dirs)}:v=1:a=0[v]", "-map", "[v]"]
    cmd += [
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[showcase] Encoding MP4 via ffmpeg -> {out_mp4}", flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"ffmpeg encoding failed (exit {proc.returncode})")


def encode_blender_vse(blender: Path, all_frames: list[Path], out_mp4: Path, fps: int, width: int, height: int) -> None:
    manifest = out_mp4.parent / "_vse_frames.json"
    manifest.write_text(json.dumps([str(p) for p in all_frames]), encoding="utf-8")
    vse_script = (
        "import json, bpy\n"
        f"frames = json.loads(open(r'{manifest}', encoding='utf-8').read())\n"
        "sc = bpy.context.scene\n"
        "sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = "
        f"{width}, {height}, 100\n"
        f"sc.render.fps, sc.render.fps_base = {fps}, 1.0\n"
        "sc.frame_start, sc.frame_end = 1, len(frames)\n"
        "sc.render.image_settings.file_format = 'FFMPEG'\n"
        "sc.render.ffmpeg.format = 'MPEG4'\n"
        "sc.render.ffmpeg.codec = 'H264'\n"
        "sc.render.ffmpeg.constant_rate_factor = 'HIGH'\n"
        "sc.render.ffmpeg.ffmpeg_preset = 'GOOD'\n"
        f"sc.render.filepath = r'{out_mp4}'\n"
        "sc.sequence_editor_create()\n"
        "seqs = sc.sequence_editor.sequences\n"
        "for idx, fp in enumerate(frames, start=1):\n"
        "    seqs.new_image(name=f'f_{idx:06d}', filepath=fp, channel=1, frame_start=idx)\n"
        "bpy.ops.render.render(animation=True)\n"
    )
    print(f"[showcase] Encoding MP4 via Blender VSE -> {out_mp4}", flush=True)
    try:
        proc = subprocess.run(
            [str(blender), "--background", "--python-expr", vse_script],
            text=True, capture_output=True, check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr[-3000:] + "\n")
            raise RuntimeError(f"Blender VSE encoding failed (exit {proc.returncode})")
    finally:
        if manifest.exists():
            manifest.unlink()


def probe_video(out_mp4: Path) -> dict:
    info: dict = {"path": str(out_mp4), "bytes": out_mp4.stat().st_size if out_mp4.exists() else 0}
    ffprobe = shutil.which("ffprobe")
    if ffprobe and out_mp4.exists():
        proc = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames,pix_fmt",
                "-show_entries", "format=duration,size",
                "-of", "json", str(out_mp4),
            ],
            text=True, capture_output=True, check=False,
        )
        if proc.returncode == 0:
            try:
                data = json.loads(proc.stdout)
                info["probe"] = data
            except json.JSONDecodeError:
                pass
    return info


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" in argv:
        split = argv.index("--")
        own, extra = argv[:split], argv[split + 1:]
    else:
        own, extra = argv, []
    p = argparse.ArgumentParser(description="Cinematic H.264 MP4 showcase recorder for ForgeCAD")
    p.add_argument("mesh", nargs="?", default=None, help="Mesh file for single-scenario mode")
    p.add_argument("--reel", action="store_true", help="Render the 3-scene flagship showcase reel")
    p.add_argument("--out", type=Path, required=True, help="Output MP4 path (e.g. _view/forgecad_showcase.mp4)")
    p.add_argument("--frames", type=int, default=96, help="Frames to capture in single-scenario mode (default 96)")
    p.add_argument("--warmup", type=int, default=24, help="Warmup sim frames before recording (default 24)")
    p.add_argument("--orbit", type=float, default=12.0, help="Camera orbit speed in deg/s (default 12)")
    p.add_argument("--record-every", type=int, default=1, help="Sim frames per captured video frame (default 1)")
    p.add_argument("--fps", type=int, default=24, help="Output video FPS (default 24)")
    p.add_argument("--width", type=int, default=1280, help="Render width in pixels (default 1280)")
    p.add_argument("--height", type=int, default=720, help="Render height in pixels (default 720)")
    p.add_argument("--bare", action="store_true", help="Do not auto-add --wind-smoke/--wind-streamlines in single-scenario mode")
    p.add_argument("--keep-frames", action="store_true", help="Keep recorded PNG directories alongside the output MP4")
    p.add_argument("--blender", default=None, help="Path to blender executable")
    args = p.parse_args(own)
    if args.reel and args.mesh is not None:
        p.error("Pass either a mesh path OR --reel, not both")
    if not args.reel and args.mesh is None:
        p.error("Pass a mesh path or --reel")
    if args.frames < 1 or args.warmup < 0 or args.record_every < 1 or args.fps < 1:
        p.error("Invalid frame/warmup/record-every/fps value")
    return args, extra


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(sys.argv[1:] if argv is None else argv)
    blender = find_blender(args.blender)
    out_mp4 = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    if args.reel:
        segments = list(REEL_SEGMENTS)
    else:
        seg_extra = list(extra)
        if not args.bare and "--wind-smoke" not in seg_extra and "--wind-streamlines" not in seg_extra:
            seg_extra = ["--wind-smoke", "--wind-streamlines", *seg_extra]
        segments = [
            Segment(
                name=Path(args.mesh).stem,
                mesh=args.mesh,
                frames=args.frames,
                warmup=args.warmup,
                orbit_deg_s=args.orbit,
                extra_args=tuple(seg_extra),
                record_every=args.record_every,
            )
        ]

    if args.keep_frames:
        work_root = out_mp4.parent / f"{out_mp4.stem}_frames"
        work_root.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_root = Path(tempfile.mkdtemp(prefix="showcase_", dir=str(out_mp4.parent)))
        cleanup = True

    t_total = time.perf_counter()
    seg_dirs: list[Path] = []
    all_frames: list[Path] = []
    try:
        for seg in segments:
            sdir = work_root / seg.name
            frames = record_segment(blender, seg, sdir, args.width, args.height)
            seg_dirs.append(sdir)
            all_frames.extend(frames)

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            encode_ffmpeg(ffmpeg_bin, seg_dirs, out_mp4, args.fps)
        else:
            encode_blender_vse(blender, all_frames, out_mp4, args.fps, args.width, args.height)
    finally:
        if cleanup and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    if not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Output video missing or empty: {out_mp4}")

    info = probe_video(out_mp4)
    lingering = count_blender_processes()
    elapsed = time.perf_counter() - t_total
    print(f"\n[showcase] Done in {elapsed:.1f} s | total frames={len(all_frames)} | blender.exe={lingering}", flush=True)
    print(json.dumps(info, indent=2), flush=True)
    if lingering != 0:
        print(f"[showcase] WARNING: {lingering} lingering blender.exe process(es)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def compare_designs(img_a: Path, img_b: Path, out_path: Path,
                    label_a: str = "Design A", label_b: str = "Design B",
                    metrics_a: str = "", metrics_b: str = "") -> Path:
    """Composite two rendered frames side-by-side with labels and engineering metrics."""
    img_a, img_b, out_path = Path(img_a), Path(img_b), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if ff:
        def _esc(s: str) -> str:
            return s.replace("\\", "/").replace(":", "\\:").replace("'", "").replace("%", "\\%")
        txt_a = _esc(f"{label_a}  |  {metrics_a}" if metrics_a else label_a)
        txt_b = _esc(f"{label_b}  |  {metrics_b}" if metrics_b else label_b)
        font_opt = "fontfile=/Windows/Fonts/arial.ttf:" if Path(r"C:\Windows\Fontsrial.ttf").is_file() else ""
        filt = (
            f"[0:v]scale=960:-1,drawbox=x=0:y=0:w=iw:h=46:color=black@0.72:t=fill,"
            f"drawtext={font_opt}text='{txt_a}':fontcolor=white:fontsize=20:x=16:y=13[a];"
            f"[1:v]scale=960:-1,drawbox=x=0:y=0:w=iw:h=46:color=black@0.72:t=fill,"
            f"drawtext={font_opt}text='{txt_b}':fontcolor=white:fontsize=20:x=16:y=13[b];"
            f"[a][b]hstack=inputs=2[v]"
        )
        proc = subprocess.run(
            [ff, "-y", "-i", str(img_a), "-i", str(img_b), "-filter_complex", filt, "-map", "[v]", "-frames:v", "1", str(out_path)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and out_path.is_file():
            print(f"Design comparison written: {out_path}", flush=True)
            return out_path
        proc2 = subprocess.run(
            [ff, "-y", "-i", str(img_a), "-i", str(img_b), "-filter_complex", "[0:v]scale=960:-1[a];[1:v]scale=960:-1[b];[a][b]hstack=inputs=2[v]", "-map", "[v]", "-frames:v", "1", str(out_path)],
            capture_output=True, text=True, check=False,
        )
        if proc2.returncode == 0 and out_path.is_file():
            print(f"Design comparison written (no text overlay): {out_path}", flush=True)
            return out_path
    raise RuntimeError("ffmpeg failed to build Design A vs Design B comparison image")
