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


def _ensure_phase3_baffle_stl(path: Path) -> Path:
    import struct
    path.parent.mkdir(parents=True, exist_ok=True)
    def box_tris(x0, y0, z0, x1, y1, z1):
        v = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
        faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(2,3,7),(2,7,6),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]
        return [(v[a], v[b], v[c]) for a, b, c in faces]
    tris = box_tris(0.0, -250.0, 50.0, 2.0, 250.0, 450.0) + box_tris(0.0, -250.0, 50.0, 400.0, -248.0, 450.0)
    with path.open("wb") as f:
        f.write(b"ForgeCAD showcase thin-wall L-baffle STL".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(tris)))
        for a, b, c in tris:
            f.write(struct.pack("<3f3f3f3fH", 0.0, 0.0, 0.0, *a, *b, *c, 0))
    return path


def _resolve_fontfile() -> str:
    candidates = [
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
    ]
    for fp in candidates:
        if fp.is_file():
            # Escape Windows drive colon for FFmpeg drawtext filter: C\:/Windows/Fonts/segoeui.ttf
            s = str(fp).replace("\\", "/").replace(":", "\\:")
            return f"fontfile='{s}':"
    return ""


def compare_designs(img_a: Path, img_b: Path, out_path: Path,
                    label_a: str = "Design A", label_b: str = "Design B",
                    metrics_a: str = "", metrics_b: str = "") -> Path:
    """Composite two rendered frames side-by-side with crisp header banners and metrics."""
    img_a, img_b, out_path = Path(img_a), Path(img_b), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("ffmpeg not found on PATH; required for compare_designs")
    def _esc(s: str) -> str:
        return s.replace("\\", "/").replace(":", "\\:").replace("'", "").replace("%", "\\%")
    txt_a = _esc(f"{label_a}  |  {metrics_a}" if metrics_a else label_a)
    txt_b = _esc(f"{label_b}  |  {metrics_b}" if metrics_b else label_b)
    font_opt = _resolve_fontfile()
    filt = (
        f"[0:v]scale=960:-1,drawbox=x=0:y=0:w=iw:h=52:color=0x0d1117@0.86:t=fill,"
        f"drawbox=x=iw-2:y=0:w=2:h=ih:color=0xffffff@0.35:t=fill,"
        f"drawtext={font_opt}text='{txt_a}':fontcolor=white:fontsize=21:x=18:y=15[a];"
        f"[1:v]scale=960:-1,drawbox=x=0:y=0:w=iw:h=52:color=0x0d1117@0.86:t=fill,"
        f"drawtext={font_opt}text='{txt_b}':fontcolor=white:fontsize=21:x=18:y=15[b];"
        f"[a][b]hstack=inputs=2[v]"
    )
    proc = subprocess.run(
        [ff, "-y", "-i", str(img_a), "-i", str(img_b), "-filter_complex", filt, "-map", "[v]", "-frames:v", "1", str(out_path)],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode == 0 and out_path.is_file():
        print(f"Design comparison written (bannered): {out_path}", flush=True)
        return out_path
    raise RuntimeError(f"ffmpeg drawtext failed for compare_designs: {proc.stderr[-800:]}")


def record_hot_revox_segment(
    blender: Path,
    stl_rel: str,
    frame_dir: Path,
    width: int,
    height: int,
    warmup: int = 18,
    pre_frames: int = 36,
    post_frames: int = 48,
) -> list[Path]:
    """Record a single continuous shot where the CAD baffle moves + rotates LIVE mid-run (~37 ms re-vox)."""
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    fdir_str = str(frame_dir).replace("\\", "/")
    expr = (
        "import sys, math\n"
        "sys.path.insert(0, '.')\n"
        "import bpy, engine\n"
        "from mathutils import Quaternion\n"
        f"args = engine.arguments(['{stl_rel}','--units','mm','--auto-ground','--min-wall-cells','1','--cell','25',"
        f"'--orbit','4','--view-distance-scale','1.65','--wind-smoke','--wind-streamlines',"
        f"'--record-dir','{fdir_str}','--record-every','1','--record-warmup','{warmup}',"
        f"'--record-width','{width}','--record-height','{height}','--start','--stop-at','{warmup + pre_frames + post_frames}'])\n"
        "app = engine.APP = engine.Application(args)\n"
        "engine.register_props()\n"
        "app.start()\n"
        f"for _ in range({warmup + pre_frames}):\n    app.tick()\n"
        "ob = app.view.bodies[0]\n"
        "ob.location.y += 0.30\n"
        "ob.rotation_mode = 'QUATERNION'\n"
        "ob.rotation_quaternion = Quaternion((0, 0, 1), math.radians(45.0)) @ ob.rotation_quaternion\n"
        "bpy.context.view_layer.update()\n"
        "ms = app._check_live_cad_dirty()\n"
        "print(f'SHOWCASE_REVOX_MS={ms:.2f}', flush=True)\n"
        f"for _ in range({post_frames}):\n    app.tick()\n"
    )
    print(f"\n[showcase] Recording '01_live_hot_revox' ({pre_frames}+{post_frames} frames @ {width}x{height}, live move+45deg mid-run)", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run([str(blender), "--background", "--python-expr", expr], cwd=str(ROOT), text=True, capture_output=True, check=False)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"Blender failed on live hot-revox segment (exit {proc.returncode})")
    frames = sorted(frame_dir.glob("frame_*.png"))
    if not frames:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        raise RuntimeError(f"No frames recorded for live hot-revox segment in {frame_dir}")
    print(f"[showcase] Recorded {len(frames)} frames for '01_live_hot_revox' in {dt:.1f} s", flush=True)
    return frames


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    if "--" in argv:
        split = argv.index("--")
        own, extra = argv[:split], argv[split + 1:]
    else:
        own, extra = argv, []
    p = argparse.ArgumentParser(description="Cinematic H.264 MP4 showcase recorder & Design A/B compositor for ForgeCAD")
    p.add_argument("mesh", nargs="?", default=None, help="Mesh file for single-scenario mode")
    p.add_argument("--reel", action="store_true", help="Render the 3-scene Phase 2 flagship showcase reel")
    p.add_argument("--phase3-reel", action="store_true", help="Render the 3-scene Phase 3 universal CAD & multi-physics showcase reel")
    p.add_argument("--compare", nargs=2, metavar=("IMG_A", "IMG_B"), default=None, help="Composite two renders side-by-side with metric banners")
    p.add_argument("--label-a", default="Design A")
    p.add_argument("--label-b", default="Design B")
    p.add_argument("--metrics-a", default="")
    p.add_argument("--metrics-b", default="")
    p.add_argument("--out", type=Path, required=True, help="Output MP4 (or PNG for --compare) path")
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
    modes = int(bool(args.reel)) + int(bool(args.phase3_reel)) + int(bool(args.compare)) + int(args.mesh is not None)
    if modes != 1:
        p.error("Pass exactly one of: a mesh path, --reel, --phase3-reel, or --compare IMG_A IMG_B")
    if args.frames < 1 or args.warmup < 0 or args.record_every < 1 or args.fps < 1:
        p.error("Invalid frame/warmup/record-every/fps value")
    return args, extra


def main(argv: list[str] | None = None) -> int:
    args, extra = parse_args(sys.argv[1:] if argv is None else argv)
    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.compare:
        compare_designs(
            Path(args.compare[0]), Path(args.compare[1]), out_path,
            label_a=args.label_a, label_b=args.label_b,
            metrics_a=args.metrics_a, metrics_b=args.metrics_b,
        )
        return 0

    blender = find_blender(args.blender)
    if args.keep_frames:
        work_root = out_path.parent / f"{out_path.stem}_frames"
        work_root.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_root = Path(tempfile.mkdtemp(prefix="showcase_", dir=str(out_path.parent)))
        cleanup = True

    t_total = time.perf_counter()
    seg_dirs: list[Path] = []
    all_frames: list[Path] = []
    try:
        if args.phase3_reel:
            stl = _ensure_phase3_baffle_stl(ROOT / "_view" / "_showcase_thin_baffle.stl")
            stl_rel = stl.relative_to(ROOT).as_posix()
            # Segment 1: Live CAD Hot Re-Voxelization (move + 45 deg rotate mid-run)
            d1 = work_root / "01_live_hot_revox"
            all_frames.extend(record_hot_revox_segment(blender, stl_rel, d1, args.width, args.height, warmup=18, pre_frames=36, post_frames=48))
            seg_dirs.append(d1)
            # Segment 2: 2D Engineering Cut-Plane & 3D Probes
            seg2 = Segment(
                name="02_cutplane_probes",
                mesh=stl_rel,
                frames=84,
                warmup=20,
                orbit_deg_s=10.0,
                extra_args=(
                    "--units", "mm", "--auto-ground", "--min-wall-cells", "1", "--cell", "25",
                    "--view-distance-scale", "1.6", "--wind-streamlines",
                    "--slice=z=0.20,speed",
                    "--probe=-0.35,0,0.20,Upstream",
                    "--probe=0.25,0,0.20,Wake",
                ),
            )
            d2 = work_root / seg2.name
            all_frames.extend(record_segment(blender, seg2, d2, args.width, args.height))
            seg_dirs.append(d2)
            # Segment 3: Composable Multi-Physics Primitives (HeatSource + Outlet + Porous + Species)
            seg3 = Segment(
                name="03_multiphysics_primitives",
                mesh=stl_rel,
                frames=84,
                warmup=20,
                orbit_deg_s=10.0,
                extra_args=(
                    "--units", "mm", "--auto-ground", "--min-wall-cells", "1", "--cell", "30",
                    "--view-distance-scale", "1.7", "--wind-smoke", "--wind-streamlines",
                    "--heat-source=0.35,0.0,0.25,0.15,0.15,0.15,28000",
                    "--outlet=0.85,0.0,0.35,1,0,0,0.22,-120",
                    "--porous=-0.45,0.0,0.25,0.15,0.35,0.25,35.0,10.0",
                    "--species=0.25,0.0,0.25,0.14,7.0,0.0005",
                ),
            )
            d3 = work_root / seg3.name
            all_frames.extend(record_segment(blender, seg3, d3, args.width, args.height))
            seg_dirs.append(d3)
        else:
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
            for seg in segments:
                sdir = work_root / seg.name
                frames = record_segment(blender, seg, sdir, args.width, args.height)
                seg_dirs.append(sdir)
                all_frames.extend(frames)

        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            encode_ffmpeg(ffmpeg_bin, seg_dirs, out_path, args.fps)
        else:
            encode_blender_vse(blender, all_frames, out_path, args.fps, args.width, args.height)
    finally:
        if cleanup and work_root.exists():
            shutil.rmtree(work_root, ignore_errors=True)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Output video missing or empty: {out_path}")

    info = probe_video(out_path)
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
