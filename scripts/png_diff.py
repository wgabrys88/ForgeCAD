"""PNG difference against the reference image. Report only, not a pass/fail gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forgecad.draw.occlusion import visible_segments  # noqa: E402
from forgecad.draw.svg import model_plane  # noqa: E402
from forgecad.model import default_part_path, load_build  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    matplotlib = _need("matplotlib")
    matplotlib.use("Agg")
    plt = _need("matplotlib.pyplot")
    image_module = _need("PIL.Image")
    parser = argparse.ArgumentParser(prog="png_diff")
    parser.add_argument("build")
    parser.add_argument("--part", default=None)
    parser.add_argument("--reference", default=str(ROOT / "examples" / "forge_base_v1_reference.png"))
    parser.add_argument("--out", default=str(ROOT / "out"))
    args = parser.parse_args(argv)
    part = Path(args.part) if args.part else default_part_path()
    build = load_build(args.build, default_part=part)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.build).stem
    rendered = out / f"{stem}_render.png"
    diff_path = out / f"{stem}_diff.png"
    report_path = out / f"{stem}_diff.txt"
    _render(plt, build, rendered)
    reference = image_module.open(args.reference).convert("RGB")
    ours = image_module.open(rendered).convert("RGB").resize(reference.size, image_module.Resampling.LANCZOS)
    changed, total = _count(reference, ours)
    percent = 100.0 * changed / total if total else 0.0
    _diff_image(image_module, reference, ours, diff_path)
    text = (
        f"pixels {changed} of {total} ({percent:.4f}%) "
        "differ by more than 16 on any channel\n"
    )
    report_path.write_text(text, encoding="utf-8")
    print(text, end="")
    print(diff_path)
    return 0


def _render(plt, build, path: Path) -> None:
    fig = plt.figure(figsize=(14, 8.5))
    ax = fig.add_subplot(111)
    ax.set_aspect("equal")
    ax.axis("off")
    for segment in visible_segments(build):
        x1, y1 = model_plane(segment.start, 35, -35)
        x2, y2 = model_plane(segment.end, 35, -35)
        if segment.state == "visible":
            ax.plot([x1, x2], [-y1, -y2], color="#333333", linewidth=1.6, solid_capstyle="butt")
        elif segment.state == "hidden":
            ax.plot(
                [x1, x2],
                [-y1, -y2],
                color="#333333",
                linewidth=0.8,
                linestyle=(0, (12, 3)),
                solid_capstyle="butt",
            )
        else:
            ax.plot(
                [x1, x2],
                [-y1, -y2],
                color="#333333",
                linewidth=0.8,
                linestyle=(0, (24, 3, 1, 3, 1, 3)),
                solid_capstyle="butt",
            )
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _count(reference, ours) -> tuple[int, int]:
    left = list(reference.getdata())
    right = list(ours.getdata())
    changed = 0
    for a, b in zip(left, right):
        if abs(a[0] - b[0]) > 16 or abs(a[1] - b[1]) > 16 or abs(a[2] - b[2]) > 16:
            changed += 1
    return changed, len(left)


def _diff_image(image_module, reference, ours, path: Path) -> None:
    width, height = reference.size
    diff = image_module.new("RGB", (width, height), (255, 255, 255))
    pixels = diff.load()
    left = reference.load()
    right = ours.load()
    for y in range(height):
        for x in range(width):
            a = left[x, y]
            b = right[x, y]
            if abs(a[0] - b[0]) > 16 or abs(a[1] - b[1]) > 16 or abs(a[2] - b[2]) > 16:
                pixels[x, y] = (220, 30, 30)
    diff.save(path)


def _need(name: str):
    import importlib

    return importlib.import_module(name)


if __name__ == "__main__":
    sys.exit(main())
