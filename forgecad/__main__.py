"""Command line: check, draw, or simulate a build."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forgecad.checks import CHECKS, inside_issues, overlap_issues
from forgecad.draw import draw_svg, paper_scale, scale_label
from forgecad.model import default_part_path, load_build


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgecad")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="run bounds, mass, overlap, inside, and contact")
    check.add_argument("build")
    check.add_argument("--part", default=None)

    draw = sub.add_parser("draw", help="write an A3 SVG")
    draw.add_argument("build")
    draw.add_argument("--part", default=None)
    draw.add_argument("-o", "--output", default=None)

    simulate = sub.add_parser("simulate", help="run a simulation; results go to out/<build>/<sim>/")
    simulate.add_argument("sim", choices=["stability", "thermal"])
    simulate.add_argument("build")
    simulate.add_argument("--part", default=None)
    simulate.add_argument("--cell-mm", type=float, default=20.0)
    simulate.add_argument("--iterations", type=int, default=500)

    args = parser.parse_args(argv)
    part = Path(args.part) if args.part else default_part_path()
    try:
        build = load_build(args.build, default_part=part)
    except (OSError, ValueError) as exc:
        print(exc)
        return 1
    if args.command == "check":
        print(f"entries {len(build.boxes)}")
        problems = []
        for check in CHECKS.values():
            text, found = check(build)
            print(text)
            problems.extend(found)
        return 1 if problems else 0
    if args.command == "simulate":
        problems = overlap_issues(build) + inside_issues(build)
        if problems:
            print("\n".join(["simulation refused: the build has overlaps", *problems]))
            return 1
        if args.sim == "stability":
            from forgecad.simulate.stability import run_stability
            return run_stability(build)
        from forgecad.simulate.thermal import run_thermal
        return run_thermal(build, args.cell_mm, args.iterations)
    output = Path(args.output) if args.output else Path("out") / (Path(args.build).stem + ".svg")
    draw_svg(build, output)
    print(f"{output}  {scale_label(paper_scale(build))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
