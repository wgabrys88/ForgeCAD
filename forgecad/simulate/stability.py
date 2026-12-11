"""Rigid-body stability in Blender Bullet. Blender writes poses JSON; this merges it."""

from __future__ import annotations

import json
import subprocess

from forgecad import config
from forgecad.model import repo_root
from forgecad.simulate import out_dir, save_result

LIMIT_MM = 1.0
LIMIT_DEG = 1.0


def run_stability(build) -> int:
    folder = out_dir(build, "stability")
    poses = folder / "poses.json"
    command = [
        config.BLENDER, "--factory-startup", "--background", "--python-exit-code", "1",
        "--python", str(repo_root() / "scripts" / "stability_run.py"), "--",
        str(build.source_path.resolve()), str(poses.resolve()),
    ]
    result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        print(result.stdout[-3000:] + result.stderr[-3000:])
        return 1
    data = json.loads(poses.read_text(encoding="utf-8"))
    lines = [f"stability {data['seconds']} s, Bullet, friction per body = sqrt(mu)"]
    stable = True
    for entry in build.boxes:
        pose = data["bodies"].get(entry.name)
        if pose is None:
            continue
        entry.state["max_translation_mm"] = round(pose["max_translation_mm"], 4)
        entry.state["max_rotation_deg"] = round(pose["max_rotation_deg"], 4)
        moved = pose["max_translation_mm"] > LIMIT_MM or pose["max_rotation_deg"] > LIMIT_DEG
        stable = stable and not (moved and pose["active"])
        lines.append(f"{entry.name:10s} {pose['max_translation_mm']:9.4f} mm {pose['max_rotation_deg']:8.4f} deg {'ACTIVE' if pose['active'] else 'PASSIVE'}")
    lines.append("omitted: " + ", ".join(data["omitted"]))
    lines.append("STABLE" if stable else "UNSTABLE")
    path = save_result(build, folder)
    (folder / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(path)
    return 0
