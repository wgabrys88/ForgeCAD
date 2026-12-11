"""forge_v2 gate and the simulation entry points (skip only when the program is missing)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from paths import ROOT

V2 = ROOT / "examples" / "forge_v2.json"


def _cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "forgecad", *args], cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


def test_forge_v2_check_gate():
    result = _cli("check", str(V2))
    assert result.returncode == 0, result.stdout
    assert "entries 22" in result.stdout
    assert "bounds 578.000 x 858.000 x 344.000 mm" in result.stdout
    assert "contacts 35" in result.stdout
    assert "overlaps 0" in result.stdout
    mass = float(result.stdout.split("mass ")[1].split()[0])
    assert abs(mass - 75.41) < 0.01


def test_tube_through_brick_without_hole_is_an_overlap(tmp_path):
    data = json.loads(V2.read_text(encoding="utf-8"))
    for entry in data["boxes"]:
        if entry["name"] == "A2":
            entry.pop("props")
            entry.pop("part")
        if "part" in entry and not entry["part"].startswith("/"):
            entry["part"] = str((V2.parent / entry["part"]).resolve())
    data["part"] = str((V2.parent / data["part"]).resolve())
    build = tmp_path / "no_hole.json"
    build.write_text(json.dumps(data), encoding="utf-8")
    result = _cli("check", str(build))
    assert result.returncode == 1
    assert "overlaps 1" in result.stdout


def test_stability_forge_v2_is_stable(tmp_path):
    if not Path(os.environ.get("FORGECAD_BLENDER", "missing")).is_file():
        pytest.skip("FORGECAD_BLENDER does not point at blender.exe")
    result = _cli("simulate", "stability", str(V2), cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads((tmp_path / "out" / "forge_v2" / "stability" / "forge_v2.json").read_text(encoding="utf-8"))
    bricks = [b for b in out["boxes"] if "max_translation_mm" in b.get("state", {})]
    assert len(bricks) == 19
    assert all(b["state"]["max_translation_mm"] < 1.0 and b["state"]["max_rotation_deg"] < 1.0 for b in bricks)
