import os
import subprocess
from pathlib import Path

import pytest

from paths import ROOT

BLENDER = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


def _blender() -> Path | None:
    env = os.environ.get("FORGECAD_BLENDER")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(BLENDER)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _run(extra: list[str]) -> subprocess.CompletedProcess[str]:
    blender = _blender()
    if blender is None:
        pytest.skip("Blender executable not found (FORGECAD_BLENDER or the Blender 5.3 default path)")
    command = [
        str(blender),
        "--factory-startup",
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        "scripts/show_build.py",
        "--",
        *extra,
    ]
    return subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )


def test_headless_check_reports_nineteen_objects():
    result = _run(["--check", "examples/forge_base_v1.json", "--expect-count", "19"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK 19 objects, centres within 0.01 mm" in result.stdout


def test_wrong_expect_count_exits_nonzero():
    result = _run(["--check", "examples/forge_base_v1.json", "--expect-count", "20"])
    assert result.returncode != 0


def test_missing_build_exits_nonzero():
    result = _run(["--check", "does_not_exist_forgecad.json"])
    assert result.returncode != 0
