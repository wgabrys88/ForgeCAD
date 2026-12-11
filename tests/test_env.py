"""Environment check only: the programs are there and the example loads."""

import subprocess
from pathlib import Path

from forgecad import config
from forgecad.model import default_part_path, load_build

ROOT = Path(__file__).resolve().parents[1]


def test_blender_found():
    assert Path(config.BLENDER).is_file()


def test_openfoam_in_wsl():
    out = subprocess.run(["wsl", "-d", config.WSL_DISTRO, "--exec", "bash", "-lc", f"source {config.OPENFOAM_BASHRC} && echo $WM_PROJECT_VERSION"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert out.stdout.strip().endswith("2606")


def test_example_loads():
    assert len(load_build(ROOT / "examples" / "forge_v2.json", default_part=default_part_path()).boxes) == 22
