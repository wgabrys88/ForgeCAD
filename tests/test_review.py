"""Public promises added after the first review. These fail on the first build."""

import json

import pytest

from forgecad.__main__ import main
from forgecad.model import load_build

from paths import BUILD, PART


def test_overlap_exits_nonzero_and_the_forge_exits_zero(tmp_path):
    assert main(["check", str(BUILD), "--part", str(PART)]) == 0
    data = json.loads(BUILD.read_text(encoding="utf-8"))
    original = next(box for box in data["boxes"] if box["name"] == "A1")
    shifted = dict(original)
    shifted["name"] = "A1x"
    shifted["x"] = original["x"] + 50
    data["boxes"].append(shifted)
    path = tmp_path / "overlap.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["check", str(path), "--part", str(PART)]) == 1


def test_duplicate_name_is_rejected(tmp_path):
    data = json.loads(BUILD.read_text(encoding="utf-8"))
    extra = dict(data["boxes"][0])
    extra["x"] = extra["x"] + 1000
    data["boxes"].append(extra)
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="A1"):
        load_build(path, default_part=PART)
    assert main(["check", str(path), "--part", str(PART)]) == 1
