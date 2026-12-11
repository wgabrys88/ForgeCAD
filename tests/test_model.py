import json

import pytest

from forgecad.model import load_build, load_part, save_build, save_part
from forgecad.quat import from_axis_angle

from paths import BUILD, FIXTURES, GOLDEN, PART, ROOT


def test_example_copies_match_fixtures_byte_for_byte():
    pairs = (
        (FIXTURES / "forge_base_v1.json", ROOT / "examples" / "forge_base_v1.json"),
        (FIXTURES / "forge_base_v1_golden_edges.json", GOLDEN),
        (FIXTURES / "forge_base_v1_3d.png", ROOT / "examples" / "forge_base_v1_reference.png"),
    )
    for source, copy in pairs:
        assert copy.read_bytes() == source.read_bytes()


def test_firebrick_keeps_unknown_material_field(tmp_path):
    part = load_part(PART)
    assert part.shape == "box"
    assert part.size == (230, 114, 64)
    assert part.material.extra["comment"].startswith("3.5 kg")
    dest = tmp_path / "firebrick.json"
    save_part(part, dest)
    again = load_part(dest)
    assert again.material.extra["comment"] == part.material.extra["comment"]
    assert again.material.density == pytest.approx(part.material.density)


def test_bad_permutation_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "boxes": [
                    {
                        "name": "bad",
                        "group": "G",
                        "x": 0,
                        "y": 0,
                        "z": 0,
                        "dx": 230,
                        "dy": 114,
                        "dz": 65,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a permutation"):
        load_build(path, default_part=PART)


def test_state_and_rotation_round_trip(tmp_path):
    build = load_build(BUILD, default_part=PART)
    assert len(build.boxes) == 19
    assert all(entry.state == {} for entry in build.boxes)
    assert all(entry.rotation == (1.0, 0.0, 0.0, 0.0) for entry in build.boxes)
    assert all(entry.part.name == "firebrick" for entry in build.boxes)
    build.boxes[0].state = {"temperature": 12.5}
    build.boxes[0].rotation = from_axis_angle((0, 0, 1), 90)
    dest = tmp_path / "round.json"
    save_build(build, dest)
    loaded = load_build(dest, default_part=PART)
    assert loaded.boxes[0].state == {"temperature": 12.5}
    for got, want in zip(loaded.boxes[0].rotation, build.boxes[0].rotation):
        assert got == pytest.approx(want, abs=1e-9)
    assert loaded.boxes[1].state == {}
