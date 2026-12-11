from forgecad.checks import bounds_mm, centre_of_gravity_mm, total_mass_kg
from forgecad.edit import copy_group
from forgecad.model import load_build

from paths import BUILD, FIXTURES, PART


def test_bounds_mass_and_centre_of_gravity():
    build = load_build(BUILD, default_part=PART)
    assert bounds_mm(build) == pytest_approx_tuple((578, 358, 344))
    assert total_mass_kg(build) == approx(66.5, abs=0.001)
    cog = centre_of_gravity_mm(build)
    assert cog[0] == approx(276.789, abs=0.01)
    assert cog[1] == approx(179.000, abs=0.01)
    assert cog[2] == approx(129.368, abs=0.01)


def test_copy_w1_matches_fixture_w2_and_does_not_rewrite_the_file():
    before = (FIXTURES / "forge_base_v1.json").read_bytes()
    example_before = BUILD.read_bytes()
    build = load_build(BUILD, default_part=PART)
    expected = [entry for entry in build.boxes if entry.group == "W2"]
    copies = copy_group(build, "W1", "W2", (0, 294, 0))
    assert len(copies) == len(expected) == 7
    for copy, want in zip(copies, expected):
        assert copy.name == want.name
        assert copy.group == "W2"
        assert copy.x == want.x
        assert copy.y == want.y
        assert copy.z == want.z
        assert (copy.dx, copy.dy, copy.dz) == (want.dx, want.dy, want.dz)
        assert copy.state == {}
    assert (FIXTURES / "forge_base_v1.json").read_bytes() == before
    assert BUILD.read_bytes() == example_before


def approx(value, abs):
    import pytest

    return pytest.approx(value, abs=abs)


def pytest_approx_tuple(values):
    import pytest

    return tuple(pytest.approx(value, abs=0.01) for value in values)
