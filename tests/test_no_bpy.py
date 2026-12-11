from paths import ROOT


def test_core_does_not_import_bpy():
    for path in (ROOT / "forgecad").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import bpy" not in text
        assert "from bpy" not in text
