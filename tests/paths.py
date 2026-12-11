"""Shared paths for the forge fixture."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART = ROOT / "parts" / "firebrick.json"
BUILD = ROOT / "examples" / "forge_base_v1.json"
GOLDEN = ROOT / "examples" / "forge_base_v1_golden_edges.json"
FIXTURES = ROOT / "fixtures"
