"""ForgeCAD core. JSON in, checks and SVG out. No bpy."""

from forgecad.checks import (
    bounds_mm,
    centre_of_gravity_mm,
    contact_pairs,
    inside_issues,
    overlap_issues,
    total_mass_kg,
)
from forgecad.draw import draw_svg, paper_scale, visible_segments
from forgecad.edit import copy_group
from forgecad.model import load_build, load_part, save_build, save_part

__all__ = [
    "bounds_mm",
    "centre_of_gravity_mm",
    "contact_pairs",
    "copy_group",
    "draw_svg",
    "inside_issues",
    "load_build",
    "load_part",
    "overlap_issues",
    "paper_scale",
    "save_build",
    "save_part",
    "total_mass_kg",
    "visible_segments",
]
