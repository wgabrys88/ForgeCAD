"""ForgeCAD core: JSON model loader (the only source of truth) and the GPU engine (forgecad.engine). No bpy."""

from forgecad.model import load_build, load_part, save_build, save_part

__all__ = ["load_build", "load_part", "save_build", "save_part"]
