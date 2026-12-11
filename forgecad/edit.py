"""Copy a group of entries. Does not write a file."""

from __future__ import annotations

from dataclasses import replace


def copy_group(build, source: str, dest: str, shift: tuple[float, float, float]) -> list:
    """Copy every entry in ``source``, in file order.

    Each copy gets a primed name, group ``dest``, the shift added to its
    minimum corner, and ``state`` set to ``{}``. The new entries are appended
    to the in-memory build and returned. The caller decides whether to save.
    """
    dx, dy, dz = shift
    copies = []
    for entry in build.boxes:
        if entry.group != source:
            continue
        copies.append(
            replace(
                entry,
                name=entry.name + "'",
                group=dest,
                x=entry.x + dx,
                y=entry.y + dy,
                z=entry.z + dz,
                state={},
            )
        )
    build.boxes.extend(copies)
    return copies
