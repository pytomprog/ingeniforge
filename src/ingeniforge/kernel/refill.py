"""Detect material added back into a void that an earlier operation had cut.

Typical mistake: drill the bore of a hub, then add a solid gear around it. The result is
valid, volume and IoU barely move, and the bore is blocked.

A refill is reported when, for one void and one lump of new material inside it:
- the lump touches the side walls the cut left in the part. A hub or standoff standing free
  inside a large opening is not a blocked hole;
- it takes at least MIN_SECTION of the void's cross-section (perpendicular to the axis of
  the cut) over the depth it occupies. Spokes across a rim opening stay below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from build123d import Box, Plane, Pos, Shape, Vector

MIN_SECTION = 0.5
MIN_VOLUME = 1e-3  # mm^3
TOL = 1e-4  # mm
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class Refill:
    volume: float  # mm^3 put back
    void_volume: float
    section: float  # blocked share of the cross-section, 0..1
    box_min: tuple[float, float, float]
    box_max: tuple[float, float, float]


def solids_of(shape: Any) -> list[Shape]:
    """Solids of a boolean result (None, a shape or a list of shapes)."""
    if shape is None:
        return []
    items = [shape] if isinstance(shape, Shape) else list(shape)
    return [s for item in items for s in item.solids() if s.volume > MIN_VOLUME]


def _apart(a: Shape, b: Shape) -> bool:
    p, q = a.bounding_box(), b.bounding_box()
    return any(
        hi <= lo + TOL
        for x, y in ((p, q), (q, p))
        for hi, lo in zip(tuple(x.max), tuple(y.min), strict=True)
    )


def _walls(void: Shape, after: Shape) -> list[tuple[Shape, np.ndarray]]:
    """(face of the void, outward normal) samples behind which the cut left material."""
    bodies = after.solids()
    walls = []
    for face in void.faces():
        for u in (0.1, 0.3, 0.5, 0.7, 0.9):
            for v in (0.3, 0.7):
                p = face.position_at(u, v)
                n = np.array(tuple(face.normal_at(p)))
                behind = Vector(*(np.array(tuple(p)) + 1e-3 * n))
                if any(s.is_inside(behind, 1e-6) for s in bodies):
                    walls.append((face, n))
    return walls


def _axes(walls: list, cut_axis: tuple[float, float, float] | None) -> list[np.ndarray]:
    """Axes to look along: the one of the cut, and the global ones the void runs through
    (no wall at either end: a keyway cut radially still runs along its bore)."""
    through = [np.array(a) for a in AXES if not any(abs(n @ a) > 0.5 for _, n in walls)]
    if cut_axis is not None:
        through.append(np.array(cut_axis, float))
    return through or [np.array(a) for a in AXES]


def _section(void: Shape, lump: Shape, axis: np.ndarray) -> float:
    """Share of the void taken by the lump, over the lump's extent along the axis."""
    frame = Plane(origin=(0, 0, 0), z_dir=tuple(axis))
    v, b = frame.to_local_coords(void), frame.to_local_coords(lump).bounding_box()
    vb = v.bounding_box()
    c, s = vb.center(), vb.size
    slab = Pos(c.X, c.Y, (b.min.Z + b.max.Z) / 2) * Box(s.X + 2, s.Y + 2, b.size.Z)
    total = sum(x.volume for x in solids_of(v & slab))
    return min(1.0, lump.volume / total) if total > 0 else 0.0


def find_refills(void: Shape, after: Shape, added: Shape, existing: Shape,
                 axis: tuple[float, float, float] | None) -> list[Refill]:  # fmt: skip
    """Lumps of `added` (minus what `existing` already filled) that block one void solid.

    `after` is the part just after the cut, `axis` the direction of the cut if it has one.
    """
    if _apart(void, added):
        return []
    lumps = []
    for common in solids_of(void & added):
        lumps += [common] if _apart(common, existing) else solids_of(common - existing)
    if not lumps:
        return []
    walls = _walls(void, after)
    axes = _axes(walls, axis)
    out = []
    for lump in lumps:
        best = max(
            (
                _section(void, lump, a)
                for a in axes
                if any(abs(n @ a) < 0.9 and w.distance_to(lump) < TOL for w, n in walls)
            ),
            default=0.0,
        )
        if best >= MIN_SECTION - 1e-3:  # a rib up to the axis of a bore blocks exactly half
            bb = lump.bounding_box()
            out.append(Refill(lump.volume, void.volume, best, tuple(bb.min), tuple(bb.max)))
    return out
