"""Reference sample parts used for smoke tests and rendering checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    Cylinder,
    GeomType,
    Hole,
    Locations,
    Part,
    chamfer,
    fillet,
)


@dataclass(frozen=True)
class PlateSpec:
    """Rectangular plate with a centered through hole and filleted vertical edges (mm)."""

    length: float = 40.0
    width: float = 30.0
    height: float = 10.0
    hole_diameter: float = 8.0
    fillet_radius: float = 2.0

    def expected_volume(self) -> float:
        """Analytical volume in mm^3."""
        r = self.fillet_radius
        box = self.length * self.width * self.height
        hole = math.pi * (self.hole_diameter / 2) ** 2 * self.height
        # Each vertical fillet removes a (r^2 - pi r^2 / 4) corner prism.
        fillets = 4 * (r**2 - math.pi * r**2 / 4) * self.height
        return box - hole - fillets

    def expected_face_count(self) -> int:
        # top + bottom + 4 planar sides + 4 fillet cylinders + 1 hole cylinder
        return 11


def make_plate(spec: PlateSpec | None = None) -> Part:
    """Build the plate centered on the origin (bbox symmetric in X, Y, Z)."""
    spec = spec or PlateSpec()
    with BuildPart() as builder:
        Box(spec.length, spec.width, spec.height)
        fillet(builder.edges().filter_by(Axis.Z), radius=spec.fillet_radius)
        Hole(radius=spec.hole_diameter / 2)
    return builder.part


@dataclass(frozen=True)
class LBracketSpec:
    """L bracket: base plate on XY + vertical wall at x in [0, wall_thickness] (mm).

    Base spans x in [0, length], y in [0, width], z in [0, base_thickness]; the wall
    rises to z = height. The outer top edge of the wall (x=0, z=height, along Y) is
    chamfered.
    """

    length: float = 60.0
    width: float = 40.0
    base_thickness: float = 8.0
    wall_thickness: float = 8.0
    height: float = 50.0
    chamfer: float = 2.0

    def expected_volume(self) -> float:
        base = self.length * self.width * self.base_thickness
        wall = self.wall_thickness * self.width * (self.height - self.base_thickness)
        return base + wall - 0.5 * self.chamfer**2 * self.width

    def expected_face_count(self) -> int:
        return 9  # L-profile prism: 6 sides + 2 caps, + 1 chamfer face


def make_l_bracket(spec: LBracketSpec | None = None) -> Part:
    spec = spec or LBracketSpec()
    with BuildPart() as builder:
        Box(spec.length, spec.width, spec.base_thickness, align=Align.MIN)
        with Locations((0, 0, spec.base_thickness)):
            Box(
                spec.wall_thickness,
                spec.width,
                spec.height - spec.base_thickness,
                align=Align.MIN,
            )
        # Edge along Y, at the top (max Z), outermost (min X).
        top_y_edges = builder.edges().filter_by(Axis.Y).group_by(Axis.Z)[-1]
        chamfer(top_y_edges.sort_by(Axis.X)[0], length=spec.chamfer)
    return builder.part


@dataclass(frozen=True)
class SteppedShaftSpec:
    """Two coaxial cylinders on +Z from z=0, chamfered top edge (mm)."""

    d1: float = 30.0
    h1: float = 20.0
    d2: float = 20.0
    h2: float = 30.0
    chamfer: float = 1.0

    def expected_volume(self) -> float:
        r1, r2, c = self.d1 / 2, self.d2 / 2, self.chamfer
        # Chamfer removes a revolved right triangle (legs c): Pappus with centroid r2 - c/3.
        removed = 2 * math.pi * (r2 - c / 3) * (0.5 * c * c)
        return math.pi * r1**2 * self.h1 + math.pi * r2**2 * self.h2 - removed

    def expected_face_count(self) -> int:
        return 6  # bottom, big cylinder, step annulus, small cylinder, chamfer cone, top


def make_stepped_shaft(spec: SteppedShaftSpec | None = None) -> Part:
    spec = spec or SteppedShaftSpec()
    with BuildPart() as builder:
        Cylinder(spec.d1 / 2, spec.h1, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0, 0, spec.h1)):
            Cylinder(spec.d2 / 2, spec.h2, align=(Align.CENTER, Align.CENTER, Align.MIN))
        top_edge = builder.edges().filter_by(GeomType.CIRCLE).sort_by(Axis.Z)[-1]
        chamfer(top_edge, length=spec.chamfer)
    return builder.part


SAMPLES = {
    "plate": (make_plate, PlateSpec),
    "l_bracket": (make_l_bracket, LBracketSpec),
    "stepped_shaft": (make_stepped_shaft, SteppedShaftSpec),
}
