"""Deterministic geometric measurements on build123d shapes.

All lengths in mm, areas in mm^2, volumes in mm^3, global frame.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from build123d import CenterOf, Compound, Shape, ShapeList
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepClass3d import BRepClass3d
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound

from ingeniforge.kernel.cached import edges_of, faces_of, per_shape, points, same

DECIMALS = 4
MANY_FACES = 500


def rnd(x: float, nd: int = DECIMALS) -> float:
    """Round and normalise -0.0 to 0.0 (keeps reports stable and readable)."""
    v = round(float(x), nd)
    return 0.0 if v == 0 else v


def vec(v: Any, nd: int = DECIMALS) -> list[float]:
    return [rnd(c, nd) for c in tuple(v)]


def edge_point(edge: Any, t: float = 0.5) -> Any:
    """A point of an edge, also of one reduced to a point (a seam between two crossing cuts)."""
    return edge.position_at(t) if edge.length > 1e-6 else edge.vertices()[0].center()


def bbox(shape: Shape) -> dict[str, list[float]]:
    bb = shape.bounding_box()
    return {
        "min": vec(bb.min),
        "max": vec(bb.max),
        "size": vec(bb.size),
        "center": vec(bb.center()),
    }


def mass_properties(shape: Shape) -> dict[str, Any]:
    """Volume, surface area and center of mass (uniform density)."""
    volume, area, com = _mass(shape)
    return {"volume": rnd(volume, 3), "area": rnd(area, 3), "center_of_mass": vec(com)}


@per_shape(moved=lambda v, m: (v[0], v[1], points(v[2], m)))
def _mass(shape: Shape) -> tuple[float, float, np.ndarray]:
    volume = shape.volume
    com = shape.center(CenterOf.MASS) if volume > 0 else shape.center(CenterOf.BOUNDING_BOX)
    return volume, shape.area, np.array(tuple(com))


@per_shape(moved=same)
def solid_volume(shape: Shape) -> float:
    return sum(s.volume for s in shape.solids())


@per_shape(moved=same)
def topology_counts(shape: Shape) -> dict[str, int]:
    return {
        "solids": len(shape.solids()),
        "shells": len(shape.shells()),
        "faces": len(faces_of(shape)),
        "edges": len(edges_of(shape)),
        "vertices": len(shape.vertices()),
    }


@per_shape(moved=same)
def validity(shape: Shape) -> dict[str, Any]:
    """OCCT validity check plus closedness of every shell (watertight solid)."""
    shells = shape.shells()
    closed = bool(shells) and all(BRep_Tool.IsClosed_s(s.wrapped) for s in shells)
    return {
        "is_valid": bool(shape.is_valid),
        "is_closed": closed,
        "is_single_solid": len(shape.solids()) == 1,
    }


@per_shape
def closed_cavities(shape: Shape) -> list[dict[str, Any]]:
    """Voids completely enclosed in the material: the inner shells of every solid."""
    out = []
    for solid in shape.solids():
        outer = BRepClass3d.OuterShell_s(solid.wrapped)
        for shell in solid.shells():
            if shell.wrapped.IsSame(outer):
                continue
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(shell.wrapped, props)
            bb = shell.bounding_box()
            out.append({"volume": rnd(abs(props.Mass()), 3), "min": vec(bb.min),
                        "max": vec(bb.max)})  # fmt: skip
    return out


def mesh_together(faces: list[Any], tolerance: float, angular: float) -> bool:
    """Mesh many faces on all the cores; `triangles` then finds the result. Few faces are left to
    it: meshed one by one they give the same points whatever else the part has."""
    if len(faces) < MANY_FACES:
        return False
    whole, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(whole)
    for f in faces:
        builder.Add(whole, f.wrapped)
    BRepMesh_IncrementalMesh(whole, tolerance, True, angular, True)
    return True


def triangles(
    face: Any, tolerance: float, angular: float, meshed: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Face.tessellate as arrays: points (n, 3) and triangles (m, 3). Several times faster."""
    if not meshed:
        face.mesh(tolerance, angular)
    place = TopLoc_Location()
    poly = BRep_Tool.Triangulation_s(face.wrapped, place)
    if poly is None:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    nodes = map(poly.Node, range(1, poly.NbNodes() + 1))
    pts = np.array([(p.X(), p.Y(), p.Z()) for p in nodes], float).reshape(-1, 3)
    if not place.IsIdentity():
        t = place.Transformation()
        m = np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])
        pts = pts @ m[:, :3].T + m[:, 3]
    found = [t.Get() for t in poly.Triangles()]
    tri = np.array(found, np.int64).reshape(-1, 3) - 1
    if face.wrapped.Orientation() == TopAbs_REVERSED:
        tri = tri[:, [0, 2, 1]]
    return pts, tri


@per_shape
def solid_boxes(shape: Shape) -> list[tuple[Shape, np.ndarray]]:
    """The solids of a shape, each with its box: [[min], [max]]."""
    out = []
    for s in shape.solids():
        bb = s.bounding_box()
        out.append((s, np.array([tuple(bb.min), tuple(bb.max)])))
    return out


def move_boxes(boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Boxes (n, 2, 3) around the same boxes once moved: a bit larger when turned."""
    mid, half = boxes.mean(axis=1), np.ptp(boxes, axis=1) / 2
    mid = mid @ matrix[:3, :3].T + matrix[:3, 3]
    half = half @ np.abs(matrix[:3, :3]).T
    return np.stack([mid - half, mid + half], axis=1)


def near_solids(
    a: Shape, b: Shape, gap: float, boxes: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[Shape, Shape] | None:
    """The solids of each shape whose box is within `gap` of one of the other, None if none is."""
    sa, sb = a.solids(), b.solids()
    if not sa or not sb:
        return a, b
    if boxes is None:
        boxes = tuple(np.array([q for _, q in solid_boxes(s)]) for s in (a, b))  # type: ignore
    p, q = boxes[0][:, None], boxes[1][None]
    close = ((p[:, :, 0] <= q[:, :, 1] + gap) & (q[:, :, 0] <= p[:, :, 1] + gap)).all(axis=2)
    if not close.any():
        return None

    def only(whole: Shape, solids: Any, use: np.ndarray) -> Shape:
        if use.all():
            return whole
        some = [s for s, u in zip(solids, use, strict=True) if u]
        return some[0] if len(some) == 1 else Compound(children=[copy.copy(s) for s in some])

    return only(a, sa, close.any(axis=1)), only(b, sb, close.any(axis=0))


def shared_volume(a: Shape, b: Shape) -> float:
    """Volume common to two bodies, without the distance between them, far slower to find."""
    common = a.intersect(b)
    if common is None:
        return 0.0
    if isinstance(common, ShapeList):  # build123d may return several shapes
        return sum(c.volume for c in common)
    return common.volume


def interference(
    a: Shape, b: Shape, tol: float = 1e-6, distance: float | None = None
) -> dict[str, Any]:
    """Relation between two solids.

    status: "overlap" (shared volume > tol), "touching" (distance <= tol, no shared
    volume) or "clear" (separated by min_distance). distance: when already known.
    """
    if distance is None:
        distance = a.distance_to(b)
    shared = shared_volume(a, b) if distance <= tol else 0.0
    if shared > tol:
        status = "overlap"
    elif distance <= tol:
        status = "touching"
    else:
        status = "clear"
    return {"status": status, "overlap_volume": rnd(shared, 3), "min_distance": rnd(distance)}


@per_shape
def summary(shape: Shape) -> dict[str, Any]:
    """Compact whole-shape summary used in state reports."""
    return {
        "bbox": bbox(shape),
        **mass_properties(shape),
        "topology": topology_counts(shape),
        "validity": validity(shape),
    }
