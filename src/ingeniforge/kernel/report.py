"""Compact textual state report: what an agent "sees" of the model.

Entity ids (F<i>, E<i>) are indices into `shape.faces()` / `shape.edges()`. They are
deterministic for a given shape, NOT persistent across operations (that is phase 4).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from build123d import Edge, Face, Shape
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Sphere, GeomAbs_Torus

from ingeniforge.kernel.cached import edges_of, faces_of, per_shape, points, same
from ingeniforge.kernel.measure import edge_point, rnd, summary, vec


def _canonical_dir(d: np.ndarray) -> np.ndarray:
    """Axis direction with a deterministic sign (first non-zero component > 0)."""
    for c in d:
        if abs(c) > 1e-9:
            return d if c > 0 else -d
    return d


def _axis_info(origin, direction, ref_point: np.ndarray) -> dict[str, list[float]]:
    """Axis as (point on axis closest to ref_point, canonical direction)."""
    o = np.array([origin.X(), origin.Y(), origin.Z()])
    d = np.array([direction.X(), direction.Y(), direction.Z()])
    d = d / np.linalg.norm(d)
    foot = o + np.dot(ref_point - o, d) * d
    return {"axis_point": vec(foot), "axis_dir": vec(_canonical_dir(d))}


def face_info(face: Face, index: int, with_bbox: bool = True) -> dict[str, Any]:
    """Description of one face: type, area, center, orientation data."""
    center = face.center()
    info: dict[str, Any] = {
        "id": f"F{index}",
        "type": face.geom_type.name.lower(),
        "area": rnd(face.area, 3),
        "center": vec(center),
    }
    surf = BRepAdaptor_Surface(face.wrapped)
    kind = surf.GetType()
    # A point on the face (the face center can lie off-surface, e.g. inside a hole).
    on_face = face.position_at(0.5, 0.5)
    p = np.array(tuple(on_face))
    try:
        n = np.array(tuple(face.normal_at(on_face)))
    except Exception:  # singular point (e.g. cone apex)
        n = np.zeros(3)
    if face.geom_type.name == "PLANE":
        info["normal"] = vec(face.normal_at(center))
        if holes := len(face.inner_wires()):  # separate openings in this face
            info["inner_loops"] = holes
    elif kind in (GeomAbs_Cylinder, GeomAbs_Cone):
        g = surf.Cylinder() if kind == GeomAbs_Cylinder else surf.Cone()
        ax = g.Axis()
        info.update(_axis_info(ax.Location(), ax.Direction(), np.array(tuple(center))))
        foot = np.array(info["axis_point"])
        radial = p - foot - np.dot(p - foot, info["axis_dir"]) * np.array(info["axis_dir"])
        # Outward normal pointing away from the axis = convex (boss); toward it = hole.
        info["convex"] = bool(np.dot(n, radial) > 0)
        if kind == GeomAbs_Cylinder:
            info["radius"] = rnd(g.Radius())
        else:
            radii = sorted(e.radius for e in face.edges() if e.geom_type.name == "CIRCLE")
            if radii:
                info["radii"] = [rnd(radii[0]), rnd(radii[-1])]
            info["half_angle_deg"] = rnd(abs(np.degrees(g.SemiAngle())), 3)
            a = g.Apex()
            info["apex"] = vec((a.X(), a.Y(), a.Z()))
    elif kind == GeomAbs_Sphere:
        g = surf.Sphere()
        c = g.Location()
        info["sphere_center"] = vec((c.X(), c.Y(), c.Z()))
        info["radius"] = rnd(g.Radius())
        info["convex"] = bool(np.dot(n, p - np.array(info["sphere_center"])) > 0)
    elif kind == GeomAbs_Torus:
        g = surf.Torus()
        ax = g.Axis()
        info.update(_axis_info(ax.Location(), ax.Direction(), np.array(tuple(center))))
        info["major_radius"] = rnd(g.MajorRadius())
        info["minor_radius"] = rnd(g.MinorRadius())
    if with_bbox:
        bb = face.bounding_box()
        info["bbox"] = [vec(bb.min), vec(bb.max)]
    return info


def edge_info(edge: Edge, index: int, faces: list[str], seam: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {
        "id": f"E{index}",
        "type": edge.geom_type.name.lower(),
        "length": rnd(edge.length, 3),
    }
    kind = edge.geom_type.name
    if edge.length <= 1e-6:
        info["type"] = "point"
        info["center"] = vec(edge_point(edge))
    elif kind == "LINE":
        info["start"] = vec(edge_point(edge, 0))
        info["end"] = vec(edge_point(edge, 1))
        d = np.array(tuple(edge_point(edge, 1) - edge_point(edge, 0)))
        info["dir"] = vec(_canonical_dir(d / np.linalg.norm(d)))
    elif kind == "CIRCLE":
        info["center"] = vec(edge.arc_center)
        info["radius"] = rnd(edge.radius)
        info["axis_dir"] = vec(_canonical_dir(np.array(tuple(edge.normal()))))
        info["full_circle"] = bool(edge.is_closed)
        if not edge.is_closed:
            info["start"] = vec(edge_point(edge, 0))
            info["end"] = vec(edge_point(edge, 1))
    else:
        info["start"] = vec(edge_point(edge, 0))
        info["mid"] = vec(edge_point(edge, 0.5))
        info["end"] = vec(edge_point(edge, 1))
    info["faces"] = faces
    if seam:
        # Parametric seam of a periodic surface: not a real crease, never fillet it.
        info["seam"] = True
    return info


@per_shape(moved=same)
def edge_face_map(shape: Shape) -> tuple[list[list[str]], list[bool]]:
    """For each edge index: ids of the faces bounding it, and whether it is a seam.

    A seam edge is bounded twice by the same periodic face (e.g. the line closing a
    cylinder); it is listed with that single face.
    """
    edges = edges_of(shape)
    index = {e: i for i, e in enumerate(edges)}
    owners: list[list[str]] = [[] for _ in edges]
    seams = [False] * len(edges)
    for fi, face in enumerate(faces_of(shape)):
        for e in face.edges():
            i = index.get(e)
            if i is None:
                continue
            if f"F{fi}" not in owners[i]:
                owners[i].append(f"F{fi}")
            if BRep_Tool.IsClosed_s(e.wrapped, face.wrapped):
                seams[i] = True
    return owners, seams


@per_shape(moved=points)
def face_middles(shape: Shape) -> np.ndarray:
    return np.array([tuple(f.center()) for f in faces_of(shape)], float).reshape(-1, 3)


@per_shape(moved=points)
def edge_middles(shape: Shape) -> np.ndarray:
    """nan for the edges that no name can mean: seams, and edges of no face."""
    owners, seams = edge_face_map(shape)
    nowhere = (np.nan,) * 3
    rows = [nowhere if seam or not own else tuple(edge_point(e))
            for e, own, seam in zip(edges_of(shape), owners, seams, strict=True)]  # fmt: skip
    return np.array(rows, float).reshape(-1, 3)


def shape_report(shape: Shape, detail: str = "full") -> dict[str, Any]:
    """Report for one shape. detail: "summary" (no entities) or "full"."""
    if detail not in ("summary", "full"):
        raise ValueError(f"Unknown detail {detail!r}; valid: 'summary', 'full'")
    report: dict[str, Any] = summary(shape)
    if detail == "full":
        report["faces"] = [face_info(f, i) for i, f in enumerate(shape.faces())]
        owners, seams = edge_face_map(shape)
        report["edges"] = [
            edge_info(e, i, owners[i], seams[i]) for i, e in enumerate(shape.edges())
        ]
    return report


def to_text(report: dict[str, Any], style: str = "compact") -> str:
    """Serialise a report. "compact": one entity per line JSON; "json": indented."""
    if style == "json":
        return json.dumps(report, indent=2)
    if style != "compact":
        raise ValueError(f"Unknown style {style!r}; valid: 'compact', 'json'")
    return _compact(report, 0)


def _compact(obj: Any, depth: int) -> str:
    """JSON where lists of entities go one per line and small values stay inline."""
    pad = "  " * depth
    if isinstance(obj, dict) and depth < 2:
        items = [f'{pad}  "{k}": {_compact(v, depth + 1).lstrip()}' for k, v in obj.items()]
        return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        rows = [pad + "  " + json.dumps(x, separators=(",", ":")) for x in obj]
        return pad + "[\n" + ",\n".join(rows) + "\n" + pad + "]"
    return pad + json.dumps(obj, separators=(",", ":"))


__all__ = ["edge_face_map", "edge_info", "face_info", "shape_report", "to_text"]
