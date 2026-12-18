"""Feature-level geometric checks on a B-rep (for the home benchmark).

IoU/Chamfer say "the shape is close"; these checks say "the 3 mm fillet is on the four
vertical edges and nowhere else", "the bore is coaxial with the hub". Each check is a
plain dict (JSON-able, stored with the task) evaluated by `run_checks(shape, checks)`.

Check kinds (all lengths mm, global frame):
- bbox: {"kind": "bbox", "min": [..], "max": [..], "tol": 0.05}
- volume: {"kind": "volume", "value": V, "rel_tol": 0.005}
- cylinders: {"kind": "cylinders", "radius": r, "axis": "Z", "convex": bool?,
  "count": n, "at": [[x, y, z] point on each axis line, ...]?}
  counts distinct cylinder axis lines (a cylinder split in two half-faces counts once).
- coaxial: {"kind": "coaxial", "radii": [r1, r2, ...]} all cylinders of these radii share
  one axis line.
- no_cylinders: {"kind": "no_cylinders", "axis": "X"} no cylindrical face with that axis
  (e.g. fillets must not be on horizontal edges).
- plane: {"kind": "plane", "normal": "+Z", "coord": z, "area": a?, "count": n?} planar
  faces with that outward normal at that position along it. `normal` may be a vector: then
  coord is the position along that vector. `axis` of cylinders may be a vector too.
  Coplanar faces that touch within LIN_TOL count as one (the same surface split in two).
- slanted_planes: {"kind": "slanted_planes", "count": n} planar faces whose normal is not
  a global axis (chamfer faces).
- solids: {"kind": "solids", "count": 1}
- cylinder_total: {"kind": "cylinder_total", "axis": "Z", "count": n} distinct cylinders
  (axis line + radius) along that axis, whatever their radius: nothing was added elsewhere.
- cones: {"kind": "cones", "count": n, "radii": [r1, r2]?, "z": [z0, z1]?} conical faces
  (chamfers of circular edges); all of them must have these radii and this Z extent.
- solid / void: {"kind": "void", "points": [[x, y, z], ...]} points in / out of material.
- no_near_miss: no sliver, narrow gap or edge-only contact (kernel/near_miss.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from build123d import Face, Shape
from OCP.gp import gp_Cylinder
from OCP.ShapeAnalysis import ShapeAnalysis_CanonicalRecognition

from ingeniforge.kernel.near_miss import find_near_misses
from ingeniforge.kernel.report import face_info

AXIS = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
SIGNED = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
          "+Z": (0, 0, 1), "-Z": (0, 0, -1)}  # fmt: skip
LIN_TOL = 1e-3
ANG_TOL = 1e-4


def _direction(value: Any, names: dict[str, tuple]) -> np.ndarray:
    """Axis name, or a vector for inclined features."""
    v = np.array(names[value] if isinstance(value, str) else value, float)
    return v / np.linalg.norm(v)


def _faces(shape: Shape) -> list[dict[str, Any]]:
    faces = [face_info(f, i, with_bbox=False) for i, f in enumerate(shape.faces())]
    for info, f in zip(faces, shape.faces(), strict=True):
        if info["type"] not in ("plane", "cylinder", "cone", "sphere", "torus"):
            info |= _as_cylinder(f)
    return faces


def _as_cylinder(face: Face) -> dict[str, Any]:
    """Cylinder fields of a face that is one within LIN_TOL, e.g. swept along a path whose
    points were rounded (the kernel then makes a general extrusion surface)."""
    cyl = gp_Cylinder()
    if not ShapeAnalysis_CanonicalRecognition(face.wrapped).IsCylinder(LIN_TOL, cyl):
        return {}
    at, d = cyl.Axis().Location(), cyl.Axis().Direction()
    p, d = np.array([at.X(), at.Y(), at.Z()]), np.array([d.X(), d.Y(), d.Z()])
    q = face.position_at(0.5, 0.5)
    out = np.array(tuple(q)) - p
    out -= (out @ d) * d
    return {"type": "cylinder", "radius": cyl.Radius(), "axis_point": p, "axis_dir": d,
            "convex": bool(np.array(tuple(face.normal_at(q))) @ out > 0)}  # fmt: skip


def _pieces(faces: list[Face]) -> int:
    """Number of faces, those that touch within LIN_TOL counted as one."""
    groups: list[list[Face]] = []
    for f in faces:
        near = [g for g in groups if any(f.distance_to(o) < LIN_TOL for o in g)]
        groups = [g for g in groups if g not in near] + [[f, *(o for g in near for o in g)]]
    return len(groups)


def _axis_lines(faces: list[dict], radius: float | None = None) -> list[dict[str, Any]]:
    """Distinct cylinder axis lines: {"dir", "foot", "radius", "convex"}."""
    lines: list[dict[str, Any]] = []
    for f in faces:
        if f["type"] != "cylinder":
            continue
        if radius is not None and abs(f["radius"] - radius) > LIN_TOL:
            continue
        d = np.array(f["axis_dir"], float)
        p = np.array(f["axis_point"], float)
        foot = p - np.dot(p, d) * d  # point of the line closest to the origin
        for line in lines:
            same_dir = abs(abs(np.dot(line["dir"], d)) - 1) < ANG_TOL
            if (
                same_dir
                and np.linalg.norm(line["foot"] - foot) < LIN_TOL
                and abs(line["radius"] - f["radius"]) < LIN_TOL
            ):
                break
        else:
            lines.append({"dir": d, "foot": foot, "radius": f["radius"], "convex": f["convex"]})
    return lines


def _on_line(point: np.ndarray, line: dict) -> bool:
    v = point - line["foot"]
    return float(np.linalg.norm(v - np.dot(v, line["dir"]) * line["dir"])) < 1e-2


def check(shape: Shape, spec: dict[str, Any], faces: list[dict] | None = None) -> dict[str, Any]:
    faces = faces if faces is not None else _faces(shape)
    kind = spec["kind"]
    got: Any
    if kind == "bbox":
        bb = shape.bounding_box()
        tol = spec.get("tol", 0.05)
        got = {"min": [round(c, 3) for c in tuple(bb.min)],
               "max": [round(c, 3) for c in tuple(bb.max)]}  # fmt: skip
        ok = np.allclose(got["min"], spec["min"], atol=tol) and np.allclose(
            got["max"], spec["max"], atol=tol
        )
    elif kind == "volume":
        got = round(sum(s.volume for s in shape.solids()), 3)
        ok = abs(got - spec["value"]) <= spec.get("rel_tol", 0.005) * spec["value"]
    elif kind == "solids":
        got = len(shape.solids())
        ok = got == spec["count"]
    elif kind == "cylinders":
        d = _direction(spec["axis"], AXIS)
        lines = [
            ln
            for ln in _axis_lines(faces, spec["radius"])
            if abs(abs(np.dot(ln["dir"], d)) - 1) < ANG_TOL
            and ("convex" not in spec or ln["convex"] == spec["convex"])
        ]
        got = len(lines)
        ok = got == spec["count"]
        if ok and "at" in spec:
            ok = all(any(_on_line(np.array(p, float), ln) for ln in lines) for p in spec["at"])
            got = {"count": got, "axes_at": [[round(c, 3) for c in ln["foot"]] for ln in lines]}
    elif kind == "coaxial":
        groups = [_axis_lines(faces, r) for r in spec["radii"]]
        got = {str(r): len(g) for r, g in zip(spec["radii"], groups, strict=True)}
        ok = all(len(g) == 1 for g in groups)
        if ok:
            ref = groups[0][0]
            ok = all(
                abs(abs(np.dot(g[0]["dir"], ref["dir"])) - 1) < ANG_TOL
                and _on_line(g[0]["foot"], ref)
                for g in groups[1:]
            )
    elif kind == "no_cylinders":
        d = _direction(spec["axis"], AXIS)
        got = sum(
            1
            for f in faces
            if f["type"] == "cylinder" and abs(abs(np.dot(f["axis_dir"], d)) - 1) < ANG_TOL
        )
        ok = got == 0
    elif kind == "plane":
        n = _direction(spec["normal"], SIGNED)
        along = n if isinstance(spec["normal"], list) else np.abs(n)  # '-X': global X
        match = [
            f
            for f in faces
            if f["type"] == "plane"
            and np.dot(f["normal"], n) > 1 - ANG_TOL
            and abs(np.array(f["center"]) @ along - spec["coord"]) < LIN_TOL
        ]
        n_pieces = _pieces([shape.faces()[faces.index(f)] for f in match])
        got = {"count": n_pieces, "areas": [f["area"] for f in match]}
        ok = n_pieces == spec.get("count", n_pieces) and n_pieces > 0
        if ok and "area" in spec:
            ok = abs(sum(f["area"] for f in match) - spec["area"]) <= 0.005 * spec["area"]
    elif kind == "slanted_planes":
        got = sum(
            1
            for f in faces
            if f["type"] == "plane" and max(abs(c) for c in f["normal"]) < 1 - ANG_TOL
        )
        ok = got == spec["count"]
    elif kind == "cylinder_total":
        d = _direction(spec["axis"], AXIS)
        lines = [ln for ln in _axis_lines(faces) if abs(abs(np.dot(ln["dir"], d)) - 1) < ANG_TOL]
        got = len(lines)
        ok = got == spec["count"]
    elif kind == "cones":
        cones = [(f, i) for i, f in enumerate(faces) if f["type"] == "cone"]
        got = [f.get("radii") for f, _ in cones]
        ok = len(cones) == spec["count"]
        if "radii" in spec:
            ok &= all(r is not None and np.allclose(r, spec["radii"], atol=LIN_TOL) for r in got)
        if "z" in spec:
            boxes = [shape.faces()[i].bounding_box() for _, i in cones]
            got = {"radii": got, "z": [[round(b.min.Z, 3), round(b.max.Z, 3)] for b in boxes]}
            ok &= all(np.allclose(z, spec["z"], atol=LIN_TOL) for z in got["z"])
    elif kind in ("solid", "void"):
        bodies = shape.solids()
        inside = [any(s.is_inside(tuple(p), 1e-6) for s in bodies) for p in spec["points"]]
        got = [p for p, i in zip(spec["points"], inside, strict=True) if i != (kind == "solid")]
        ok = not got  # `got`: the points on the wrong side
    elif kind == "no_near_miss":
        got = [f"{m.kind} {m.faces}" for m in find_near_misses(shape) or []]
        ok = not got
    else:
        raise ValueError(f"Unknown check kind {kind!r}")
    return {"check": spec, "ok": bool(ok), "got": got}


def run_checks(shape: Shape, specs: list[dict[str, Any]]) -> dict[str, Any]:
    faces = _faces(shape)
    results = [check(shape, s, faces) for s in specs]
    return {
        "passed": sum(r["ok"] for r in results),
        "total": len(results),
        "all_ok": all(r["ok"] for r in results),
        "results": results,
    }
