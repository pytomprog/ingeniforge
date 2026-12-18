"""Advanced typed operations: profiles (lines + arcs), extrude/revolve a profile, sweep
along a path, shell.

Coordinates stay global (design decision Q2-A). A profile lies on an explicit base plane
XY, XZ or YZ at an `offset` along the plane normal; its points are given by their two
global coordinates in the plane, named by the plane: XY -> [x, y], XZ -> [x, z],
YZ -> [y, z]. A sweep path is fully 3D ([x, y, z] points). Arcs are always three-point
arcs (end + a point the arc passes through): no clockwise/counter-clockwise ambiguity.

These are mixed into CadToolbox (see tools.py); every method returns through
`self._apply` / `self._commit`, so the usual atomicity and state summaries apply.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from build123d import Axis, Edge, Face, Plane, Solid, Transition, Vertex, Wire

from ingeniforge.kernel.errors import CadError
from ingeniforge.naming.topo import inner_point, track_shell

# plane -> (index of 1st in-plane axis, index of 2nd, index of normal axis)
PLANES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
POS_NORMAL = {"XY": "+Z", "XZ": "+Y", "YZ": "+X"}
TOL = 1e-6

UV = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
P3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
SEGMENT_DOC = (
    "Segments, each {'line_to': P} or {'arc_to': P, 'through': Q} (three-point arc from the"
    " current point through Q to P)."
)
PROFILE = {
    "type": "object",
    "description": "Closed planar profile. plane: XY|XZ|YZ; offset: position along the plane"
    " normal (Z for XY, Y for XZ, X for YZ); points are [x, y] on XY, [x, z] on XZ, [y, z] on"
    " YZ; start + segments; the profile is closed automatically back to start. " + SEGMENT_DOC,
    "properties": {
        "plane": {"type": "string", "enum": list(PLANES)},
        "offset": {"type": "number"},
        "start": UV,
        "segments": {"type": "array", "items": {"type": "object"}, "minItems": 1},
    },
    "required": ["plane", "start", "segments"],
    "additionalProperties": False,
}
PATH = {
    "type": "object",
    "description": "3D sweep path: start [x, y, z] + segments (same form as profiles, with"
    " [x, y, z] points). Consecutive segments should be tangent (use an arc between two lines).",
    "properties": {
        "start": P3,
        "segments": {"type": "array", "items": {"type": "object"}, "minItems": 1},
    },
    "required": ["start", "segments"],
    "additionalProperties": False,
}


def to3d(plane: str, offset: float, uv: list[float]) -> np.ndarray:
    i, j, k = PLANES[plane]
    p = np.zeros(3)
    p[i], p[j], p[k] = uv[0], uv[1], offset
    return p


def _point(raw: Any, dim: int, where: str) -> np.ndarray:
    ok = (
        isinstance(raw, list)
        and len(raw) == dim
        and all(
            isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c) for c in raw
        )
    )
    if not ok:
        raise CadError(f"{where} must be a list of {dim} numbers, got {raw!r}.")
    return np.array(raw, float)


def _edges(start: np.ndarray, segments: list[dict], conv, dim: int, what: str) -> list[Edge]:
    """Edges of a chain of line/arc segments; conv maps a dim-point to 3D."""
    edges: list[Edge] = []
    cur = start
    for n, seg in enumerate(segments):
        where = f"{what}.segments[{n}]"
        if not isinstance(seg, dict):
            raise CadError(f"{where} must be an object.", SEGMENT_DOC)
        keys = set(seg)
        if keys == {"line_to"}:
            end = _point(seg["line_to"], dim, f"{where}.line_to")
            a, b = conv(cur), conv(end)
            if np.linalg.norm(b - a) < TOL:
                raise CadError(f"{where}: zero-length line (end = current point {list(cur)}).")
            edges.append(Edge.make_line(tuple(a), tuple(b)))
        elif keys == {"arc_to", "through"}:
            end = _point(seg["arc_to"], dim, f"{where}.arc_to")
            mid = _point(seg["through"], dim, f"{where}.through")
            a, m, b = conv(cur), conv(mid), conv(end)
            if np.linalg.norm(np.cross(m - a, b - a)) < 1e-9 * max(1.0, np.linalg.norm(b - a)) ** 2:
                raise CadError(
                    f"{where}: the arc points are collinear (or coincide).",
                    "'through' must be a point ON the arc, off the straight line from the"
                    " current point to 'arc_to' (e.g. the arc midpoint).",
                )
            edges.append(Edge.make_three_point_arc(tuple(a), tuple(m), tuple(b)))
        else:
            raise CadError(f"{where} has keys {sorted(keys)}.", SEGMENT_DOC)
        cur = end
    return edges


def build_profile(spec: dict[str, Any]) -> tuple[Face, dict[str, Any]]:
    plane, offset = spec["plane"], float(spec.get("offset", 0.0))
    start = _point(spec["start"], 2, "profile.start")

    def conv(uv):
        return to3d(plane, offset, list(uv))

    edges = _edges(start, spec["segments"], conv, 2, "profile")
    end = edges[-1].position_at(1)
    if np.linalg.norm(np.array(tuple(end)) - conv(start)) > TOL:
        edges.append(Edge.make_line(tuple(end), tuple(conv(start))))  # close the profile
    try:
        wire = Wire(edges)
        face = Face(wire)
    except Exception as e:
        raise CadError(
            f"Could not build a face from the profile ({type(e).__name__}).",
            "Check that segments connect end to start and do not cross each other.",
        ) from None
    if face.area < TOL or not face.is_valid:
        raise CadError(
            "The profile is degenerate or self-intersecting (zero or invalid area).",
            "Check the point order: the outline must not cross itself.",
        )
    # A point on each segment, in the order given (closing line last): names the faces in B4.
    face.segment_points = [np.array(tuple(e.position_at(0.5))) for e in edges]
    return face, {"plane": plane, "offset": offset, "area": round(face.area, 3)}


def build_path(spec: dict[str, Any]) -> tuple[Wire, list[str]]:
    start = _point(spec["start"], 3, "path.start")
    edges = _edges(start, spec["segments"], lambda p: np.array(p, float), 3, "path")
    warnings = []
    for n in range(len(edges) - 1):
        t0 = np.array(tuple(edges[n].tangent_at(1)))
        t1 = np.array(tuple(edges[n + 1].tangent_at(0)))
        ang = math.degrees(math.acos(float(np.clip(np.dot(t0, t1), -1, 1))))
        if ang > 0.5:
            warnings.append(
                f"path segments {n} and {n + 1} meet at a {ang:.1f} deg kink: the sweep uses a"
                " rounded transition there. Insert an arc for a smooth bend."
            )
    return Wire(edges), warnings


def _turned(p: np.ndarray, axis: Axis, angle: float) -> np.ndarray:
    return np.array(tuple(Vertex(*p).rotate(axis, angle)))


class AdvancedOps:
    """Mixin for CadToolbox (uses self._add, self._apply, self._commit, self.session)."""

    def _register_advanced(self) -> None:
        from ingeniforge.mcp_server.tools import EDGE_FILTER, MODE, PART, POS

        a = self._add
        a("extrude_profile",
          "Extrude a closed profile (lines + arcs on plane XY, XZ or YZ) along the plane"
          " normal axis. side: 'positive' (toward +normal: +Z for XY, +Y for XZ, +X for YZ),"
          " 'negative', or 'symmetric' (distance/2 each side).",
          {"part": PART, "mode": MODE, "profile": PROFILE, "distance": POS,
           "side": {"type": "string", "enum": ["positive", "negative", "symmetric"]}},
          ["part", "mode", "profile", "distance"], self.t_extrude_profile, True)  # fmt: skip
        a("revolve_profile",
          "Revolve a closed profile around an axis lying in the profile plane (e.g. profile on"
          " XZ revolved around the Z axis through the origin). The profile must stay on one"
          " side of the axis. angle in degrees (360 = full turn).",
          {"part": PART, "mode": MODE, "profile": PROFILE, "axis_point": P3,
           "axis_direction": {"type": "string", "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]},
           "angle": {"type": "number", "exclusiveMinimum": 0, "maximum": 360}},
          ["part", "mode", "profile", "axis_point", "axis_direction"],
          self.t_revolve_profile, True)  # fmt: skip
        a("sweep",
          "Sweep a section along a 3D path (lines + arcs). section: {'circle': {'radius': r,"
          " 'inner_radius': ri}} for a rod or a tube (placed at the path start, perpendicular"
          " to it), or {'profile': <closed profile>} whose plane must contain the path start.",
          {"part": PART, "mode": MODE, "path": PATH,
           "section": {"type": "object", "description": "{'circle': {...}} or {'profile': {...}}"}},
          ["part", "mode", "path", "section"], self.t_sweep, True)  # fmt: skip
        a("shell",
          "Hollow a solid part with a constant wall `thickness`, removing (opening) the faces"
          " selected by ids (['F3']) or by `face_filter` (e.g. {'normal': '+Z', 'extreme':"
          " 'max_z'} for an open top). direction: 'inward' (default, keeps the outer size) or"
          " 'outward'.",
          {"part": PART, "thickness": POS, "faces": {"type": "array", "items": {"type": "string"}},
           "face_filter": EDGE_FILTER,
           "direction": {"type": "string", "enum": ["inward", "outward"]},
           "ids_step": {"type": "integer", "minimum": 0}},
          ["part", "thickness"], self.t_shell, True)  # fmt: skip

    # ---- implementations ---------------------------------------------------------------
    def t_extrude_profile(self, part: str, mode: str, profile: dict, distance: float,
                          side: str = "positive") -> dict:  # fmt: skip
        face, info = build_profile(profile)
        points = face.segment_points
        k = PLANES[info["plane"]][2]
        n = np.zeros(3)
        n[k] = 1.0
        if side == "negative":
            n = -n
        if side == "symmetric":
            face = face.translate(tuple(-n * distance / 2))
        body = Solid.extrude(face, tuple(n * distance))
        half = 0 * n if side == "symmetric" else n * distance / 2
        sides = [(f"seg_{i}", p + half) for i, p in enumerate(points, 1)]
        out = self._apply(part, body, mode, "extrude_profile",
                          {"profile": profile, "distance": distance, "side": side},
                          axis=n, sides=sides)  # fmt: skip
        out["profile"] = info
        return out

    def t_revolve_profile(self, part: str, mode: str, profile: dict, axis_point: list[float],
                          axis_direction: str, angle: float = 360.0) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import unit

        face, info = build_profile(profile)
        plane, k = info["plane"], PLANES[info["plane"]][2]
        d = unit(axis_direction)
        if abs(d[k]) > TOL:
            raise CadError(
                f"Axis {axis_direction} is perpendicular to the profile plane {plane}: it must"
                " lie in the plane.",
                f"For a profile on {plane}, use an axis along"
                f" {[ax for ax in ('X', 'Y', 'Z') if 'XYZ'.index(ax) != k]}.",
            )
        p0 = np.array(axis_point, float)
        if abs(p0[k] - info["offset"]) > 1e-6:
            raise CadError(
                f"axis_point {axis_point} is not on the profile plane ({plane} at"
                f" {'XYZ'[k]}={info['offset']}).",
                f"Set the {'XYZ'[k]} coordinate of axis_point to {info['offset']}.",
            )
        # Profile must not straddle the axis: signed distance of vertices in the plane.
        normal = np.zeros(3)
        normal[k] = 1.0
        side_dir = np.cross(normal, d)
        verts = [np.array(tuple(v)) for v in face.vertices()]
        verts += [np.array(tuple(e.position_at(0.5))) for e in face.edges()]
        s = [float(np.dot(v - p0, side_dir)) for v in verts]
        if min(s) < -1e-6 and max(s) > 1e-6:
            raise CadError(
                "The profile crosses the revolution axis.",
                "Keep the whole profile on one side of the axis (it may touch the axis).",
            )
        axis = Axis(tuple(p0), tuple(d))
        body = Solid.revolve(face, angle, axis)
        sides = [
            (f"seg_{i}", p)
            for i, p in enumerate(face.segment_points, 1)
            if abs((p - p0) @ side_dir) > 1e-6
        ]  # a segment on the axis makes no face
        if angle < 360:
            sides = [(n, _turned(p, axis, angle / 2)) for n, p in sides]
            inside = np.array(tuple(inner_point(face)[0]))
            sides += [("start", inside), ("end", _turned(inside, axis, angle))]
        out = self._apply(part, body, mode, "revolve_profile",
                          {"profile": profile, "axis_point": axis_point,
                           "axis_direction": axis_direction, "angle": angle},
                          sides=sides)  # fmt: skip
        out["profile"] = info
        return out

    def t_sweep(self, part: str, mode: str, path: dict, section: dict) -> dict:
        wire, warnings = build_path(path)
        start = np.array(tuple(wire.position_at(0)))
        tangent = np.array(tuple(wire.tangent_at(0)))
        if set(section) == {"circle"}:
            c = section["circle"]
            r, ri = c.get("radius"), c.get("inner_radius")
            if not isinstance(r, int | float) or r <= 0:
                raise CadError("section.circle.radius must be a number > 0.")
            extra = sorted(set(c) - {"radius", "inner_radius"})
            if extra:
                raise CadError(f"Unknown keys in section.circle: {extra}.",
                               "Valid: radius, inner_radius.")  # fmt: skip
            pl = Plane(origin=tuple(start), z_dir=tuple(tangent))
            outer = Wire([Edge.make_circle(r, pl)])
            inner = []
            if ri is not None:
                if not isinstance(ri, int | float) or not 0 < ri < r:
                    raise CadError(f"inner_radius must be > 0 and < radius ({r}), got {ri!r}.")
                inner = [Wire([Edge.make_circle(ri, pl)])]
            face = Face(outer, inner)
            tight = [round(e.radius, 4) for e in wire.edges()
                     if e.geom_type.name == "CIRCLE" and e.radius <= r + TOL]  # fmt: skip
            if tight:
                raise CadError(
                    f"Path bend radius {min(tight)} mm is not larger than the section radius"
                    f" {r} mm: the swept solid would self-intersect.",
                    f"Use a bend radius > {r} mm (typically >= 1.5 x the outer radius), or a"
                    " smaller section.",
                )
        elif set(section) == {"profile"}:
            face, info = build_profile(section["profile"])
            k = PLANES[info["plane"]][2]
            if abs(start[k] - info["offset"]) > 1e-6:
                raise CadError(
                    f"The path starts at {list(start)}, not on the profile plane"
                    f" ({info['plane']} at {'XYZ'[k]}={info['offset']}).",
                    "Start the path on the profile plane, ideally inside the profile.",
                )
            if abs(tangent[k]) < 1e-3:
                raise CadError(
                    "The path starts parallel to the profile plane: the sweep would be flat.",
                    "Start the path perpendicular to the profile plane.",
                )
        else:
            raise CadError(
                f"section must have exactly one key, 'circle' or 'profile'; got {sorted(section)}."
            )
        try:
            body = Solid.sweep(face, wire, transition=Transition.ROUND)
        except Exception as e:
            raise CadError(
                f"Sweep failed in the kernel ({type(e).__name__}).",
                "A section larger than the bend radius makes the sweep self-intersect: use a"
                " bend radius > section radius, or a smaller section.",
            ) from None
        if not body.is_valid or body.volume <= TOL:
            raise CadError(
                "The sweep produced an invalid or empty solid.",
                "Use a bend radius larger than the section radius, and a tangent path.",
            )
        sides = []
        if "circle" in section:
            for i, e in enumerate(wire.edges(), 1):
                t = np.array(tuple(e.tangent_at(0.5)))
                out_dir = np.cross(t, (1, 0, 0) if abs(t[0]) < 0.9 else (0, 1, 0))
                out_dir /= np.linalg.norm(out_dir)
                mid = np.array(tuple(e.position_at(0.5)))
                sides.append((f"side_{i}", mid + r * out_dir))
                if ri is not None:
                    sides.append((f"inner_{i}", mid + ri * out_dir))
            for role, at in (("start", 0), ("end", 1)):
                t = np.array(tuple(wire.tangent_at(at)))
                across = np.cross(t, (1, 0, 0) if abs(t[0]) < 0.9 else (0, 1, 0))
                across *= (r + (ri or 0)) / 2 / np.linalg.norm(across)
                sides.append((role, np.array(tuple(wire.position_at(at))) + across))
        out = self._apply(part, body, mode, "sweep", {"path": path, "section": section},
                          sides=sides)  # fmt: skip
        out["warnings"] = warnings + out.get("warnings", [])
        out["path_length"] = round(wire.length, 4)
        return out

    def t_shell(self, part: str, thickness: float, faces: list[str] | None = None,
                face_filter: dict | None = None, direction: str = "inward",
                ids_step: int | None = None) -> dict:  # fmt: skip
        shape = self.session.get(part)
        idx = self._faces_from(part, faces, face_filter, ids_step, "to open")
        all_faces = shape.faces()
        size = min(tuple(shape.bounding_box().size))
        if direction == "inward" and thickness >= size / 2:
            raise CadError(
                f"Wall thickness {thickness} mm is too large for {part!r} (smallest bbox side"
                f" {size:.3g} mm).",
                f"Use a thickness < {size / 2:.3g} mm.",
            )
        if len(shape.solids()) > 1:
            raise CadError(f"{part!r} has several solids: shell works on one solid.")
        amount = -thickness if direction == "inward" else thickness
        try:
            result = shape.solids()[0].offset_3d([all_faces[i] for i in idx], amount)
        except Exception as e:
            raise CadError(
                f"Shell failed in the kernel ({type(e).__name__}).",
                "Try a thinner wall, open other faces, or shell before adding small fillets/holes.",
            ) from None
        if self.named:
            track_shell(result, shape, -amount, self._feature)
        out = self._commit(part, result, "shell",
                           {"thickness": thickness, "faces": [f"F{i}" for i in idx],
                            "direction": direction}, new=False)  # fmt: skip
        return out

    def _faces_from(self, part: str, faces: list[str] | None, face_filter: dict | None,
                    ids_step: int | None, purpose: str) -> list[int]:  # fmt: skip
        """Indices of the faces chosen by name, id or filter."""
        if (faces is None) == (face_filter is None):
            raise CadError(
                "Give exactly one of 'faces' (e.g. "
                + ("['base.top']" if self.named else "['F5']")
                + ") or 'face_filter' to choose the"
                f" faces {purpose}.",
                "For the top face of a box: face_filter={'normal': '+Z', 'extreme': 'max_z'}.",
            )
        if ids_step is not None and faces is not None and ids_step != self._part_step(part):
            raise CadError("Face ids are stale: the part changed since list_entities.",
                           "Call list_entities again.")  # fmt: skip
        if face_filter is not None:
            return [e["index"] for e in self._select(part, "face", face_filter)]
        if self.named:
            return sorted({i for ref in faces for i in self._names(part).find_faces(ref)})
        idx = []
        for ref in faces:
            if not (ref[:1] == "F" and ref[1:].isdigit()):
                raise CadError(f"Bad face id {ref!r}.", "Face ids look like 'F3'.")
            idx.append(self._check_index(part, "face", int(ref[1:])))
        return idx
