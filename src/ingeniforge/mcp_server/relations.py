"""Baseline B5: the tools of B4, plus positions given by relations instead of coordinates.

`at` is an optional argument of the tools that start on a face. It is solved when the step is
run, against the model as it is at that step: only the new feature moves. It is stored with the
step, so every replay (edit_step, insertion point, load...) places the feature again.

Every relation is a linear equation on the position p of the feature in its start plane
(n . p = c), so there is nothing to iterate on. The constraints inside a sketch are another
matter: see constraints.py.

Mixed into CadToolbox (see tools.py); active with `relations=True`.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
from build123d import Axis, Vector

from ingeniforge.kernel.cached import edges_of, faces_of
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import vec
from ingeniforge.mcp_server.constraints import CONSTRAINT_DOC
from ingeniforge.mcp_server.named import ON_FACE
from ingeniforge.mcp_server.sketch import NORMALS, plane_axes

SAME = 1e-6  # mm: two relations that agree
AT_TOOLS = ("extrude_rectangle", "extrude_circle", "extrude_polygon", "hole", "hole_circle",
            "create_sketch")  # fmt: skip
EXTENT = {"extrude_rectangle": "distance", "extrude_circle": "distance",
          "extrude_polygon": "distance", "hole": "depth"}  # fmt: skip
RELATIONS = {
    "centered_on": "['base.left', 'base.right'] (midway) or 'base.top' (center of what is left of"
    " that face: a wall standing on it shifts the center) or, to reach a hole from its side,"
    " 'bore.side'",
    "distance_from": "{'base.left': 10, 'base.front': 8}: from each face or straight edge to the"
    " CENTER of the feature, on the side where the start face is",
    "flush_with": "'base.left' or {'base.left': 2}: the nearest side of the feature lies in that"
    " face (or 2 mm before it); with a face facing the extrusion, the extrusion stops there"
    " (then omit distance/depth)",
    "coaxial_with": "'bore.side' or a circular edge: on its axis",
    "symmetric_to": "{'feature': 'hole_1', 'about': ['base.left', 'base.right'] or 'XZ'}: mirror"
    " position of another feature",
    "opens_into": "'bore.side' (cuts only): the cut is prolonged into that hole, to its axis (omit"
    " distance/depth if it goes across the axis). Keyway along the axis: {'face': 'bore.side',"
    " 'direction': '+Y', 'depth': 2.8}, 2.8 mm beyond the wall, centered on the hole (leave"
    " that side out of `size`)",
    "offset": "[dx, dy, dz]: shift added to the position the others give (from a face of another"
    " part, it may leave that face: a gap)",
}
AT_DOC = (
    "Position by relations, instead of computing coordinates. They are kept: the feature is"
    " placed again when an earlier step changes. Combine 1 or 2: "
    + "; ".join(f"{k}: {v}" for k, v in RELATIONS.items())
    + ". What they leave free keeps the point given, else the center of the start face."
    " Reference on another part: 'other:base.top'."
)
INSTEAD = {"concentric": "coaxial_with", "concentric_with": "coaxial_with",
           "coaxial": "coaxial_with", "centered": "centered_on", "center": "centered_on",
           "distance": "distance_from", "flush": "flush_with", "symmetric": "symmetric_to",
           "symmetric_about": "symmetric_to", "on_face": "the on_face argument"}  # fmt: skip


@dataclass
class _Row:
    """One equation n . p = c on the position, with the relation it comes from."""

    n: np.ndarray
    c: float
    said: str


@dataclass
class _Start:
    """Start plane of the feature."""

    tool: str
    part: str | None
    d: np.ndarray  # direction the feature goes
    p: np.ndarray  # starting position
    faces: list[Any]  # faces it starts on (empty without on_face)
    args: dict[str, Any]
    free: list[np.ndarray] = field(default_factory=list)  # directions no relation fixes
    given: bool = False  # the agent gave the point
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))  # offset

    def flat(self, v: np.ndarray) -> np.ndarray:
        return v - (v @ self.d) * self.d


def walk_refs(value: Any, change) -> Any:
    """Copy of an `at` argument with change(reference) applied to keys and values."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [walk_refs(v, change) for v in value]
    if isinstance(value, dict):
        keep = {*RELATIONS, "face", "direction", "depth", "feature", "about"}
        return {k if k in keep else change(k): walk_refs(v, change) for k, v in value.items()}
    return value


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and np.isfinite(v)


def _parallel(a: np.ndarray, b: np.ndarray) -> bool:
    return abs(abs(a @ b) - 1) < 1e-6


class RelationOps:
    """Mixin for CadToolbox (uses self.tools, self._names, self._flat_face, self._live_calls)."""

    def _register_relations(self) -> None:
        for tool in AT_TOOLS:
            schema = self.tools[tool].schema
            schema["properties"]["at"] = {"type": "object", "description": AT_DOC}
            if tool != AT_TOOLS[0]:  # said in full once
                schema["properties"]["at"]["description"] = (
                    f"Position by relations ({', '.join(RELATIONS)}), kept when an earlier step"
                    f" changes: see `at` of {AT_TOOLS[0]}."
                    + (" Places [0, 0] of the sketch." if tool == "create_sketch" else "")
                )
            if EXTENT.get(tool) == "distance":
                schema["required"] = [r for r in schema["required"] if r != "distance"]
        self.tools["create_sketch"].schema["properties"]["constraints"] = {
            "type": "array", "items": {"type": "object"}, "minItems": 1,
            "description": CONSTRAINT_DOC,
        }  # fmt: skip

    # ---- stored form ----
    def _stable_relations(self, args: dict[str, Any]) -> dict[str, Any]:
        """Ids (F3, E5) in `at` and `constraints` replaced by names."""

        def name(ref: str) -> str:
            head, sep, ent = ref.rpartition(":")
            part = head if head not in ("", "face") else args.get("part")
            if not re.fullmatch(r"[FE]\d+", ent) or part not in self.session.names:
                return ref
            kind = "face" if ent[0] == "F" else "edge"
            return head + sep + self._names(part).stable(kind, [ent])[0]

        out = dict(args)
        for key in ("at", "constraints"):
            if key in out:
                out[key] = walk_refs(copy.deepcopy(out[key]), name)
        return out

    # ---- references ----
    def _designated(self, ref: Any, st: _Start, who: str) -> tuple[str, list[Any]]:
        """('face' | 'edge', what `ref` designates)."""
        if not isinstance(ref, str):
            raise CadError(f"{who} needs a face or edge name, got {ref!r}.",
                           f"{who}: {RELATIONS.get(who, '')}.")  # fmt: skip
        head, _, ent = ref.rpartition(":")
        part = head or st.part
        if part not in self.session.names:
            raise CadError(f"{who}: {ref!r} is not in an existing part.",
                           f"Write '<part>:<face>'. Parts: {self.session.names}.")  # fmt: skip
        idx, shape = self._names(part), self.session.get(part)
        if "/" in ent or re.fullmatch(r"E\d+", ent):
            edges = edges_of(shape)
            return "edge", [edges[i] for i in idx.find_edges(ent)]
        faces = faces_of(shape)
        return "face", [faces[i] for i in idx.find_faces(ent)]

    def _axis_of(self, ref: Any, st: _Start, who: str) -> tuple[np.ndarray, np.ndarray, Any]:
        """(a point, direction, entity) of the axis of a cylinder, a cone or a circular edge."""
        kind, hit = self._designated(ref, st, who)
        found = []
        for e in hit:
            if kind == "edge" and e.geom_type.name == "CIRCLE":
                found.append((np.array(tuple(e.arc_center)), np.array(tuple(e.normal())), e))
            elif kind == "face" and e.geom_type.name in ("CYLINDER", "CONE"):
                ax = e.axis_of_rotation
                found.append((np.array(tuple(ax.position)), np.array(tuple(ax.direction)), e))
        if not found or len(found) != len(hit):
            raise CadError(f"{who}: {ref!r} has no axis (it is not round).",
                           "Name the side of a hole or cylinder, e.g. 'bore.side'.")  # fmt: skip
        o, a, _ = found[0]
        for q, b, _ in found[1:]:
            if not _parallel(a, b) or np.linalg.norm(np.cross(q - o, a)) > 1e-4:
                raise CadError(f"{who}: {ref!r} covers round faces with different axes.",
                               "Name one of them.")  # fmt: skip
        return found[0]

    def _line_of(self, ref: Any, st: _Start, who: str) -> tuple[np.ndarray, np.ndarray]:
        """Trace of a flat face or straight edge on the start plane: (outward normal in that
        plane, a point)."""
        kind, hit = self._designated(ref, st, who)
        wanted = "PLANE" if kind == "face" else "LINE"
        if any(e.geom_type.name != wanted for e in hit):
            raise CadError(f"{who}: {ref!r} is not a flat face or a straight edge.",
                           "For a hole or a cylinder use coaxial_with, with an offset if"
                           " needed.")  # fmt: skip
        lines = []
        for e in hit:
            if kind == "face":
                q = np.array(tuple(e.center()))
                n0 = np.array(tuple(e.normal_at(e.center())))
                n = st.flat(n0)
            else:
                q = np.array(tuple(e.position_at(0.5)))
                n0 = n = np.cross(np.array(tuple(e.tangent_at(0.5))), st.d)
            if np.linalg.norm(n) < 1e-6:
                raise CadError(f"{who}: {ref!r} is parallel to the start plane: it gives no"
                               " position in it.", "Name a side face.")  # fmt: skip
            # An inclined face is taken where it meets the start plane.
            q = q + n * (((st.p - q) @ st.d) * -(n0 @ st.d) / (n @ n)) if kind == "face" else q
            lines.append((n / np.linalg.norm(n), q))
        n, q = lines[0]
        if any(not _parallel(n, m) or abs((r - q) @ n) > 1e-6 for m, r in lines[1:]):
            raise CadError(f"{who}: {ref!r} covers several planes or lines.", "Name one.")
        return n, q

    @staticmethod
    def _side(n: np.ndarray, q: np.ndarray, st: _Start) -> float:
        """On which side of the line (q, n) the start face is: -1 inside, +1 outside."""
        q = q + ((st.p - q) @ st.d) * st.d
        if not st.faces:
            return 1.0 if (st.p - q) @ n > SAME else -1.0
        size = max(f.bounding_box().diagonal for f in st.faces)
        size += float(np.linalg.norm(q - np.array(tuple(st.faces[0].center()))))
        for t in np.geomspace(0.01, size, 80):
            for s in (-1.0, 1.0):
                at = tuple(q + s * t * n)
                if any(f.is_inside(at) for f in st.faces):
                    return s
        return 1.0 if (st.p - q) @ n > SAME else -1.0

    def _projected(self, ref: str, part: str | None, sk: Any) -> tuple:
        """A face or an edge of a part seen in a sketch: ('line', a, b) or ('circle', c, r)."""
        st = _Start("create_sketch", part, sk.normal, sk.origin, [], {})
        kind, hit = self._designated(ref, st, "face:")

        def uv(p: np.ndarray) -> np.ndarray:
            return np.array([(p - sk.origin) @ sk.u, (p - sk.origin) @ sk.v])

        if hit[0].geom_type.name in ("CYLINDER", "CIRCLE"):
            o, a, e = self._axis_of(ref, st, "face:")
            if not _parallel(a, sk.normal):
                raise CadError(f"'face:{ref}' is not a circle in this sketch: its axis is along"
                               f" {vec(a, 3)}.", "Use one square to the sketch.")  # fmt: skip
            return "circle", uv(o), float(e.radius)
        n, q = self._line_of(ref, st, "face:")
        along = np.cross(sk.normal, n)
        return "line", uv(q), uv(q + along)

    # ---- each relation ----
    def _rel_centered_on(self, v: Any, st: _Start) -> list[_Row]:
        if isinstance(v, list) and len(v) == 2:
            (n, a), (m, b) = (self._line_of(x, st, "centered_on") for x in v)
            if not _parallel(n, m):
                raise CadError(f"centered_on: {v[0]!r} and {v[1]!r} are not parallel.",
                               "Give two opposite faces.")  # fmt: skip
            return [_Row(n, float(n @ (a + b) / 2), f"centered_on {v}")]
        kind, hit = self._designated(v, st, "centered_on")
        flat = kind == "face" and all(
            f.geom_type.name == "PLANE"
            and _parallel(np.array(tuple(f.normal_at(f.center()))), st.d) for f in hit
        )  # fmt: skip
        if kind == "face" and hit[0].geom_type.name == "CYLINDER":
            o, a, _ = self._axis_of(v, st, "centered_on")
            if abs(a @ st.d) < 1e-6:  # seen from its side: in front of its axis, at mid-length
                across = np.cross(a, st.d)
                lo, hi, c, axes = self._face_box(hit, st.d)
                mid = c + sum((lo[k] + hi[k]) / 2 * u for k, u in enumerate(axes))
                return [_Row(across, float(across @ o), f"centered_on {v!r}"),
                        _Row(a, float(a @ mid), f"centered_on {v!r}")]  # fmt: skip
        if not flat:
            raise CadError(f"centered_on: {v!r} is not a flat face parallel to the start plane.",
                           "Give such a face, or two opposite side faces ['base.left',"
                           " 'base.right']; for a hole, coaxial_with.")  # fmt: skip
        lo, hi, o, axes = self._face_box(hit, st.d)
        mid = o + sum((lo[k] + hi[k]) / 2 * a for k, a in enumerate(axes))
        return [_Row(a, float(a @ mid), f"centered_on {v!r}") for a in axes]

    @staticmethod
    def _face_box(faces: list[Any], d: np.ndarray) -> tuple:
        from build123d import Plane

        u, v = plane_axes(d)
        o = np.array(tuple(faces[0].center()))
        local = Plane(origin=tuple(o), x_dir=tuple(u), z_dir=tuple(np.cross(u, v)))
        boxes = [local.to_local_coords(f).bounding_box() for f in faces]
        lo = np.min([tuple(b.min)[:2] for b in boxes], axis=0)
        return lo, np.max([tuple(b.max)[:2] for b in boxes], axis=0), o, (u, v)

    def _rel_distance_from(self, v: Any, st: _Start) -> list[_Row]:
        if not isinstance(v, dict) or not v or not all(map(_is_number, v.values())):
            raise CadError("distance_from needs {'<face>': distance, ...}.",
                           "Example: {'base.left': 10, 'base.front': 8}.")  # fmt: skip
        out = []
        for ref, d in v.items():
            n, q = self._line_of(ref, st, "distance_from")
            s = self._side(n, q, st)
            out.append(_Row(n, float(n @ q + s * d), f"distance_from {ref!r} = {d:g}"))
        return out

    def _half_size(self, st: _Start, n: np.ndarray) -> float:
        """Half width of the feature along n."""
        a = st.args
        if st.tool == "extrude_circle":
            return a["radius"]
        if st.tool == "hole":
            return a["diameter"] / 2
        if st.tool != "extrude_rectangle":
            raise CadError(f"flush_with does not apply to the sides of {st.tool}.",
                           "Use distance_from, measured to its center.")  # fmt: skip
        half = 0.0
        for axis, key in self._size_axes(st.d):
            along = abs(axis @ n)
            if along > 1e-9:
                size = {k.lower(): x for k, x in a["size"].items()}.get(key)
                if not _is_number(size):
                    raise CadError(f"flush_with needs `size.{key}`.")
                half += along * size / 2
        return half

    @staticmethod
    def _size_axes(d: np.ndarray) -> list[tuple[np.ndarray, str]]:
        if max(abs(d)) > 1 - 1e-9:
            return [(np.eye(3)[k], "xyz"[k]) for k in range(3) if abs(d[k]) < 0.5]
        return list(zip(plane_axes(d), "uv", strict=True))

    def _set_extent(self, st: _Start, value: float, who: str) -> None:
        """The relation gives the length of the extrusion or the depth of the hole."""
        key = EXTENT.get(st.tool)
        if key is None:
            raise CadError(f"{who} cannot give the depth of {st.tool}.")
        if value <= SAME:
            raise CadError(f"{who}: that face is not ahead of the start, along the direction of the"
                           f" feature. This relation says where the feature ends ({key}), not where"
                           " it starts.",
                           "Check `direction`. To start on a face, of this part or of"
                           " another: on_face='<part>:<face>'.")  # fmt: skip
        if key in st.args or st.args.get("through") or st.args.get("symmetric"):
            given = [k for k in (key, "through", "symmetric") if st.args.get(k)]
            raise CadError(f"{who} gives where this feature ends, and so does {given}.",
                           f"Keep one of them. {who} alone gives {key} = {value:.6g}.")  # fmt: skip
        st.args[key] = round(float(value), 9)

    def _rel_flush_with(self, v: Any, st: _Start) -> list[_Row]:
        pairs = v if isinstance(v, dict) else dict.fromkeys(v if isinstance(v, list) else [v], 0)
        out = []
        for ref, gap in pairs.items():
            if not _is_number(gap):
                raise CadError(f"flush_with: the gap to {ref!r} must be a number, got {gap!r}.")
            kind, hit = self._designated(ref, st, "flush_with")
            if kind == "face" and hit[0].geom_type.name == "PLANE":
                n = np.array(tuple(hit[0].normal_at(hit[0].center())))
                if _parallel(n, st.d):
                    end = (np.array(tuple(hit[0].center())) - st.p) @ st.d - gap
                    self._set_extent(st, end, f"flush_with {ref!r}")
                    continue
            n, q = self._line_of(ref, st, "flush_with")
            away = gap + self._half_size(st, n)
            out.append(_Row(n, float(n @ q + self._side(n, q, st) * away),
                            f"flush_with {ref!r}"))  # fmt: skip
        return out

    def _rel_coaxial_with(self, v: Any, st: _Start) -> list[_Row]:
        o, a, _ = self._axis_of(v, st, "coaxial_with")
        if not _parallel(a, st.d):
            raise CadError(f"coaxial_with: the axis of {v!r} is along {vec(a, 3)}, the feature goes"
                           f" along {vec(st.d, 3)}.",
                           "Start on a face perpendicular to that axis. To reach a hole from its"
                           " side, use opens_into.")  # fmt: skip
        return [_Row(u, float(u @ o), f"coaxial_with {v!r}") for u in plane_axes(st.d)]

    def _rel_symmetric_to(self, v: Any, st: _Start) -> list[_Row]:
        if not isinstance(v, dict) or set(v) != {"feature", "about"}:
            raise CadError("symmetric_to needs 'feature' and 'about'.", RELATIONS["symmetric_to"])
        placed = {c.feature: c.point for c in self._live_calls().values() if c.point is not None}
        if v["feature"] not in placed:
            raise CadError(f"symmetric_to: no placed feature named {v['feature']!r}.",
                           f"Features: {sorted(k for k in placed if k)}.")  # fmt: skip
        about = v["about"]
        if isinstance(about, str) and about in NORMALS:
            n, q = np.array(NORMALS[about], float), np.zeros(3)
        elif isinstance(about, list) and len(about) == 2:
            (row,) = self._rel_centered_on(about, st)
            n, q = row.n, row.n * row.c
        else:
            n, q = self._line_of(about, st, "symmetric_to")
        p = np.array(placed[v["feature"]], float)
        p = p - 2 * ((p - q) @ n) * n
        return [_Row(u, float(u @ p), f"symmetric_to {v['feature']!r}")
                for u in plane_axes(st.d)]  # fmt: skip

    def _open_into(self, v: Any, st: _Start) -> None:
        """Prolong a cut to the axis of a hole. Runs last: the position is known."""
        who = "opens_into"
        key = isinstance(v, dict)
        if key and set(v) != {"face", "direction", "depth"}:
            raise CadError("opens_into needs a face name, or 'face', 'direction' and 'depth'.",
                           RELATIONS[who])  # fmt: skip
        ref = v["face"] if key else v
        o, a, face = self._axis_of(ref, st, who)
        at = face.position_at(0.5, 0.5) if face.geom_type.name == "CYLINDER" else None
        if (
            at is None
            or np.array(tuple(face.normal_at(at)))
            @ (np.array(tuple(at)) - o - ((np.array(tuple(at)) - o) @ a) * a)
            > 0
        ):
            raise CadError(f"opens_into: {ref!r} is not the wall of a cylindrical hole.",
                           "Name the side of a hole, e.g. 'bore.side'.")  # fmt: skip
        r = face.radius
        if _parallel(a, st.d):
            if st.tool != "extrude_rectangle":
                raise CadError(f"opens_into: {st.tool} runs along the axis of {ref!r}; only a"
                               " rectangle can be prolonged sideways.",
                               "Use extrude_rectangle, or start on a face that looks at the"
                               " hole.")  # fmt: skip
            self._keyway(v if key else None, st, o, r, ref)
            return
        if key:
            raise CadError(f"opens_into: 'direction' and 'depth' are for a cut along {ref!r}.",
                           "Here the cut goes across it: give the face name alone.")  # fmt: skip
        if abs(a @ st.d) > 1e-6:
            raise CadError(f"opens_into: the cut is neither along nor across {ref!r}.",
                           "Give the depth yourself.")  # fmt: skip
        miss = abs((st.p - o) @ np.cross(a, st.d))
        if miss >= r:
            raise CadError(f"opens_into: the cut passes {miss:.4g} mm from the axis of {ref!r},"
                           f" whose radius is {r:.4g}: they do not meet.",
                           f"centered_on {ref!r} keeps the cut in front of that hole.")  # fmt: skip
        self._set_extent(st, (o - st.p) @ st.d, f"opens_into {ref!r}")

    def _keyway(self, v: dict | None, st: _Start, o: np.ndarray, r: float, ref: str) -> None:
        from ingeniforge.mcp_server.tools import unit

        size = {k.lower(): x for k, x in st.args["size"].items()}
        axes = self._size_axes(st.d)
        to = st.flat(o - st.p)  # from the cut to the axis
        if v is not None:
            if not _is_number(v["depth"]) or v["depth"] <= 0:
                raise CadError(f"opens_into.depth must be a number > 0, got {v['depth']!r}.")
            w = unit(v["direction"], "opens_into.direction")
            hit = [(x, k) for x, k in axes if _parallel(x, w)]
            if not hit:
                raise CadError(f"opens_into.direction {v['direction']!r} is not a side of the"
                               " rectangle.", f"Sides: {[k for _, k in axes]}.")  # fmt: skip
            x, k = hit[0]
            if k in size:
                raise CadError(f"opens_into gives the length along {k}, and so does `size.{k}`.",
                               f"Leave {k} out of `size`.")  # fmt: skip
            y = next(a for a, j in axes if j != k)
            if not st.given and any(_parallel(f, y) for f in st.free):
                # Nothing places it across: a keyway is centered on its bore, and stays so.
                st.p = st.p + (y @ (to + st.shift)) * y
                st.free = [f for f in st.free if not _parallel(f, y)]
            st.free = [f for f in st.free if not _parallel(f, x)]
            length = r + v["depth"]
            st.p = st.p + (x @ (to + w * length / 2)) * x
            size[k] = round(length, 9)
        else:
            x, k = max(axes, key=lambda s: abs(s[0] @ to))
            half = size.get(k)
            if not _is_number(half):
                raise CadError(f"`size.{k}` is missing.")
            reach, s = abs(x @ to), float(np.sign(x @ to))
            if reach > half / 2:  # else the cut already reaches the axis
                size[k] = round(half / 2 + reach, 9)
                st.p = st.p + s * x * (reach - half / 2) / 2
        y, j = next(s for s in axes if s[1] != k)
        across = size.get(j)
        if _is_number(across) and abs(y @ st.flat(o - st.p)) >= r + across / 2:
            raise CadError(f"opens_into: prolonged along {k}, the cut passes beside {ref!r}.",
                           f"Align it with the hole along {j}, e.g. coaxial_with.")  # fmt: skip
        st.args["size"] = size

    # ---- resolution ----
    def _place(self, tool: str, args: dict[str, Any], at: dict[str, Any]) -> tuple[dict, dict]:
        """Arguments with the position, and the depth if a relation gives it, computed from
        `at`; and what was decided."""
        from ingeniforge.mcp_server.tools import unit

        unknown = sorted(set(at) - set(RELATIONS))
        if unknown or not at:
            better = [f"{k} -> {INSTEAD[k]}" for k in unknown if k in INSTEAD]
            raise CadError(f"Unknown relation(s) {unknown} in `at`." if unknown else "Empty `at`.",
                           (f"Use {', '.join(better)}. " if better else "")
                           + f"Valid relations: {list(RELATIONS)}.")  # fmt: skip
        before = {k: args.get(k) for k in (EXTENT.get(tool), "size") if k}
        args, part, ref = dict(args), args.get("part"), args.get("on_face")
        faces: list[Any] = []
        if ref is not None:
            faces = self._flat_face(part, ref)[0]
        if tool == "create_sketch":
            if "normal" in args and "origin" not in args:
                raise CadError("A sketch given by 'normal' needs an 'origin' [x, y, z].")
            keys = ("part", "on_face", "plane", "offset", "origin", "normal", "u_dir")
            o, n, *_ = self._sketch_frame(*(args.get(k) for k in keys))
            point, d = "origin", n
        else:
            point, direction = ON_FACE[tool]
            given = args.get(point) is not None
            placed = {}
            if ref is not None:
                args, placed = self._place_on_face(tool, args)
            for key in (point, direction):
                if key not in args:
                    raise CadError(f"Missing argument '{key}' for '{tool}()'.",
                                   "With `at`, start on a face with 'on_face'; or give the point"
                                   " and the direction.")  # fmt: skip
            d, o = unit(args[direction], direction), np.array(args[point], float)
            if faces and not given:
                lo, hi, c, axes = self._face_box(faces, d)
                o = c + sum((lo[k] + hi[k]) / 2 * a for k, a in enumerate(axes))
        st = _Start(tool, part, d, o, faces, args, given=tool != "create_sketch" and given)
        shift = at.get("offset", [0, 0, 0])
        if not (isinstance(shift, list) and len(shift) == 3 and all(map(_is_number, shift))):
            raise CadError(f"offset must be [dx, dy, dz], got {shift!r}.")
        shift = np.array(shift, float)
        if ref is not None and ":" in ref and not ref.startswith(f"{part}:"):
            st.p = st.p + (shift @ d) * d  # the gap between two parts
            shift = shift - (shift @ d) * d
        rows = [r for k, v in at.items() if k not in ("offset", "opens_into")
                for r in getattr(self, f"_rel_{k}")(v, st)]  # fmt: skip
        st.p, st.free = self._solve(rows, st)
        if "offset" in at:
            if abs(shift @ d) > SAME:
                raise CadError("offset leaves the start plane.",
                               f"Its component along {vec(d, 3)} must be 0, unless the start is"
                               " a face of another part (a gap between them).")  # fmt: skip
            st.shift = shift
            st.p = st.p + st.shift
        if tool == "hole" and ref is None and np.linalg.norm(st.p - np.array(args[point])) > SAME:
            st.p = self._on_wall(st)
        if "opens_into" in at:
            if tool != "hole" and args.get("mode") != "cut":
                raise CadError("opens_into only applies to a cut.", "Use mode 'cut' or hole.")
            self._open_into(at["opens_into"], st)
        st.args[point] = [round(float(c), 9) + 0.0 for c in st.p]
        out = {**({} if tool == "create_sketch" else placed), point: vec(st.p)}
        out |= {k: st.args[k] for k, v in before.items() if st.args.get(k) != v}
        if st.free:
            out["not_fixed_by_relations"] = [self._free_text(w, st.p) for w in st.free]
        return st.args, out

    def _on_wall(self, st: _Start) -> np.ndarray:
        """A hole moved by its relations along a wall that is not flat starts on it again."""
        from ingeniforge.mcp_server.tools import _is_opening

        if st.part not in self.session.names:
            return st.p
        shape = self.session.get(st.part)
        if _is_opening(shape, st.p, st.d):
            return st.p
        reach = shape.bounding_box().diagonal + float(
            np.linalg.norm(st.p - np.array(tuple(shape.center())))
        )
        line = Axis(Vector(*(st.p - reach * st.d)), Vector(*st.d))
        hits = [q for f in shape.faces() for q, _ in f.find_intersection_points(line)]
        along = sorted((np.array(tuple(q)) - st.p) @ st.d for q in hits)
        middles = [(a, st.p + (a + b) / 2 * st.d) for a, b in pairwise(along) if b - a > 1e-6]
        starts = [a for a, m in middles if any(s.is_inside(tuple(m)) for s in shape.solids())]
        return st.p + min(starts, key=abs) * st.d if starts else st.p

    @staticmethod
    def _free_text(w: np.ndarray, p: np.ndarray) -> str:
        k = int(np.argmax(np.abs(w)))
        w = w * np.sign(w[k])
        name = "XYZ"[k] if abs(w[k]) > 1 - 1e-6 else str(vec(w, 3))
        return f"position along {name}: kept at {float(w @ p):.6g}"

    @staticmethod
    def _solve(rows: list[_Row], st: _Start) -> tuple[np.ndarray, list[np.ndarray]]:
        u, v = plane_axes(st.d)
        a = np.array([[r.n @ u, r.n @ v] for r in rows]).reshape(-1, 2)
        b = np.array([r.c - r.n @ st.p for r in rows])
        move = np.linalg.pinv(a, rcond=1e-6) @ b if rows else np.zeros(2)
        off = a @ move - b if rows else np.zeros(0)
        if len(off) and np.abs(off).max() > SAME:
            # Say which ones disagree: the first that does not fit with those before it.
            for k in range(1, len(rows) + 1):
                m = np.linalg.pinv(a[:k], rcond=1e-6) @ b[:k]
                gap = np.abs(a[:k] @ m - b[:k]).max()
                if gap > SAME:
                    break
            before = np.linalg.pinv(a[: k - 1], rcond=1e-6) @ b[: k - 1]
            miss = abs(a[k - 1] @ before - b[k - 1])
            fixed = list(dict.fromkeys(r.said for r in rows[: k - 1]))
            raise CadError(
                f"These relations contradict each other: {rows[k - 1].said!s} is off by"
                f" {miss:.4g} mm once {' and '.join(fixed)} is respected.",
                "Remove or change one of them; `offset` shifts the result.",
            )
        free = []
        if np.linalg.matrix_rank(a, tol=1e-6) < 2 if rows else True:
            null = np.linalg.svd(a)[2][np.linalg.matrix_rank(a, tol=1e-6) :] if rows else np.eye(2)
            free = [c[0] * u + c[1] * v for c in null]
        return st.p + move[0] * u + move[1] * v, free
