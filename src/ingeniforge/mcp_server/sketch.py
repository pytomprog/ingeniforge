"""Sketches: several closed contours drawn in the plane of a face or on a free plane.

Common to B3 and B4. A sketch is a history step of its own, so that `edit_step` can change it
and every feature made from it follows. It is drawn in local coordinates (u, v), the only
local frame of the toolbox; `create_sketch` returns the frame.

The region is built in 3D: one prism per contour, united or subtracted in the order given.
The names of the faces (<feature>.<contour>.<role>) then follow from the usual tracking.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from build123d import Edge, Face, Plane, Shape, Solid, Wire

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import rnd, vec
from ingeniforge.mcp_server.advanced import P3, SEGMENT_DOC, _edges, _point
from ingeniforge.mcp_server.constraints import solve
from ingeniforge.naming.topo import GLOBAL_ROLES, name_body, track

NAME = re.compile(r"^[a-z][a-z0-9_]{0,29}$")
SHAPES = {
    "rectangle": ({"size"}, {"center", "angle"}),
    "circle": ({"radius"}, {"center"}),
    "polygon": ({"sides"}, {"center", "radius", "across_flats", "angle"}),
    "path": ({"start", "segments"}, set()),
}  # shape -> (required keys, optional keys)
RESERVED = {*GLOBAL_ROLES.values(), "start", "end"}  # roles of the two end faces
NORMALS = {"XY": (0, 0, 1), "XZ": (0, 1, 0), "YZ": (1, 0, 0)}
CONTOUR_DOC = (
    "A contour has exactly one shape: {'rectangle': {'center': [u, v], 'size': [du, dv],"
    " 'angle': deg}}, {'circle': {'center': [u, v], 'radius': r}}, {'polygon': {'center':"
    " [u, v], 'sides': n, 'radius': r (to a corner) or 'across_flats': d, 'angle': deg}} or"
    " {'path': {'start': [u, v], 'segments': [...]}} (closed automatically); plus optional"
    " 'name' and 'hollow': true to remove it from the contours before it. center defaults to"
    " [0, 0], angle to 0 (from u toward v)."
)


def plane_axes(normal: np.ndarray, u_dir: np.ndarray | None = None) -> tuple:
    """In-plane axes (u, v). u is horizontal, v points up the slope; on a horizontal plane
    u = +X and v = +Y. On global planes they are the axes of the profiles (XY, XZ, YZ),
    whichever side the normal points to."""
    if u_dir is not None:
        u = u_dir - (u_dir @ normal) * normal
        if np.linalg.norm(u) < 1e-6:
            raise CadError("u_dir is perpendicular to the sketch plane.",
                           "Give a direction lying in the plane.")  # fmt: skip
        u /= np.linalg.norm(u)
        return u, np.cross(normal, u)
    if abs(normal[2]) > 1 - 1e-9:
        return np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    u = np.array([-normal[1], normal[0], 0.0])
    u /= np.linalg.norm(u)
    main = 0 if abs(u[0]) > abs(u[1]) - 1e-6 else 1  # no jump when both are equal
    if u[main] < 0:
        u = -u
    v = np.cross(normal, u)
    return u + 0.0, (v if v[2] > 0 else -v) + 0.0


def contour_names(contours: list[Any]) -> list[str]:
    """Given names, else rectangle_1, circle_1, circle_2..."""
    out: list[str] = []
    used = {c["name"] for c in contours if isinstance(c, dict) and isinstance(c.get("name"), str)}
    for c in contours:
        name = c.get("name") if isinstance(c, dict) else None
        if not isinstance(name, str):
            kind = next((k for k in SHAPES if isinstance(c, dict) and k in c), "contour")
            k = 1
            while f"{kind}_{k}" in used:
                k += 1
            name = f"{kind}_{k}"
            used.add(name)
        out.append(name)
    return out


def merge_contours(contours: list[dict], changes: dict[str, Any]) -> list[dict]:
    """edit_step form {'bore': {'circle': {'radius': 6}}}: change some values of some contours
    (null removes the contour)."""
    names = contour_names(contours)
    unknown = sorted(set(changes) - set(names))
    if unknown:
        raise CadError(f"No contour named {unknown} in this sketch.", f"Its contours: {names}.")
    out = []
    for name, old in zip(names, contours, strict=True):
        new = {**old, "name": name}
        if name in changes:
            if changes[name] is None:
                continue
            if not isinstance(changes[name], dict):
                raise CadError(f"The change of contour {name!r} must be an object.", CONTOUR_DOC)
            if any(k in SHAPES for k in changes[name]):  # another shape replaces the old one
                new = {k: v for k, v in new.items() if k not in SHAPES or k in changes[name]}
            for k, v in changes[name].items():
                same = isinstance(v, dict) and isinstance(new.get(k), dict)
                new[k] = {**new[k], **v} if same else v
                if k == "polygon" and same:  # two ways to give the size: the new one wins
                    for a, b in (("radius", "across_flats"), ("across_flats", "radius")):
                        if a in v and b not in v:
                            new[k].pop(b, None)
        out.append(new)
    return out


def _number(body: dict, key: str, where: str, positive: bool = False, default=None) -> float:
    v = body.get(key, default)
    ok = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    if not ok or (positive and v <= 0):
        raise CadError(f"{where}.{key} must be a number{' > 0' if positive else ''}, got {v!r}.")
    return float(v)


@dataclass
class Contour:
    name: str
    face: Face
    hollow: bool
    sides: list[tuple[str, np.ndarray]]  # (role, a point on that side)


@dataclass
class Sketch:
    name: str
    origin: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    contours: list[Contour]
    on_face: str | None  # the part whose face it lies on

    def at(self, uv) -> np.ndarray:
        return self.origin + uv[0] * self.u + uv[1] * self.v

    def body(self, start: float, length: float, feature: str | None = None) -> Shape:
        """The region extruded along the normal, from `start` to `start + length`."""
        n, out = self.normal, None
        lift = tuple(n * start)
        for c in self.contours:
            prism = Solid.extrude(c.face.translate(lift), tuple(n * length))
            if feature is not None:
                mid = n * (start + length / 2)
                name_body(prism, feature, n, [(f"{c.name}.{r}", p + mid) for r, p in c.sides])
            if out is None:
                out = prism
                continue
            inputs = [out, prism]
            out = out - prism if c.hollow else out + prism
            if isinstance(out, list):
                from build123d import Compound

                out = Compound(list(out))
            if feature is not None and out.faces():
                track(out, inputs)
        return out


def build_contour(spec: Any, name: str, i: int, sk: Sketch) -> Contour:
    where = f"contours[{i}]"
    if not isinstance(spec, dict):
        raise CadError(f"{where} must be an object.", CONTOUR_DOC)
    kinds = [k for k in SHAPES if k in spec]
    extra = sorted(set(spec) - set(SHAPES) - {"name", "hollow"})
    if len(kinds) != 1 or extra:
        raise CadError(f"{where} has keys {sorted(spec)}.", CONTOUR_DOC)
    if not NAME.match(name) or name in RESERVED:
        raise CadError(
            f"Invalid contour name {name!r}.",
            f"Use lowercase letters, digits and '_'; not {sorted(RESERVED)}.",
        )
    if not isinstance(spec.get("hollow", False), bool):
        raise CadError(f"{where}.hollow must be true or false.")
    kind, body = kinds[0], spec[kinds[0]]
    where = f"{where}.{kind}"
    needed, optional = SHAPES[kind]
    if not isinstance(body, dict) or not needed <= set(body) <= needed | optional:
        raise CadError(
            f"{where} needs the keys {sorted(needed)}"
            + (f" and accepts {sorted(optional)}." if optional else "."),
            CONTOUR_DOC,
        )
    sides: list[tuple[str, np.ndarray]]
    if kind == "path":
        start = _point(body["start"], 2, f"{where}.start")
        if not isinstance(body["segments"], list) or not body["segments"]:
            raise CadError(f"{where}.segments must be a non-empty list.", SEGMENT_DOC)
        edges = _edges(start, body["segments"], sk.at, 2, where)
        end = np.array(tuple(edges[-1].position_at(1)))
        if np.linalg.norm(end - sk.at(start)) > 1e-6:
            edges.append(Edge.make_line(tuple(end), tuple(sk.at(start))))
        roles = [f"seg_{k}" for k in range(1, len(edges) + 1)]
    else:
        c = _point(body.get("center", [0, 0]), 2, f"{where}.center")
        if kind == "circle":
            r = _number(body, "radius", where, positive=True)
            pl = Plane(origin=tuple(sk.at(c)), z_dir=tuple(sk.normal), x_dir=tuple(sk.u))
            edges, roles = [Edge.make_circle(r, pl)], ["side"]
        else:
            turn = math.radians(_number(body, "angle", where, default=0.0))
            if kind == "rectangle":
                du, dv = _point(body["size"], 2, f"{where}.size") / 2
                if min(du, dv) <= 0:
                    raise CadError(f"{where}.size must be two numbers > 0, got {body['size']}.")
                local = [(-du, -dv), (du, -dv), (du, dv), (-du, dv)]
                roles = ["v_min", "u_max", "v_max", "u_min"]
            else:
                n = body["sides"]
                if not isinstance(n, int) or isinstance(n, bool) or not 3 <= n <= 100:
                    raise CadError(f"{where}.sides must be an integer from 3 to 100, got {n!r}.")
                if ("radius" in body) == ("across_flats" in body):
                    raise CadError(f"{where} needs exactly one of 'radius' or 'across_flats'.")
                if "radius" in body:
                    r = _number(body, "radius", where, positive=True)
                elif n % 2:
                    raise CadError(
                        f"across_flats has no meaning with {n} sides (odd).",
                        "Use 'radius', the distance from the center to a corner.",
                    )
                else:
                    flats = _number(body, "across_flats", where, positive=True)
                    r = flats / 2 / math.cos(math.pi / n)
                ang = 2 * np.pi * np.arange(n) / n
                local = [(r * math.cos(t), r * math.sin(t)) for t in ang]
                roles = [f"side_{k}" for k in range(1, n + 1)]
            cos, sin = math.cos(turn), math.sin(turn)
            pts = [tuple(sk.at((c[0] + x * cos - y * sin, c[1] + x * sin + y * cos)))
                   for x, y in local]  # fmt: skip
            edges = [Edge.make_line(p, pts[(k + 1) % len(pts)]) for k, p in enumerate(pts)]
    try:
        face = Face(Wire(edges))
        ok = face.is_valid and face.area > 1e-6
    except Exception:
        ok = False
    if not ok:
        raise CadError(
            f"{where} is not a valid closed contour (it crosses itself, or has no area).",
            "Check the point order: the outline must not cross itself.",
        )
    if np.array(tuple(face.normal_at(face.center()))) @ sk.normal < 0:
        face = -face
    sides = [(r, np.array(tuple(e.position_at(0.5)))) for r, e in zip(roles, edges, strict=True)]
    return Contour(name, face, spec.get("hollow", False), sides)


class SketchOps:
    """Mixin for CadToolbox (uses self._add, self._apply, self._sketches, self.session)."""

    def _register_sketches(self) -> None:
        from ingeniforge.mcp_server.tools import DIRECTION, MODE, PART, POS

        a = self._add
        face = "name ('base.top') or id" if self.named else "id ('F3')"
        a("create_sketch",
          "Draw a reusable sketch of one or more closed contours on a planar face, inclined or"
          " not (`part` + `on_face`), on a global plane (`plane` + `offset`) or on any plane"
          " (`origin` + `normal`). Points are [u, v] in the sketch's own frame. u and v are X"
          " and Y on a horizontal plane, X and Z on XZ, Y and Z on YZ; on an inclined plane u"
          " is horizontal and v goes up the slope. [0, 0] is the center of the face, or the"
          " global origin projected on a global plane; `origin` moves it. The result gives the"
          " frame. Makes no material: use extrude_sketch. Changed by edit_step, whose `contours`"
          " may then be {'<contour name>': {'circle': {'radius': 6}}} to change only that.",
          {"name": {"type": "string", "description": "Name of the sketch."},
           "contours": {"type": "array", "items": {"type": "object"}, "minItems": 1,
                        "description": CONTOUR_DOC + " Path s" + SEGMENT_DOC[1:]},
           "part": {**PART, "description": "With on_face: the part that has this face."},
           "on_face": {"type": "string", "description": f"Planar face: {face}."},
           "plane": {"type": "string", "enum": list(NORMALS)},
           "offset": {"type": "number", "description": "With plane: position along its normal"
                      " (Z for XY, Y for XZ, X for YZ)."},
           "origin": {**P3, "description": "Global point [x, y, z] of [0, 0], projected on the"
                      " plane."},
           "normal": DIRECTION, "u_dir": DIRECTION},
          ["name", "contours"], self.t_create_sketch, True)  # fmt: skip
        a("extrude_sketch",
          "Extrude a sketch perpendicular to its plane. Can be called several times with the"
          " same sketch. side: 'positive' (along the sketch normal, which points out of the"
          " material on a face), 'negative', or 'symmetric' (distance/2 each way). Default:"
          " 'positive', but 'negative' (into the material) to cut from a sketch on a face.",
          {"part": PART, "mode": MODE, "sketch": {"type": "string"}, "distance": POS,
           "side": {"type": "string", "enum": ["positive", "negative", "symmetric"]}},
          ["part", "mode", "sketch", "distance"], self.t_extrude_sketch, True)  # fmt: skip

    def _live_sketches(self) -> dict[str, Sketch]:
        """Sketches of the current history (not of steps undone since)."""
        return {
            held[1].name: held[1] for r in self.session.history
            if (held := self._sketches.get(r.step)) is not None and held[0] is r
        }  # fmt: skip

    def _flat_face(self, part: str, ref: str) -> tuple[list[Face], np.ndarray, np.ndarray]:
        """Faces designated by `ref`, on one plane: (faces, outward normal, a point)."""
        if self.named and ":" in ref:  # a face of another part
            part, _, ref = ref.partition(":")
            if part not in self.session.names:
                raise CadError(f"on_face: there is no part {part!r} at this step.",
                               f"Write '<part>:<face>'. Parts: {self.session.names}.")  # fmt: skip
        faces = self.session.get(part).faces()
        if self.named:
            hit = [faces[i] for i in self._names(part).find_faces(ref)]
        elif re.fullmatch(r"F\d+", ref):
            hit = [faces[self._check_index(part, "face", int(ref[1:]))]]
        else:
            raise CadError(f"Bad face id {ref!r}.", "Face ids look like 'F3' (list_entities).")
        if any(f.geom_type.name != "PLANE" for f in hit):
            example = "'base.top'" if self.named else "from list_entities with type 'plane'"
            raise CadError(f"{ref!r} is not a planar face.", f"Pick a flat face, e.g. {example}.")
        n = np.array(tuple(hit[0].normal_at(hit[0].center())))
        o = np.array(tuple(hit[0].center()))
        for f in hit[1:]:
            off = abs((np.array(tuple(f.center())) - o) @ n)
            if abs(np.array(tuple(f.normal_at(f.center()))) @ n - 1) > 1e-6 or off > 1e-6:
                raise CadError(f"{ref!r} covers faces on different planes.", "Name one face.")
        return hit, n, o

    def _sketch_frame(self, part, on_face, plane, offset, origin, normal, u_dir) -> tuple:
        """(origin, normal, u, v, extent of the face in u, v or None)."""
        from ingeniforge.mcp_server.tools import unit

        ways = [on_face is not None, plane is not None, normal is not None]
        alone = self.named and ways[0] and ":" in on_face  # 'part:face'
        if (
            sum(ways) != 1
            or (part is not None and not ways[0])
            or (part is None and ways[0] and not alone)
            or (offset is not None and not ways[1])
        ):
            raise CadError(
                "Say where the sketch lies, in exactly one way: 'part' + 'on_face', 'plane'"
                " (+ 'offset'), or 'origin' + 'normal'.",
                "Example: {'plane': 'XY', 'offset': 10}.",
            )
        extent = None
        if ways[0]:
            hit, n, o = self._flat_face(part, on_face)
        elif ways[1]:
            n = np.array(NORMALS[plane], float)
            o = n * (offset or 0.0)
        else:
            if origin is None:
                raise CadError("A sketch given by 'normal' needs an 'origin' [x, y, z].")
            n, o = unit(normal, "normal"), np.array(origin, float)
        n = np.where(np.abs(n) < 1e-12, 0.0, n)
        u, v = plane_axes(n, None if u_dir is None else unit(u_dir, "u_dir"))
        if ways[0]:
            # Center of the outline: unlike the centroid, it ignores the holes drilled since.
            local = Plane(origin=tuple(o), x_dir=tuple(u), z_dir=tuple(np.cross(u, v)))
            boxes = [local.to_local_coords(f).bounding_box() for f in hit]
            lo = np.min([tuple(b.min)[:2] for b in boxes], axis=0)
            hi = np.max([tuple(b.max)[:2] for b in boxes], axis=0)
            mid = o + (lo + hi)[0] / 2 * u + (lo + hi)[1] / 2 * v
            at = mid if origin is None else np.array(origin, float)
            at = at + ((o - at) @ n) * n
            shift = np.array([(at - o) @ u, (at - o) @ v])
            extent = [[rnd(c, 4) for c in lo - shift], [rnd(c, 4) for c in hi - shift]]
            o = at
        elif ways[1] and origin is not None:
            p = np.array(origin, float)
            o = p + ((o - p) @ n) * n
        return np.round(o, 9) + 0.0, n, u, v, extent

    def t_create_sketch(self, name: str, contours: list[dict], part: str | None = None,
                        on_face: str | None = None, plane: str | None = None,
                        offset: float | None = None, origin: list[float] | None = None,
                        normal: Any = None, u_dir: Any = None,
                        constraints: list[dict] | None = None) -> dict:  # fmt: skip
        if not NAME.match(name):
            raise CadError(f"Invalid sketch name {name!r}.",
                           "Use lowercase letters, digits and '_', e.g. 'outline'.")  # fmt: skip
        if name in (live := self._live_sketches()):
            raise CadError(f"Sketch {name!r} already exists.",
                           f"Change it with edit_step, or use another name. Sketches:"
                           f" {sorted(live)}.")  # fmt: skip
        o, n, u, v, extent = self._sketch_frame(part, on_face, plane, offset, origin, normal, u_dir)
        names = contour_names(contours)
        twice = sorted({x for x in names if names.count(x) > 1})
        if twice:
            raise CadError(f"Contour name(s) used twice: {twice}.", "Give each its own name.")
        host = on_face.rpartition(":")[0] or part if on_face else None
        sk = Sketch(name, o, n, u, v, [], host)
        sk.contours = [
            build_contour(c, x, i, sk) for i, (c, x) in enumerate(zip(contours, names, strict=True))
        ]
        report = {}
        if constraints is not None:  # B5; the contours above were the first approximation
            solved, report = solve(contours, names, constraints,
                                   lambda ref: self._projected(ref, part, sk))  # fmt: skip
            sk.contours = [build_contour(c, c["name"], i, sk) for i, c in enumerate(solved)]
        if sk.contours[0].hollow:
            raise CadError("The first contour cannot be hollow: there is nothing to remove yet.",
                           "Start with the outline, then the hollow contours.")  # fmt: skip
        warnings, area = [], 0.0
        for k, c in enumerate(sk.contours, 1):
            part_of = Sketch(name, o, n, u, v, sk.contours[:k], sk.on_face)
            slab = part_of.body(0.0, 1.0)  # 1 mm thick: its volume is the area
            new = sum(s.volume for s in slab.solids())
            if new < 1e-6:
                raise CadError(f"Contour {c.name!r} removes the whole sketch.",
                               "A hollow contour must leave material around it.")  # fmt: skip
            if abs(new - area) < 1e-6:
                does = "removes nothing: it lies outside" if c.hollow else "adds nothing: it is in"
                warnings.append(f"contour {c.name!r} {does} the contours before it.")
            area = new
        rec = self.session.note("create_sketch", sketch=name)
        self._sketches[rec.step] = (rec, sk)
        local = Plane(origin=tuple(o), x_dir=tuple(u), z_dir=tuple(np.cross(u, v)))
        boxes = [local.to_local_coords(c.face).bounding_box() for c in sk.contours if not c.hollow]
        low = np.min([tuple(b.min)[:2] for b in boxes], axis=0)
        high = np.max([tuple(b.max)[:2] for b in boxes], axis=0)
        out = {
            "step": rec.step,
            "sketch": name,
            "frame": {"origin": vec(o), "u": vec(u), "v": vec(v), "normal": vec(n)},
            "contours": names,
            "area": rnd(area, 3),
            "regions": len(slab.solids()),
            "extent_uv": [[rnd(c, 3) for c in low], [rnd(c, 3) for c in high]],
        }
        if extent is not None:
            out["face_extent_uv"] = extent
        return {**out, **report, "warnings": warnings}

    def t_extrude_sketch(self, part: str, mode: str, sketch: str, distance: float,
                         side: str | None = None) -> dict:  # fmt: skip
        live = self._live_sketches()
        if sketch not in live:
            raise CadError(
                f"No sketch named {sketch!r}.",
                f"Sketches: {sorted(live)}." if live else "Use create_sketch first.",
            )
        sk = live[sketch]
        if side is None:
            side = "negative" if sk.on_face == part and mode in ("cut", "intersect") else "positive"
        start = {"positive": 0.0, "negative": -distance, "symmetric": -distance / 2}[side]
        body = sk.body(start, distance, self._feature if self.named else None)
        out = self._apply(part, body, mode, "extrude_sketch",
                          {"sketch": sketch, "distance": distance, "side": side})  # fmt: skip
        out["side"] = side
        out["direction"] = vec(-sk.normal if side == "negative" else sk.normal)
        return out
