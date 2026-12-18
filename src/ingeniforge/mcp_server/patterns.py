"""Loft, regular polygon, repetition (mirror, linear, circular), booleans and transforms.

What is repeated, the same for `mirror`, `linear_pattern` and `circular_pattern`:
- `feature_step`: the feature made at that history step (a hole, a boss, a pocket...). It is
  repeated on its own part with the mode it was made with;
- `source`: another part, applied to `part` with `mode`;
- neither: the whole part, united with its copies.
Each call is one undoable step. Source and tool parts are never deleted implicitly.

Mixed into CadToolbox (see tools.py), like AdvancedOps.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from build123d import Axis, Edge, Plane, Shape, Solid, Wire

from ingeniforge.kernel.cached import carry, kept
from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.advanced import PLANES, build_profile, to3d
from ingeniforge.naming.topo import copy_names

NUM = {"type": "number"}
POS = {"type": "number", "exclusiveMinimum": 0}
P3 = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}
COUNT = {"type": "integer", "minimum": 2, "maximum": 200}
SECTION_KEYS = ("circle", "rectangle", "profile")
MIRROR = {"XY": (0, 0, 1), "XZ": (0, 1, 0), "YZ": (1, 0, 0)}


def _numbers(raw: Any, n: int, where: str, positive: bool = False) -> list[float]:
    ok = isinstance(raw, list) and len(raw) == n and all(
        isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c)
        and (c > 0 or not positive) for c in raw
    )  # fmt: skip
    if not ok:
        kind = "numbers > 0" if positive else "numbers"
        raise CadError(f"{where} must be a list of {n} {kind}, got {raw!r}.")
    return [float(c) for c in raw]


def loft_wire(plane: str, sec: Any, n: int) -> Wire:
    """Closed wire of one loft section at its `offset` along the plane normal."""
    where = f"sections[{n}]"
    doc = (
        "A section is {'offset': d, 'circle': {'center': [u, v], 'radius': r}}, or"
        " 'rectangle': {'center': [u, v], 'size': [du, dv]}, or 'profile': {'start': [u, v],"
        " 'segments': [...]}; u, v are the two global coordinates of the plane."
    )
    if not isinstance(sec, dict) or "offset" not in sec:
        raise CadError(f"{where} needs an 'offset'.", doc)
    kinds = [k for k in SECTION_KEYS if k in sec]
    extra = sorted(set(sec) - {"offset", *SECTION_KEYS})
    if len(kinds) != 1 or extra:
        raise CadError(f"{where} must have 'offset' and one shape; got {sorted(sec)}.", doc)
    (off,) = _numbers([sec["offset"]], 1, f"{where}.offset")
    kind, body = kinds[0], sec[kinds[0]]
    allowed = {"circle": {"center", "radius"}, "rectangle": {"center", "size"},
               "profile": {"start", "segments"}}[kind]  # fmt: skip
    if not isinstance(body, dict) or set(body) - allowed or not allowed - {"center"} <= set(body):
        raise CadError(f"{where}.{kind} needs the keys {sorted(allowed)}.", doc)
    if kind == "profile":
        face, _ = build_profile({"plane": plane, "offset": off, **body})
        return face.outer_wire()
    u, v = _numbers(body.get("center", [0, 0]), 2, f"{where}.{kind}.center")
    if kind == "circle":
        (r,) = _numbers([body["radius"]], 1, f"{where}.circle.radius", positive=True)
        z = [0.0, 0.0, 0.0]
        z[PLANES[plane][2]] = 1.0
        at = Plane(origin=tuple(to3d(plane, off, [u, v])), z_dir=tuple(z))
        return Wire([Edge.make_circle(r, at)])
    du, dv = (s / 2 for s in _numbers(body["size"], 2, f"{where}.rectangle.size", positive=True))
    corners = [(u - du, v - dv), (u + du, v - dv), (u + du, v + dv), (u - du, v + dv)]
    pts = [tuple(to3d(plane, off, list(c))) for c in corners]
    return Wire([Edge.make_line(pts[i], pts[(i + 1) % 4]) for i in range(4)])


REPEATS = ("mirror", "linear_pattern", "circular_pattern")


class PatternOps:
    """Mixin for CadToolbox (uses self._add, self._apply, self._features, self.session)."""

    def _register_patterns(self) -> None:
        from ingeniforge.mcp_server.tools import DIRECTION, MODE, PART

        a = self._add
        what = {
            "part": {**PART, "description": "Part to modify."},
            "feature_step": {
                "type": "integer", "minimum": 1,
                "description": "Repeat the feature made at this step (the `step` returned when"
                " it was made): extrusion, hole, revolve, sweep, loft... not fillets/chamfers.",
            },
            **({"feature": {"type": "string", "description": "Or the name of that feature: surer"
                            " than a step number when several calls are sent together."}}
               if self.named else {}),
            "source": {**PART, "description": "Or repeat this other part, with `mode`."},
            "mode": {**MODE, "description": "Only with `source`: how copies are applied to"
                     " `part` (default add; 'new' creates `part`)."},
        }  # fmt: skip
        tail = (
            " Repeats a feature (`feature_step`), another part (`source`), or, with neither,"
            " the whole part united with its copies."
        )
        a("extrude_polygon",
          "Regular polygon prism (hexagon, triangle...), perpendicular to an axis. Give"
          " `radius` (center to corner) or `across_flats` (even number of sides). First corner"
          " at start_angle; angle 0 is +X for a Z axis, +Y for X, +Z for Y, the horizontal for an"
          " inclined direction.",
          {"part": PART, "mode": MODE, "direction": DIRECTION,
           "base_center": {**P3, "description": "Center of the START face, where the"
                           " extrusion begins (not the middle of the body)."},
           "sides": {"type": "integer", "minimum": 3, "maximum": 100}, "radius": POS,
           "across_flats": POS, "distance": POS, "start_angle": NUM},
          ["part", "mode", "base_center", "direction", "sides", "distance"],
          self.t_extrude_polygon, True)  # fmt: skip
        a("loft",
          "Solid blending two or more closed sections on parallel planes, e.g. a rectangle to"
          " a circle (duct transition). `plane` (XY, XZ, YZ) is common to all sections; each"
          " section has its `offset` along the plane normal (in increasing order) and one"
          " shape: {'offset': 0, 'rectangle': {'center': [0, 0], 'size': [60, 40]}},"
          " {'offset': 50, 'circle': {'center': [0, 0], 'radius': 15}}, or 'profile':"
          " {'start', 'segments'}. ruled: straight sides between 3+ sections instead of a"
          " smooth surface.",
          {"part": PART, "mode": MODE, "plane": {"type": "string", "enum": list(PLANES)},
           "sections": {"type": "array", "items": {"type": "object"}, "minItems": 2},
           "ruled": {"type": "boolean"}},
          ["part", "mode", "plane", "sections"], self.t_loft, True)  # fmt: skip
        a("mirror",
          "Mirror across the global plane XY, XZ or YZ moved by `offset` along its normal"
          " (Z, Y, X)." + tail,
          {**what, "plane": {"type": "string", "enum": list(MIRROR)}, "offset": NUM},
          ["part", "plane"], self.t_mirror, True)  # fmt: skip
        a("linear_pattern",
          "Repeat along a direction: `count` instances in total (original included), `spacing`"
          " mm apart. Add direction2/count2/spacing2 for a grid, or for pairs along"
          " the same line." + tail,
          {**what, "direction": DIRECTION, "count": COUNT, "spacing": POS,
           "direction2": DIRECTION, "count2": COUNT, "spacing2": POS},
          ["part", "direction", "count", "spacing"], self.t_linear_pattern, True)  # fmt: skip
        a("circular_pattern",
          "Repeat around an axis: `count` instances in total (original included). angle 360"
          " (default): evenly spaced on the full turn; smaller: the last instance is at"
          " `angle` degrees. Positive = counter-clockwise seen from the tip of the axis."
          + tail,
          {**what, "axis_point": P3, "axis_direction": DIRECTION, "count": COUNT,
           "angle": {"type": "number", "exclusiveMinimum": 0, "maximum": 360}},
          ["part", "axis_point", "axis_direction", "count"],
          self.t_circular_pattern, True)  # fmt: skip
        a("combine",
          "Boolean between two existing parts: add (union), cut (part minus tool_part) or"
          " intersect. The result replaces `part`; tool_part is kept.",
          {"part": PART, "tool_part": PART,
           "mode": {"type": "string", "enum": ["add", "cut", "intersect"]}},
          ["part", "tool_part", "mode"], self.t_combine, True)  # fmt: skip
        a("move_part",
          "Translate a part by `vector` [dx, dy, dz]. With `copy_as`, the part stays in place"
          " and the moved copy becomes a new part.",
          {"part": PART, "vector": P3, "copy_as": PART}, ["part", "vector"],
          self.t_move_part, True)  # fmt: skip
        a("rotate_part",
          "Rotate a part by `angle` degrees around an axis (right-hand rule). With `copy_as`,"
          " the part stays in place and the rotated copy becomes a new part.",
          {"part": PART, "axis_point": P3, "axis_direction": DIRECTION, "angle": NUM,
           "copy_as": PART},
          ["part", "axis_point", "axis_direction", "angle"], self.t_rotate_part, True)  # fmt: skip

    # ---- construction ------------------------------------------------------------------
    def t_extrude_polygon(self, part: str, mode: str, base_center: list[float], direction: Any,
                          sides: int, distance: float, radius: float | None = None,
                          across_flats: float | None = None,
                          start_angle: float = 0.0) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import circle_axes, unit

        if (radius is None) == (across_flats is None):
            raise CadError("Give exactly one of 'radius' (to a corner) or 'across_flats'.")
        if across_flats is not None:
            if sides % 2:
                raise CadError(
                    f"across_flats has no meaning with {sides} sides (odd).",
                    "Use 'radius', the distance from the center to a corner.",
                )
            radius = across_flats / 2 / math.cos(math.pi / sides)
        d = unit(direction)
        c, (u, v) = np.array(base_center, float), circle_axes(d)
        ang = np.radians(start_angle) + 2 * np.pi * np.arange(sides) / sides
        pts = [tuple(c + radius * (math.cos(t) * u + math.sin(t) * v)) for t in ang]
        wire = Wire([Edge.make_line(pts[i], pts[(i + 1) % sides]) for i in range(sides)])
        from build123d import Face

        body = Solid.extrude(Face(wire), tuple(d * distance))
        mids = [(np.array(pts[i]) + np.array(pts[(i + 1) % sides])) / 2 for i in range(sides)]
        faces = [(f"side_{i}", p + d * distance / 2) for i, p in enumerate(mids, 1)]
        return self._apply(part, body, mode, "extrude_polygon",
                           {"base_center": base_center, "direction": direction, "sides": sides,
                            "radius": round(radius, 6), "distance": distance,
                            "start_angle": start_angle},
                           axis=d, sides=faces)  # fmt: skip

    def t_loft(self, part: str, mode: str, plane: str, sections: list[dict],
               ruled: bool = False) -> dict:  # fmt: skip
        wires = [loft_wire(plane, s, n) for n, s in enumerate(sections)]
        offsets = [float(s["offset"]) for s in sections]
        if any(b - a < 1e-6 for a, b in zip(offsets, offsets[1:], strict=False)):
            raise CadError(
                f"Section offsets must be strictly increasing, got {offsets}.",
                f"Order the sections along +{'XYZ'[PLANES[plane][2]]}; two sections cannot be at"
                " the same offset.",
            )
        advice = (
            "Keep the sections roughly aligned and similar in size from one to the next, or"
            " set ruled=true, or split the shape into several lofts."
        )
        try:
            body = Solid.loft(wires, ruled)
        except Exception as e:
            raise CadError(f"Loft failed in the kernel ({type(e).__name__}).", advice) from None
        if not body.is_valid or abs(body.volume) <= 1e-6:
            raise CadError("The loft produced an invalid or empty solid.", advice)
        return self._apply(part, body, mode, "loft",
                           {"plane": plane, "sections": sections, "ruled": ruled},
                           axis=np.eye(3)[PLANES[plane][2]])  # fmt: skip

    # ---- repetition --------------------------------------------------------------------
    def _live_features(self) -> dict[int, tuple[str, Shape, str, str]]:
        """Features of the current history: {step: (part, tool body, op, mode)}."""
        out: dict[int, tuple[str, Shape, str, str]] = {}
        for rec in self.session.history:
            stored = self._features.get(rec.step)
            if rec.op in ("move_part", "rotate_part", "remove"):  # older bodies are misplaced
                out = {s: f for s, f in out.items() if f[0] != rec.part}
            if stored is not None and stored[0] is rec:  # not a step undone since
                out[rec.step] = (rec.part, *stored[1:])
        return out

    def _feature_by_name(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """The same call with the step of the feature: steps are kept up to date everywhere."""
        name, part = args["feature"], args.get("part")
        usable = {c.feature: s for s, c in self._live_calls().items()
                  if c.feature and c.rec.part == part and s in self._live_features()}  # fmt: skip
        if name not in usable:
            raise CadError(f"{tool}: no feature {name!r} to repeat in {part!r}.",
                           f"Features: {list(usable)}. Fillets, chamfers and shells cannot be"
                           " repeated.")  # fmt: skip
        rest = {k: v for k, v in args.items() if k != "feature"}
        return {**rest, "feature_step": usable[name]}

    def _repeated(self, part: str, feature_step: int | None, source: str | None,
                  mode: str | None) -> tuple[Shape, str, bool]:  # fmt: skip
        """(body to repeat, mode, whether the original is already in the part)."""
        if feature_step is not None and source is not None:
            raise CadError("Give 'feature_step' or 'source', not both.")
        if source is not None:
            if source == part:
                raise CadError(
                    "'source' and 'part' are the same part.",
                    "Leave 'source' out to repeat the whole part.",
                )
            return self.session.get(source), mode or "add", False
        if mode not in (None, "add"):
            raise CadError(
                f"mode {mode!r} only applies with 'source'.",
                "A feature is repeated with the mode it was made with; a whole part is united"
                " with its copies.",
            )
        if feature_step is None:
            return self.session.get(part), "add", True
        usable = {s: f"{f[2]} on {f[0]!r}" for s, f in self._live_features().items()}
        if feature_step not in usable:
            calls = self._live_calls() if self.named else {}
            mine = {s: calls[s].feature if s in calls else w for s, w in usable.items()
                    if self._live_features()[s][0] == part}  # fmt: skip
            raise CadError(
                f"Step {feature_step} is not a feature that can be repeated.",
                f"Repeatable steps of {part!r}: {mine or 'none'}. Fillets, chamfers and"
                " shells cannot be repeated (apply them after the pattern), nor features made"
                " before their part was moved or rotated.",
            )
        owner, body, op, made_with = self._live_features()[feature_step]
        if owner != part:
            raise CadError(
                f"The feature of step {feature_step} belongs to part {owner!r}, not {part!r}.",
                f"Set part to {owner!r}, or build the feature as its own part and use 'source'.",
            )
        if made_with == "intersect":
            raise CadError(
                f"Step {feature_step} ({op}) was an intersection: it cannot be repeated."
            )
        return body, "add" if made_with == "new" else made_with, True

    def _repeat(self, op: str, part: str, feature_step, source, mode, copies, params) -> dict:
        """copies(body) -> transformed copies, without the original."""
        body, mode, has_original = self._repeated(part, feature_step, source, mode)
        new = copies(body)
        bodies = new if has_original else [body, *new]
        missed = []
        if mode == "cut" and part in self.session.names:
            base = self.session.get(part)
            first = 2 if has_original else 1
            missed = [i + first for i, b in enumerate(bodies) if (base & b) is None
                      or _volume(base & b) <= 1e-6]  # fmt: skip
            if len(missed) == len(bodies):
                raise CadError(
                    f"No copy made by {op} cuts into {part!r}.",
                    "Check the direction, spacing or axis against the part bbox (get_state).",
                )
        if self.named:
            made = self._live_calls().get(feature_step)
            first = 2 if has_original else 1
            if not has_original:
                bodies[0] = body.translate((0, 0, 0))  # the source keeps its own names
            self._name_copies(bodies, body, first, made.feature if made else None)
        tool = self._fused(bodies)
        what = {"feature_step": feature_step, "source": source}
        out = self._apply(part, tool, mode, op,
                          {**{k: v for k, v in what.items() if v is not None},
                           **params})  # fmt: skip
        out["instances"] = len(new) + 1
        if mode == "add" and abs(out.get("delta", {}).get("volume", 1.0)) <= 1e-6:
            out["warnings"].append(
                "Nothing changed: the copies coincide with existing material. Check the plane,"
                " axis or spacing."
            )
        if missed:
            out["warnings"].append(
                f"Instances {missed} (1 = original) do not cut into {part!r}: check count and"
                " spacing."
            )
        if source is not None:
            out["note"] = f"Part {source!r} still exists: delete_part it if no longer needed."
        return out

    def t_mirror(self, part: str, plane: str, offset: float = 0.0,
                 feature_step: int | None = None, source: str | None = None,
                 mode: str | None = None) -> dict:  # fmt: skip
        n = np.array(MIRROR[plane], float)
        at = Plane(origin=tuple(n * offset), z_dir=tuple(n))
        return self._repeat("mirror", part, feature_step, source, mode,
                            lambda b: [b.mirror(at)],
                            {"plane": plane, "offset": offset})  # fmt: skip

    def t_linear_pattern(self, part: str, direction, count: int, spacing: float,
                         direction2=None, count2: int | None = None,
                         spacing2: float | None = None, feature_step: int | None = None,
                         source: str | None = None, mode: str | None = None) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import unit

        second = (direction2, count2, spacing2)
        if any(x is not None for x in second) and any(x is None for x in second):
            raise CadError("A grid needs direction2, count2 and spacing2 together.")
        d1 = unit(direction) * spacing
        steps = [i * d1 for i in range(count)]
        if direction2 is not None:
            d2 = unit(direction2, "direction2")
            if np.linalg.norm(np.cross(unit(direction), d2)) < 1e-6:
                along = [
                    s + j * spacing2 * d2 for j in range(count2) for s in steps
                ]  # pairs in a row
                gaps = [np.linalg.norm(a - b) for i, a in enumerate(along) for b in along[:i]]
                if min(gaps, default=1.0) < 1e-6:
                    raise CadError(
                        "direction2 is parallel to direction, and some copies fall at the same"
                        " place.",
                        "Change spacing2 or use another axis.",
                    )
            steps = [s + j * spacing2 * d2 for j in range(count2) for s in steps]
        params = {"direction": direction, "count": count, "spacing": spacing}
        if direction2 is not None:
            params |= {"direction2": direction2, "count2": count2, "spacing2": spacing2}
        return self._repeat("linear_pattern", part, feature_step, source, mode,
                            lambda b: [b.translate(tuple(s)) for s in steps[1:]],
                            params)  # fmt: skip

    def t_circular_pattern(self, part: str, axis_point: list[float], axis_direction, count: int,
                           angle: float = 360.0, feature_step: int | None = None,
                           source: str | None = None, mode: str | None = None) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import unit

        axis = Axis(tuple(axis_point), tuple(unit(axis_direction)))
        step = angle / count if angle >= 360 - 1e-9 else angle / (count - 1)
        return self._repeat("circular_pattern", part, feature_step, source, mode,
                            lambda b: [b.rotate(axis, i * step) for i in range(1, count)],
                            {"axis_point": axis_point, "axis_direction": axis_direction,
                             "count": count, "angle": angle})  # fmt: skip

    # ---- booleans and transforms ---------------------------------------------------------
    def t_combine(self, part: str, tool_part: str, mode: str) -> dict:
        if part == tool_part:
            raise CadError("'part' and 'tool_part' are the same part.", "Name two parts.")
        out = self._apply(part, self.session.get(tool_part), mode, "combine",
                          {"tool_part": tool_part})  # fmt: skip
        out["note"] = f"Part {tool_part!r} still exists: delete_part it if no longer needed."
        return out

    def _transform(self, part: str, moved: Shape, copy_as: str | None, op: str, params) -> dict:
        if self.named:
            copy_names(self.session.get(part), moved,
                       (lambda n: f"{copy_as}.{n}") if copy_as else (lambda n: n))  # fmt: skip
        if copy_as is None:
            return self._commit(part, moved, op, params, new=False, rigid=True)
        return self._apply(copy_as, moved, "new", op, {"copy_of": part, **params})

    @staticmethod
    def _once(shape: Shape, copy_as: str | None, how: Any, move: Callable[[], Shape]) -> Shape:
        """A part moved again the same way by a replay is the same object."""
        moved = move() if copy_as else kept(shape, f"moved {how}", move)
        carry(shape, moved)  # the same body elsewhere: its volume, validity... are known
        return moved

    def t_move_part(self, part: str, vector: list[float], copy_as: str | None = None) -> dict:
        shape = self.session.get(part)
        moved = self._once(shape, copy_as, vector, lambda: shape.translate(tuple(vector)))
        return self._transform(part, moved, copy_as, "move_part", {"vector": vector})

    def t_rotate_part(self, part: str, axis_point: list[float], axis_direction, angle: float,
                      copy_as: str | None = None) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import unit

        axis = Axis(tuple(axis_point), tuple(unit(axis_direction)))
        shape = self.session.get(part)
        how = [list(axis_point), str(axis_direction), angle]
        moved = self._once(shape, copy_as, how, lambda: shape.rotate(axis, angle))
        return self._transform(part, moved, copy_as, "rotate_part",
                               {"axis_point": axis_point, "axis_direction": axis_direction,
                                "angle": angle})  # fmt: skip


def _volume(shape: Any) -> float:
    return sum(s.volume for s in shape.solids()) if shape is not None else 0.0
