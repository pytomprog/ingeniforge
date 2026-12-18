"""Upstream edits: change the arguments of an earlier call and replay the later ones.

Common to B3 and B4, so that both can edit parametrically. The only difference is what the
replayed calls refer to: in B3 an id such as 'E7' is applied as it was written, although the
numbering may have changed; in B4 ids were stored as names (see named.py).

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

from ingeniforge.kernel.cached import edges_of, faces_of
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import edge_point, near_solids, rnd
from ingeniforge.kernel.report import edge_face_map
from ingeniforge.mcp_server.formulas import as_text
from ingeniforge.mcp_server.loops import REFS
from ingeniforge.mcp_server.sketch import merge_contours
from ingeniforge.naming.refs import NameIndex

MAX_LISTED = 12
TOUCH = 1e-3  # mm


@dataclass
class Call:
    """The tool call that made one history step."""

    rec: Any
    tool: str
    args: dict[str, Any]  # as given (B4: ids replaced by names)
    feature: str | None = None
    filled: list[tuple[str, int]] = field(default_factory=list)  # cuts it was said to block
    point: list[float] | None = None  # where it was placed (B5)


# Ways of saying the same thing: giving one removes the others.
ALTERNATIVES: dict[str, tuple[tuple[str, ...], ...]] = {
    "hole": (("depth",), ("through",)),
    "hole_circle": (("depth",), ("through",)),
    "extrude_polygon": (("radius",), ("across_flats",)),
    "fillet": (("edges",), ("edge_filter",)),
    "chamfer": (("edges",), ("edge_filter",)),
    "shell": (("faces",), ("face_filter",)),
    "draft": (("faces",), ("face_filter",)),
    "mirror": (("feature_step",), ("source", "mode")),
    "linear_pattern": (("feature_step",), ("source", "mode")),
    "circular_pattern": (("feature_step",), ("source", "mode")),
    "cut_by_plane": (("plane", "offset"), ("origin", "normal")),
    "add_instance": (("joint",), ("position", "rotation")),
    "create_sketch": (("on_face", "part"), ("plane", "offset"), ("normal",)),
}
MERGED = ("profile", "path", "section")  # objects whose items may be given alone


def _merge(old: Any, new: Any, depth: int = 1) -> Any:
    """Objects merged item by item, None removing one; anything else is replaced."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return copy.deepcopy(new)
    out = {**old, **{k: _merge(old.get(k), v, depth - 1) if depth else v for k, v in new.items()}}
    return {k: v for k, v in out.items() if v is not None}


def merge_args(args: dict[str, Any], params: dict[str, Any], tool: str = "") -> dict[str, Any]:
    """New arguments: None removes one; objects may be given partially, None removing one of
    their items too."""
    out = copy.deepcopy(args)
    given = {k for k, v in params.items() if v is not None and v is not False}
    ways = ALTERNATIVES.get(tool, ())
    chosen = [w for w in ways if w[0] in given]
    if len(chosen) == 1:
        for k in {k for w in ways if w is not chosen[0] for k in w}:
            out.pop(k, None)
    if tool == "import_model" and "file" in params:
        out.pop("copy", None)  # read the file again, even under the same name
    for k, v in params.items():
        old = out.get(k)
        if v is None:
            out.pop(k, None)
        elif k == "size" and isinstance(v, dict) and isinstance(old, dict):
            whole = len([x for x in v.values() if x is not None]) > 1  # both sides
            out[k] = _merge({} if whole else old, v)
        elif k == "contours" and isinstance(v, dict):
            out[k] = merge_contours(old, v)
        elif k in ("joint", "parameters") and isinstance(v, dict) and isinstance(old, dict):
            out[k] = _merge(old, v)
        elif k in ("joints", "values") and isinstance(v, dict) and isinstance(old, dict):
            out[k] = _merge(old, v, 2)  # one part of a group
        elif k == "at" and isinstance(v, dict) and isinstance(old, dict):
            # An emptied relation is a removed one.
            out[k] = {r: x for r, x in _merge(old, v).items() if x != {}}
        elif k == "constraints" and isinstance(v, dict):
            out[k] = _merge_constraints(old or [], v)
        elif k in MERGED and isinstance(v, dict) and isinstance(old, dict):
            if k == "section" and set(v) - set(old):  # circle <-> profile
                old = {}
            out[k] = _merge(old, v)
        else:
            out[k] = v
        if k in ("at", "constraints", "parameters") and not out.get(k):
            out.pop(k, None)
    _turn_keyway(out, args, params)
    _turn_size(out, params)
    return out


def _turn_size(new: dict[str, Any], params: dict[str, Any]) -> None:
    """A rectangle extruded along another axis has no side along it."""
    toward, size = params.get("direction"), new.get("size")
    if isinstance(toward, str) and isinstance(size, dict) and len(size) > 2:
        size.pop(toward[-1:].lower(), None)


def _keyway_axis(args: dict[str, Any]) -> str | None:
    """'y' for a keyway toward +Y or -Y: the side of `size` that opens_into computes."""
    at = args.get("at")
    into = at.get("opens_into") if isinstance(at, dict) else None
    toward = into.get("direction") if isinstance(into, dict) else None
    return toward[-1:].lower() if isinstance(toward, str) else None


def _turn_keyway(new: dict[str, Any], old: dict[str, Any], params: dict[str, Any]) -> None:
    """A keyway turned from +Y to +X: its width, along X until now, goes along Y."""
    was, now = _keyway_axis(old), _keyway_axis(new)
    size, given = new.get("size"), params.get("size")
    given = given if isinstance(given, dict) else {}
    if not now or now == was or not isinstance(size, dict):
        return
    if now in size and given.get(now) is None:
        width = size.pop(now)
        if was and was not in size:
            size[was] = width


def _merge_constraints(old: list[Any], changes: dict[str, Any]) -> list[Any]:
    """{'2': {...}, '3': None}: change the second constraint, remove the third one."""
    valid = [str(k) for k in range(1, len(old) + 2)]
    if unknown := sorted(set(changes) - set(valid)):
        raise CadError(f"No constraint number {unknown}.",
                       f"This sketch has {len(old)}; {valid[-1]} adds one.")  # fmt: skip
    new = {**{str(k): c for k, c in enumerate(old, 1)}, **changes}
    return [c for k in valid if (c := new.get(k)) is not None]


def _has_ids(value: Any) -> bool:
    if isinstance(value, str):
        return bool(re.fullmatch(r"[FE]\d+", value))
    if isinstance(value, dict):
        return any(_has_ids(v) for v in value.values())
    return isinstance(value, list) and any(_has_ids(v) for v in value)


def _strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (str(k), *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


def _same_shape(a: Any, b: Any) -> bool:
    if a is b:
        return True
    p, q = a.bounding_box(), b.bounding_box()
    ends = ((p.min, q.min), (p.max, q.max))
    return abs(a.volume - b.volume) < 1e-6 and all(
        abs(x - y) < 1e-6 for m, n in ends for x, y in zip(tuple(m), tuple(n), strict=True)
    )


def _common_volume(a: Any, b: Any) -> float:
    common = a.intersect(b)
    found = common if isinstance(common, list) else [common] if common is not None else []
    return sum(s.volume for c in found for s in c.solids())


def _axis(d: tuple, signed: bool = True) -> Any:
    """'+Z', or 'parallel to Z' when the sign has no meaning; the vector if inclined."""
    for k, axis in enumerate("XYZ"):
        if abs(abs(d[k]) - 1) < 1e-6:
            return ("+" if d[k] > 0 else "-") + axis if signed else f"parallel to {axis}"
    return [rnd(c, 4) for c in d]


def _face_kind(face: Any) -> str:
    """'plane facing +Z', 'cylinder of radius 4': what the agent can check at a glance."""
    kind = face.geom_type.name.lower()
    if kind == "plane":
        return f"plane facing {_axis(tuple(face.normal_at(face.center())))}"
    return f"cylinder of radius {rnd(face.radius, 3):g}" if kind == "cylinder" else kind


class EditOps:
    """Mixin for CadToolbox (uses self._add, self._run, self._calls, self.session)."""

    def _register_editing(self) -> None:
        params = {"type": "object", "description": "Arguments to change, e.g. {'distance': 25}."
                  " The others keep their value; null removes an optional one. Objects (size, at,"
                  " profile...) may be given partially, e.g. {'at': {'distance_from':"
                  " {'base.left': 12}}}, null removing an item."}  # fmt: skip
        self._add("edit_step",
          "Change arguments of an earlier modelling step, then replay the following steps on the"
          " new geometry: the way to modify a dimension without rebuilding. Steps and their"
          " arguments: see `history`. One step: `step` + `params`. Several at once (a"
          " thickness and the holes drilled from its top, say): `edits`, a list of {'step',"
          " 'params'}. Later steps keep their own coordinates: include those that must move."
          " Nothing changes if a step cannot be replayed."
          + (" An instance can become one of another part, with the faces of that part in its"
             " joint: {'part': 'horn_b', 'joint': {'against': ['disc_b.bottom', 'arm_1:arm.top'],"
             " 'axis': [...]}}; angle, limits and what it carries stay."
             if self.assembly else ""),
          {"step": {"type": "integer", "minimum": 1}, "params": params,
           "edits": {"type": "array", "minItems": 1, "items": {
               "type": "object", "properties": {"step": {"type": "integer", "minimum": 1},
                                                "params": params},
               "required": ["step", "params"], "additionalProperties": False}}},
          [], self.t_edit_step, True)  # fmt: skip

    def _live_calls(self) -> dict[int, Call]:
        """Calls of the current history (not of steps undone since)."""
        return {
            r.step: c for r in self.session.history
            if (c := self._calls.get(r.step)) is not None and c.rec is r
        }  # fmt: skip

    def _freeze(self) -> tuple:
        return (self.session.freeze(), dict(self._calls), dict(self._features),
                dict(self._sketches), self._waiting, self._floor, dict(self._given),
                self._params, self._pose)  # fmt: skip

    def _restore(self, state: tuple) -> None:
        self.session.restore(state[0])
        self._calls, self._features = dict(state[1]), dict(state[2])
        self._sketches = dict(state[3])
        self._waiting, self._floor, self._given = state[4], state[5], dict(state[6])
        self._params, self._pose = state[7], state[8]

    def t_edit_step(self, step: int | None = None, params: dict | None = None,
                    edits: list[dict] | None = None) -> dict:  # fmt: skip
        if (edits is None) == (step is None) or (step is None) != (params is None):
            raise CadError("Give either 'step' and 'params', or 'edits'.")
        live = self._live_calls()
        new_args: dict[int, dict] = {}
        for e in edits or [{"step": step, "params": params}]:
            s, change = e["step"], e["params"]
            if s not in live or live[s].tool == "delete_part":
                steps = {k: c.tool for k, c in live.items() if c.tool != "delete_part"}
                note = " Later steps wait: set_insert_point first." if self._waiting else ""
                raise CadError(f"Step {s} cannot be edited.", f"Editable steps: {steps}.{note}")
            fixed = {"part", "name", "copy_as"} & set(change)
            if live[s].tool == "create_sketch" and "on_face" in change:
                fixed -= {"part"}  # says whose face it is
            if live[s].tool == "add_instance":
                fixed -= {"part"}  # another part at the same place
            fixed = sorted(fixed)
            if fixed:
                raise CadError(
                    f"{fixed} cannot be changed by edit_step.",
                    "Use `rename` for the name of a part"
                    + (" or of a feature." if self.named else ".")
                    + (
                        " To put features on another part: move_to_part."
                        if self.assembly
                        else " To put a feature on another part, remake it there."
                    ),
                )
            props = self.tools[live[s].tool].schema["properties"]
            unknown = sorted(set(change) - set(props))
            if unknown:
                raise CadError(
                    f"Step {s} is a {live[s].tool} call: it has no argument {unknown}.",
                    f"Its arguments: {live[s].args}.",
                )
            args = new_args.get(s, live[s].args)
            other = live[s].tool == "add_instance" and change.get("part", args["part"])
            if other and other != args["part"]:
                args = self._other_part(args, other)
            if self.parameters:
                tool = live[s].tool
                part = self._scope(tool, {**args, **change})
                change = self._with_numbers(tool, change, part, partial=True)
            change = self._edit_refs(s, args, change)
            new_args[s] = merge_args(args, change, live[s].tool)
            if "ids_step" in new_args[s] and {"edges", "faces"} & set(change):
                new_args[s].pop("ids_step")
        if all(as_text(new_args[s]) == as_text(live[s].args) for s in new_args):
            raise CadError("These edits change nothing: the steps already have these values.",
                           "Their arguments: " + "; ".join(
                               f"step {s}: {live[s].args}" for s in new_args) + ".")  # fmt: skip
        first, last = min(new_args), len(self.session.history)
        old_parts = {p: self.session.get(p) for p in self.session.names}
        known = {p: [m for m in self._near_misses(p) or [] if not m.is_defect] for p in old_parts}
        old = {p: (old_parts[p], self._near_misses(p) or []) for p in old_parts}
        state = self._freeze()
        report = []
        s = first
        self._replaying = True
        try:
            self.session.revert_to(first - 1)
            for s in range(first, last + 1):
                call = live[s]
                self._told = call.filled
                out = self._run(call.tool, new_args.get(s, call.args), call.feature)
                report.append(self._replayed(s, call, s in new_args, out))
        except Exception as e:
            self._restore(state)
            cause = e.cause if isinstance(e, CadError) else f"{type(e).__name__}: {e}"
            hint = (e.hint or "") if isinstance(e, CadError) else ""
            hint = self._made_later(s, new_args.get(s), live) or hint
            what = "with the new arguments" if s in new_args else "after the edit"
            raise CadError(
                f"Edit not applied, the model is unchanged: step {s} ({live[s].tool}) fails"
                f" {what}: {cause}",
                f"{hint} Its arguments are {live[s].args}. Edit that step in the same call, with"
                " `edits` (null removes an argument), or remove or move it first (delete_step,"
                " move_step).".strip(),
            ) from None
        finally:
            self._replaying, self._told = False, []
        self._remember("edit_step", state)
        parts = {live[k].rec.part for k in range(first, last + 1)} & set(self.session.names)
        contacts = self._contact_warnings(old_parts)
        # Defects and cavities are said again even if they were there before the edit.
        final = [
            w
            for p in sorted(parts)
            for w in self._state_warnings(p, None, known.get(p, []), old.get(p))
        ]
        lost = [f"step {k}: {x}" for k in sorted(new_args)
                for x in self._lost_formulas(live[k].args, new_args[k])]  # fmt: skip
        return {
            "edited_steps": sorted(new_args),
            **({"formulas_replaced_by_numbers": lost} if lost else {}),
            "replayed": report,
            "step": len(self.session.history),
            "parts": {p: self._compact(self.session.get(p)) for p in sorted(parts)},
            "warnings": contacts
            + final
            + [f"step {r['step']}: {w}" for r in report for w in r.pop("warnings")],
        }

    @staticmethod
    def _other_part(args: dict[str, Any], part: str) -> dict[str, Any]:
        """Arguments of an instance for another part: its faces without the name of the old one."""
        out = copy.deepcopy(args)
        for key in REFS:
            if pair := (out.get("joint") or {}).get(key):
                pair[0] = pair[0].removeprefix(f"{args['part']}:")
        return {**out, "part": part}

    @staticmethod
    def _made_later(step: int, args: dict[str, Any] | None, live: dict[int, Call]) -> str:
        """Why a reference given to a step cannot be found there: it is made after it."""
        text = " ".join(_strings({k: v for k, v in (args or {}).items() if k != "name"}))
        for s, c in live.items():
            if s <= step:
                continue
            new_part = c.rec.part if c.args.get("mode") == "new" else None
            if c.feature and re.search(rf"(^|[ :/.]){re.escape(c.feature)}[./]", text):
                what = f"{c.feature!r}"
            elif new_part and re.search(rf"(^| ){re.escape(new_part)}:", text):
                what = f"part {new_part!r}"
            else:
                continue
            return (
                f"{what} is made at step {s}, after this one: a step can only refer to"
                f" earlier ones. Move it first: move_step(step={step}, after={s})."
            )
        return ""

    # ---- contacts between parts ----
    def _contact_warnings(self, before: dict[str, Any]) -> list[str]:
        """Parts that touched before a change and no longer do, or that now overlap."""
        out = []
        now = {p: self.session.get(p) for p in self.session.names if p in before}
        moved = {p for p in now if not _same_shape(before[p], now[p])}
        for a, b in combinations(now, 2):
            if not {a, b} & moved:
                continue
            was, near = near_solids(before[a], before[b], TOUCH), near_solids(now[a], now[b], TOUCH)
            touched = was is not None and was[0].distance_to(was[1]) <= TOUCH
            touch = near is not None and near[0].distance_to(near[1]) <= TOUCH
            if touched and not touch:
                gap = now[a].distance_to(now[b])
                out.append(
                    f"CONTACT LOST: {a!r} and {b!r} touched before this change and are now"
                    f" {gap:.4g} mm apart. If they must stay in contact, place the second"
                    " by relations (on_face='<part>:<face>', `at`): it will follow."
                )
            elif touch:
                common = _common_volume(*near)
                if common > 0.01 and (was is None or _common_volume(*was) <= 0.01):
                    out.append(f"OVERLAP: {a!r} and {b!r} now share {common:.4g} mm^3 of material;"
                               " they did not before this change.")  # fmt: skip
        return out

    def _edit_refs(self, step: int, args: dict[str, Any], change: dict[str, Any]) -> dict:
        """Changes with what the agent reads now turned into what the step can use.

        Ids (F3, E5) are those of the model as it is now, not as it was at that step: B4
        stores their names. A distance from a face replaces the one from the face opposite."""
        if not self.named:
            return change
        part = args.get("part")
        if part in self.session.names:
            refs = {k: v for k, v in change.items() if v is not None}
            refs = self._stable_args({"part": part, **refs})
            refs = self._stable_relations(refs) if self.relations else refs
            change = {k: refs.get(k) if v is not None else None for k, v in change.items()}
        old, new = (
            ((a.get("at") or {}) if isinstance(a.get("at"), dict) else {}).get("distance_from")
            for a in (args, change)
        )
        if not (isinstance(old, dict) and isinstance(new, dict)):
            return change
        around = {f: self._flat_normal(step, part, f) for f in {*old, *new}}
        replaced = {
            f: None for f in set(old) - set(new) for g in set(new) - set(old)
            if new[g] is not None and around[f] is not None and around[g] is not None
            and abs(abs(around[f] @ around[g]) - 1) < 1e-6
        }  # fmt: skip
        return {**change, "at": {**change["at"], "distance_from": {**new, **replaced}}}

    def _flat_normal(self, step: int, part: str | None, ref: str) -> np.ndarray | None:
        """Direction of a flat face as it is just before a step, None if there is none."""
        head, _, name = ref.rpartition(":")
        shape = self.session.around(step)[0].get(head or part)
        if shape is None:
            return None
        try:
            faces = [faces_of(shape)[i] for i in NameIndex(shape, head or part).find_faces(name)]
        except CadError:
            return None
        if not faces or any(f.geom_type.name != "PLANE" for f in faces):
            return None
        return np.array(tuple(faces[0].normal_at(faces[0].center())))

    def _replayed(self, step: int, call: Call, edited: bool, out: dict) -> dict:
        line: dict[str, Any] = {"step": step, "tool": call.tool, "edited": edited}
        line["warnings"] = list(out.get("warnings", []))
        if call.feature:
            line["feature"] = call.feature
        if "at" in call.args or (edited and "placed" in out):
            line["placed"] = out.get("placed")
        if edited and "spans" in out:
            line["spans"] = out["spans"]
        if call.tool in ("fillet", "chamfer"):
            line["edges"] = self._selected
            if not self.named and _has_ids(call.args) and not edited:
                line["warnings"].append(
                    "its edge ids were read before this edit and may now designate other edges:"
                    " check `edges` in `replayed`."
                )
        elif not self.named and _has_ids(call.args) and not edited:
            line["warnings"].append(
                "its face ids were read before this edit and may now designate other faces."
            )
        return line

    def _note_selection(self, part: str, idx: list[int]) -> None:
        """Short description of the edges an operation was applied to."""
        shape = self.session.get(part)
        edges, faces = edges_of(shape), faces_of(shape)
        owners, _ = edge_face_map(shape)
        self._selected: Any = []
        names = self._names(part).edge_names if self.named else None
        for i in idx[:MAX_LISTED]:
            e = edges[i]
            circle = e.geom_type.name == "CIRCLE"
            at = e.arc_center if circle else edge_point(e)
            where = {"center" if circle else "middle": [rnd(c, 3) for c in tuple(at)]}
            size = {"radius": rnd(e.radius, 3)} if circle else {"length": rnd(e.length, 3)}
            if e.geom_type.name == "LINE":
                size["direction"] = _axis(tuple(e.tangent_at(0.5)), signed=False)
            who = {"name": names[i]} if names else {"id": f"E{i}"}
            between = [_face_kind(faces[int(f[1:])]) for f in owners[i]]
            self._selected.append(
                {**who, "type": e.geom_type.name.lower(), **where, **size, "between": between}
            )
        if len(idx) > MAX_LISTED:
            self._selected.append(f"... {len(idx)} edges in total")
