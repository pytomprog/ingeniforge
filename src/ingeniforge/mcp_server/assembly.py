"""Assembly: parts modelled once and placed several times.

A part is modelled in the workshop, the common space of all parts. An instance is that part
placed somewhere in the assembly. It has no shape of its own: a change of the part changes all
its instances. A joint places an instance and never changes a shape, so the assembly is worked
out after the workshop, from the parts as they are now, in the order of the steps.

A group is several parts kept as they are in the workshop, a motor and its support for example:
one name, placed like a part, as many times as needed. Some of its parts may hang on another one
by a joint, whose value is set for each instance of the group; and a group may hold groups.
What is inside an instance is written as a path: 'unit_1:arm', 'robot_1:unit:arm'.

add_instance is a step of the history that makes no material, like create_sketch: edit_step,
delete_step, undo and the saves work on it as on the others. After each change of the model the
instances are placed again, and the change is refused if one of them cannot be.

Mixed into CadToolbox (see tools.py), with `assembly=True` and stable names only.
"""

from __future__ import annotations

import copy
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
from build123d import CenterOf, Compound, Location, Shape
from OCP.gp import gp_Trsf

from ingeniforge.kernel.cached import faces_of
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import (
    bbox,
    move_boxes,
    near_solids,
    rnd,
    shared_volume,
    solid_boxes,
    vec,
)
from ingeniforge.kernel.session import NAME_RE
from ingeniforge.mcp_server.formulas import computed
from ingeniforge.mcp_server.loops import REFS, TURNS, tilt_of
from ingeniforge.mcp_server.mechanism import inverse

TOUCH = 1e-3  # mm
PARALLEL = 1e-6
JOINTS = ("fixed", "revolute", "slider", "cylindrical", "planar", "ball", "screw", "free")
UNITS = {
    "angle": "deg",
    "offset": "mm",
    "slide": "mm",
    "across": "mm",
    "turn_x": "deg",
    "turn_y": "deg",
    "turn_z": "deg",
    "x": "mm",
    "y": "mm",
    "z": "mm",
}  # values of a joint that may move
OVERLAP = 0.01  # mm^3
BY_HAND = "moves by hand"
POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
PAIR = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}


@dataclass
class Placed:
    """An instance where its joint puts it: x -> rotation @ x + shift, from the workshop."""

    name: str
    part: str  # or the group
    step: int
    rotation: np.ndarray
    shift: np.ndarray
    on: str | None = None  # the instance that carries it
    joint: str | None = None
    # What is left free: {"angle": {"value": 30, "limits": [-90, 90]}}.
    free: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Global direction of each free motion, the outermost first, and a point of the axis.
    along: dict[str, np.ndarray] = field(default_factory=dict)
    center: np.ndarray | None = None
    # What a group holds, by path from here: {"arm": ..., "drive": ..., "drive:motor": ...}.
    inside: dict[str, Placed] = field(default_factory=dict)
    pitch: float = 0.0  # screw joint: mm per degree
    cone: tuple[np.ndarray, float] | None = None  # ball joint: axis and largest tilt
    model: str = ""  # its shape: the part, or a variant of it

    def __post_init__(self) -> None:
        self.model = self.model or self.part

    def holding(self, q: Placed) -> Placed:
        """q, placed in this group, seen from where the group is."""
        r, t = self.rotation, self.shift
        return Placed(f"{self.name}:{q.name}", q.part, self.step, r @ q.rotation, r @ q.shift + t,
                      f"{self.name}:{q.on}" if q.on else self.name, q.joint, q.free,
                      {k: r @ d for k, d in q.along.items()},
                      None if q.center is None else r @ q.center + t, pitch=q.pitch, cone=q.cone,
                      model=q.model)  # fmt: skip

    def location(self) -> Location:
        t, r = gp_Trsf(), self.rotation
        t.SetValues(*(float(v) for k in range(3) for v in (*r[k], self.shift[k])))
        return Location(t)

    def matrix(self) -> list[float]:
        """4 x 4, column by column, for the 3D view."""
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.rotation, self.shift
        return [float(v) for v in m.T.ravel()]


def turn(axis: np.ndarray, degrees: float) -> np.ndarray:
    """Rotation matrix about a unit axis."""
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def bring(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation that takes direction a to direction b."""
    axis, c = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    s = np.linalg.norm(axis)
    if s < PARALLEL:
        if c > 0:
            return np.eye(3)
        # Half a turn, about Z if possible: what stood upright stays upright.
        for other in ((0, 0, 1), (1, 0, 0)):
            axis = np.array(other, float) - (np.array(other) @ a) * a
            if np.linalg.norm(axis) > 0.1:
                return turn(axis / np.linalg.norm(axis), 180)
    return turn(axis / s, np.degrees(np.arctan2(s, c)))


def _direction(name: str) -> np.ndarray:
    return np.eye(3)["XYZ".index(name[1])] * (1 if name[0] == "+" else -1)


def _on(joint: dict[str, Any]) -> str:
    """The pair of faces that says what carries the part."""
    return "center" if joint["type"] == "ball" else "against"


def free_motions(joint: dict[str, Any]) -> list[str]:
    """The values of a joint that its type lets move."""
    return {
        "fixed": [],
        "revolute": ["angle"],
        "slider": ["slide" if "direction" in joint else "offset"],
        "cylindrical": ["angle", "offset"],
        "planar": ["slide", "across", "angle"],
        "ball": ["turn_x", "turn_y", "turn_z"],
        "screw": ["angle"],
        "free": ["x", "y", "z", "turn_z", "turn_y", "turn_x"],
    }[joint["type"]]


class AssemblyOps:
    """Mixin for CadToolbox (uses self._add, self._names, self._live_calls, self.session)."""

    def _register_assembly(self) -> None:
        self._add("add_instance",
          "Place a part in the assembly. The part is modelled once, in the workshop (what all the"
          " other tools see), and may be placed as many times as needed, each time under its own"
          " name: changing the part changes all its instances. Placing never changes a part nor"
          " the workshop. Position, either `joint`: on another instance, by faces, kept when the"
          " parts change; or `position` / `rotation`: a displacement from the workshop. Without"
          " any: where the part is in the workshop (for the first instance, the one that does not"
          " move). It is a step: change it with edit_step, remove it with delete_step.",
          {"part": {"type": "string", "description": "Part to place, or group (create_group)."
                    " The faces of a group are written '<part>:<face>', and"
                    " '<instance>:<part>:<face>' once placed."},
           "name": {"type": "string", "description": "Name of the instance (default <part>_1,"
                    " <part>_2...). Not the name of a part."},
           "joint": {"type": "object", "additionalProperties": False, "properties": {
               "type": {"type": "string", "enum": list(JOINTS), "description":
                        "fixed: nothing moves. revolute: turns about `axis` (`angle`). slider:"
                        " slides along `axis` (`offset`), or along `direction` on the flat faces"
                        " (`slide`), like a drawer. cylindrical: turns and slides along `axis`"
                        " (`angle`, `offset`). planar: slides and turns on the flat faces (`slide`,"
                        " `across`, `angle`). ball: turns any way about `center` (`turn_x`,"
                        " `turn_y`, `turn_z`). screw: turns about `axis` and advances by `pitch`"
                        " (`angle`). free: anywhere, for what is around the object"
                        " (set_surroundings): moved by `x`, `y`, `z` from its place in the"
                        " workshop and turned about its middle by `turn_z`, `turn_y`, `turn_x`;"
                        " no face needed."},
               "on": {"type": "string", "description": "free only: the instance it goes with"
                      " (default: none, it stays where it is)."},
               **{k: {"type": "number", "description": f"free: displacement along {k.upper()},"
                      " mm."} for k in "xyz"},
               "against": {**PAIR, "description": "Two flat faces put in contact, facing each"
                           " other: [face of this part, '<instance>:<face>']. E.g. ['base.bottom',"
                           " 'frame_1:plate.top']. Without `axis`, center on center."},
               "axis": {**PAIR, "description": "Two round faces put on the same axis: [face of"
                        " this part, '<instance>:<face>']. E.g. ['bore.side',"
                        " 'frame_1:pin.side']."},
               "center": {**PAIR, "description": "ball only, instead of `against`: two spherical"
                          " faces with the same center, [face of this part,"
                          " '<instance>:<face>']."},
               "offset": {"type": "number", "description": "Gap between the two flat faces, mm"
                          " (default 0)."},
               "angle": {"type": "number", "description": "Turn about the normal of the contact,"
                         " degrees (default 0)."},
               "direction": {"type": "string", "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
                             "description": "slider without `axis`, planar: direction of `slide`,"
                             " as seen in the workshop on the part that carries. ball: the rod,"
                             " whose `tilt` may be limited (default +Z)."},
               "slide": {"type": "number", "description": "Distance along `direction`, mm"
                         " (default 0: centers of the faces aligned)."},
               "across": {"type": "number", "description": "planar: distance at a right angle to"
                          " `slide`, mm."},
               **{f"turn_{k}": {"type": "number", "description": f"ball, free: turn about"
                                f" {k.upper()} of the part that carries, degrees (0: as in the"
                                " workshop)."}
                  for k in "xyz"},
               "pitch": {"type": "number", "description": "screw: advance for one turn, mm."
                         " Positive for a usual right-hand thread."},
               "limits": {"type": "object", "additionalProperties": False, "description":
                          "Stops of what moves, e.g. {'angle': [-90, 90]}. For a ball joint also"
                          " {'tilt': [0, 25]}, how far `direction` may lean.",
                          "properties": {k: {
                              "type": "array", "items": {"type": "number"},
                              "minItems": 2, "maxItems": 2} for k in (*UNITS, "tilt")}}},
               "required": ["type"]},
           "values": {"type": "object", "description": "For a group with joints inside: their"
                      " values in this instance, e.g. {'arm': {'angle': 30}}; in a group of the"
                      " group: {'drive:arm': {...}}."},
           **({"parameters": {"type": "object", "additionalProperties": {"type": "number"},
                              "description": "Own values of parameters of the part, for this"
                              " instance only: {'length': 300} places the same part, longer. For a"
                              " group: {'rail.length': 300}."}} if self.parameters else {}),
           "position": {**POINT, "description": "Displacement [x, y, z] from the place of the part"
                        " in the workshop, mm."},
           "rotation": {"type": "object", "additionalProperties": False, "properties": {
               "axis": {"type": "string", "enum": ["X", "Y", "Z"]}, "angle": {"type": "number"}},
               "required": ["axis", "angle"], "description": "Turn about an axis through the"
               " workshop origin, degrees, done before the displacement."}},
          ["part"], self.t_add_instance, True)  # fmt: skip
        self._add("create_group",
          "Name several parts that go together, placed as they are in the workshop relative to each"
          " other: a motor and its support, say. Then add_instance places the group like a part, as"
          " many times as needed. Change its parts with edit_step ({'parts': [...]}). With"
          " `joints`, some of them move inside the group, each instance having its own values.",
          {"name": {"type": "string", "description": "Name of the group."},
           "parts": {"type": "array", "items": {"type": "string"}, "minItems": 2, "description":
                     "Parts, or groups made before."},
           "joints": {"type": "object", "description": "{part of the group: joint}, same fields as"
                      " `joint` of add_instance, on another part of the group: {'arm': {'type':"
                      " 'revolute', 'against': ['bar.bottom', 'base:slab.top'], 'axis':"
                      " ['bore.side', 'base:pin.side']}}. The others stay as in the workshop."},
           "links": {"type": "array", "items": {"type": "object"}, "description": "Loops and linked"
                     " motions inside the group: each item has the arguments of add_joint or of"
                     " link_motions, with parts of the group instead of instances."}},
          ["name", "parts"], self.t_create_group, True)  # fmt: skip
        self.tools["measure"].description += (
            " In the assembly: 'arm_1', 'arm_1:bar.top', 'unit_1:arm:bar.top' (distance, angle,"
            " overlap; between the axes of round faces too)."
        )
        self._add("get_assembly",
          "Report of the assembly: instances with their place, what carries them and what is left"
          " free to move, quantity of each part, and the pairs that touch or overlap. Read-only.",
          {}, [], self.t_get_assembly)  # fmt: skip
        self._add("check_motion",
          "Move an instance along its joint, with all it carries, and report where it runs into"
          " the others. The model does not change (to move it for good: edit_step on its step,"
          " {'joint': {'angle': 30}}).",
          {"instance": {"type": "string", "description": "Its name; '<instance>:<part>' for a"
                        " part that moves inside a group."},
           "motion": {"type": "string", "enum": list(UNITS), "description":
                      "Which one, if the joint leaves two free."},
           "range": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2,
                     "description": "From, to (default: the limits; a full turn for an angle"
                     " without limits)."},
           "steps": {"type": "integer", "minimum": 2, "maximum": 360, "description":
                     "Number of intervals checked (default 36)."}},
          ["instance"], self.t_check_motion)  # fmt: skip
        self._register_loops()

    # ---- tools ----
    def t_create_group(self, name: str, parts: list[str], joints: dict | None = None,
                       links: list | None = None) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import validate

        if not NAME_RE.match(name):
            raise CadError(f"Invalid group name {name!r}.",
                           "Use lowercase letters, digits and '_', e.g. 'drive_unit'.")  # fmt: skip
        kinds = {"part": self.session.names, "group": self._groups(),
                 "instance": [c.args["name"] for c in self._instance_calls()]}  # fmt: skip
        for kind, names in kinds.items():
            if name in names:
                raise CadError(f"{name!r} is already the name of {'an' if kind[0] == 'i' else 'a'}"
                               f" {kind}.", "Give the group another name.")  # fmt: skip
        if len(set(parts)) < len(parts):
            raise CadError(f"A part is there twice: {parts}.", "Place the group or the part again"
                           " with add_instance: a group holds each part once.")  # fmt: skip
        for p in parts:
            if p not in self._groups():
                self.session.get(p)
        self._check_inner_joints(name, parts, joints or {})
        for i, link in enumerate(links or []):
            tool = self.tools["add_joint" if "joint" in link else "link_motions"]
            validate(link, tool.schema, f"links[{i}]")
        self.session.note("create_group", group=name)
        return {
            "group": name,
            "parts": parts,
            **({"joints": joints} if joints else {}),
            **({"links": links} if links else {}),
            "step": len(self.session.history),
        }

    def _check_inner_joints(self, name: str, parts: list[str], joints: dict[str, Any]) -> None:
        from ingeniforge.mcp_server.tools import validate

        if unknown := sorted(set(joints) - set(parts)):
            raise CadError(f"`joints` is about {unknown}, not in the group {name!r}.",
                           f"Its parts: {parts}.")  # fmt: skip
        schema = self.tools["add_instance"].schema["properties"]["joint"]
        for p, joint in joints.items():
            validate(joint, schema, f"joints.{p}")
            if joint["type"] == "free":
                raise CadError(f"{p!r} cannot be free inside a group.",
                               "Place it on its own, with add_instance.")  # fmt: skip
            for key in REFS:
                if key in joint:
                    self._split(p, p, joint[key], key, set(parts) - {p}, "part of the group")

    def t_add_instance(self, part: str, name: str, joint: dict | None = None,
                       values: dict | None = None,
                       position: list[float] | None = None, rotation: dict | None = None,
                       parameters: dict | None = None) -> dict:  # fmt: skip
        self._can_place(part)
        self._own_values(part, parameters)
        if joint is not None and (position is not None or rotation is not None):
            raise CadError("Give either 'joint', or 'position' and 'rotation'.",
                           "`offset` and `angle` of a joint shift it.")  # fmt: skip
        taken = {c.args["name"] for c in self._instance_calls()}
        if joint is not None:
            for key in REFS:
                if key in joint:
                    self._split(part, name, joint[key], key, taken)
        self.session.note("add_instance", instance=name)
        n = sum(c.args["part"] == part for c in self._instance_calls()) + 1
        return {"instance": name, "part": part, "quantity": n, "step": len(self.session.history)}

    def t_get_assembly(self) -> dict:
        placed = self._assembly()
        if not placed:
            return {"instances": [], "note": "No instance yet: place parts with add_instance.",
                    "parts": self.session.names}  # fmt: skip
        bodies = self._instance_bodies(placed)
        rows, groups = [], self._groups()
        for p in placed:
            row = {"name": p.name, "part": p.part, "step": p.step}
            row |= {"surroundings": True} if self._only_around(p) else {}
            row |= {"joint": p.joint, "on": p.on, "free": p.free} if p.joint else {}
            if own := self._calls[p.step].args.get("parameters"):
                row["parameters"] = own
            if p.part in groups:
                row["parts"] = groups[p.part]
            if inner := [q for q in p.inside.values() if q.joint]:
                row["inner_joints"] = [
                    {"name": q.name, "joint": q.joint, "on": q.on, "free": q.free} for q in inner
                ]
            rows.append({**row, "bbox": bbox(self._whole(bodies[p.name]))})
        pairs = {"touching": [], "overlap": []}
        for a, b in combinations(placed, 2):
            touches, shared = self._contact(bodies[a.name], bodies[b.name])
            if shared > OVERLAP:
                pairs["overlap"].append({"instances": [a.name, b.name], "volume": shared})
            elif touches:
                pairs["touching"].append([a.name, b.name])
        for p in placed:
            pairs["overlap"] += self._inner_overlaps(p, bodies[p.name])
        leaves = [q for p in placed for q in self._leaves(p).values()]
        count = Counter(q.model for q in leaves if not self._is_around(q.part))
        used = Counter(q.part for q in self._nodes(placed).values())
        out = {"instances": rows, "quantities": dict(count), "contacts": pairs["touching"],
               "overlaps": pairs["overlap"]}  # fmt: skip
        if self._links_now:
            out["links"] = self._links_now
        if groups:
            out["groups"] = {g: {"parts": ps, "quantity": used[g]}
                             for g, ps in groups.items()}  # fmt: skip
        if unused := [p for p in self.session.names if p not in {q.part for q in leaves}]:
            out["parts_not_placed"] = unused
        return out

    def t_check_motion(self, instance: str, motion: str | None = None,
                       range: list[float] | None = None, steps: int = 36) -> dict:  # fmt: skip
        self._not_while_waiting("Checking a motion")
        tops = self._assembly()
        placed = self._nodes(tops)
        if instance not in placed:
            raise CadError(f"No instance {instance!r}.", f"Instances: {list(placed)}.")
        p = placed[instance]
        if not p.free:
            moving = {k: list(q.free) for k, q in placed.items() if q.free}
            raise CadError(f"{instance!r} cannot move: "
                           + (f"its joint is {p.joint}." if p.joint else "it has no joint."),
                           f"What can: {moving}." if moving else "Nothing can move yet: give it a"
                           " revolute, slider or cylindrical joint.")  # fmt: skip
        if motion is None and len(p.free) > 1:
            raise CadError(f"{instance!r} can move in two ways.", f"Give 'motion': {list(p.free)}.")
        motion = motion or next(iter(p.free))
        if motion not in p.free:
            raise CadError(f"The {p.joint} joint of {instance!r} does not free its {motion}.",
                           f"Free: {list(p.free)}.")  # fmt: skip
        if p.free[motion].get("found"):
            drives = next(x["set"] for x in self._links_now if f"{instance} {motion}" in x["found"])
            raise CadError(f"The {motion} of {instance!r} is found from the others (a loop, or"
                           " linked motions).",
                           f"Check the one that drives: {drives}.")  # fmt: skip
        now, limits = p.free[motion]["value"], p.free[motion].get("limits")
        drive = self._drive(tops, (instance, motion))
        turns = motion in TURNS
        lo, hi = range or limits or ([0, 360] if turns else [None, None])
        if drive.m is not None and not range and not limits:
            lo, hi = (now - 180, now + 180) if turns else (now - 1000, now + 1000)
        if lo is None:
            raise CadError(f"How far may {instance!r} go? Its {motion} has no limits.",
                           "Give 'range': [from, to], in mm.")  # fmt: skip
        if lo >= hi:
            raise CadError(f"Bad range [{lo}, {hi}].", "Give [from, to], the smaller one first.")
        if limits and (lo < limits[0] or hi > limits[1]):
            raise CadError(f"The range [{lo}, {hi}] goes beyond the limits {limits}.")
        wanted = [lo, hi]
        if drive.m is not None and not lo <= now <= hi:
            raise CadError(f"{instance!r} is at {now:g}, outside the range {wanted}.",
                           "With a loop, the motion is followed from where it is: take a range"
                           " that holds it.")  # fmt: skip
        lo, hi = drive.reach(lo, hi)
        units = self._units(tops, {n: drive.chain(n) for n in placed})
        moving = [n for n, (_, chain) in units.items() if chain]
        if len({chain for _, chain in units.values()}) < 2:
            raise CadError("Everything moves together: nothing to run into.")

        def shared(a: str, b: str, value: float) -> float:
            (one, x), (other, y) = units[a], units[b]
            move = _place(inverse(drive.moved(y, value)) @ drive.moved(x, value))
            return self._pair({k: _moved(s, move) for k, s in one.items()}, other)

        values = [float(v) for v in np.linspace(lo, hi, steps + 1)]
        found = []
        pairs = [(a, b) for a, b in combinations(units, 2) if units[a][1] != units[b][1]]
        for a, b in [(a, b) if units[a][1] else (b, a) for a, b in pairs]:
            volumes = [shared(a, b, v) for v in values]
            hits = [v > OVERLAP for v in volumes]
            zones = []
            for k, hit in enumerate(hits):
                if hit and (k == 0 or not hits[k - 1]):
                    first = k
                if hit and (k == len(hits) - 1 or not hits[k + 1]):

                    def edge(free: int, hit: int, a: str = a, b: str = b) -> float:
                        """Where the contact begins, between a free value and a hit."""
                        out, into = values[free], values[hit]
                        for _ in values[:8]:
                            mid = (out + into) / 2
                            if shared(a, b, mid) > OVERLAP:
                                into = mid
                            else:
                                out = mid
                        return rnd(out, 2)

                    start = values[first] if first == 0 else edge(first - 1, first)
                    end = values[k] if k == len(hits) - 1 else edge(k + 1, k)
                    zones.append(
                        {
                            "from": rnd(start, 2),
                            "to": rnd(end, 2),
                            "max_volume": rnd(max(volumes[first : k + 1]), 3),
                        }
                    )
            if zones:
                found.append({"instances": [a, b], "where": zones})
        step = rnd((hi - lo) / steps, 3)
        out = {"instance": instance, "motion": motion, "unit": UNITS[motion], "range": [lo, hi],
               "value_now": now, "moves": moving,
               "free_everywhere": not found, "collisions": found,
               "note": f"Checked every {step:g} {UNITS[motion]}: a collision shorter than that can"
               " be missed (more `steps` to be finer)."}  # fmt: skip
        if drive.m is not None:
            out["range"] = [rnd(lo, 2), rnd(hi, 2)]
            out["moves_with_it"] = [f"{n} {k}" for n, k in drive.keys - {drive.key}]
            if hi - lo < wanted[1] - wanted[0] - 1e-6 and (range or limits or turns):
                out["cannot_go_beyond"] = (
                    f"Asked for {[rnd(v, 2) for v in wanted]}: outside this range the loop cannot"
                    " close, or something is at its limit."
                )
        return out

    def move_instances(self, moves: dict[str, dict[str, float]],
                       tool: str = BY_HAND) -> list[list[str]]:  # fmt: skip
        """Instances moved by hand in the 3D view: {instance: {"angle": 30}}. Inside a group:
        {"unit_1:arm": {...}}.

        Only the values of joints change, so nothing is replayed. `undo` takes back the moves
        made in a row. Returns the pairs that now overlap. Raises CadError."""
        self._not_while_waiting("Moving an instance")
        placed = self._nodes(self._assembly())
        state = self._freeze()
        for name, values in moves.items():
            if name not in placed:
                raise CadError(f"No instance {name!r}.", f"Instances: {list(placed)}.")
            p = placed[name]
            if not values or set(values) - set(p.free):
                raise CadError(f"{name!r} cannot move so: {values}.", f"Free: {list(p.free)}.")
            if any(p.free[k].get("found") for k in values):
                raise CadError(f"{name!r} follows other motions: it is not set by hand.",
                               "Move what drives it.")  # fmt: skip
            if led := {k: p.free[k]["formula"] for k in values if "formula" in p.free[k]}:
                raise CadError(f"{name!r} follows a formula: {led}.",
                               "Change its parameter: set_parameters.")  # fmt: skip
            if not all(isinstance(v, int | float) and np.isfinite(v) for v in values.values()):
                raise CadError(f"Bad value in {values}.")
        try:
            self._set_values(moves, placed)
            now = self._assembly()
        except CadError:
            self._restore(state)
            raise
        last = self._edits[-1] if self._edits else None
        if tool == BY_HAND and last and last[0] == BY_HAND and last[4] == self._calls_key(state[1]):
            self._edits.pop()
            state = last[1]
        self._remember(tool, state)
        self._edits[-1] = (*self._edits[-1], self._calls_key(self._calls))
        self._keep_pose()
        nodes = self._nodes(now)
        changed = {(n, k) for n, values in moves.items() for k in values}
        for m, _ in self._linkages(now):
            if changed & set(m.keys):
                changed |= {m.keys[i] for i in m.found}
        chains = {n: tuple(k for k in self._chain(nodes, n) if k in changed) for n in nodes}
        units = self._units(now, chains)
        return [[a, b] for a, b in combinations(units, 2)
                if (units[a][1] or units[b][1]) and a.partition(":")[0] != b.partition(":")[0]
                or units[a][1] != units[b][1]
                if self._pair(units[a][0], units[b][0]) > OVERLAP]  # fmt: skip

    @staticmethod
    def _calls_key(calls: dict[int, Any]) -> list[tuple[int, int]]:
        return sorted((s, id(c)) for s, c in calls.items())

    # ---- groups ----
    def _groups(self) -> dict[str, list[str]]:
        calls = [c for _, c in sorted(self._live_calls().items()) if c.tool == "create_group"]
        return {c.args["name"]: c.args["parts"] for c in calls}

    def _inner_joints(self) -> dict[str, dict[str, Any]]:
        calls = [c for _, c in sorted(self._live_calls().items()) if c.tool == "create_group"]
        return {c.args["name"]: c.args.get("joints", {}) for c in calls}

    def _leaf(self, part: str, ref: str) -> tuple[str, str, str]:
        """(path, part, face) of a face of a part or of a group: 'drive:support:base.top'."""
        groups, path = self._groups(), []
        while part in groups:
            member, sep, face = ref.removeprefix(f"{part}:").partition(":")
            if not sep or member not in groups[part]:
                raise CadError(
                    f"{ref!r} does not say which part of the group {part!r} it is on.",
                    f"Write '<part>:<face>'. Its parts: {groups[part]}.",
                )
            path.append(member)
            part, ref = member, face
        return ":".join(path), part, ref.removeprefix(f"{part}:")

    def _inside(self, part: str, values: dict[str, Any],
                own: dict[str, dict[str, float]] | None = None) -> dict[str, Placed]:  # fmt: skip
        """What a group holds, by path, where the workshop and the inner joints put it."""
        groups = self._groups()
        if part not in groups:
            if values:
                raise CadError(f"{part!r} is a part: nothing moves inside, so no `values`.",
                               "They are for a group made with `joints`.")  # fmt: skip
            return {}
        parts, joints = groups[part], self._inner_joints()[part]
        if own and joints:  # lengths of the variant, not of the part
            joints = self._with_numbers("create_group", {"joints": joints},
                                        params=self._params_with(own))["joints"]  # fmt: skip
        for key, given in values.items():
            member, _, deeper = key.partition(":")
            if member not in parts or (not deeper and member not in joints):
                raise CadError(f"`values`: no joint {key!r} in the group {part!r}.",
                               f"Its joints: {sorted(joints)}; its parts: {parts}.")  # fmt: skip
            if not isinstance(given, dict) or any(
                not isinstance(v, int | float) or isinstance(v, bool) or not np.isfinite(v)
                for v in given.values()
            ):
                raise CadError(f"`values`: {key!r} needs numbers, e.g. {{'angle': 30}}.")
            if not deeper and (extra := set(given) - set(free_motions(joints[member]))):
                raise CadError(f"`values`: the joint of {member!r} does not free its"
                               f" {sorted(extra)}.",
                               f"Free: {free_motions(joints[member])}.")  # fmt: skip
        out: dict[str, Placed] = {}
        todo = [p for p in parts if p not in joints] + [p for p in parts if p in joints]
        while todo:
            ready = [p for p in todo if p not in joints
                     or joints[p][_on(joints[p])][1].partition(":")[0] in out]  # fmt: skip
            if not ready:
                raise CadError(f"In the group {part!r}, {todo} hang on each other.",
                               "At least one part stays without joint and carries the"
                               " others.")  # fmt: skip
            p = ready[0]
            todo.remove(p)
            deeper = {k.partition(":")[2]: v for k, v in values.items() if k.startswith(f"{p}:")}
            inner = self._inside(p, deeper, own)
            model = self._variant(p, own[p]) if own and p in own else p
            if p in joints:
                joint = {**joints[p], **values.get(p, {})}
                try:
                    at = self._join(p, p, 0, joint, inner, out, model)
                except CadError as e:
                    raise CadError(f"in the group {part!r}, {p!r}: {e.cause}", e.hint) from None
            else:
                at = Placed(p, p, 0, np.eye(3), np.zeros(3), model=model)
            out |= {p: at} | {f"{p}:{k}": at.holding(q) for k, q in inner.items()}
        return out

    def _leaves(self, p: Placed) -> dict[str, Placed]:
        """The parts of an instance, by path inside it (the part itself if it is no group)."""
        groups = self._groups()
        if p.part not in groups:
            return {p.part: p}
        return {k: q for k, q in p.inside.items() if q.part not in groups}

    @staticmethod
    def _nodes(placed: list[Placed]) -> dict[str, Placed]:
        """Instances and all they hold, by name. What carries comes first."""
        return {q.name: q for p in placed for q in (p, *p.inside.values())}

    def _units(self, placed: list[Placed], chains: dict[str, tuple]
               ) -> dict[str, tuple[dict[str, Shape], tuple]]:  # fmt: skip
        """{name: (bodies, what moves them)}: instances, or their parts if they do not all move
        together."""
        bodies, out = self._instance_bodies(placed), {}
        for p in placed:
            moves = {k: chains[q.name] for k, q in self._leaves(p).items()}
            if len(set(moves.values())) == 1:
                out[p.name] = (bodies[p.name], next(iter(moves.values())))
                continue
            for k, m in moves.items():
                out[f"{p.name}:{k}"] = ({k: bodies[p.name][k]}, m)
        return out

    def _inner_overlaps(self, p: Placed, bodies: dict[str, Shape]) -> list[dict[str, Any]]:
        """Overlaps made by the joints inside a group, not those of the workshop."""
        out = []
        for (a, x), (b, y) in combinations(self._leaves(p).items(), 2):
            if np.allclose(x.matrix(), y.matrix(), atol=1e-6):
                continue
            volume = self._pair({a: bodies[a]}, {b: bodies[b]})
            if volume > OVERLAP:
                out.append({"instances": [x.name, y.name], "volume": volume})
        return out

    # ---- measuring ----
    def _placed_item(self, item: str) -> tuple[Shape, np.ndarray | None] | None:
        """An instance, a part of it, or one of their faces or edges, where it is in the
        assembly; None if `item` does not begin with an instance."""
        name = item.partition(":")[0]
        if name not in {c.args["name"] for c in self._instance_calls()}:
            return None
        self._not_while_waiting("Measuring in the assembly")
        tops, groups = self._assembly(), self._groups()
        nodes = self._nodes(tops)
        q, rest = nodes[name], item.partition(":")[2]
        while rest and q.part in groups:
            member, _, rest = rest.partition(":")
            if f"{q.name}:{member}" not in nodes:
                raise CadError(
                    f"{item!r} does not say which part of {q.name!r} it is on.",
                    f"Write '{q.name}:<part>'. Its parts: {groups[q.part]}.",
                )
            q = nodes[f"{q.name}:{member}"]
        if not rest:
            bodies = self._instance_bodies([p for p in tops if p.name == name])[name]
            path = q.name.partition(":")[2]
            return self._whole({k: b for k, b in bodies.items()
                                if not path or f"{k}:".startswith(f"{path}:")}), None  # fmt: skip
        with self._holding(q.part, q.model):
            shape, _, d = self._item(f"{q.part}:{rest}")
        return shape.moved(q.location()), None if d is None else q.rotation @ d

    def _measured_apart(self, a: Any, b: Any) -> None:
        """Refuse a part of the workshop with an instance: they are not in the same space."""
        used = {c.args["name"]: c.args["part"] for c in self._instance_calls()}
        heads = [x.partition(":")[0] for x in (a, b) if isinstance(x, str)]
        if len(heads) == 2 and (heads[0] in used) != (heads[1] in used):
            inst, part = heads if heads[0] in used else heads[::-1]
            if part in self.session.names:
                raise CadError(
                    f"{part!r} is a part of the workshop and {inst!r} is in the assembly: not the"
                    " same space.",
                    f"Its instances: {[n for n, p in used.items() if p == part]}. Measure"
                    " instance to instance, or part to part.",
                )

    # ---- placing ----
    def _instance_calls(self) -> list[Any]:
        return [c for _, c in sorted(self._live_calls().items()) if c.tool == "add_instance"]

    def _instance_name(self, args: dict[str, Any]) -> str:
        """The name asked for, checked, or the next free one."""
        used = {c.args["name"] for c in self._instance_calls()}
        used |= {c.args["name"] for _, c in self._waiting if c.tool == "add_instance"}
        name, part = args.get("name"), args.get("part")
        if name is None:
            k = 1
            while f"{part}_{k}" in {*used, *self.session.names, *self._groups()}:
                k += 1
            return f"{part}_{k}"
        if not isinstance(name, str) or not NAME_RE.match(name):
            raise CadError(f"Invalid instance name {name!r}.",
                           "Use lowercase letters, digits and '_', e.g. 'screw_left'.")  # fmt: skip
        if name in self.session.names or name in self._groups():
            what = "part" if name in self.session.names else "group"
            raise CadError(f"{name!r} is the name of a {what}: an instance needs another one.",
                           f"For example '{name}_1'.")  # fmt: skip
        if name in {c.args["name"] for c in self._instance_calls()}:
            raise CadError(f"There is already an instance {name!r}.", f"Used: {sorted(used)}.")
        return name

    def _can_place(self, part: str) -> None:
        if part in self.session.names or part in self._groups():
            return
        of = next((c.args["part"] for c in self._instance_calls() if c.args["name"] == part), None)
        if of:
            raise CadError(f"{part!r} is an instance, not a part.", f"Its part is {of!r}.")
        self.session.get(part)  # says which parts exist

    def _split(self, part: str, name: str, pair: list[str], key: str,
               instances: set[str], of: str = "instance"
               ) -> tuple[str, str, str]:  # fmt: skip
        """(own face, carrying instance, its face) of ['bore.side', 'frame_1:pin.side']."""
        own, (host, sep, face) = pair[0].removeprefix(f"{part}:"), pair[1].partition(":")
        if sep and host in instances:
            return own, host, face
        if of != "instance":
            raise CadError(f"{name}, {key}: {pair[1]!r} is not a face of another {of}.",
                           f"Write [<face of {part}>, '<part>:<face>']. Parts:"
                           f" {sorted(instances)}.")  # fmt: skip
        hint = f"Write [<face of {part}>, '<instance>:<face>']. Instances: {sorted(instances)}."
        if sep and host in self.session.names:
            hint = f"{host!r} is a part: name one of its instances. " + hint
        elif not instances:
            hint = "Place the part that carries it first (add_instance without joint)."
        raise CadError(f"{name}, {key}: {pair[1]!r} is not a face of an instance placed before it.",
                       hint)  # fmt: skip

    def _assembly(self) -> list[Placed]:
        """Every instance where it is now. Raises CadError if one cannot be placed."""
        return self._solve_links(self._placed_tree())

    def _placed_tree(self) -> list[Placed]:
        """Every instance where its own joint puts it, before the loops and linked motions."""
        done: dict[str, Placed] = {}
        for step, c in sorted(self._live_calls().items()):
            if c.tool == "create_group":
                group, gone = c.args["name"], set(c.args["parts"])
                gone -= {*self.session.names, *self._groups()}
                if gone:
                    raise CadError(f"The group {group!r} (step {step}) holds {sorted(gone)}, which"
                                   " no longer exist.", "Take them out of it first: edit_step"
                                   f"(step={step}, params={{'parts': [...]}}).")  # fmt: skip
                if group in self.session.names:
                    raise CadError(f"{group!r} is already the name of a group (step {step}).",
                                   "Give the part another name.")  # fmt: skip
                if c.args.get("joints"):
                    try:
                        self._inside(group, {})
                    except CadError as e:
                        raise CadError(f"The group {group!r} (step {step}) does not hold:"
                                       f" {e.cause}", e.hint) from None  # fmt: skip
            if c.tool != "add_instance":
                continue
            a = c.args
            if a["part"] not in self.session.names and a["part"] not in self._groups():
                raise CadError(
                    f"The instance {a['name']!r} (step {step}) places {a['part']!r}, which no"
                    " longer exists.",
                    f"Remove the instance first: delete_step([{step}]).",
                )
            if a["name"] in self.session.names:
                raise CadError(f"{a['name']!r} is already the name of an instance (step {step}).",
                               "Give the part another name.")  # fmt: skip
            try:
                p = self._place_instance(step, a, done)
            except CadError as e:
                raise CadError(f"The instance {a['name']!r} (step {step}) cannot be placed:"
                               f" {e.cause}", e.hint) from None  # fmt: skip
            done |= {q.name: q for q in (p, *p.inside.values())}
        return [p for p in done.values() if ":" not in p.name]

    def _place_instance(self, step: int, a: dict[str, Any], done: dict[str, Placed]) -> Placed:
        part, name, joint = a["part"], a["name"], a.get("joint")
        own = self._own_values(part, a.get("parameters"))
        inner = self._inside(part, a.get("values", {}), own)
        model = self._variant(part, own[part]) if part in own else part
        if joint is None:
            r = a.get("rotation")
            rotation = turn(np.eye(3)["XYZ".index(r["axis"])], r["angle"]) if r else np.eye(3)
            shift = np.array(a.get("position", [0, 0, 0]), float)
            p = Placed(name, part, step, rotation, shift, model=model)
        else:
            p = self._join(name, part, step, joint, inner, done, model)
        p.inside = {k: p.holding(q) for k, q in inner.items()}
        return p

    @staticmethod
    def _mover(q: Placed | None, nodes: dict[str, Placed]) -> Placed | None:
        """The nearest of q and what carries it that its joint lets move."""
        while q is not None and not q.free:
            q = nodes.get(q.on)
        return q

    def _join(self, name: str, part: str, step: int, joint: dict[str, Any],
              inner: dict[str, Placed], done: dict[str, Placed],
              model: str = "") -> Placed:  # fmt: skip
        """Put a part, or a group holding `inner`, on one of `done` by a joint."""
        hosts = {n for n in done if ":" not in n}
        free, on = self._check_joint(joint), _on(joint)
        if joint["type"] == "free":
            return self._set_free(name, part, step, joint, inner, done, model, free)
        own, host, face = self._split(part, name, joint[on], on, hosts)
        still = Placed(name, part, step, np.eye(3), np.zeros(3), model=model)

        def mine(ref: str) -> tuple[Placed, str, str]:
            path, _, name_ = self._leaf(part, ref)
            q = inner[path] if path else still
            if (m := self._mover(q, inner)) is not None:
                raise CadError(f"{ref!r} moves inside the group {part!r} ({m.name!r} has a"
                               f" {m.joint} joint): the group cannot hang by it.",
                               "Take a face of a part that does not move in the"
                               " group.")  # fmt: skip
            return q, q.model, name_

        def theirs(ref: str) -> tuple[Placed, str, str]:
            path, _, name_ = self._leaf(done[host].part, ref)
            q = done[f"{host}:{path}" if path else host]
            return q, q.model, name_

        def seen(find: Any, spot: tuple[Placed, str, str]) -> tuple[np.ndarray, np.ndarray]:
            q, leaf, ref = spot
            at, d = find(leaf, ref)
            return q.rotation @ at + q.shift, q.rotation @ d

        base = theirs(face)[0]
        if joint["type"] == "ball":
            (mate, _), (at, _) = seen(self._ball, mine(own)), seen(self._ball, theirs(face))
            rotation, along = base.rotation, {}
            for k in "xyz":
                along[f"turn_{k}"] = rotation @ np.eye(3)["xyz".index(k)]
                rotation = rotation @ turn(np.eye(3)["xyz".index(k)], joint.get(f"turn_{k}", 0))
            tilt = joint.get("limits", {}).get("tilt")
            rod = _direction(joint.get("direction", "+Z"))
            p = Placed(name, part, step, rotation, at - rotation @ mate, base.name, "ball", free,
                       along, at, cone=(rod, tilt[1]) if tilt else None, model=model)  # fmt: skip
            t = tilt and tilt_of({k: v["value"] for k, v in free.items()}, rod)
            if tilt and t > tilt[1]:
                raise CadError(f"It tilts by {t:.2f} deg, beyond its limit {tilt[1]:g}.",
                               "Change turn_x, turn_y or the limit.")  # fmt: skip
            return p
        mate, n = seen(self._flat, mine(own))
        ground, normal = seen(self._flat, theirs(face))
        q, at = mate, ground
        rotation = turn(normal, joint.get("angle", 0)) @ bring(base.rotation @ n, -normal)
        rotation = rotation @ base.rotation
        axis, along = joint.get("axis"), {"angle": normal, "offset": normal}
        if axis is not None:
            round_, other, pin = self._split(part, name, axis, "axis", hosts)
            if other != host or (
                self._mover(theirs(pin)[0], done) is not self._mover(base, done)
            ):  # fmt: skip
                raise CadError(
                    f"`against` is on {joint['against'][1]!r} and `axis` on {axis[1]!r}, which"
                    " can move apart.",
                    "A joint links two instances: take both faces on the same one.",
                )
            q, own_along = seen(self._round_axis, mine(round_))
            at, pin_along = seen(self._round_axis, theirs(pin))
            for d, f, o in ((own_along, round_, n), (pin_along, pin, normal)):
                if np.linalg.norm(np.cross(d, o)) > PARALLEL:
                    raise CadError(
                        f"The axis of {f!r} is not perpendicular to the flat face of `against`.",
                        "Take the flat face that the axis goes through at a right angle.",
                    )
        shift = at - rotation @ q
        # Along the normal, the two planes decide.
        gap = (ground - rotation @ mate - shift) @ normal
        pitch = joint.get("pitch", 0) / 360
        shift = shift + (gap + joint.get("offset", 0) + pitch * joint.get("angle", 0)) * normal
        if "direction" in joint or joint["type"] == "planar":
            d = self._in_plane(joint.get("direction"), base.rotation, normal, face)
            along["slide"], along["across"] = d, np.cross(normal, d)
            for k in ("slide", "across"):
                shift = shift + joint.get(k, 0) * along[k]
            if axis is None:
                at = rotation @ mate + shift
        return Placed(name, part, step, rotation, shift, base.name, joint["type"], free,
                      {k: along[k] for k in free}, at, pitch=pitch, model=model)  # fmt: skip

    def _set_free(self, name: str, part: str, step: int, joint: dict[str, Any],
                  inner: dict[str, Placed], done: dict[str, Placed], model: str,
                  free: dict[str, dict[str, Any]]) -> Placed:  # fmt: skip
        """Anywhere: turned about its middle, then moved from its place in the workshop."""
        host = joint.get("on")
        if host is not None and host not in done:
            raise CadError(f"{name}: 'on' is {host!r}, not an instance placed before it.",
                           f"Instances: {sorted(done)}.")  # fmt: skip
        base = done[host] if host else Placed("", "", 0, np.eye(3), np.zeros(3))
        leaves = [q for q in inner.values() if q.part not in self._groups()]
        leaves = leaves or [Placed(part, part, 0, np.eye(3), np.zeros(3), model=model)]
        boxes = np.concatenate([_boxes(_moved(self._shape(q.model), q.location()))
                                for q in leaves])  # fmt: skip
        middle = (boxes[:, 0].min(axis=0) + boxes[:, 1].max(axis=0)) / 2
        along = {k: base.rotation @ np.eye(3)["xyz".index(k)] for k in "xyz"}
        rotation = base.rotation
        for k in "zyx":  # turn_z stays upright: what stands on a table turns on it
            axis = np.eye(3)["xyz".index(k)]
            along[f"turn_{k}"] = rotation @ axis
            rotation = rotation @ turn(axis, joint.get(f"turn_{k}", 0))
        moved = middle + np.array([joint.get(k, 0) for k in "xyz"], float)
        center = base.rotation @ moved + base.shift
        return Placed(name, part, step, rotation, center - rotation @ middle, host, "free", free,
                      along, center, model=model)  # fmt: skip

    @staticmethod
    def _in_plane(asked: str | None, host: np.ndarray, normal: np.ndarray,
                  face: str) -> np.ndarray:  # fmt: skip
        """The direction of a slide on a flat face; without one asked, the first that fits."""
        for name in [asked] if asked else ["+X", "+Y", "+Z"]:
            d = host @ _direction(name)
            if abs(d @ normal) < PARALLEL:
                return d
        if asked is None:  # an inclined face
            d = np.cross(normal, host @ np.eye(3)[2])
            return d / np.linalg.norm(d)
        raise CadError(
            f"{asked} is not in the plane of {face!r}: it would slide off it.",
            "Take a direction along the flat faces, or an `axis` to slide along it.",
        )

    @staticmethod
    def _check_joint(joint: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """What the joint leaves free, with its value and stops. Raises CadError."""
        kind = joint["type"]
        if kind != "free" and (bad := sorted({"x", "y", "z", "on"} & set(joint))):
            raise CadError(f"{bad} are for a free joint, not a {kind} joint.")
        if kind == "free":
            if bad := sorted(set(joint) - {"type", "on", "limits", *free_motions(joint)}):
                raise CadError(f"{bad}: not for a free joint.", "It takes x, y, z, turn_z, turn_y,"
                               " turn_x, limits and `on`. To stay on a face: planar.")  # fmt: skip
        elif kind == "ball":
            if "center" not in joint or {"against", "axis"} & set(joint):
                raise CadError("A ball joint takes 'center', without 'against' nor 'axis'.",
                               "center: [spherical face of the part, '<instance>:<spherical"
                               " face>'].")  # fmt: skip
        elif "against" not in joint:
            raise CadError(f"A {kind} joint needs 'against': two flat faces in contact.")
        elif "center" in joint:
            raise CadError(f"'center' is for a ball joint, not a {kind} joint.")
        if (kind == "screw") != bool(joint.get("pitch")):
            raise CadError("A screw joint needs its 'pitch' (mm per turn), and only it has one.")
        for k, of in (("across", "planar"), ("turn_x", "ball"), ("turn_y", "ball"),
                      ("turn_z", "ball")):  # fmt: skip
            if k in joint and kind not in (of, "free" if k[0] == "t" else of):
                raise CadError(f"{k!r} is for a {of} joint, not a {kind} joint.")
        if kind in ("revolute", "cylindrical", "screw") and "axis" not in joint:
            raise CadError(
                f"A {kind} joint turns about an axis: 'axis' is missing.",
                "Give axis: [round face of the part, '<instance>:<round face>'].",
            )
        if kind == "slider" and ("axis" in joint) == ("direction" in joint):
            raise CadError("A slider needs either 'axis' or 'direction'.",
                           "`axis` (two round faces) to slide along a rod; `direction` ('+X'...) to"
                           " slide on the flat faces of `against`.")  # fmt: skip
        wrong = {"slide"} if kind in ("ball", "planar") else {"direction", "slide"}
        if kind not in ("slider", "planar", "free") and (bad := wrong & set(joint)):
            raise CadError(f"{sorted(bad)} are for a slider or a planar joint, not a {kind} joint.")
        if kind == "planar" and "axis" in joint:
            raise CadError("A planar joint has no 'axis': it slides on its flat faces.")
        if kind == "slider" and "slide" in joint and "direction" not in joint:
            raise CadError("'slide' goes with 'direction'.",
                           "Along an axis, the distance is 'offset'.")  # fmt: skip
        free, limits = free_motions(joint), joint.get("limits", {})
        if kind == "ball" and "tilt" in limits:
            if limits["tilt"][0] != 0 or not 0 < limits["tilt"][1] <= 180:
                raise CadError(f"Bad limits for tilt: {limits['tilt']}.",
                               "[0, largest angle], in degrees.")  # fmt: skip
            limits = {k: v for k, v in limits.items() if k != "tilt"}
        if extra := sorted(set(limits) - set(free)):
            raise CadError(f"This {kind} joint does not free its {extra}: it has no limits.",
                           f"Free: {free}. Remove the others from `limits`.")  # fmt: skip
        out = {}
        for k in free:
            value = joint.get(k, 0)
            out[k] = {"value": value}
            if said := dict(computed(value)):
                out[k]["formula"] = said[""].text  # not moved by hand: the parameter decides
            if k not in limits:
                continue
            lo, hi = limits[k]
            if lo >= hi:
                raise CadError(f"Bad limits for {k}: [{lo}, {hi}].", "The smaller one first.")
            if not lo <= value <= hi:
                raise CadError(f"{k} = {value:g} {UNITS[k]} is outside its limits [{lo}, {hi}].",
                               "Change the value or the limits.")  # fmt: skip
            out[k]["limits"] = [lo, hi]
        return out

    def _faces_of(self, part: str, ref: str) -> list[Any]:
        faces = faces_of(self._shape(part))
        return [faces[i] for i in self._names(part).find_faces(ref)]

    def _several(self, part: str, ref: str, faces: list[Any]) -> CadError:
        index = self._names(part)
        names = [index.face_names[i] for i in index.find_faces(ref)]
        said = ", ".join(
            f"{n!r} centered at {vec(f.center(), 2)}" for n, f in zip(names, faces, strict=True)
        )
        return CadError(f"{ref!r} is several faces of {part!r}.", f"Name one of them: {said}.")

    def _flat(self, part: str, ref: str) -> tuple[np.ndarray, np.ndarray]:
        """Center and outward normal of a flat face, in the workshop."""
        faces = self._faces_of(part, ref)
        f = faces[0]
        if any(g.geom_type.name != "PLANE" for g in faces):
            raise CadError(
                f"{ref!r} of {part!r} is not a flat face.",
                "`against` takes flat faces; a hole or a shaft goes in `axis`.",
            )
        on, n = np.array(tuple(f.center())), np.array(tuple(f.normal_at(f.center())))
        for g in faces[1:]:  # a plane cut into pieces is still one plane
            m = np.array(tuple(g.normal_at(g.center())))
            if m @ n < 1 - PARALLEL or abs((np.array(tuple(g.center())) - on) @ n) > TOUCH:
                raise self._several(part, ref, faces)
        whole = f if len(faces) == 1 else Compound(children=[copy.copy(g) for g in faces])
        # The middle of the box: the same with or without holes.
        c = np.array(tuple(whole.center(CenterOf.BOUNDING_BOX)))
        return c - ((c - on) @ n) * n, n

    def _ball(self, part: str, ref: str) -> tuple[np.ndarray, np.ndarray]:
        """Center of a spherical face."""
        faces = self._faces_of(part, ref)
        if any(f.geom_type.name != "SPHERE" for f in faces):
            raise CadError(f"{ref!r} of {part!r} is not a spherical face: it has no center.",
                           "Take the ball or its socket.")  # fmt: skip
        spots = [f.geom_adaptor().Sphere().Location() for f in faces]
        spots = [np.array([p.X(), p.Y(), p.Z()]) for p in spots]
        if any(np.linalg.norm(p - spots[0]) > TOUCH for p in spots):
            raise self._several(part, ref, faces)
        return spots[0], np.zeros(3)

    def _round_axis(self, part: str, ref: str) -> tuple[np.ndarray, np.ndarray]:
        faces = self._faces_of(part, ref)
        f = faces[0]
        if any(g.geom_type.name != "CYLINDER" for g in faces):
            raise CadError(
                f"{ref!r} of {part!r} is not a round face: it has no axis.",
                "Take the side of a hole or of a cylinder, e.g. 'bore.side'.",
            )
        a = f.axis_of_rotation
        p, d = np.array(tuple(a.position)), np.array(tuple(a.direction))
        for g in faces[1:]:  # a cylinder cut into pieces still has one axis
            b = g.axis_of_rotation
            away = np.array(tuple(b.position)) - p
            turned = np.linalg.norm(np.cross(d, np.array(tuple(b.direction))))
            if turned > PARALLEL or np.linalg.norm(np.cross(away, d)) > TOUCH:
                raise self._several(part, ref, faces)
        return p, d

    def _instance_bodies(self, placed: list[Placed]) -> dict[str, dict[str, Shape]]:
        """{instance: {part: shape at its place}}, several parts for a group."""

        return {
            p.name: {
                k: _moved(self._shape(q.model), q.location()) for k, q in self._leaves(p).items()
            }
            for p in placed
        }

    @staticmethod
    def _whole(bodies: dict[str, Shape]) -> Shape:
        shapes = list(bodies.values())
        return shapes[0] if len(shapes) == 1 else Compound(children=shapes)

    @staticmethod
    def _pair(one: dict[str, Shape], other: dict[str, Shape]) -> float:
        """How much two instances share. Boxes are compared first."""
        return AssemblyOps._contact(one, other, touch=False)[1]

    @staticmethod
    def _contact(one: dict[str, Shape], other: dict[str, Shape],
                 touch: bool = True) -> tuple[bool, float]:  # fmt: skip
        """Do two instances touch (found only if asked: slower), and how much do they share?"""
        touches, volume = False, 0.0
        for a in one.values():
            for b in other.values():
                near = near_solids(a, b, TOUCH, (_boxes(a), _boxes(b)))
                if near is None:
                    continue
                rel = _relation(a, b, near, touch and not touches)
                volume += rel["shared"]
                touches = touches or bool(rel.get("touches"))
        return touches, rnd(volume, 3)

    def _stable_joint(self, part: str, joint: dict[str, Any],
                      of: dict[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
        """The joint with names instead of the ids (F3) it may have been given. of: the part of
        each thing it may be on (default: the instances)."""
        of = of or {c.args["name"]: c.args["part"] for c in self._instance_calls()}

        def stable(p: str, ref: str) -> str:
            try:
                path, leaf, face = self._leaf(p, ref)
                name = self._names(leaf).stable("face", [face])[0]
                return f"{path}:{name}" if path else name
            except CadError:
                return ref  # said when the instance is placed

        out = dict(joint)
        for key in REFS:
            pair = joint.get(key)
            if not (isinstance(pair, list) and len(pair) == 2):
                continue
            own, (host, sep, face) = pair[0].removeprefix(f"{part}:"), pair[1].partition(":")
            other = f"{host}:{stable(of[host], face)}" if sep and host in of else pair[1]
            out[key] = [stable(part, own), other]
        return out

    def _render_assembly(self, views: list[str], focus: Any, focus_size: Any,
                         colors: str = "distinct", surroundings: bool = False
                         ) -> dict[str, Any]:  # fmt: skip
        from ingeniforge.kernel.render import render_views

        placed, hidden = self._assembly(), []
        if not placed:
            raise CadError("The assembly is empty.", "Place the parts with add_instance.")
        if not surroundings and (made := [p for p in placed if not self._only_around(p)]):
            hidden = [p.name for p in placed if self._only_around(p)]
            placed = made
        if focus_size is not None and focus is None:
            raise CadError("focus_size needs a 'focus' point [x, y, z].")
        bodies = self._instance_bodies(placed)
        whole = Compound(children=[s for b in bodies.values() for s in b.values()])
        self._renders += 1
        rendered = render_views(
            whole, self.workdir / f"render_{self._renders:03d}", views=views,
            size=self.image_size, labels="none", focus=focus, focus_size=focus_size,
            looks=self._drawn_looks([
                (q.model, q.name) for p in placed for q in self._leaves(p).values()
            ]) if colors == "realistic" else None,
        )  # fmt: skip
        rows = [r.to_dict() for r in rendered]
        for v in rows:  # ids of a compound that no tool knows
            v.pop("visible_faces", None)
            v.pop("visible_edges", None)
        return {"instances": [p.name for p in placed], "views": rows,
                **({"hidden_surroundings": hidden} if hidden else {}),
                "images": [str(r.file) for r in rendered]}  # fmt: skip

    def _instance_note(self, placed: list[Placed], name: str) -> dict[str, Any]:
        p = next(x for x in placed if x.name == name)
        bodies = self._instance_bodies(placed)
        turned = rnd(np.degrees(np.arccos(np.clip((np.trace(p.rotation) - 1) / 2, -1, 1))), 3)
        box = bbox(self._whole(bodies[name]))
        out = {"displacement": vec(p.shift, 3), "turned_by": turned, "bbox": box}
        if p.free:
            out["free"] = p.free
        into = {
            n: v
            for n, b in bodies.items()
            if n != name and (v := self._pair(bodies[name], b)) > OVERLAP
        }
        if into:
            out["overlaps"] = into  # {instance: shared volume in mm^3}
        if self._calls[p.step].args.get("parameters"):
            models = list(
                dict.fromkeys(q.model for q in self._leaves(p).values() if q.model != q.part)
            )
            out["variants"] = models or "none: the part already has these values"
            if said := [f"{m}: {w}" for m in models for w in self._variants[m][2]]:
                out["warnings"] = said
        if inner := self._inner_overlaps(p, bodies[name]):
            out["inner_overlaps"] = inner
        return out


_relations: OrderedDict[tuple, tuple[Any, Any, dict[str, Any]]] = OrderedDict()


def _place(m: np.ndarray) -> Location:
    return Placed("", "", 0, m[:3, :3], m[:3, 3]).location()


def _relation(a: Shape, b: Shape, near: tuple[Shape, Shape], touch: bool) -> dict[str, Any]:
    """What two bodies share, and whether they touch if asked: kept while neither changes nor
    moves relative to the other."""
    x, y = _origin(a), _origin(b)
    rel = np.linalg.inv(x[1]) @ y[1]
    key = (id(x[0]), id(y[0]), tuple(np.round(rel, 7).ravel().tolist()))
    if key not in _relations:
        shared = shared_volume(*near)
        _relations[key] = (x[0], y[0], {"shared": shared})  # the ids stay taken
        if shared > 1e-6:
            _relations[key][2]["touches"] = True
        while len(_relations) > 2000:
            _relations.popitem(last=False)
    _relations.move_to_end(key)
    found = _relations[key][2]
    if touch and "touches" not in found:
        found["touches"] = near[0].distance_to(near[1]) <= TOUCH
    return found


def _origin(shape: Shape) -> tuple[Any, np.ndarray]:
    """The kernel shape of the part in the workshop, and where this body of it was put."""
    held = getattr(shape, "_cad_boxes", None)
    if held is not None and held[0] is shape.wrapped:
        return held[2], held[3]
    return shape.wrapped, np.eye(4)


def _boxes(shape: Shape) -> np.ndarray:
    """Boxes of the solids of a body of the assembly, known from those of its part."""
    held = getattr(shape, "_cad_boxes", None)
    if held is not None and held[0] is shape.wrapped:
        return held[1]
    return np.array([b for _, b in solid_boxes(shape)])


def _moved(shape: Shape, place: Location) -> Shape:
    """A body somewhere else, with the boxes of its solids: finding them again is slow."""
    out, t = shape.moved(place), place.wrapped.Transformation()
    matrix = np.eye(4)
    matrix[:3] = [[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)]
    source, at = _origin(shape)
    # With the kernel shape, as build123d copies attributes onto derived shapes.
    out._cad_boxes = (out.wrapped, move_boxes(_boxes(shape), matrix),
                      source, matrix @ at)  # fmt: skip
    return out
