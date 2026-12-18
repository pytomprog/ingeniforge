"""What is around the object, and the positions worth keeping.

Surroundings are parts that nobody makes nor buys: the table, the track, the bottle that a gripper
takes. They are modelled, placed and moved like the others, and count for collisions and measures;
they are left out of the list of materials, the exports, the thin-detail warnings and the wiring.

A configuration is a name for the values of all the joints: 'gripper open, bottle on the table'.
The shapes do not change. It can be checked without going there.

Words beside the history, like the list of materials. Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations
from typing import Any

import numpy as np

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import rnd
from ingeniforge.mcp_server.assembly import OVERLAP, _boxes
from ingeniforge.mcp_server.loops import TURNS

MAX_CONFIGS = 40
SAME = 1e-3  # mm or degrees
Values = dict[str, dict[str, float]]


def good_configurations(given: Any) -> bool:
    """Can it be used? (a save is a file, it may hold anything)"""
    return isinstance(given, dict) and all(
        isinstance(c, dict)
        and isinstance(c.get("text", ""), str)
        and isinstance(c.get("values"), dict)
        and all(
            isinstance(v, dict)
            and all(isinstance(x, int | float) and math.isfinite(x) for x in v.values())
            for v in c["values"].values()
        )
        for c in given.values()
    )


def _apart(motion: str, a: float, b: float, bounded: bool) -> float:
    d = abs(a - b)
    return min(d % 360, 360 - d % 360) if motion in TURNS and not bounded else d


class SurroundingOps:
    """Mixin for CadToolbox (uses self._around, self._configs: replaced, never modified)."""

    def _register_surroundings(self) -> None:
        self._add("set_surroundings",
          "Say which parts are only there to see the object in its place: table, floor, track, the"
          " thing that a gripper takes. They count for collisions and measures, but not in the"
          " list of materials, the mass, the exports, the thin-detail warnings and the wiring;"
          " the user can hide them in the 3D view. Simple shapes are enough. Place them with"
          " add_instance, on a joint (planar: slides and turns on a table) or with a 'free' joint"
          " (anywhere). Leave the object where it is and move the surroundings. Without `set`,"
          " only reports.",
          {"set": {"type": "object", "additionalProperties": {"type": "boolean"},
                   "description": "{'table': true, 'bottle': true}; false: a part of the object"
                   " again."}},
          [], self.t_set_surroundings)  # fmt: skip
        row = {
            "type": "object", "additionalProperties": False, "properties": {
                "text": {"type": "string", "description": "What it shows, one short sentence."},
                "start_from": {"type": "string", "description": "'now' (default for a new one):"
                               " where everything is at present; or another configuration."},
                "values": {"type": "object", "description": "Changes to it: {'jaw_1': {'angle':"
                           " 30}, 'bottle_1': {'x': 120}}. Names and motions as in `free` of"
                           " get_assembly."}},
        }  # fmt: skip
        self._config_row = row
        self._add("set_configurations",
          "Keep positions of the whole assembly under a name, surroundings included: 'gripper"
          " open, bottle on the table', 'bottle held'. The user goes from one to the other in the"
          " 3D view. A configuration holds the values of all the joints that move, not the shapes."
          " Those given are checked at once, where they are, without moving the model: overlaps,"
          " contacts and gaps with the surroundings. Without argument, lists them.",
          {"set": {"type": "object", "description": "{'bottle held': {'values': {'jaw_1': {'slide':"
                   " 4}}, 'text': '...'}}; null removes.",
                   "additionalProperties": {"anyOf": [{"type": "null"}, row]}},
           "rename": {"type": "object", "additionalProperties": {"type": "string"},
                      "description": "{'old name': 'new name'}."},
           "apply": {"type": "string", "description": "Move the assembly to this one (`undo` goes"
                     " back)."},
           "check": {"type": "boolean", "description": "Check them all, after a change of the"
                     " parts for instance."}},
          [], self.t_set_configurations)  # fmt: skip

    # ---- surroundings ----
    def t_set_surroundings(self, set: dict[str, bool] | None = None) -> dict:
        now = list(self._around)
        for part, yes in (set or {}).items():
            if part in self._groups():
                raise CadError(f"{part!r} is a group.", f"Give its parts: {self._groups()[part]}.")
            self.session.get(part)  # says which parts exist
            line = next((k for k, r in self._materials.items() if part in self._parts_of(k, r)),
                        None)  # fmt: skip
            if yes and line:
                raise CadError(f"{part!r} is in the list of materials (line {line!r}): it is a part"
                               " of the object.", "Take it out first with set_materials, if it is"
                               " only there to be seen around.")  # fmt: skip
            now = [p for p in now if p != part] + ([part] if yes else [])
        if set:
            self._around = now
        parts = [p for p in self.session.names if self._is_around(p)]
        placed = {q.part for q in self._placed_leaves()}
        out: dict[str, Any] = {"surroundings": parts}
        if missing := [p for p in parts if p not in placed]:
            out["not_placed"] = missing
        return out

    def _is_around(self, part: str) -> bool:
        return part in self._around

    def _only_around(self, p: Any) -> bool:
        """An instance of which nothing is made."""
        return all(self._is_around(q.part) for q in self._leaves(p).values())

    def _rename_around(self, old: str, to: str) -> None:
        def path(name: str) -> str:
            head, *inside = name.split(":")
            return ":".join([head, *(to if x == old else x for x in inside)])

        self._around = [to if p == old else p for p in self._around]
        self._configs = {
            n: {**c, "values": {path(k): v for k, v in c["values"].items()}}
            for n, c in self._configs.items()
        }

    # ---- configurations ----
    def t_set_configurations(self, set: dict[str, Any] | None = None,
                             rename: dict[str, str] | None = None, apply: str | None = None,
                             check: bool = False) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import validate

        self._not_while_waiting("Using configurations")
        nodes = self._nodes(self._assembly())
        now, configs = self._values_now(nodes), dict(self._configs)
        for old, new in (rename or {}).items():
            self._known(old, configs)
            new = self._good_name(new)
            if new != old and new in configs:
                raise CadError(f"There is already a configuration {new!r}.", "Remove it first.")
            configs = {new if n == old else n: c for n, c in configs.items()}
        fresh = []
        for name, given in (set or {}).items():
            if given is None:
                self._known(name, configs)
                del configs[name]
                continue
            validate(given, self._config_row, f"set.{name}")
            name, was = self._good_name(name), configs.get(name)
            if was and not given:
                raise CadError(f"{name!r} exists and nothing changes it.",
                               "`start_from`: 'now' takes the present position.")  # fmt: skip
            start = given.get("start_from")
            if start in (None, "now") or start == name:
                base = was["values"] if was and start != "now" else now
            else:
                base = self._known(start, configs)["values"]
            base = {n: dict(v) for n, v in base.items()}
            for n, v in (given.get("values") or {}).items():
                free = list(now.get(n, {}))
                if not isinstance(v, dict) or not v or not {*v} <= {*free}:
                    movable = {k: list(x) for k, x in now.items()}
                    raise CadError(f"{name}: {n!r} cannot be set to {v}.", f"What can: {movable}."
                                   if movable else "Nothing can move: give the instances joints"
                                   " that leave something free.")  # fmt: skip
                if not all(isinstance(x, int | float) and math.isfinite(x) for x in v.values()):
                    raise CadError(f"{name}: {n!r} needs numbers, e.g. {{{free[0]!r}: 30}}.")
                base[n] = {**base.get(n, {}), **v}
            text = given.get("text", (was or {}).get("text", ""))
            configs[name] = {"values": base, **({"text": text} if text else {})}
            fresh.append(name)
        if len(configs) > MAX_CONFIGS:
            raise CadError(f"More than {MAX_CONFIGS} configurations.", "Remove some.")
        if apply is not None:
            self._known(apply, configs)
        found = self._checked(configs, fresh) if fresh else {}
        for name in fresh:
            if "impossible" in found[name]:
                raise CadError(f"{name}: {found[name]['impossible']}", "Change its `values`.")
        out: dict[str, Any] = {}
        if apply is not None:
            moves, _ = self._toward(configs[apply]["values"], nodes)
            hits = self.move_instances(moves, "set_configurations") if moves else []
            now = self._values_now(self._nodes(self._assembly()))
            out["applied"] = apply
            if hits:
                out["overlaps"] = hits
        self._configs = configs
        if check:
            found = self._checked(configs, list(configs))
        return {**out, **self._configs_report(now, found)}

    def _configs_report(self, now: Values, found: dict[str, Any]) -> dict[str, Any]:
        rows = {}
        for n, c in self._configs.items():
            rows[n] = {**c, **({"check": found[n]} if n in found else {})}
        out: dict[str, Any] = {"configurations": rows, "present": self._config_now(now)}
        if not now:
            out["note"] = "Nothing can move in the assembly: every configuration is the same."
        return out

    @staticmethod
    def _good_name(name: str) -> str:
        name = " ".join(name.split())
        if not name or len(name) > 40 or not name.isprintable():
            raise CadError("The name of a configuration has 1 to 40 characters.",
                           "For example 'gripper open'.")  # fmt: skip
        return name

    @staticmethod
    def _known(name: str, configs: dict[str, Any]) -> dict[str, Any]:
        if name not in configs:
            raise CadError(f"No configuration {name!r}.", f"Configurations: {list(configs)}.")
        return configs[name]

    @staticmethod
    def _values_now(nodes: dict[str, Any]) -> Values:
        """What is set by hand: not what a formula or a loop decides."""
        out = {}
        for n, q in nodes.items():
            mine = {k: float(f["value"]) for k, f in q.free.items()
                    if "formula" not in f and not f.get("found")}  # fmt: skip
            if mine:
                out[n] = mine
        return out

    def _config_now(self, now: Values) -> str | None:
        """The configuration where the assembly is."""
        nodes = self._nodes(self._assembly())
        return next((n for n, c in self._configs.items() if not self._toward(c["values"], nodes)[0]
                     and any(k in now for k in c["values"])), None)  # fmt: skip

    def _toward(self, values: Values, nodes: dict[str, Any]) -> tuple[Values, list[str]]:
        """(what must move to be there, what the configuration sets and no longer moves)."""
        now, moves, gone = self._values_now(nodes), {}, []
        for n, v in values.items():
            for k, x in v.items():
                if k not in now.get(n, {}):
                    gone.append(f"{n} {k}")
                elif _apart(k, x, now[n][k], "limits" in nodes[n].free[k]) > SAME:
                    moves.setdefault(n, {})[k] = x
        return moves, gone

    def _checked(self, configs: dict[str, Any], names: list[str]) -> dict[str, dict[str, Any]]:
        """What touches what in each configuration. The model does not move."""
        state, tops, placed = self._freeze(), self._assembly(), {}
        nodes = self._nodes(tops)
        out: dict[str, dict[str, Any]] = {}
        try:
            for n in names:
                moves, gone = self._toward(configs[n]["values"], nodes)
                out[n] = {"no_longer_moves": gone} if gone else {}
                try:
                    self._set_values(moves, nodes)
                    placed[n] = self._assembly()
                except CadError as e:
                    out[n]["impossible"] = e.cause
                self._restore(state)
        finally:
            self._restore(state)
            self._assembly()  # what the loops decide, as before
        around = {p.name for p in tops if self._only_around(p)}
        changing = self._changing(tops, list(placed.values()))
        for n, there in placed.items():
            out[n] |= self._meeting(there, around, changing)
        return out

    @staticmethod
    def _changing(tops: list[Any], others: list[list[Any]]) -> set[str]:
        """Instances that are not always at the same place, or whose inside moves."""

        def places(p: Any) -> np.ndarray:
            return np.array([q.matrix() for q in (p, *p.inside.values())])

        return {p.name for k, p in enumerate(tops)
                if any(not np.allclose(places(o[k]), places(p), atol=1e-6) for o in others)
                }  # fmt: skip

    def _meeting(self, tops: list[Any], around: set[str], changing: set[str]) -> dict[str, Any]:
        bodies = self._instance_bodies(tops)
        overlaps, contacts, alone = [], [], set(around)
        for a, b in combinations([p.name for p in tops], 2):
            look = bool({a, b} & (around | changing))
            touches, shared = self._contact(bodies[a], bodies[b], touch=look)
            if shared > OVERLAP:
                overlaps.append({"instances": [a, b], "volume": shared})
            elif touches and look:
                contacts.append([a, b])
            if touches or shared > OVERLAP:
                # on the ground is not enough: how far is it from the object?
                alone -= {x for x, y in ((a, b), (b, a)) if y not in around}
        for p in tops:
            overlaps += self._inner_overlaps(p, bodies[p.name])
        out: dict[str, Any] = {"overlaps": overlaps}
        if contacts:
            out["contacts"] = contacts
        if gaps := {a: g for a in sorted(alone) if (g := self._nearest(a, bodies, around))}:
            out["gaps"] = gaps  # between the surroundings and the object
        return out

    @staticmethod
    def _nearest(a: str, bodies: dict[str, dict[str, Any]], around: set[str]
                 ) -> dict[str, Any] | None:  # fmt: skip
        """The instance of the object that is the nearest."""

        def between(x: Any, y: Any) -> float:
            p, q = _boxes(x), _boxes(y)
            lo, hi = p[:, None, 0] - q[None, :, 1], q[None, :, 0] - p[:, None, 1]
            return float(np.linalg.norm(np.maximum(0, np.maximum(lo, hi)), axis=2).min())

        pairs = sorted(
            ((between(s, t), n, s, t) for s in bodies[a].values()
             for n, b in bodies.items() if n not in around for t in b.values()),
            key=lambda x: x[0],
        )  # fmt: skip
        best, name = math.inf, None
        for least, n, s, t in pairs:
            if least >= best:
                break
            d = float(s.distance_to(t))
            if d < best:
                best, name = d, n
        return None if name is None else {"nearest": name, "gap": rnd(best, 3)}

    def _set_values(self, moves: Values, nodes: dict[str, Any]) -> None:
        """New values of joints, in the calls that placed the instances."""
        for name, values in moves.items():
            step, path = nodes[name].step, name.partition(":")[2]
            call = self._calls[step]
            if path:
                inner = call.args.get("values", {})
                inner = {**inner, path: {**inner.get(path, {}), **values}}
                args = {**call.args, "values": inner}
            else:
                args = {**call.args, "joint": {**call.args["joint"], **values}}
            self._calls[step] = replace(call, args=args)
