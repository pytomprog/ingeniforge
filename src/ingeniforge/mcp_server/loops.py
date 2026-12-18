"""Loops of joints and linked motions of the assembly.

add_instance hangs each instance on another: a tree. Two kinds of steps tie its motions together.
add_joint puts a joint between two instances already placed, which closes a loop (crank and
slider, four bars). link_motions makes a motion follow another (gears, rack, cam). A group may
hold both, in `links`.

The values that are set stay so; the others are found (mechanism.py). Where the parts were the last
time is kept, so that a mechanism goes on from there and does not jump to its other side.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import rnd
from ingeniforge.kernel.session import NAME_RE
from ingeniforge.mcp_server.mechanism import Closing, Key, Linkage, Relation, Screw

TURNS = ("angle", "turn_x", "turn_y", "turn_z")
REFS = ("against", "axis", "center")  # pairs of faces in a joint
LINKS = ("add_joint", "link_motions")
REACH = 5.0  # degrees, or mm: step of the search of how far a motion goes


def said(key: Key) -> str:
    return f"{key[0]} {key[1]}"


def tilt_of(values: dict[str, float], axis: np.ndarray) -> float:
    """Angle between the axis of a ball joint and where it is when nothing is turned."""
    from scipy.spatial.transform import Rotation

    r = Rotation.from_euler("XYZ", [values[f"turn_{k}"] for k in "xyz"], degrees=True)
    return float(np.degrees(np.arccos(np.clip(r.apply(axis) @ axis, -1, 1))))


class LoopOps:
    """Mixin for CadToolbox (uses self._live_calls, self._join, self._nodes)."""

    def _register_loops(self) -> None:
        joint = self.tools["add_instance"].schema["properties"]["joint"]
        pair = "['<instance>:<face>', '<instance>:<face>']"
        kind = joint["properties"]["type"]
        kind = {**kind, "enum": [t for t in kind["enum"] if t != "free"],
                "description": kind["description"].partition(" free: ")[0]}  # fmt: skip
        props = {
            k: {**v, "description": f"As in add_instance, but {pair}."} if k in REFS else v
            for k, v in joint["properties"].items()
            if k not in ("slide", "x", "y", "z", "on") and not k.startswith("turn_")
        }  # fmt: skip
        props["type"] = kind
        self._add("add_joint",
          "Put one more joint between two instances already placed: it closes a loop, like the rod"
          " on the piston of a crank and slider, or the last pin of four bars. Place the instances"
          " first (add_instance), each hung by one joint, roughly on the side wanted. The"
          " values that the loop decides are then found, and follow when the others change: set"
          " the motion that drives, e.g. the crank, and the rest moves with it. Refused if the"
          " loop cannot close.",
          {"joint": {**joint, "properties": props, "description":
                     "Same fields as in add_instance. What its type leaves free (the angle of a"
                     " revolute) is found, not given; `limits` may bound it."},
           "driver": {"type": "string", "description": "Instance whose value stays the one that is"
                      " set (default: the first ones placed)."},
           "name": {"type": "string", "description": "Default link_1, link_2..."}},
          ["joint"], self.t_add_joint, True)  # fmt: skip
        motion = "'<instance>', or '<instance>.offset' if its joint leaves several motions"
        self._add("link_motions",
          "Make the motion of an instance follow the one of another: gears and belts (`ratio`),"
          " rack and pinion, lead screw (`per_turn`), cam (`table`). It is the relation only: no"
          " teeth are drawn. Both must already have a joint that moves.",
          {"driver": {"type": "string", "description": f"The motion that decides: {motion}."},
           "follower": {"type": "string", "description": "The motion that follows, same form."},
           "ratio": {"type": "number", "description": "follower = ratio * driver + offset, in the"
                     " units of each (deg, mm). Two gears side by side turn opposite ways:"
                     " -teeth_driver / teeth_follower; a belt: positive."},
           "per_turn": {"type": "number", "description": "Instead of ratio: what the follower does"
                        " for one turn of the driver. Rack: pi * pitch diameter of the pinion;"
                        " lead screw: its lead; mm."},
           "table": {"type": "array", "minItems": 3, "items": {
               "type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
               "description": "Instead of ratio, a cam: [[driver, follower], ...] in increasing"
               " order, joined smoothly. From 0 to 360 with the same ends, it repeats every turn."},
           "offset": {"type": "number", "description": "Default: what keeps the present position"
                      " (0 with a table)."},
           "name": {"type": "string", "description": "Default link_1, link_2..."}},
          ["driver", "follower"], self.t_link_motions, True)  # fmt: skip

    # ---- tools ----
    def _link_calls(self) -> list[tuple[int, Any]]:
        return [(s, c) for s, c in sorted(self._live_calls().items()) if c.tool in LINKS]

    def _link_args(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        """A name, and the offset that keeps two linked motions where they are."""
        used = {c.args["name"] for _, c in self._link_calls()}
        used |= {c.args["name"] for _, c in self._waiting if c.tool in LINKS}
        name = args.get("name")
        if name is None:
            k = 1
            while f"link_{k}" in used:
                k += 1
            name = f"link_{k}"
        elif not NAME_RE.match(name):
            raise CadError(f"Invalid name {name!r}.", "Use lowercase letters, digits and '_'.")
        elif name in used:
            raise CadError(f"There is already a link {name!r}.", f"Used: {sorted(used)}.")
        args = {**args, "name": name}
        if tool == "link_motions" and "offset" not in args and "table" not in args:
            nodes = self._nodes(self._assembly())
            a, b = (self._motion_key(nodes, args[k], k) for k in ("driver", "follower"))
            now = [nodes[k[0]].free[k[1]]["value"] for k in (a, b)]
            args["offset"] = round(now[1] - self._rule({**args, "offset": 0}, a)(now[0]), 6) + 0.0
        return args

    def t_add_joint(self, joint: dict, name: str, driver: str | None = None) -> dict:
        nodes = self._nodes(self._placed_tree())
        self._closing(name, joint, nodes)
        if driver is not None:
            self._has_motion(nodes, driver, "driver")
        self.session.note("add_joint", link=name)
        return {"link": name, "step": len(self.session.history)}

    def t_link_motions(self, name: str, driver: str, follower: str, **rule: Any) -> dict:
        nodes = self._nodes(self._placed_tree())
        self._relation(name, {"driver": driver, "follower": follower, **rule}, nodes)
        self.session.note("link_motions", link=name)
        return {"link": name, "step": len(self.session.history)}

    # ---- reading them ----
    @staticmethod
    def _has_motion(nodes: dict[str, Any], name: str, what: str) -> Any:
        if name not in nodes:
            raise CadError(f"{what}: no instance {name!r}.", f"Instances: {list(nodes)}.")
        if not nodes[name].free:
            can = {n: list(q.free) for n, q in nodes.items() if q.free}
            raise CadError(f"{what}: {name!r} does not move by itself.",
                           f"What has a motion: {can}.")  # fmt: skip
        return nodes[name]

    def _motion_key(self, nodes: dict[str, Any], ref: str, what: str) -> Key:
        name, _, motion = ref.partition(".")
        free = list(self._has_motion(nodes, name, what).free)
        if not motion and len(free) > 1:
            raise CadError(f"{what}: {name!r} can move in several ways.",
                           f"Say which: {[f'{name}.{k}' for k in free]}.")  # fmt: skip
        if motion and motion not in free:
            raise CadError(f"{what}: {name!r} has no free {motion!r}.", f"Free: {free}.")
        return name, motion or free[0]

    @staticmethod
    def _rule(link: dict[str, Any], driver: Key) -> Any:
        """follower = f(driver)."""
        ways = [k for k in ("ratio", "per_turn", "table") if k in link]
        if len(ways) != 1:
            raise CadError(f"Give one of 'ratio', 'per_turn' and 'table', got {ways or 'none'}.")
        by = link.get("offset", 0)
        if ways == ["table"]:
            x, y = np.array(link["table"], float).T
            if np.any(np.diff(x) <= 0):
                raise CadError("`table`: the values of the driver must increase.",
                               "[[0, 0], [90, 10], [180, 0], ...]")  # fmt: skip
            around = abs(x[-1] - x[0] - 360) < 1e-9 and driver[1] in TURNS
            if around and abs(y[-1] - y[0]) > 1e-6:
                raise CadError("`table` covers one turn but does not come back to its first"
                               " value.", "End it with the value it begins with.")  # fmt: skip
            # flat at each end and between equal values: no bump where nothing was asked
            slope = np.gradient(y, x)
            same = np.diff(y) == 0
            slope[:-1][same] = slope[1:][same] = 0
            for i in range(1, len(y) - 1):
                if (y[i] - y[i - 1]) * (y[i + 1] - y[i]) <= 0:
                    slope[i] = 0
            if around:
                turn = (y[1] - y[0], y[-1] - y[-2])
                slope[0] = slope[-1] = (
                    0 if turn[0] * turn[1] <= 0 else sum(turn) / (x[1] - x[0] + x[-1] - x[-2])
                )

            curve = CubicHermiteSpline(x, y, slope)
            if around:
                return lambda v: float(curve(x[0] + (v - x[0]) % 360)) + by
            return lambda v: float(curve(np.clip(v, x[0], x[-1]))) + by
        ratio = link["ratio"] if "ratio" in link else link["per_turn"] / 360
        if "per_turn" in link and driver[1] not in TURNS:
            raise CadError(f"`per_turn` needs a driver that turns, {said(driver)} slides.",
                           "Give `ratio`.")  # fmt: skip
        if not ratio:
            raise CadError("A ratio of 0 links nothing.")
        return lambda v: ratio * v + by

    def _relation(self, name: str, link: dict[str, Any], nodes: dict[str, Any]) -> Relation:
        driver = self._motion_key(nodes, link["driver"], "driver")
        follower = self._motion_key(nodes, link["follower"], "follower")
        if driver == follower:
            raise CadError("A motion cannot follow itself.")
        return Relation(name, driver, follower, self._rule(link, driver))

    def _closing(self, name: str, joint: dict[str, Any], nodes: dict[str, Any]) -> Closing:
        """The equation of a joint between two instances, from where they are now."""
        free = self._check_joint({k: v for k, v in joint.items() if k != "limits"})
        if given := sorted(set(free) & set(joint)):
            raise CadError(f"{given} is found by closing the loop, not given.",
                           "Remove it. `limits` may bound it.")  # fmt: skip
        if joint["type"] == "screw":
            raise CadError("A loop is not closed by a screw joint.",
                           "Hang the instance by the screw joint (add_instance), and close the"
                           " loop with another joint.")  # fmt: skip
        own, spots, other = {}, set(), set()
        for key in REFS:
            if key not in joint:
                continue
            ends = []
            for ref in joint[key]:
                inst, sep, rest = ref.partition(":")
                if not sep or inst not in nodes:
                    tops = [n for n in nodes if ":" not in n]
                    raise CadError(f"{key}: {ref!r} is not a face of an instance.",
                                   f"Write '<instance>:<face>'. Instances: {tops}.")  # fmt: skip
                path, _, face = self._leaf(nodes[inst].part, rest)
                ends.append((f"{inst}:{path}" if path else inst, face))
            spots.add(ends[0][0])
            other.add(ends[1][0])
            own[key] = [ends[0][1], joint[key][1]]
        if len(spots) > 1 or len({n.partition(":")[0] for n in other}) > 1:
            raise CadError(f"The faces of the joint are on several instances: {sorted(spots)} and"
                           f" {sorted(other)}.",
                           "All the first faces on one instance, all the second on another"
                           " one.")  # fmt: skip
        a, b = nodes[spots.pop()], nodes[sorted(other)[0]]
        if a.name == b.name:
            raise CadError(f"Both sides of the joint are on {a.name!r}.", "Join two instances.")
        target = self._join(a.name, a.part, a.step, {**joint, **own}, {}, nodes, a.model)
        slides = [target.along[k] for k in free if k not in TURNS]
        turning = [k for k in free if k in TURNS]
        turn = "all" if len(turning) == 3 else "axis" if turning else "none"
        gap = np.array(a.matrix()).reshape(4, 4).T @ np.linalg.inv(
            np.array(target.matrix()).reshape(4, 4).T
        )
        return Closing(name, self._chain(nodes, a.name), self._chain(nodes, b.name), gap,
                       target.center, turn, target.along.get("angle"), slides,
                       between=(a.name, b.name), sliding=tuple(k for k in free if k not in TURNS),
                       limits=joint.get("limits"))  # fmt: skip

    @staticmethod
    def _chain(nodes: dict[str, Any], name: str | None) -> list[Key]:
        """The motions that move an instance, the one nearest to the ground first."""
        out: list[Key] = []
        while name is not None:
            out = [(name, k) for k in nodes[name].along] + out
            name = nodes[name].on
        return out

    def _every_link(self, tops: list[Any]) -> list[tuple[str, dict[str, Any], str]]:
        """(name, link, step or group) of the steps, and of the groups in each instance."""
        out = [(c.args["name"], c.args, f"step {s}") for s, c in self._link_calls()]
        inner = {c.args["name"]: c.args["links"] for c in self._live_calls().values()
                 if c.tool == "create_group" and c.args.get("links")}  # fmt: skip
        if not inner:
            return out
        for n, q in self._nodes(tops).items():
            for i, link in enumerate(inner.get(q.part, []), 1):
                link = {
                    **link,
                    **{k: f"{n}:{link[k]}" for k in ("driver", "follower") if k in link},
                }
                if "joint" in link:
                    link["joint"] = {
                        k: [f"{n}:{x}" for x in v] if k in REFS else v
                        for k, v in link["joint"].items()
                    }
                out.append((f"{n}:{link.get('name', f'link_{i}')}", link, f"group {q.part!r}"))
        return out

    # ---- solving ----
    def _linkages(self, tops: list[Any]) -> list[tuple[Linkage, list[tuple[Any, dict]]]]:
        """Motions tied together, with the links that tie them."""
        links = self._every_link(tops)
        if not links:
            return []
        nodes = self._nodes(tops)
        ties: list[tuple[set[Key], Any, dict[str, Any]]] = []
        for name, link, where in links:
            try:
                if "joint" in link:
                    tie: Any = self._closing(name, link["joint"], nodes)
                else:
                    tie = self._relation(name, link, nodes)
                if link.get("driver") and "joint" in link:
                    self._has_motion(nodes, link["driver"], "driver")
            except CadError as e:
                raise CadError(f"The link {name!r} ({where}) does not hold: {e.cause}",
                               e.hint) from None  # fmt: skip
            ties.append((tie.keys, tie, link))
        led_by: dict[Key, str] = {}
        for _, tie, _ in ties:
            if isinstance(tie, Relation):
                if tie.follower in led_by:
                    raise CadError(f"{said(tie.follower)} already follows another motion, by"
                                   f" {led_by[tie.follower]!r}; {tie.name!r} cannot lead it too.",
                                   "Remove one of the links, or make this motion the driver of the"
                                   " other one.")  # fmt: skip
                led_by[tie.follower] = tie.name
        # those that share a motion are solved together
        sets: list[tuple[set[Key], list[tuple[Any, dict]]]] = []
        for keys, tie, link in ties:
            near = [s for s in sets if s[0] & keys]
            sets = [s for s in sets if not s[0] & keys]
            sets.append((keys.union(*(s[0] for s in near)),
                         [t for s in near for t in s[1]] + [(tie, link)]))  # fmt: skip
        places = [np.array(q.matrix())[12:15] for q in nodes.values()]
        size = max(10.0, float(np.ptp(places, axis=0).max()))
        out = []
        for keys, mine in sets:
            order = [(n, k) for n, q in nodes.items() for k in q.along if (n, k) in keys]
            led = [k for k in order if "formula" in nodes[k[0]].free[k[1]]]
            hold = {link["driver"] for tie, link in mine if "joint" in link and "driver" in link}
            first = [tie.follower for tie, _ in mine if isinstance(tie, Relation)]
            if hold:
                first += [k for k in reversed(order) if k[0] not in hold]
            closings = [tie for tie, _ in mine if isinstance(tie, Closing)]
            for c in closings:
                c.size = size
            screws = {(n, k): Screw(nodes[n].along[k], nodes[n].center if k in TURNS else None,
                                    nodes[n].pitch) for n, k in order}  # fmt: skip
            base = {(n, k): nodes[n].free[k]["value"] for n, k in order}
            relations = [tie for tie, _ in mine if isinstance(tie, Relation)]
            out.append((Linkage(order, base, screws, closings, relations, led, first), mine))
        return out

    def _solve_links(self, tops: list[Any]) -> list[Any]:
        """Put every instance where the loops and the linked motions want it."""
        self._links_now: list[dict[str, Any]] = []
        self._pose_now: dict[Key, tuple[float, float]] = {}
        linkages = self._linkages(tops)
        if not linkages:
            return tops
        nodes = self._nodes(tops)
        moved = {}
        for m, mine in linkages:
            q = self._solved(m, mine, nodes)
            for i, k in enumerate(m.keys):
                self._pose_now[k] = (float(m.base[i]), float(q[i]))
            moved |= {k: m.screws[k].by(q[i] - m.base[i]) for i, k in enumerate(m.keys)}
            for i in m.found:
                n, k = m.keys[i]
                free = {kk: v for kk, v in nodes[n].free[k].items() if kk != "value"}
                nodes[n].free = {
                    **nodes[n].free,
                    k: {"value": rnd(float(q[i]), 4), **free, "found": True},
                }
            self._links_now += self._links_said(m, mine, q)
        chains = {n: self._chain(nodes, n) for n in nodes}
        for n, q in nodes.items():
            d, before = np.eye(4), []
            for k in chains[n]:
                before.append(d)
                d = d @ moved.get(k, np.eye(4))
            self._displace(q, d, before[-len(q.along) :] if q.along else [])
        return tops

    @staticmethod
    def _displace(q: Any, d: np.ndarray, before: list[np.ndarray]) -> None:
        """before: what moves each of its own screws, the outermost first."""
        if q.center is not None:
            turning = [b for b, k in zip(before, q.along, strict=True) if k in TURNS] or [d]
            q.center = turning[0][:3, :3] @ q.center + turning[0][:3, 3]
        q.along = {k: b[:3, :3] @ v for b, (k, v) in zip(before, q.along.items(), strict=True)}
        q.rotation, q.shift = d[:3, :3] @ q.rotation, d[:3, :3] @ q.shift + d[:3, 3]

    def _solved(self, m: Linkage, mine: list[Any], nodes: dict[str, Any]) -> np.ndarray:
        names = " and ".join(repr(tie.name) for tie, _ in mine)
        target = {i: float(m.base[i]) for i in m.set}
        held = [self._pose.get(k) for k in m.keys]
        # where it was, unless a value to find was given again: then that says the side wanted
        start = m.base.copy()
        for i, h in enumerate(held):
            if h is not None and (i in m.set or abs(h[0] - m.base[i]) < 1e-9):
                start[i] = h[1]
        q, ok = m.correct(start)
        if not ok:
            for i, v in target.items():
                start[i] = v
            near = m.first_close(start)
            if near is None:
                self._cannot_close(m, mine, start, names)
            q = near
        for i, k in enumerate(m.keys):  # the short way round, if nothing counts the turns
            bounded = "limits" in nodes[k[0]].free[k[1]]
            if i in target and k[1] in TURNS and not m.relations and not bounded:
                q[i] += 360 * round((target[i] - q[i]) / 360)
        there, ok = m.follow(q, target)
        if not ok:
            p = there.copy()
            for i, v in target.items():
                p[i] = v
            p, ok = m.correct(p)
            if not ok:
                near = m.first_close(p)
                if near is None:
                    self._cannot_close(m, mine, there, names, target)
                p = near
            there = p
        self._within(m, there, nodes, names)
        return there

    @staticmethod
    def _cannot_close(m: Linkage, mine: list[Any], q: np.ndarray, names: str,
                      target: dict[int, float] | None = None) -> None:  # fmt: skip
        """Raise: impossible at these values, or whatever the values."""
        target = target if target is not None else {i: float(q[i]) for i in m.set}
        near, ok = m.correct(q, list(range(len(m.keys))), 200)
        if ok and target:
            now = ", ".join(f"{said(m.keys[i])} = {v:.6g}" for i, v in target.items())
            can = ", ".join(f"{said(m.keys[i])} = {near[i]:.2f}" for i in target)
            raise CadError(f"With {now}, {names} cannot close: the parts do not reach each other.",
                           f"Nearest position that closes: {can}. Change this value, or the"
                           " lengths.")  # fmt: skip
        moved = m.mover(near)
        worst = max(m.closings, key=lambda c: np.abs(c.errors(moved)).max(), default=None)
        if worst is None:
            raise CadError(f"{names}: the linked motions contradict each other.",
                           "Two links decide the same motion: remove one of them.")  # fmt: skip
        r, u = worst.left(moved)
        tilt = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
        if worst.turn == "axis":
            tilt = float(np.degrees(np.arccos(np.clip(r @ worst.axis @ worst.axis, -1, 1))))
        u = u - sum(((u @ s) * s for s in worst.slides), np.zeros(3))
        gap = float(np.linalg.norm(u))
        what = (
            [f"a gap of {gap:.4g} mm ([{', '.join(f'{x:.3g}' for x in u)}])"] if gap > 1e-4 else []
        )
        what += [f"an angle of {tilt:.3g} deg"] if tilt > 1e-3 and worst.turn != "all" else []
        nothing = "" if m.found else " Nothing in this loop can move to close it."
        raise CadError(
            f"{worst.name!r} cannot close, whatever the position: {' and '.join(what)} remains."
            + nothing,
            "The joints of the loop ask too much: the faces in contact must be in line and the axes"
            " parallel, for all the joints together. Fix the offsets or the parts, or take a joint"
            " that leaves more freedom (cylindrical, ball).",
        )

    def _within(self, m: Linkage, q: np.ndarray, nodes: dict[str, Any], names: str) -> None:
        if bad := self._beyond(m, q, nodes):
            raise CadError(f"{names}: to follow, {bad}.",
                           "Change the motion that drives, or these limits.")  # fmt: skip

    def _beyond(self, m: Linkage, q: np.ndarray, nodes: dict[str, Any]) -> str:
        """Which stop is passed, '' if none. Turns q by 360 degrees if that fits the limits."""
        counted = {k for r in m.relations for k in r.keys}
        for i in m.found:
            n, k = m.keys[i]
            limits = nodes[n].free[k].get("limits")
            if k in TURNS and (n, k) not in counted:
                middle = sum(limits) / 2 if limits else 0.0
                q[i] -= 360 * np.ceil((q[i] - middle - 180 - 1e-7) / 360)
            if limits and not limits[0] - 1e-3 <= q[i] <= limits[1] + 1e-3:
                return f"{said(m.keys[i])} would be {q[i]:.2f}, beyond its limits {limits}"
        for n in dict.fromkeys(k[0] for k in m.keys):
            if cone := nodes[n].cone:
                values = {k: v["value"] for k, v in nodes[n].free.items()}
                values |= {k: q[i] for i, (nn, k) in enumerate(m.keys) if nn == n}
                if (t := tilt_of(values, cone[0])) > cone[1] + 1e-3:
                    return f"{n} would tilt by {t:.2f}, beyond its limit {cone[1]:g}"
        moved = m.mover(q)
        for c in m.closings:
            if limits := c.limits:
                angle, slides = c.values(moved)
                for k, v in [("angle", angle), *zip(c.sliding, slides, strict=True)]:
                    if k in limits and not limits[k][0] - 1e-3 <= v <= limits[k][1] + 1e-3:
                        return f"the {k} of {c.name!r} would be {v:.2f}, beyond {limits[k]}"
        return ""

    @staticmethod
    def _links_said(m: Linkage, mine: list[Any], q: np.ndarray) -> list[dict[str, Any]]:
        moved, out = m.mover(q), []
        drives = [said(m.keys[i]) for i in m.set]
        for tie, _ in mine:
            row: dict[str, Any] = {"name": tie.name}
            if isinstance(tie, Closing):
                angle, slides = tie.values(moved)
                here = {} if angle is None else {"angle": rnd(angle, 3)}
                here |= {k: rnd(v, 3) for k, v in zip(tie.sliding, slides, strict=True)}
                row |= {"closes": list(tie.between), "free": here}
            else:
                row |= {"driver": said(tie.driver), "follower": said(tie.follower)}
            out.append({**row, "set": drives, "found": [said(m.keys[i]) for i in m.found]})
        if m.closings and not m.found:
            out[-1]["note"] = "Already true without it: it holds the parts, and moves nothing."
        elif not drives:
            out[-1]["note"] = "Nothing can move any more: the loop is rigid."
        return out

    def _keep_pose(self) -> None:
        self._pose = dict(getattr(self, "_pose_now", {}))

    # ---- moving one value ----
    def _drive(self, tops: list[Any], key: Key) -> Drive:
        for m, _ in self._linkages(tops):
            if key in m.at:
                return Drive(self, tops, key, m)
        return Drive(self, tops, key, None)


class Drive:
    """What moves, and how, when one value changes."""

    def __init__(self, tb: Any, tops: list[Any], key: Key, linkage: Linkage | None):
        self.tb, self.nodes, self.key, self.m = tb, tb._nodes(tops), key, linkage
        p = self.nodes[key[0]]
        self.now = p.free[key[1]]["value"]
        if linkage is None:
            self.keys = {key}
            turning = key[1] in TURNS
            self.screw = Screw(p.along[key[1]], p.center if turning else None, p.pitch)
            return
        self.i = linkage.at[key]
        self.now = float(linkage.base[self.i])
        # it may already be closed to a rounding: the values shown have 4 decimals
        q, _ = linkage.correct(linkage.base)
        self.seen: dict[float, np.ndarray | None] = {self.now: q}
        self.keys = {linkage.keys[j] for j in linkage.found} | {key}

    def at(self, value: float) -> np.ndarray | None:
        """The values of the linkage, None if it cannot get there."""
        if value not in self.seen:
            near = min((v for v, q in self.seen.items() if q is not None),
                       key=lambda v: abs(v - value))  # fmt: skip
            q, ok = self.m.follow(self.seen[near], {self.i: value})
            self.seen[value] = q if ok else None
        return self.seen[value]

    def fits(self, value: float) -> bool:
        if self.m is None:
            return True
        q = self.at(value)
        return q is not None and not self.tb._beyond(self.m, q.copy(), self.nodes)

    def reach(self, lo: float, hi: float) -> tuple[float, float]:
        """How far it can go from where it is, between lo and hi."""
        if self.m is None:
            return lo, hi
        out = []
        for end in (lo, hi):
            good = self.now
            while abs(end - good) > 1e-9:
                to = good + np.clip(end - good, -REACH, REACH)
                if not self.fits(float(to)):
                    bad = float(to)
                    for _ in range(10):
                        mid = (good + bad) / 2
                        good, bad = (mid, bad) if self.fits(mid) else (good, mid)
                    break
                good = float(to)
            out.append(good)
        return out[0], out[1]

    def chain(self, node: str) -> tuple[Key, ...]:
        """The motions that change, among those that carry a node: what has the same ones moves
        as one piece."""
        return tuple(k for k in self.tb._chain(self.nodes, node) if k in self.keys)

    def moved(self, chain: tuple[Key, ...], value: float) -> np.ndarray:
        if not chain:
            return np.eye(4)
        if self.m is None:
            return self.screw.by(value - self.now)
        return self.m.mover(self.at(value))(list(chain))

    def table(self, lo: float, hi: float) -> dict[str, Any]:
        """Values found for the 3D view, which draws them without the solver."""
        steps = max(2, int(np.ceil((hi - lo) / REACH)) + 1)
        at = [float(v) for v in np.linspace(lo, hi, steps)]
        rows = [self.at(v) for v in at]
        follow: dict[str, dict[str, list[float]]] = {}
        for j in self.m.found:
            n, k = self.m.keys[j]
            follow.setdefault(n, {})[k] = [round(float(q[j]), 4) for q in rows]
        return {"at": at, "follow": follow}


__all__ = ["LINKS", "REFS", "TURNS", "Drive", "LoopOps", "tilt_of"]
