"""The wires in the object: kinds of wires, way around the parts, shape, length, and what happens
when something moves.

The language model (or the user) chooses the kind of wire, its length or its slack, and the places
it must pass through; everything else is computed here. The geometry is in wire_path.py. Mixed
into CadToolbox (see tools.py).
"""

from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Any

import numpy as np
from build123d import Box, Cylinder, Plane, Pos, Vertex
from scipy.spatial import cKDTree

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.circuit_check import Told
from ingeniforge.mcp_server.loops import TURNS
from ingeniforge.mcp_server.wire_path import (
    FAN,
    Grid,
    Group,
    Scene,
    Strand,
    _lead,
    length_of,
    put,
    resample,
    rounded,
    settled,
    sharpest,
    surface_points,
    tightest,
)

SIZES = (100, 150, 200, 300)  # mm: jumpers sold everywhere
GENDERS = ("male-male", "male-female", "female-male", "female-female")
SLACK = {"free": 1.1, "tidy": 1.03}  # a wire is never at its shortest
CURVE = {"wire": 3, "jumper": 3, "cable": 6}  # times the outside diameter: radius of the curves
SQUARE_BEND = 1.5  # the same for the corners of a tidy wire, bent with pliers
TOO_TIGHT = 0.5  # of it: below, it is told
AIR = 1.6  # price of a cell away from the parts
TIP = 1.8  # mm: largest side of the end of a pin
OFF = 0.6  # mm: farther, a pin is not on its part
ON_A_PIN = 1.2  # mm: nearer, a place given is for this pin (2.54 mm between two)
SHARE = 6.0  # mm from a pin that two wires share, where their ways may meet
TRIES = 4  # to take shorter ways
ROUNDS = 7  # to take tidy wires out of each other
BUNCH = 6.0  # mm around a hole
SPARE = 30  # mm too long, before a tidy wire has to make a loop
MARGIN = {"jumper": 10, "wire": 20, "cable": 10}  # mm more, for the ends
ROUND = 10  # mm
LEAD = {"jumper": 8.0, "wire": 3.0, "cable": 6.0}  # mm straight out of a pin
BEND = 10  # times the outside diameter: usual advice for a wire that moves
POSES = 9  # along a motion
DETOUR = 1.5  # times the straight line: longer, a wire goes far around
CUT = 12.0  # mm of wire that a hole has to save
PER_LAYER = 10  # wires side by side under a board
JOINT = 1.0  # mm: a soldered wire may turn right after it
FULL = 0.93  # of its length: below, the wire does not fit
SHORT = 6  # cells of the grid: a piece this short, with no surface on it, goes straight
INSIDE = 10.0  # mm: how far to look for the surface around a point, to know if it is inside
FOLLOW = 40.0  # mm: a point given as [x, y, z] moves with the part nearest to it, this near


HOUSING = 3.7  # mm: hole that lets the end of a jumper through (2.54 mm square, in diagonal)


def packed(count: int, size: float) -> np.ndarray:
    """Middles of round wires held together, the closest to the middle first: (count, 2)."""
    if count == 1:
        return np.zeros((1, 2))
    if count < 6:  # a ring
        a = 2 * np.pi * np.arange(count) / count
        return np.stack([np.cos(a), np.sin(a)], axis=1) * size / (2 * np.sin(np.pi / count))
    k = np.arange(-count, count + 1) if count < 40 else np.arange(-40, 41)
    x, y = (v.ravel() for v in np.meshgrid(k, k))
    p = np.stack([x + y / 2, y * np.sqrt(3) / 2], axis=1) * size
    return p[np.argsort(np.round(np.hypot(*p.T), 6), kind="stable")][:count]


def words_of(wire: dict[str, Any], kind: str) -> set[str]:
    """What a wire can be called in the filter of a zone."""
    a, b = wire["from"], wire["to"]
    out = {kind, wire["type"], a, b, a.partition(".")[0], b.partition(".")[0],
           f"{a} - {b}", f"{b} - {a}"}  # fmt: skip
    return out | ({wire["group"]} if "group" in wire else set())


def outside(section: str | None, kind: str) -> float:
    """Outside diameter of a wire, estimated from its copper: mm."""
    text = (section or "").replace(",", ".")
    if m := re.search(r"AWG\s*(\d+)", text, re.I):
        copper = 0.127 * 92 ** ((36 - int(m[1])) / 39)
    elif m := re.search(r"(\d+(?:\.\d+)?)\s*mm", text):
        copper = math.sqrt(4 * float(m[1]) / math.pi)
    else:
        copper = 0.5 if kind != "cable" else 2.5
    return min(1.15 * copper + 0.8, 12.0)


class RouteOps:
    """Mixin for CadToolbox (reads self._circuit; keeps the last result in self._routed)."""

    def _wire(self, wire: dict[str, Any]) -> dict[str, Any]:
        """A wire with the choices made for all of them. Tidy is for wires that can be bent before
        their two components are put in the object: as a default, it is only for those."""
        usual = self._circuit.get("defaults", {})
        out = {"type": "wire", **usual, **wire}
        asked = wire.get("style", "auto")
        if asked == "auto":
            bent = out["type"] == "wire" and usual.get("style") != "free" and self._together(wire)
            asked = "tidy" if bent else "free"
        return {**out, "style": asked}

    def _bases(self, name: str) -> set[str]:
        """What a component is fixed to before it goes in the object: itself, its board, the group
        that holds it."""
        parts = self._circuit["components"]
        c = parts[name]
        out = {c.get("instance"), c.get("mounted_on")}
        if c.get("mounted_on") in parts:
            out.add(parts[c["mounted_on"]].get("instance"))
        out |= {x.partition("/")[0] for x in list(out) if x and "/" in x}
        return out - {None}

    def _together(self, wire: dict[str, Any]) -> bool:
        a, b = (wire[k].partition(".")[0] for k in ("from", "to"))
        return a == b or bool(self._bases(a) & self._bases(b))

    def _place_of(self, nodes: dict[str, Any], place: Any, at: Any) -> tuple[Any, Any]:
        """The instance that holds a pin, and its place there. 'socket_1:tails.3.bottom' is on
        another instance than the component: the socket it is plugged in."""
        if not isinstance(at, str) or ":" not in at:
            return place, at
        name = max((n for n in nodes if at.startswith(f"{n}:")), key=len, default=None)
        if name is None:
            raise CadError(f"{at!r} is not on an instance.", f"Instances: {list(nodes)}.")
        return nodes[name], at[len(name) + 1 :]

    # ---- ends of pins ----
    def _tips(self, q: Any) -> list[tuple[np.ndarray, str]]:
        """The small flat faces of an instance, as at the end of a pin: (where, name)."""
        out, names = [], self._names(q.model)
        for i, f in enumerate(self._shape(q.model).faces()):
            b = f.bounding_box()
            size = sorted(tuple(b.size))
            if size[0] < 1e-3 and size[2] <= TIP:
                p = q.rotation @ np.array(tuple(b.center())) + q.shift
                out.append((p, names.face_names[i]))
        return out

    def _row(
        self, nodes: dict[str, Any], instance: str | None, row: dict[str, Any]
    ) -> dict[str, Any]:
        """Places of pins in a line at a regular pitch: {pin: at}. Each is put on the end of a pin
        of the model if there is one there."""
        place = nodes.get(instance)
        if place is None:
            raise CadError("`rows` needs the `instance` of the component.")
        names, spots = row["pins"], []
        for end in ("first", "last"):
            if end in row:
                q, at = self._place_of(nodes, place, row[end])
                spots.append((q, self._pin_point(q, at)))
        (q, start), n = spots[0], len(names)
        if len(spots) == 2:
            step = (spots[1][1] - start) / max(n - 1, 1)
        elif "along" in row:
            way = "XYZ".index(row["along"][1])
            step = place.rotation[:, way] * float(row["along"][0] + "1") * row.get("pitch", 2.54)
        else:
            raise CadError("A row needs `last`, or `along` ('+Y') with its `pitch`.")
        own = isinstance(row["first"], str)
        near = [q] if own else [x for x in nodes.values() if x.part not in self._groups()]
        tips = [(p, x, f) for x in near for p, f in self._tips(x)]
        out = {}
        for k, pin in enumerate(names):
            if pin is None:
                continue
            p = start + step * k
            d, i = min(((float(np.linalg.norm(t[0] - p)), i) for i, t in enumerate(tips)),
                       default=(np.inf, 0))  # fmt: skip
            if d < ON_A_PIN:
                _, x, face = tips[i]
                out[pin] = face if x.name == place.name else f"{x.name}:{face}"
            else:
                local = place.rotation.T @ (p - place.shift)
                out[pin] = [round(float(v), 3) for v in local]
        return out

    def _off_the_part(self, nodes: dict[str, Any], p: np.ndarray) -> tuple[float, str] | None:
        """A pin given by its coordinates that is not on a part: how far, and the end of a pin
        near it."""
        near, tips = np.inf, []
        for q in nodes.values():
            if q.part in self._groups():
                continue
            b = self._shape(q.model).bounding_box()
            local = q.rotation.T @ (p - q.shift)
            if (local < np.array(tuple(b.min)) - 3).any() or (
                local > np.array(tuple(b.max)) + 3).any():  # fmt: skip
                continue
            near = min(near, Vertex(*local).distance_to(self._shape(q.model)))
            tips += [(float(np.linalg.norm(t - p)), f"{q.name}:{f}") for t, f in self._tips(q)]
        if near <= OFF:
            return None
        d, name = min(tips, default=(np.inf, ""))
        return near, name if d < 3 else ""

    # ---- the object ----
    def _wire_groups(self, nodes: dict[str, Any]) -> tuple[list[Group], list[tuple]]:
        """Surfaces, by what moves them."""
        found: dict[tuple, list] = {}
        for q in nodes.values():
            if q.part in self._groups():
                continue
            p, n = surface_points(self._shape(q.model))
            found.setdefault(tuple(self._chain(nodes, q.name)), []).append(
                (q.name, p @ q.rotation.T + q.shift, n @ q.rotation.T)
            )
        groups = []
        for mine in found.values():
            groups.append(Group(np.concatenate([p for _, p, _ in mine]),
                                np.concatenate([n for *_, n in mine]),
                                np.concatenate([np.full(len(p), i)
                                                for i, (_, p, _) in enumerate(mine)]),
                                [name for name, *_ in mine]))  # fmt: skip
        return groups, list(found)

    def _pin_normal(self, place: Any, at: str | list[float]) -> np.ndarray | None:
        """The way a wire leaves a flat face."""
        if not isinstance(at, str):
            return None
        path, part, face = self._leaf(place.part, at)
        q = place.inside[path] if path else place
        faces = self._shape(q.model).faces()
        mine = [faces[i] for i in self._names(q.model).find_faces(face)]
        if any(f.geom_type.name != "PLANE" for f in mine):
            return None
        return q.rotation @ np.array(tuple(mine[0].normal_at()))

    def _hole(self, nodes: dict[str, Any], at: str | list[float]) -> np.ndarray | None:
        """Half the depth of a hole that a wire goes through, along its axis."""
        if not isinstance(at, str):
            return None
        name = max((n for n in nodes if at.startswith(f"{n}:")), key=len)
        path, part, face = self._leaf(nodes[name].part, at[len(name) + 1 :])
        q = nodes[name].inside[path] if path else nodes[name]
        faces = self._shape(q.model).faces()
        mine = [faces[i] for i in self._names(q.model).find_faces(face)]
        if any(f.geom_type.name != "CYLINDER" for f in mine):
            return None
        axis = np.array(tuple(mine[0].axis_of_rotation.direction))
        along = np.array([tuple(v.center()) for f in mine for v in f.vertices()]) @ axis
        return q.rotation @ axis * (float(np.ptp(along)) / 2 + 2)

    def _hole_radius(self, nodes: dict[str, Any], at: str) -> float:
        name = max((n for n in nodes if at.startswith(f"{n}:")), key=len)
        path, part, face = self._leaf(nodes[name].part, at[len(name) + 1 :])
        q = nodes[name].inside[path] if path else nodes[name]
        faces = self._shape(q.model).faces()
        return min(faces[i].radius for i in self._names(q.model).find_faces(face))

    # ---- places kept free of wires ----
    def _zone_shape(self, z: dict[str, Any]) -> Any:
        if "box" in z:
            lo, hi = (np.array(z["box"][k], float) for k in ("min", "max"))
            return Pos(*((lo + hi) / 2)) * Box(*(hi - lo))
        a, b = (np.array(z["cylinder"][k], float) for k in ("from", "to"))
        long = float(np.linalg.norm(b - a))
        plane = Plane(origin=tuple((a + b) / 2), z_dir=tuple(b - a))
        return plane.location * Cylinder(z["cylinder"]["radius"], long)

    def _zones(self, nodes: dict[str, Any]) -> dict[str, tuple[Group, str | None]]:
        """The surface of each zone, as if it were a part, and what it follows."""
        out = {}
        for name, z in self._circuit.get("keep_out", {}).items():
            q = nodes.get(z.get("on"))
            p, n = surface_points(self._zone_shape(z))
            if q is not None:
                p, n = p @ q.rotation.T + q.shift, n @ q.rotation.T
            out[name] = Group(p, n, np.zeros(len(p), int), [f"keep_out {name!r}"]), z.get("on")
        return out

    def _kept_out(self, wire: dict[str, Any], kind: str) -> frozenset[str]:
        """The zones that a wire must not enter."""
        mine = words_of(self._wire(wire), kind)
        return frozenset(
            name for name, z in self._circuit.get("keep_out", {}).items()
            if ("wires" not in z or mine & {*z["wires"]}) and not mine & {*z.get("except", [])}
        )  # fmt: skip

    # ---- the wires ----
    def _routes(self, nodes: dict[str, Any], runs: list[dict[str, Any]], kinds: list[str],
                quick: bool = False) -> list[dict[str, Any]]:  # fmt: skip
        """For each wire: shape, length, problems. runs: from _wire_run. kinds: signal,
        supply... quick: those found before
        if the wires and their ends have not changed, even if a part has."""
        wires = [self._wire(w) for w in self._circuit["wires"]]
        out = [self._kept_out(w, k) for w, k in zip(self._circuit["wires"], kinds, strict=True)]
        pins = {n: (c.get("pins"), c.get("like")) for n, c in self._circuit["components"].items()}
        key = (repr((wires, self._circuit.get("keep_out"), [sorted(x) for x in out], pins,
                     [(k, m.get("status")) for k, m in self._materials.items()])),
               repr(runs),
               tuple((n, id(self._shape(q.model)), q.rotation.tobytes(), q.shift.tobytes(),
                      repr(q.free)) for n, q in nodes.items()
                     if q.part not in self._groups()))  # fmt: skip
        held = self._routed
        self._routes_old = bool(quick and held and held[0][:2] == key[:2] and held[0] != key)
        if held is None or (held[0] != key and not self._routes_old):
            kept = [self._shape(q.model) for q in nodes.values() if q.part not in self._groups()]
            router = Router(self, nodes, wires, runs, out)
            self._routed = (key, router.all(), kept)
            self._wire_changes = router.changes()
        return self._routed[1]


class Router:
    """One computation, for all the wires."""

    def __init__(self, tb: Any, nodes: dict[str, Any], wires: list[dict], runs: list[dict],
                 out: list[frozenset[str]]):  # fmt: skip
        self.tb, self.nodes, self.wires, self.out = tb, nodes, wires, out
        self.groups, self.chains = tb._wire_groups(nodes)
        self.zones = tb._zones(nodes) if any(out) else {}
        self.around = np.concatenate([g.points for g, _ in self.zones.values()]) if (
            self.zones) else None  # fmt: skip
        self.rest = Scene(self.groups)
        self.scenes = {frozenset(): self.rest}
        self.rows: list[dict[str, Any]] = [{"problems": []} for _ in wires]
        self.drawn = [i for i, r in enumerate(runs) if "path" in r]
        self.runs = runs
        self.radius = {i: outside(wires[i].get("section"), wires[i]["type"]) / 2
                       for i in self.drawn}  # fmt: skip
        self.holes: list[dict[str, Any]] = []
        self.ends, self.via, self.told = {}, {}, set()
        self.narrow: dict[int, set[str]] = {}  # holes told as too small
        self.pins: dict[str, dict[str, np.ndarray]] = {}
        for i in self.drawn:
            self._prepare(i)
        self._share_holes()
        self._share_points()
        self._hold_free_points()

    def _scene(self, out: frozenset[str]) -> Scene:
        """The parts, and the zones that this wire must not enter."""
        if out not in self.scenes:
            self.scenes[out] = Scene([*self.groups, *(self.zones[z][0] for z in sorted(out))])
        return self.scenes[out]

    def _by_zones(self, which: Any) -> dict[frozenset[str], list[int]]:
        found: dict[frozenset[str], list[int]] = {}
        for i in which:
            found.setdefault(self.out[i], []).append(i)
        return found

    def _places(self, name: str) -> dict[str, np.ndarray]:
        """Where the pins of a component are."""
        from ingeniforge.mcp_server.circuit import pins_of

        if name not in self.pins:
            tb, parts = self.tb, self.tb._circuit["components"]
            found, place = {}, self.nodes[parts[name]["instance"]]
            for p, pin in pins_of(parts, name).items():
                if "at" in pin:
                    try:
                        found[p] = tb._pin_point(*tb._place_of(self.nodes, place, pin["at"]))
                    except (CadError, KeyError):
                        continue  # told by check_circuit
            self.pins[name] = found
        return self.pins[name]

    def _ways(self, p: np.ndarray, name: str, normal: np.ndarray | None) -> list[np.ndarray]:
        """Directions in which a wire may leave a pin, never towards the pins next to it."""
        sides = [np.array(v, float) for v in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                              (0, -1, 0), (0, 0, -1))]  # fmt: skip
        ways = ([normal] if normal is not None else []) + [
            d for d in sides if normal is None or d @ normal < 0.99]  # fmt: skip
        others = np.array([x for x in self._places(name).values()
                           if np.linalg.norm(x - p) > 0.8]).reshape(-1, 3) - p  # fmt: skip

        def toward(d: np.ndarray) -> bool:
            along = others @ d
            aside = np.linalg.norm(others - along[:, None] * d, axis=1)
            return bool(((along > 0.8) & (along < 12) & (aside < 1.2)).any())

        return [d for d in ways if not toward(d)] or ways

    def said(self, i: int, en: str, fr: str) -> None:
        w = self.wires[i]
        self.rows[i]["problems"].append(
            Told(f"{w['from']} - {w['to']}: {en}", f"Fil {w['from']} → {w['to']} : {fr}")
        )

    def _prepare(self, i: int) -> None:
        from ingeniforge.mcp_server.circuit import pins_of

        w, path, tb = self.wires[i], self.runs[i]["path"], self.tb
        parts, mine = tb._circuit["components"], []
        for end, spot in ((w["from"], path[0]), (w["to"], path[-1])):
            name, _, pin = end.partition(".")
            given = pins_of(parts, name)[pin]
            at, p = given.get("at"), np.array(spot["at"])
            holder = self.nodes[spot["on"]]
            normal = None if at is None else tb._pin_normal(*tb._place_of(self.nodes, holder, at))
            ways = self._ways(p, name, normal)
            if out := given.get("out"):
                ways = [holder.rotation[:, "XYZ".index(out[1])] * float(out[0] + "1")]
            first = bool(out) or (normal is not None and ways[0] is normal)
            way, far, walls = self.rest.way_out(p, self.radius[i] + 0.05, ways, first,
                                                LEAD[w["type"]])  # fmt: skip
            if walls and normal is not None:  # the bottom of a slot: it lies on it, and goes out
                lies = p + normal * (self.radius[i] + 0.1)
                aside = [d for d in (ways if out else self._ways(p, name, None))
                         if abs(d @ normal) < 0.3]  # fmt: skip
                if aside:
                    found = self.rest.way_out(lies, 0.7 * self.radius[i], aside, bool(out),
                                              LEAD[w["type"]])  # fmt: skip
                    if not found[2]:
                        p, (way, far, walls) = lies, found
            if isinstance(at, list) and end not in self.told and (
                off := tb._off_the_part(self.nodes, p)):  # fmt: skip
                self.told.add(end)
                self.rows[i].setdefault("pins", []).append(
                    f"{end}: `at` is {off[0]:.1f} mm away from any part."
                    + (f" The end of a pin near it: {off[1]!r}." if off[1] else "")
                )
            if walls and at is not None and end not in self.told:
                self.told.add(end)
                own = [n for n in walls if n == spot["on"] or n.startswith(f"{spot['on']}:")]
                self.said(i, f"no room to plug it at {end}, on {spot['on']}: all around are"
                             f" {walls}." + (" Is `at` inside the component?" if own else ""),
                          f"pas la place de le brancher en {end}, à cause de"
                          f" {', '.join(walls)}.")  # fmt: skip
            mine.append((p, way, far, spot["on"]))
        self.ends[i] = mine
        self.via[i] = [(np.array(p["at"]), tb._hole(self.nodes, at), p["on"])
                       for p, at in zip(path[1:-1], w.get("via", []), strict=True)]  # fmt: skip

    def _share_holes(self) -> None:
        """Wires through the same hole: side by side, if it is wide enough."""
        uses: dict[str, list[tuple[int, int]]] = {}
        for i in self.drawn:
            for k, at in enumerate(self.wires[i].get("via", [])):
                if isinstance(at, str) and self.via[i][k][1] is not None:
                    uses.setdefault(at, []).append((i, k))
        for at, mine in uses.items():
            size = 2 * max(self.radius[i] for i, _ in mine) * 1.05
            spots = packed(len(mine), size)
            need = 2 * float(np.hypot(*spots.T).max()) + size
            if any(self.wires[i]["type"] == "jumper" for i, _ in mine):
                need = max(need, HOUSING)
            p, half, on = self.via[mine[0][0]][mine[0][1]]
            hole = 2 * self.tb._hole_radius(self.nodes, at)
            if hole < need:
                many = len(mine)
                for i, _ in mine:
                    self.narrow.setdefault(i, set()).add(on)
                self.said(mine[0][0], f"{at} is {hole:g} mm wide and {many} wire(s) go through it:"
                                      f" {need:.1f} mm at least (more for their connectors).",
                          f"le trou {at} fait {hole:g} mm pour {many} fil{'s' * (many > 1)} : il"
                          f" faut au moins {need:.1f} mm, plus si un connecteur doit"
                          " passer.")  # fmt: skip
                spots = spots * max(0.0, (hole - size) / max(need - size, 1e-9))
            axis = half / np.linalg.norm(half)
            x = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
            x /= np.linalg.norm(x)
            y = np.cross(axis, x)
            # each on the side where its end is, so that they do not cross
            order = np.argsort([float(self.ends[i][0][0] @ x) for i, _ in mine], kind="stable")
            for (i, k), (u, v) in zip([mine[n] for n in order], spots[np.argsort(spots[:, 0])],
                                      strict=True):  # fmt: skip
                self.via[i][k] = (p + u * x + v * y, half, on)

    def _share_points(self) -> None:
        """Wires through the same point: side by side, like a ribbon, in the order of their ends;
        in a bunch if there is no room for that."""
        uses: dict[tuple, list[tuple[int, int]]] = {}
        for i in self.drawn:
            for k, at in enumerate(self.wires[i].get("via", [])):
                if not isinstance(at, str):
                    uses.setdefault(tuple(at), []).append((i, k))
        for at, mine in uses.items():
            if len(mine) < 2:
                continue
            p, befores, afters = np.array(at, float), [], []
            for i, k in mine:
                line = [self.ends[i][0][0], *(np.array(v[0]) for v in self.via[i]),
                        self.ends[i][1][0]]  # fmt: skip
                befores.append(line[k])
                afters.append(line[k + 2])
            way = np.mean(afters, axis=0) - np.mean(befores, axis=0)
            way /= max(float(np.linalg.norm(way)), 1e-9)
            size = 2 * max(self.radius[i] for i, _ in mine) * 1.1
            row = (np.arange(len(mine)) - (len(mine) - 1) / 2) * size
            sides = [x / np.linalg.norm(x) for e in np.eye(3)[[2, 0, 1]]
                     if np.linalg.norm(x := np.cross(way, e)) > 0.3]  # fmt: skip

            def fits(q: np.ndarray, size: float = size) -> bool:
                return not np.isfinite(self.rest.near(q, size / 2)[0]).any()

            side = next((s for s in sides if fits(p + row[:, None] * s)), None)
            if side is not None:
                spots = p + row[:, None] * side
            else:
                side, flat = sides[0], packed(len(mine), size)
                flat = flat[np.argsort(flat[:, 0], kind="stable")]
                spots = p + flat[:, :1] * side + flat[:, 1:] * np.cross(way, side)
            where = (np.array(befores) + np.array(afters)) @ side
            for n, spot in zip(np.argsort(where, kind="stable"), spots, strict=True):
                i, k = mine[n]
                self.via[i][k] = (spot, None, None)

    def _hold_free_points(self) -> None:
        """A point given as [x, y, z] follows the part nearest to it, so that it moves with the
        arm that it is in. Fixed in the room, it would make every wire through a motion fail."""
        for i in self.drawn:
            self.via[i] = [(p, half, on or self._nearest(p)) for p, half, on in self.via[i]]

    def _nearest(self, p: np.ndarray) -> str | None:
        """The instance nearest to a point, FOLLOW mm at most."""
        best, name = FOLLOW, None
        for g in self.groups:
            d, k = g.tree.query(p, distance_upper_bound=best)
            if d < best:
                best, name = float(d), g.names[g.owner[k]]
        return name

    def _chain_of(self, on: str | None) -> tuple:
        return tuple(self.tb._chain(self.nodes, on)) if on else ()

    # ---- one position ----
    def _tunnels(self, move: Any, which: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for i in which:
            for p, way, far, on in self.ends[i]:
                m = move(on)
                out.append((put(m, p), put(m, p + way * far)))
            for p, half, on in self.via[i]:
                if half is not None:
                    m = move(on)
                    out.append((put(m, p - half), put(m, p + half)))
        return out

    def _tight(self, scene: Scene, move: Any, i: int, grid: Any, find: Any = None
               ) -> tuple[np.ndarray, bool]:  # fmt: skip
        """The shortest way of a wire, and whether there is one. find: another way to go from a
        point to the next."""
        tips = []
        for p, way, far, on in self.ends[i]:
            tips.append((put(move(on), p), put(move(on), p + way * far)))
        stops = [tips[0][1]]
        for p, half, on in self.via[i]:
            m = move(on)
            if half is None:
                stops.append(put(m, p))
                continue
            a, b = put(m, p - half), put(m, p + half)
            if np.linalg.norm(a - stops[-1]) > np.linalg.norm(b - stops[-1]):
                a, b = b, a
            stops += [a, b]
        stops.append(tips[1][1])
        line, found = [tips[0][0][None]], True
        for k, (a, b) in enumerate(zip(stops, stops[1:], strict=False)):
            short = float(np.linalg.norm(b - a)) <= SHORT * grid.h
            way = None if short else (find or grid.way)(a, b)
            if way is None and self._straight(scene, a, b):
                way = np.array([a, b])
            elif way is None and short:
                way = (find or grid.way)(a, b)
            found = found and way is not None
            way = np.array([a, b]) if way is None else way
            line.append(way if k == 0 else way[1:])
        line.append(tips[1][0][None])
        return np.concatenate(line), found

    @staticmethod
    def _straight(scene: Scene, a: np.ndarray, b: np.ndarray) -> bool:
        """A piece that goes through no surface, and not inside a part: straight. The cells of the
        grid can be too big to see such a way (a channel a few mm wide in a large object)."""
        if scene.crossed(np.array([a, b])):
            return False
        p = np.array([a, (a + b) / 2, b])
        d, at, n, _ = scene.near(p, INSIDE)
        return not (np.isfinite(d) & (np.einsum("ij,ij->i", p - at, n) < 0)).any()

    def _shut_in(self, i: int) -> tuple[str, str] | None:
        """A pin of this wire that is inside a zone where it must not go."""
        for k, end in enumerate(("from", "to")):
            p = self.ends[i][k][0]
            for name in sorted(self.out[i]):
                z = self.tb._circuit["keep_out"][name]
                q = self.nodes.get(z.get("on"))
                x = p if q is None else q.rotation.T @ (p - q.shift)
                if self.tb._zone_shape(z).is_inside(tuple(x)):
                    return self.wires[i][end], name
        return None

    def _leads(self, i: int) -> tuple[float, float]:
        return self.ends[i][0][2], self.ends[i][1][2]

    def _stiff(self, i: int) -> tuple[float, float]:
        """What stays straight at each end: the housing of a jumper, the joint of a cut wire."""
        a, b = self._leads(i)
        return (min(a, JOINT), min(b, JOINT)) if self.wires[i]["type"] == "wire" else (a, b)

    def _bend(self, i: int) -> float:
        """Smallest radius of its curves, less between two pins side by side."""
        w = self.wires[i]
        apart = float(np.linalg.norm(self.ends[i][0][0] - self.ends[i][1][0]))
        times = SQUARE_BEND if w["style"] == "tidy" else CURVE[w["type"]]
        return min(2 * self.radius[i] * times, max(0.5 * apart, self.radius[i]))

    def _real(self, i: int) -> bool:
        """Its whole length is in the object, slack included: it is not cut on the spot."""
        w, ends = self.wires[i], self.ends[i]
        return w["style"] != "tidy" and ("length" in w or w["type"] == "jumper"
            or self._chain_of(ends[0][3]) != self._chain_of(ends[1][3]))  # fmt: skip

    def _shapes(self, scene_of: Any, move: Any, tight: dict[int, np.ndarray],
                lengths: dict[int, float]) -> dict[int, np.ndarray]:  # fmt: skip
        strands = [
            Strand(
                tight[i],
                self.radius[i],
                self._bend(i),
                self._stiff(i),
                lengths[i] if self._real(i) else None,
                [put(move(on), p) for p, _, on in self.via[i]],
                self.wires[i]["style"] == "tidy",
            )
            for i in tight
        ]
        got = settled(strands, [scene_of(self.out[i]) for i in tight])
        return dict(zip(tight, got, strict=True))

    def _faults(self, shapes: dict[int, np.ndarray]) -> dict[int, float]:
        """Wires that touch, go in a part or bend too much, and by how much."""
        out: dict[int, float] = {}
        for i, j, x in self._touching(shapes, 0.85, FAN):
            for k in (i, j):
                out[k] = out.get(k, 0) + len(x)
        for i, p in shapes.items():
            bad = 20 * len(self._scene(self.out[i]).crossed(p[~_lead(p, self._leads(i))]))
            bad += 10 * (sharpest(p)[0] < TOO_TIGHT * self._bend(i))
            if bad:
                out[i] = out.get(i, 0) + bad
        return out

    def _shorter(self, still: Any, ways: dict[int, np.ndarray], alone: dict[int, np.ndarray],
                 lengths: dict[int, float]) -> dict[int, np.ndarray]:  # fmt: skip
        """The shapes. Wires kept out of each other on a coarse grid may go far around: each one
        that does is tried on the way it would have alone, and stays there if there is room."""
        ways = dict(ways)
        shapes = self._shapes(self._scene, still, ways, lengths)
        faults = self._faults(shapes)
        tidy = {i for i in ways if self.wires[i]["style"] == "tidy"}
        tried: set[int] = set()
        for _ in range(TRIES):
            far = [i for i in ways if i not in tried and self.rows[i]["routed"]
                   and (i in faults or length_of(shapes[i]) > 1.2 * length_of(alone[i]) + 4)
                   and length_of(ways[i]) > length_of(alone[i]) + 1]  # fmt: skip
            if not far:
                break
            new = ways | {
                i: self._rounded(i, alone[i], self._bend(i)) if i in tidy else alone[i] for i in far
            }
            got = self._shapes(self._scene, still, new, lengths)
            bad = self._faults(got)
            back = [i for i in far if bad.get(i, 0) > faults.get(i, 0)]
            if back and len(back) < len(far):
                new |= {i: ways[i] for i in back}
                got = self._shapes(self._scene, still, new, lengths)
                bad = self._faults(got)
            tried |= set(back) or set(far)
            if sum(bad.values()) <= sum(faults.values()):
                ways, shapes, faults = new, got, bad
        for _ in range(2):  # once more from there, for those left
            if not faults:
                break
            got = self._shapes(self._scene, still, shapes, lengths)
            bad = self._faults(got)
            if sum(bad.values()) < sum(faults.values()):
                shapes, faults = got, bad
        return shapes

    # ---- wires next to each other ----
    def _bunches(self) -> np.ndarray:
        """Places where wires are held together: holes that they go through."""
        out = [p + s * half for i in self.drawn for p, half, _ in self.via[i] if half is not None
               for s in np.linspace(-1, 1, 9)]  # fmt: skip
        return np.array(out).reshape(-1, 3)

    def _meet(self, i: int, j: int) -> np.ndarray:
        """Where two wires may touch: the pins that they share, the holes."""
        ends = [p for p, *_ in self.ends[i] for q, *_ in self.ends[j]
                if np.linalg.norm(p - q) < 1.0]  # fmt: skip
        return np.array(ends).reshape(-1, 3)

    def _touching(self, lines: dict[int, np.ndarray], part: float,
                  share: float = SHARE) -> list[tuple[int, int, np.ndarray]]:  # fmt: skip
        """Pairs of wires closer than `part` of the space they need, and where."""
        points = {i: resample(p, step=0.5) for i, p in lines.items()}
        trees = {i: cKDTree(p) for i, p in points.items()}
        lows = {i: p.min(axis=0) - 2 * self.radius[i] for i, p in points.items()}
        highs = {i: p.max(axis=0) + 2 * self.radius[i] for i, p in points.items()}
        holes, out = self._bunches(), []
        for i, j in combinations(points, 2):
            if (lows[i] > highs[j]).any() or (lows[j] > highs[i]).any():
                continue
            d, _ = trees[j].query(points[i])
            near = points[i][d < part * (self.radius[i] + self.radius[j])]
            at_pin = share if share == SHARE else share + max(*self._leads(i), *self._leads(j))
            for apart, spots in ((at_pin, self._meet(i, j)), (min(BUNCH, at_pin), holes)):
                if len(near) and len(spots):
                    near = near[cKDTree(spots).query(near)[0] > apart]
            if len(near):
                out.append((i, j, near))
        return out

    def _untangled(self, grids: dict[frozenset[str], Any], still: Any,
                   tight: dict[int, np.ndarray]) -> dict[int, np.ndarray]:  # fmt: skip
        """Ways that keep the wires out of each other, the shortest first. A wire may first go
        through another, at a price that rises at each round, until each has found its own place:
        those that arrive first do not close the way of the next ones."""
        which = [i for i in self.drawn if self.rows[i]["routed"]]
        tidy = {i for i in which if self.wires[i]["style"] == "tidy"}
        for i in sorted(tidy):
            if self._chain_of(self.ends[i][0][3]) != self._chain_of(self.ends[i][1][3]):
                tidy.discard(i)
                self.wires[i] = {**self.wires[i], "style": "free"}
                self.said(i, "it follows a motion: drawn free, not tidy.",
                          "il suit un mouvement : il reste libre, pas rangé.")  # fmt: skip
        if not tidy and len(which) < 2:
            return {}
        grid = grids[frozenset()]
        _, ny, nz = grid.shape
        flat = np.array([ny * nz, nz, 1])
        around = np.array(list(np.ndindex(5, 5, 5))) - 2

        def cover(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """The cells near a line: their numbers, middles, and distances to it."""
            p = resample(line, step=0.5)
            c = np.unique((np.unique(grid.cell(p), axis=0)[:, None] + around).reshape(-1, 3),
                          axis=0)  # fmt: skip
            c = c[((c >= 0) & (c < np.array(grid.shape))).all(axis=1)]
            middle = grid.lo + (c + 0.5) * grid.h
            return c @ flat, middle, cKDTree(p).query(middle)[0]

        # tidy wires go on the surfaces, the others in the air; none over the pins of the others
        bases = {True: np.where(grid.cost > 1, 1.0, AIR), False: grid.cost.copy()}
        for name in {w[k].partition(".")[0] for w in (self.wires[i] for i in which)
                     for k in ("from", "to")}:  # fmt: skip
            for p in self._places(name).values():
                at, _, d = cover(np.array([p, p + [0, 0, 1e-3]]))
                for base in bases.values():
                    base[at[d < 1.8]] += 2
        holes = self._bunches()
        there = {i: [cover(np.array([a, b])) for a, b in self._tunnels(still, [i])] for i in which}
        past = np.zeros(len(grid.bits))  # where wires met in the rounds before

        def price_for(i: int, rate: float, more: float) -> tuple[np.ndarray, np.ndarray]:
            base = bases[i in tidy]
            out, beside = base + past, []
            taken = np.zeros(len(out), bool)
            for j in which:
                if j == i:
                    continue
                need, meet = 0.75 * (self.radius[i] + self.radius[j]) + more, self._meet(i, j)
                for at, middle, d in there[j]:
                    ok = d < need
                    for apart, spots in ((SHARE, meet), (BUNCH, holes)):
                        if len(spots) and ok.any():
                            ok[ok] = cKDTree(spots).query(middle[ok])[0] > apart
                    out[at[ok]] += rate
                    taken[at[ok]] = True
                    same = self.wires[i].get("group", i) == self.wires[j].get("group", j)
                    if same or (i in tidy and j in tidy):
                        near = at[(d >= need) & (d < need + grid.h)]
                        beside.append((near, 0.5 if same else 0.7))
            for at, k in beside:
                at = at[~taken[at]]
                out[at] = np.minimum(out[at], k * base[at])
            return out, taken

        lines: dict[int, np.ndarray] = {}
        best: tuple[float, dict[int, np.ndarray]] = np.inf, {}
        # the tidy ones first: the others go around them more easily
        todo = sorted(which, key=lambda i: (i not in tidy, length_of(tight[i])))
        for k in range(ROUNDS):
            for i in todo:
                mine = grids[self.out[i]]
                # the ends of a line are moved from the middle of the cells to the pins
                price, taken = price_for(i, 3.0 * 2**k, 0.3 * grid.h * min(k, 2))
                if i in tidy:
                    find = lambda a, b, g=mine, c=price: g.square(a, b, c)  # noqa: E731
                else:
                    find = lambda a, b, g=mine, c=price, t=taken: g.way_beside(a, b, c, t)  # noqa: E731
                line, found = self._tight(self.rest, still, i, mine, find)
                if not found:
                    continue
                lines[i] = (
                    self._rounded(i, line, self._bend(i)) if i in tidy else self._off_edges(i, line)
                )
                there[i] = [cover(lines[i])]
            met = self._touching(lines, 0.6)
            bad = sum(len(x) for *_, x in met)
            if bad < best[0]:
                best = bad, dict(lines)
            if not met:
                break
            for *_, x in met:
                past[np.unique(grid.cell(x) @ flat)] += 3
            again = {i for a, b, _ in met for i in (a, b)}
            todo = sorted(again, key=lambda i: (length_of(lines[i]), i), reverse=bool(k % 2))
        self.left_touching = best[0]
        return best[1]

    def _off_edges(self, i: int, line: np.ndarray) -> np.ndarray:
        """Where it turns around an edge, leave room for the thickness of the wire."""
        scene, clear, p = self._scene(self.out[i]), self.radius[i] + 0.4, line.copy()
        for _ in range(3):
            d, at, _, _ = scene.near(p[2:-2], clear)
            near = np.isfinite(d) & (d > 1e-3)
            if not near.any():
                break
            away = (p[2:-2] - at)[near] / d[near, None]
            p[2:-2][near] += away * (clear - d[near])[:, None]
        lead = self._leads(i)
        before, after = (
            len(scene.crossed(x[~_lead(x, lead)])) for x in (resample(line), resample(p))
        )
        return p if after <= before else line

    def _rounded(self, i: int, line: np.ndarray, radius: float) -> np.ndarray:
        """Round corners, as long as they do not cut through the corner of a part."""
        scene = self._scene(self.out[i])
        for r in (radius, radius / 2, radius / 4):
            out = rounded(line, r)
            if not scene.crossed(out[~_lead(out, self._leads(i))]):
                return out
        return line

    def _check_touching(self, shapes: dict[int, np.ndarray]) -> None:
        """Tell which wires are one in the other."""
        told: dict[int, list[tuple[int, np.ndarray]]] = {}
        for i, j, x in self._touching(shapes, 0.85, FAN):
            told.setdefault(i, []).append((j, x[len(x) // 2]))
        for i, mine in told.items():
            other = lambda j: f"{self.wires[j]['from']} - {self.wires[j]['to']}"  # noqa: E731
            what = "; ".join(f"{other(j)} at {[round(float(v), 1) for v in x]}" for j, x in mine)
            self.said(i, f"it touches {what}. Another `via`, pins in the same order at both ends,"
                         " or a wider passage.",
                      f"il touche {', '.join(other(j) for j, _ in mine)}.")  # fmt: skip

    # ---- all ----
    def all(self) -> list[dict[str, Any]]:
        if not self.drawn:
            return self.rows

        def still(on: str | None) -> np.ndarray:
            return np.eye(4)

        tunnels = self._tunnels(still, self.drawn)
        grids = {z: self._scene(z).grid(tunnels, self.around)
                 for z in {frozenset(), *(self.out[i] for i in self.drawn)}}  # fmt: skip
        tight, need = {}, {}
        for i in self.drawn:
            scene = self._scene(self.out[i])
            line, found = self._tight(scene, still, i, grids[self.out[i]])
            if not found and (shut := self._shut_in(i)):
                end, zone = shut
                self.said(i, f"{end} is inside the zone {zone!r}: make the zone smaller, or add"
                             " this wire to its `except`.",
                          f"la broche {end} est dans la zone interdite « {zone} ».")  # fmt: skip
            elif not found:
                met = scene.crossed(line[1:-1])
                walls = list(dict.fromkeys(n for n, _ in met))
                where = [[round(float(x), 1) for x in p] for _, p in met]
                fr = ", ".join(walls).replace("keep_out", "zone interdite")
                zone = " Or change the zone, its `wires` or `except`." if self.out[i] else ""
                self.said(i, f"no way around the parts. In a straight line it goes through {walls},"
                             f" at {where}: make a hole or a notch there, and name it in `via`."
                             f"{zone}",
                          f"aucun passage entre les pièces ({fr}) : il faut un trou"
                          " ou une encoche.")  # fmt: skip
            tight[i], need[i] = line, length_of(line)
            self.rows[i]["routed"] = found
        alone = dict(tight)
        ways = self._untangled(grids, still, tight)
        for i, line in ways.items():
            tight[i], need[i] = line, length_of(line)
        motions = self._motions(need)
        lengths = {i: self._length(i, need[i]) for i in self.drawn if self._real(i)}
        shapes = self._shorter(still, tight, alone, lengths)
        for i in self.drawn:
            if i not in lengths:
                lengths[i] = self._length(i, length_of(shapes[i]))
        self._check_spare(shapes, lengths)
        self._check_touching(shapes)
        self._check_shapes(shapes)
        self._check_detours(shapes, alone)
        for i, p in shapes.items():
            row, got = self.rows[i], length_of(p)
            if row["routed"] and self._real(i) and got < FULL * lengths[i]:
                self.said(i, f"{lengths[i]:.0f} mm does not fit here: no room for its slack. A"
                             " shorter wire, or another path (`via`).",
                          f"{lengths[i]:.0f} mm, c'est trop long pour la place qu'il y a. Prends-le"
                          " plus court, ou change son passage.")  # fmt: skip
            on = [e[3] for e in self.ends[i]]
            row |= {"shape": np.round(p, 2).tolist(), "on": on,
                    "moves": self._chain_of(on[0]) != self._chain_of(on[1]),
                    "shown": round(got, 1),
                    "diameter": round(2 * self.radius[i], 2)}  # fmt: skip
        for m in motions:
            self._along(m, shapes, lengths)
        return self.rows

    def _check_shapes(self, shapes: dict[int, np.ndarray]) -> None:
        """Curves that are too tight, wires in a part."""
        for i, p in shapes.items():
            if not self.rows[i]["routed"]:
                continue
            inside = p[~_lead(p, self._leads(i))]
            for part, x in self._scene(self.out[i]).crossed(inside):
                if part in self.narrow.get(i, ()):
                    continue
                where = [round(float(v), 1) for v in x]
                self.said(i, f"it cuts into {part} at {where}: more room there, or another way.",
                          f"il entre dans {part} : il faut plus de place, ou un autre"
                          " passage.")  # fmt: skip
            r, x = sharpest(p)
            least = self._bend(i)
            if r < TOO_TIGHT * least:
                where = [round(float(v), 1) for v in x]
                self.said(i, f"it has to bend to a radius of {r:.1f} mm at {where}, {least:.1f} is"
                             " normal: more room there (under a board: higher spacers), or `out`.",
                          f"il doit se plier à un rayon de {r:.1f} mm, {least:.1f} conseillé : il"
                          " manque de la place à cet endroit.")  # fmt: skip

    # ---- what the parts could change ----
    def _made_here(self) -> set[str]:
        """The instances that can be drilled: not bought, neither a component nor its board."""
        tb, parts = self.tb, self.tb._circuit["components"]
        status = {p: m.get("status") for k, m in tb._materials.items()
                  for p in tb._parts_of(k, m)}  # fmt: skip
        fixed = {c.get(k) for c in parts.values() for k in ("instance", "mounted_on")}
        return {
            n
            for n, q in self.nodes.items()
            if status.get(q.part) == "make" or (q.part not in status and n not in fixed)
        }

    def _check_detours(self, shapes: dict[int, np.ndarray], alone: dict[int, np.ndarray]) -> None:
        """Wires that go far around: whose fault it is, and the hole that would avoid it."""
        mine = self._made_here()
        far = {}
        for i, p in shapes.items():
            a, b = (p + way * lead for p, way, lead, _ in self.ends[i])
            straight = float(np.linalg.norm(a - b)) + sum(self._leads(i))
            now = length_of(p) if self.rows[i]["routed"] else np.inf
            if self._chain_of(self.ends[i][0][3]) == self._chain_of(self.ends[i][1][3]) and (
                now > max(DETOUR * straight, straight + 15)):  # fmt: skip
                far[i] = a, b, straight, now
        if not far:
            return
        for out, which in self._by_zones(far).items():
            holes = self._cuts(out, {i: far[i] for i in which}, mine)
            for i in which:
                _, _, straight, now = far[i]
                if not self.rows[i]["routed"]:
                    continue
                least = length_of(alone[i])
                why = ("a hole would avoid it, see `changes_to_parts`" if i in holes else
                       "its `via` or the other wires are in the way"
                       if now > 1.25 * least + 5 or self.via[i] else
                       "the parts are in the way: move one, or turn a component")  # fmt: skip
                self.rows[i]["detour"] = (
                    f"{now:.0f} mm in the object for {straight:.0f} in a straight line: {why}."
                )

    def _cuts(self, out: frozenset[str], far: dict[int, tuple], mine: set[str]) -> set[int]:
        """For wires that go far around: the shortest way if the parts made here could be cut."""
        scene = self._scene(out)
        kept, soft = [], []
        for g in scene.groups:
            cut = np.isin(g.owner, [k for k, n in enumerate(g.names) if n in mine])
            for part, to in ((~cut, kept), (cut, soft)):
                if part.any():
                    to.append(Group(g.points[part], g.normals[part], g.owner[part], g.names))
        if not soft or not kept:
            return set()
        tunnels = [t for i in self.drawn for t in self._tunnels(lambda on: np.eye(4), [i])]
        walls = np.concatenate([g.points for g in soft])
        around = walls if self.around is None else np.concatenate([walls, self.around])
        grid = Grid(Scene(kept), tunnels, around)
        price = grid.cost.copy()
        there = np.ravel_multi_index(tuple(np.unique(grid.cell(walls), axis=0).T), grid.shape)
        price[there] += CUT / grid.h
        closed = np.zeros(len(price), bool)
        closed[there] = True
        soft, done = Scene(soft), set()
        for i, (a, b, _, now) in far.items():
            line = grid.way_beside(a, b, price, closed)
            if line is None:
                continue
            gain = now - length_of(line) - sum(self._leads(i))
            spots = soft.crossed(line, every=True)
            if not spots or gain < max(10, 0.2 * min(now, 1e6)):
                continue
            by: dict[str, list[np.ndarray]] = {}
            for name, x in spots:
                by.setdefault(name, []).append(x)
            if len(by) > 2:
                continue  # not a small change any more
            done.add(i)
            for name, x in by.items():
                self._add_hole(i, name, x[0], x[-1], gain)
        return done

    def _add_hole(self, i: int, name: str, a: np.ndarray, b: np.ndarray, gain: float) -> None:
        middle = (a + b) / 2
        hole = next((h for h in self.holes if h["part"] == name
                     and np.linalg.norm(np.mean(h["at"], axis=0) - middle) < 10), None)  # fmt: skip
        if hole is None:
            hole = {"part": name, "at": [], "wires": [], "gains": []}
            self.holes.append(hole)
        hole["at"].append(middle)
        hole["wires"].append(i)
        hole["gains"].append(gain)
        hole["through"] = max(float(np.linalg.norm(a - b)), hole.get("through", 0))

    def changes(self) -> list[str]:
        """Small changes to the parts that would make the wiring simpler, the best first."""
        out = []
        for h in sorted(self.holes, key=lambda h: -sum(h["gains"])):
            names = [f"{self.wires[i]['from']} - {self.wires[i]['to']}" for i in h["wires"]]
            size = 2 * max(self.radius[i] for i in h["wires"])
            need = 2 * float(np.hypot(*packed(len(names), size * 1.05).T).max()) + size + 1
            if any(self.wires[i]["type"] == "jumper" for i in h["wires"]):
                need = max(need, HOUSING)
            at = [round(float(v), 1) for v in np.mean(h["at"], axis=0)]
            gain = sum(h["gains"])
            gain = "there is no way without it" if np.isinf(gain) else f"{gain:.0f} mm less in all"
            out.append(f"{h['part']}: a hole {math.ceil(need * 2) / 2:g} mm wide near {at}, or a"
                       f" notch if an edge is close, for {', '.join(names)}: {gain}.")  # fmt: skip
        return out + self.rooms()

    def rooms(self) -> list[str]:
        """Boards whose wires have too little height to turn."""
        sides: dict[tuple, list[tuple[float, int]]] = {}
        steps = np.arange(1.0, 30.0, 0.5)
        for i in self.drawn:
            for p, way, _, on in self.ends[i]:
                d, at, _, who = self.rest.near(p + way * steps[:, None], 0.9)
                hit = [k for k in np.flatnonzero(np.isfinite(d)) if self.rest.name(who[k]) != on]
                if hit:
                    key = (tuple(np.round(way).astype(int)), self.rest.name(who[hit[0]]))
                    sides.setdefault(key, []).append((float((at[hit[0]] - p) @ way), i))
        out = []
        for (way, wall), found in sides.items():
            if len(found) < 3:
                continue
            room = float(np.median([r for r, _ in found]))
            size = 2 * max(self.radius[i] for _, i in found)
            layers = min(math.ceil(len(found) / PER_LAYER), 3)
            need = JOINT + size * (CURVE["wire"] + layers)
            if room < need - 1:
                axis = "XYZ"[int(np.argmax(np.abs(way)))]
                out.append(f"{wall}: about {room:.1f} mm along {axis} between it and"
                           f" {len(found)} ends of wires, {need:.0f} would let them turn and cross:"
                           " raise the board or lower this part.")  # fmt: skip
        return out

    def _check_spare(self, shapes: dict[int, np.ndarray], lengths: dict[int, float]) -> None:
        for i, p in shapes.items():
            if self.wires[i]["style"] != "tidy":
                continue
            spare = lengths[i] - length_of(p) - MARGIN[self.wires[i]["type"]]
            if spare > SPARE:
                self.said(i, f"{spare:.0f} mm too long to be tidy: fold it in a loop with a tie,"
                             " cut a wire to length, or use the style 'free'.",
                          f"{spare:.0f} mm de trop pour être bien rangé : fais une boucle attachée,"
                          " ou prends un fil coupé à la longueur.")  # fmt: skip

    def _length(self, i: int, need: float) -> float:
        """The length to buy or to cut."""
        w, row = self.wires[i], self.rows[i]
        row["least"] = round(need)
        good = need * SLACK[w["style"]] + w.get("margin", MARGIN[w["type"]])
        given = w.get("length")
        if given is not None:
            row["length"] = given
            if row["routed"] and given < need * 1.02:
                self.said(i, f"too short: {given:g} mm, it needs at least {need:.0f}, better"
                             f" {math.ceil(good / ROUND) * ROUND}.",
                          f"trop court : {given:g} mm, il faut au moins {need:.0f}, plutôt"
                          f" {math.ceil(good / ROUND) * ROUND}.")  # fmt: skip
            return float(given)
        if w["type"] == "jumper":
            size = next((s for s in SIZES if s >= good), None)
            if size is None:
                self.said(i, f"no usual jumper is long enough ({good:.0f} mm, sold up to"
                             f" {SIZES[-1]}): use a cut wire, or an extension.",
                          f"aucun jumper courant n'est assez long ({good:.0f} mm, vendus jusqu'à"
                          f" {SIZES[-1]}) : prends un fil coupé ou une rallonge.")  # fmt: skip
                return good
            row["length"] = size
            return float(size)
        row["length"] = math.ceil(good / ROUND) * ROUND
        return float(row["length"])

    # ---- motions ----
    def _motions(self, need: dict[int, float]) -> list[dict[str, Any]]:
        """Each motion with its positions; adds what the moving wires need."""
        tb, out = self.tb, []
        tops = tb._assembly()
        for name, q in self.nodes.items():
            for motion, free in q.free.items():
                if free.get("found"):
                    continue
                drive = tb._drive(tops, (name, motion))
                chains = [drive.chain(self.groups[g].names[0]) for g in range(len(self.groups))]
                over = [
                    i
                    for i in self.drawn
                    if drive.chain(self.ends[i][0][3]) != drive.chain(self.ends[i][1][3])
                ]
                limits, turns = free.get("limits"), motion in TURNS
                if not limits and not turns:
                    for i in over:
                        self.said(i, f"it follows the {motion} of {name}, which has no limits: give"
                                     " them, its length depends on them.",
                                  f"il suit le mouvement de {name}, qui n'a pas de butées : sa"
                                  " longueur ne peut pas être vérifiée.")  # fmt: skip
                    continue
                endless = turns and (not limits or limits[1] - limits[0] >= 360)
                if endless:
                    for i in over:
                        self.said(i, f"{name} can turn without end, the wire would wind up. Give"
                                     " the joint limits, move the component to the other side, or"
                                     " use a slip ring.",
                                  f"{name} peut tourner sans fin, le fil s'enroulerait. Il faut des"
                                  " butées, mettre le composant de l'autre côté, ou un collecteur"
                                  " tournant.")  # fmt: skip
                    over = []
                lo, hi = limits or (drive.now - 180, drive.now + 180)
                lo, hi = drive.reach(lo, hi)
                m = {"name": name, "motion": motion, "unit": "°" if turns else " mm",
                     "over": over, "drive": drive, "chains": chains,
                     "values": [float(v) for v in np.linspace(lo, hi, POSES)]}  # fmt: skip
                m["tight"] = {}
                for v in m["values"] if over else ():
                    scene_of, move = self._pose(m, v)
                    for i in over:
                        if not self.rows[i]["routed"] or i in m.get("blocked", {}):
                            m["tight"][i, v] = None, False  # told once is enough
                            continue
                        scene = scene_of(self.out[i])
                        grid = scene.grid(self._tunnels(move, over))
                        line, found = self._tight(scene, move, i, grid)
                        m["tight"][i, v] = line, found
                        if found:
                            need[i] = max(need[i], length_of(line))
                        elif self.rows[i]["routed"]:
                            m.setdefault("blocked", {}).setdefault(i, v)
                out.append(m)
        return out

    def _pose(self, m: dict[str, Any], v: float) -> tuple[Any, Any]:
        drive, made = m["drive"], {}

        def move(on: str | None) -> np.ndarray:
            return drive.moved(drive.chain(on), v) if on else np.eye(4)

        def scene_of(out: frozenset[str]) -> Scene:
            if out not in made:
                zones = [self.zones[z] for z in sorted(out)]
                made[out] = Scene([*self.groups, *(g for g, _ in zones)],
                                  [*(drive.moved(c, v) for c in m["chains"]),
                                   *(move(on) for _, on in zones)])  # fmt: skip
            return made[out]

        return scene_of, move

    def _along(self, m: dict[str, Any], shapes: dict[int, np.ndarray], lengths: dict[int, float]
               ) -> None:  # fmt: skip
        """What the wires meet when this motion goes from one end to the other."""
        name, unit, over = m["name"], m["unit"], m["over"]
        for i, v in m.get("blocked", {}).items():
            self.said(i, f"no way left for it when {name} is at {v:g}{unit}.",
                      f"plus de passage quand {name} est à {v:g}{unit}.")  # fmt: skip
        firm = [
            i
            for i in self.drawn
            if i not in over
            and i in shapes
            and self._chain_of(self.ends[i][0][3]) == self._chain_of(self.ends[i][1][3])
        ]
        hits: dict[tuple[int, str], float] = {}
        bends: dict[int, tuple[float, float]] = {}
        for v in m["values"]:
            scene_of, move = self._pose(m, v)
            for g, chain in enumerate(m["chains"]):
                there = np.linalg.inv(m["drive"].moved(chain, v))
                for i in firm:
                    on = self.ends[i][0][3]
                    if m["drive"].chain(on) == chain:
                        continue
                    p, reach = shapes[i], self.radius[i] + 0.4
                    before = self.groups[g].tree.query(p, distance_upper_bound=reach)[0]
                    d, k = self.groups[g].tree.query(put(there @ move(on), p),
                                                     distance_upper_bound=reach)  # fmt: skip
                    for x in np.flatnonzero(np.isfinite(d) & ~np.isfinite(before)):
                        part = self.groups[g].names[self.groups[g].owner[k[x]]]
                        hits.setdefault((i, part), v)
            # on the wires that bend, at every other position
            here = {i: m["tight"][i, v][0] for i in over if m["tight"][i, v][1]}
            if m["values"].index(v) % 2 or not here:
                continue
            for i, p in self._shapes(scene_of, move, here, lengths).items():
                if length_of(p) < FULL * lengths[i] and length_of(here[i]) <= lengths[i]:
                    hits.setdefault((i, ""), v)
                r = tightest(p[~_lead(p, self._leads(i))])
                if r < bends.get(i, (np.inf, 0))[0]:
                    bends[i] = r, v
        for (i, part), v in hits.items():
            if part:
                self.said(i, f"{part} touches it when {name} is at {v:g}{unit}: hold it elsewhere"
                             " (`via`, a clip, a guide).",
                          f"{part} le touche quand {name} est à {v:g}{unit} : il faut un guide ou"
                          " une attache.")  # fmt: skip
            else:
                self.said(i, f"no room for its slack when {name} is at {v:g}{unit}.",
                          f"pas la place pour son mou quand {name} est à {v:g}{unit}.")  # fmt: skip
        for i, (r, v) in bends.items():
            least = 2 * self.radius[i] * BEND
            if r < least:
                self.said(i, f"it bends to a radius of about {r:.0f} mm when {name} is at"
                             f" {v:g}{unit}; {least:.0f} or more is advised for a wire that moves:"
                             " more slack, a loop near the pivot, or the axis of the pivot.",
                          f"il se plie trop (rayon d'environ {r:.0f} mm, {least:.0f} conseillé)"
                          f" quand {name} est à {v:g}{unit} : donne du mou, ou une boucle près du"
                          " pivot.")  # fmt: skip


__all__ = ["GENDERS", "SIZES", "RouteOps"]
