"""Names for the faces of a solid that was not modelled here, from its geometry alone.

Round faces are gathered by axis into holes (with their counterbore, cone and bottom) and
cylinders; equal holes or cylinders side by side make a pattern. The main flat faces take the
name of their side (top, left...). What is left is numbered, the largest first.

    hole_1.side, hole_1.end       a hole and its bottom
    holes_1.3.side                the third hole of a pattern
    cylinder_1.side, .top         a shaft, a boss, a round body, and its end
    top, left...                  the main flat face on that side
    flat_1, round_1, cone_1, face_1   other planes, fillets, cones, anything else

It says where things are, not what they are for: a motor shaft is cylinder_2 until it is
renamed. The same solid always gets the same names.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from build123d import Face, Solid

from ingeniforge.kernel.measure import edge_point, rnd, vec
from ingeniforge.naming.topo import global_role

TOL = 1e-2  # mm, between faces of one hole: files come with rounded numbers
ANG = 1e-4
FULL = 0.6  # part of the turn that a round face must cover: less is a fillet or a slot end
WIDE = 0.25  # a main face covers at least this part of its side
AROUND = np.linspace(0, 1, 5)


@dataclass(eq=False)
class Round:
    """Faces of one cylinder, or one cone, about an axis."""

    point: np.ndarray  # of the axis, the closest to the origin
    axis: np.ndarray
    radius: float  # the largest for a cone
    hollow: bool
    lo: float
    hi: float
    faces: list[int]
    area: float = 0.0
    tip: bool = False  # a cone that ends in a point

    def turn(self) -> float:
        return self.area / (2 * math.pi * self.radius * max(self.hi - self.lo, 1e-9))


@dataclass(eq=False)
class Element:
    kind: str  # "hole" | "cylinder"
    point: np.ndarray
    axis: np.ndarray
    radii: list[float]  # smallest first
    lo: float
    hi: float
    roles: dict[int, str] = field(default_factory=dict)  # face -> role
    closed: str | None = None  # blind hole: the end that has a bottom, "lo" or "hi"
    name: str = ""

    def signature(self) -> tuple:
        return (self.kind, *(round(r, 2) for r in self.radii), *np.round(self.axis, 3) + 0.0,
                round(self.lo, 1), round(self.hi, 1), self.closed)  # fmt: skip


def _near(a: np.ndarray, b: np.ndarray, tol: float = TOL) -> bool:
    return float(np.linalg.norm(a - b)) < tol


def _a(v: Any) -> np.ndarray:
    return np.array(tuple(v), float)


def _along(edges: Any) -> list[np.ndarray]:
    """Points of some edges, without those reduced to a point (the tip of a cone)."""
    out = []
    for e in edges:
        out += [_a(edge_point(e, t)) for t in AROUND]
    return out


def _round(i: int, f: Face, kind: str) -> Round | None:
    line = f.axis_of_rotation
    if line is None:
        return None
    p, d = _a(line.position), _a(line.direction)
    if d[np.argmax(np.abs(d) > ANG)] < 0:
        d = -d
    p = p - (p @ d) * d
    pts = np.array(_along(f.edges()))
    if not len(pts):
        return None
    along = pts @ d
    away = np.linalg.norm(pts - p - along[:, None] * d, axis=1)
    q = _a(f.position_at(0.5, 0.5))
    out = q - p - ((q - p) @ d) * d
    hollow = float(_a(f.normal_at(tuple(q))) @ out) < 0
    radius = f.radius if kind == "CYLINDER" else float(away.max())
    return Round(p, d, float(radius), hollow, float(along.min()), float(along.max()), [i],
                 f.area, kind == "CONE" and float(away.min()) < TOL)  # fmt: skip


def _same_axis(a: Round, b: Round) -> bool:
    return abs(a.axis @ b.axis) > 1 - ANG and _near(a.point, b.point)


def _barrels(faces: list[Round]) -> list[Round]:
    """Faces of the same cylinder put together, when they follow each other along the axis."""
    groups: list[list[Round]] = []
    for r in faces:
        for g in groups:
            h = g[0]
            if h.hollow == r.hollow and abs(h.radius - r.radius) < TOL and _same_axis(h, r):
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        for r in sorted(g, key=lambda r: r.lo):
            last = out[-1] if out else None
            if last is not None and r is not g[0] and last in g and r.lo <= last.hi + TOL:
                last.hi, last.area = max(last.hi, r.hi), last.area + r.area
                last.faces += r.faces
            else:
                g.append(r)
                out.append(r)
    return out


def _chains(rounds: list[Round]) -> list[list[Round]]:
    """Hollow cylinders and cones that follow each other on one axis: one hole."""
    out: list[list[Round]] = []
    for r in sorted(rounds, key=lambda r: r.lo):
        for c in out:
            if _same_axis(c[0], r) and r.lo <= max(x.hi for x in c) + TOL:
                c.append(r)
                break
        else:
            out.append([r])
    return [c for c in out if any(not x.tip for x in c)]


def _elements(rounds: dict[str, list[Round]]) -> list[Element]:
    full = [b for b in _barrels(rounds["CYLINDER"]) if b.turn() > FULL]
    cones = [c for c in _barrels(rounds["CONE"]) if c.hollow]
    out = []
    for chain in _chains([b for b in full if b.hollow] + cones):
        sides = sorted((r for r in chain if r not in cones), key=lambda r: r.radius)
        if not sides:
            continue
        lo, hi = min(r.lo for r in chain), max(r.hi for r in chain)
        e = Element("hole", sides[0].point, sides[0].axis, [r.radius for r in sides], lo, hi)
        wide = 0
        for r in chain:
            if r in cones:
                role = "cone"
                if r.tip:
                    e.closed = "lo" if abs(r.lo - lo) < TOL else "hi"
            elif abs(r.radius - sides[0].radius) < TOL:
                role = "side"
            else:
                wide += 1
                role = "bore" if wide == 1 else f"bore_{wide}"
            e.roles |= dict.fromkeys(r.faces, role)
        out.append(e)
    for b in full:
        if not b.hollow:
            out.append(Element("cylinder", b.point, b.axis, [b.radius], b.lo, b.hi,
                               dict.fromkeys(b.faces, "side")))  # fmt: skip
    return out


def _cap(f: Face, i: int, elements: list[Element]) -> bool:
    """Give a round flat face to the hole it closes or to the cylinder it ends."""
    edges = f.outer_wire().edges()
    arcs = [e for e in edges if e.geom_type.name == "CIRCLE"]
    if not arcs:
        return False
    arc = max(arcs, key=lambda e: e.length)
    c, r = _a(arc.arc_center), arc.radius
    # Inside the circle all along: a shaft may have a flat or a keyway.
    if any(np.linalg.norm(q - c) > r + TOL for q in _along(edges)):
        return False
    if sum(e.length for e in arcs if _near(_a(e.arc_center), c)) < math.pi * r:
        return False
    n, best = _a(f.normal_at(f.center())), None
    for e in elements:
        if abs(n @ e.axis) < 1 - ANG or not _near(c - (c @ e.axis) * e.axis, e.point):
            continue
        at, up = float(c @ e.axis), n @ e.axis > 0
        for big in e.radii:
            # A chamfer or a fillet may stand between the two.
            if not -TOL <= big - r <= 0.35 * big:
                continue
            if e.kind == "cylinder":
                gap = at - e.hi if up else e.lo - at
            else:  # the bottom looks into the hole
                gap = e.lo - at if up else at - e.hi
                if gap < -TOL and len(e.radii) > 1 and big > e.radii[0]:
                    gap = 0.0  # the seat of a counterbore, inside
            if -TOL <= gap <= big - r + TOL + 0.1 * big and (best is None or gap < best[0]):
                best = (gap, e, up, at)
    if best is None:
        return False
    _, e, up, at = best
    if e.kind == "cylinder":
        e.roles[i] = global_role(n) or ("end" if up else "start")
    elif e.lo + TOL < at < e.hi - TOL:
        e.roles[i] = "seat"
    else:
        e.roles[i], e.closed = "end", "lo" if up else "hi"
    return True


def _layout(points: np.ndarray, axis: np.ndarray) -> str | None:
    """How the members of a pattern are arranged, with the dimension one would measure."""
    n, c = len(points), points.mean(axis=0)
    away = np.linalg.norm(points - c, axis=1)
    if n == 2:
        return f"{rnd(2 * away[0], 2):g} mm apart"
    gaps = sorted(float(np.linalg.norm(p - q)) for k, p in enumerate(points) for q in points[:k])
    if np.ptp(away) < 5 * TOL:
        if n == 4 and abs(gaps[4] - gaps[5]) < 5 * TOL and gaps[0] < gaps[4]:  # equal diagonals
            a, b = rnd(gaps[0], 2), rnd(gaps[2], 2)
            return f"square, {a:g} mm apart" if abs(a - b) < 0.05 else f"rectangle {b:g} x {a:g} mm"
        u = (points[0] - c) / away[0]
        v = np.cross(axis, u)
        turns = np.sort(np.degrees(np.arctan2((points - c) @ v, (points - c) @ u)) % 360)
        if np.ptp(np.diff([*turns, turns[0] + 360])) < 0.5:
            return f"on a circle of diameter {rnd(2 * away.mean(), 2):g} mm"
    d = points[-1] - points[0]
    d = d / max(np.linalg.norm(d), 1e-9)
    t = np.sort((points - c) @ d)
    if np.linalg.norm(np.cross(points - c, d), axis=1).max() < 5 * TOL:
        steps = np.diff(t)
        return f"in line, {rnd(steps.mean(), 2):g} mm apart" if np.ptp(steps) < 0.05 else "in line"
    return None


def _name_elements(elements: list[Element]) -> list[dict[str, Any]]:
    """Give each element its name; the report of holes and cylinders."""
    groups: dict[tuple, list[Element]] = defaultdict(list)
    for e in elements:
        groups[e.signature()].append(e)

    def size(g: list[Element]) -> tuple:
        e = g[0]
        return (-len(g), -round(e.radii[-1] * (e.hi - e.lo), 1), e.signature()[1:-1],
                *np.round(e.point, 2))  # fmt: skip

    count: dict[str, int] = defaultdict(int)
    rows = []
    for g in sorted(groups.values(), key=size):
        e, word = g[0], g[0].kind + ("s" if len(g) > 1 else "")
        count[word] += 1
        name = f"{word}_{count[word]}"
        g.sort(key=lambda x: tuple(np.round(x.point, 2) + 0.0))
        for k, x in enumerate(g, 1):
            x.name = f"{name}.{k}" if len(g) > 1 else name
        row = {"name": name, "diameter": rnd(2 * e.radii[0], 3), "axis": vec(e.axis, 4)}
        if e.kind == "hole":
            if len(e.radii) > 1:
                row["widened_to"] = [rnd(2 * r, 3) for r in e.radii[1:]]
            row["through" if e.closed is None else "blind"] = True
            row["depth"] = rnd(e.hi - e.lo, 3)
        else:
            row["length"] = rnd(e.hi - e.lo, 3)
        if len(g) > 1:
            row["count"] = len(g)
            if how := _layout(np.array([x.point for x in g]), e.axis):
                row["layout"] = how
            row["center"] = vec(np.mean([x.point for x in g], axis=0) + (e.lo + e.hi) / 2 * e.axis)
        else:
            row["center"] = vec(e.point + (e.lo + e.hi) / 2 * e.axis)
        rows.append(row)
    return rows


def recognize(solid: Solid) -> tuple[list[str], dict[str, Any]]:
    """(one name per face, what was found) for one solid."""
    faces = solid.faces()
    kinds = [f.geom_type.name for f in faces]
    rounds: dict[str, list[Round]] = {"CYLINDER": [], "CONE": []}
    for i, (f, kind) in enumerate(zip(faces, kinds, strict=True)):
        if kind in rounds and (r := _round(i, f, kind)) is not None:
            rounds[kind].append(r)
    elements = _elements(rounds)
    planes = [i for i, kind in enumerate(kinds) if kind == "PLANE"]
    planes = [i for i in planes if not _cap(faces[i], i, elements)]
    found = _name_elements(elements)
    names = [""] * len(faces)
    for e in elements:
        for i, role in e.roles.items():
            names[i] = f"{e.name}.{role}"

    box = np.array(tuple(solid.bounding_box().size))
    main: dict[str, tuple] = {}
    for i in planes:
        c = _a(faces[i].center())
        n = _a(faces[i].normal_at(faces[i].center()))
        side = global_role(n)
        across = np.prod(box[np.abs(n) < 0.5]) if side else 0
        if side and faces[i].area > WIDE * across:
            rank = (round(faces[i].area, 2), round(float(c @ n), 3), *np.round(c, 2))
            if side not in main or rank > main[side][0]:
                main[side] = (rank, i, c)
    for side, (_, i, _) in main.items():
        names[i] = side
    rest = [i for i, n in enumerate(names) if not n]
    rest.sort(key=lambda i: (-round(faces[i].area, 2), *np.round(_a(faces[i].center()), 2)))
    words = {"PLANE": "flat", "CONE": "cone"}
    words |= dict.fromkeys(("CYLINDER", "TORUS", "SPHERE"), "round")
    count: dict[str, int] = defaultdict(int)
    for i in rest:
        word = words.get(kinds[i], "face")
        count[word] += 1
        names[i] = f"{word}_{count[word]}"
    report = {
        "holes": [r for r in found if r["name"].startswith("hole")],
        "cylinders": [r for r in found if r["name"].startswith("cyl")],
        "main_faces": {side: f"{'XYZ'[k]} = {rnd(float(c[k]), 3):g}"
                       for side, (_, i, c) in sorted(main.items())
                       for k in [int(np.argmax(np.abs(_a(faces[i].normal_at(c)))))]},
        "other_faces": dict(count),
    }  # fmt: skip
    return names, report
