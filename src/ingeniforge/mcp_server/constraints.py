"""2D constraints inside a sketch, solved together with scipy (B5).

The contours given to create_sketch are a first approximation. Their values (centers, sizes,
radii, points of the paths) are the unknowns; each constraint gives one or more equations that
must be zero. `solve` then keeps what the agent wrote wherever the constraints allow it: values
are held one by one, sizes first, then positions in the order of the contours, as long as a
solution remains; least_squares moves the others, starting from the values given.

A contradiction is reported with a smallest set of constraints that cannot hold together, and
what nothing fixes is listed (degrees of freedom).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ingeniforge.kernel.errors import CadError

TOL = 1e-7  # mm
CONSTRAINTS = {
    "coincident": "[point, point | line | circle]",
    "horizontal": "line or [point, point] (along u)",
    "vertical": "line or [point, point] (along v)",
    "parallel": "[line, line]",
    "perpendicular": "[line, line]",
    "tangent": "[line | circle, circle]",
    "concentric": "[circle, circle | point]",
    "centered": "[contour or point, contour or point]",
    "symmetric": "[a, b, line] (two points or two circles)",
    "equal": "[line, line] (lengths) or [circle, circle] (radii)",
    "distance": "[a, b, mm] (points, parallel lines; a circle counts as its center) or"
    " [line, mm] (its length)",
    "radius": "[circle, mm]",
    "angle": "[line, line, degrees]",
}
CONSTRAINT_DOC = (
    "Constraints solved together in this call: the contours given are then a first"
    " approximation, adjusted to respect them (what is not constrained keeps its value). Each is"
    " one object: " + "; ".join(f"{{'{k}': {v}}}" for k, v in CONSTRAINTS.items()) + "."
    " Entities: circle 'bore' ('bore.center'); rectangle 'outline.center', sides"
    " 'outline.u_min|u_max|v_min|v_max', corner 'outline.u_min/v_min'; polygon 'hex.center',"
    " 'hex.side_1'; path lines and arcs 'p.seg_1', points 'p.p1' (start), 'p.p2' (end of seg_1)"
    "..., 'p.seg_2.center'; 'origin', 'u_axis', 'v_axis'; a face or round edge of the part,"
    " fixed: 'face:base.left', 'face:bore.side'. The result gives the solved contours and what is"
    " still free. edit_step: 'constraints': {'2': {'distance': [...]}} replaces the second one,"
    " null removes it."
)


@dataclass
class Entity:
    """A point, a line (two points) or a circle, as a function of the unknowns."""

    kind: str  # "point" | "line" | "circle"
    at: Callable[[np.ndarray], Any]
    name: str = ""
    center: Callable[[np.ndarray], np.ndarray] | None = None
    ends: tuple = ()  # unknowns of the point itself, or of the two ends of a segment
    path: str = ""  # for a segment: its contour
    turn: int = 0  # for an arc: +1 if it turns left, -1 right


@dataclass
class _Unknowns:
    values: list[float] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    order: list[int] = field(default_factory=list)  # 0: sizes, held first; 1: positions; 2: arcs
    sizes: list[int] = field(default_factory=list)  # must stay > 0
    turns: dict[str, int] = field(default_factory=dict)  # contour -> its angle

    def add(self, value: float, name: str, order: int, size: bool = False) -> int:
        self.values.append(float(value))
        self.names.append(name)
        self.order.append(order)
        if size:
            self.sizes.append(len(self.values) - 1)
        return len(self.values) - 1

    def point(self, p: Any, name: str) -> tuple[int, int]:
        return self.add(p[0], name, 1), self.add(p[1], name, 1)


def _bulge(a: np.ndarray, m: np.ndarray, b: np.ndarray) -> float:
    """tan(quarter of the arc angle), signed: one number instead of a point on the arc."""
    c, r = _circumcircle(a, m, b)
    chord = b - a
    left = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
    side = math.copysign(1.0, (m - a) @ left)
    h = (c - (a + b) / 2) @ left * side  # center above (+) or below the chord
    return side * (h + r) / (np.linalg.norm(chord) / 2)


def _circumcircle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, float]:
    m = 2 * np.array([b - a, c - a])
    o = np.linalg.solve(m, [b @ b - a @ a, c @ c - a @ a])
    return o, float(np.linalg.norm(o - a))


def _arc(a: np.ndarray, b: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(point at the middle, center, radius) of the arc from a to b of bulge k."""
    chord = b - a
    half = np.linalg.norm(chord) / 2
    left = np.array([-chord[1], chord[0]]) / (2 * half + 1e-300)
    k = k if abs(k) > 1e-9 else math.copysign(1e-9, k)
    mid = (a + b) / 2
    return (mid + left * k * half, mid + left * half * (k * k - 1) / (2 * k),
            half * (1 + k * k) / (2 * abs(k)))  # fmt: skip


class Model:
    """Unknowns and entities of the contours of one sketch."""

    def __init__(self, contours: list[dict], names: list[str],
                 external: Callable[[str], tuple]) -> None:  # fmt: skip
        self.contours, self.names, self.external = contours, names, external
        self.u = _Unknowns()
        self.entities: dict[str, Entity] = {
            "origin": Entity("point", lambda x: np.zeros(2)),
            "u_axis": Entity("line", lambda x: (np.zeros(2), np.array([1.0, 0]))),
            "v_axis": Entity("line", lambda x: (np.zeros(2), np.array([0, 1.0]))),
        }
        self.on: dict[str, set] = {}  # circle or line -> ends put on it by `coincident`
        self.put: list[Callable[[np.ndarray, dict], None]] = []  # writes a solution back
        self.paths: list[Callable[[np.ndarray], np.ndarray]] = []  # vertices, arc middles included
        for name, spec in zip(names, contours, strict=True):
            kind = next(k for k in ("rectangle", "circle", "polygon", "path") if k in spec)
            getattr(self, f"_{kind}")(name, spec[kind])
        for k, e in self.entities.items():
            e.name = k

    # ---- contours ----
    def _circle(self, name: str, b: dict) -> None:
        i, j = self.u.point(b.get("center", [0, 0]), f"{name}.center")
        r = self.u.add(b["radius"], f"{name}.radius", 0, size=True)

        def center(x: np.ndarray) -> np.ndarray:
            return x[[i, j]]

        self.entities[name] = Entity("circle", lambda x: (x[[i, j]], x[r]), center=center)
        self.entities[f"{name}.center"] = Entity("point", center)
        self.put.append(lambda x, s: s["circle"].update(center=_out(x[[i, j]]), radius=_out(x[r])))

    def _turned(self, name: str, local: Callable[[np.ndarray], np.ndarray], i: int, j: int,
                t: int, sides: list[str]) -> Callable:  # fmt: skip
        """Entities of a contour given by its corners around a center."""

        def corners(x: np.ndarray) -> np.ndarray:
            c, s = math.cos(x[t]), math.sin(x[t])
            return local(x) @ np.array([[c, s], [-s, c]]) + x[[i, j]]

        n = len(sides)
        self.entities[f"{name}.center"] = Entity("point", lambda x: x[[i, j]])
        self.entities[name] = Entity("contour", lambda x: x[[i, j]], center=lambda x: x[[i, j]])
        for k, side in enumerate(sides):
            self.entities[f"{name}.{side}"] = Entity(
                "line", lambda x, k=k: (corners(x)[k], corners(x)[(k + 1) % n])
            )
            after = sides[(k + 1) % n]
            corner = Entity("point", lambda x, k=k: corners(x)[(k + 1) % n])
            for a, b in ((side, after), (after, side)):
                self.entities[f"{name}.{a}/{b}"] = corner
                self.entities[f"{name}.{a}/{name}.{b}"] = corner
        return corners

    def _rectangle(self, name: str, b: dict) -> None:
        i, j = self.u.point(b.get("center", [0, 0]), f"{name}.center")
        p = self.u.add(b["size"][0], f"{name}.size", 0, size=True)
        q = self.u.add(b["size"][1], f"{name}.size", 0, size=True)
        t = self.u.add(math.radians(b.get("angle", 0)), f"{name}.angle", 0)
        self.u.turns[name] = t
        signs = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) / 2
        self._turned(name, lambda x: signs * x[[p, q]], i, j, t,
                     ["v_min", "u_max", "v_max", "u_min"])  # fmt: skip
        self.put.append(lambda x, s: s["rectangle"].update(
            center=_out(x[[i, j]]), size=_out(x[[p, q]]),
            angle=_out(math.degrees(x[t]))))  # fmt: skip

    def _polygon(self, name: str, b: dict) -> None:
        n = b["sides"]
        flat = math.cos(math.pi / n)
        i, j = self.u.point(b.get("center", [0, 0]), f"{name}.center")
        key = "radius" if "radius" in b else "across_flats"
        radius = b["radius"] if key == "radius" else b[key] / 2 / flat
        r = self.u.add(radius, f"{name}.{key}", 0, size=True)
        t = self.u.add(math.radians(b.get("angle", 0)), f"{name}.angle", 0)
        self.u.turns[name] = t
        ang = 2 * np.pi * np.arange(n) / n
        ring = np.column_stack([np.cos(ang), np.sin(ang)])
        self._turned(name, lambda x: ring * x[r], i, j, t, [f"side_{k + 1}" for k in range(n)])
        scale = 1.0 if key == "radius" else 2 * flat
        self.put.append(lambda x, s: s["polygon"].update(
            {"center": _out(x[[i, j]]), key: _out(x[r] * scale),
             "angle": _out(math.degrees(x[t]))}))  # fmt: skip

    def _path(self, name: str, b: dict) -> None:
        pts = [np.array(b["start"], float)]
        pts += [np.array(s.get("line_to", s.get("arc_to")), float) for s in b["segments"]]
        back = len(pts) > 2 and np.linalg.norm(pts[-1] - pts[0]) < 1e-6
        at = [self.u.point(p, f"{name}.p{k}") for k, p in
              enumerate(pts[:-1] if back else pts, 1)]  # fmt: skip
        if back:
            at.append(at[0])
        ends = [*zip(at, at[1:], strict=False)]
        if not back:
            ends.append((at[-1], at[0]))  # the line that closes the contour
        for k, p in enumerate(at, 1):
            self.entities[f"{name}.p{k}"] = Entity("point", lambda x, p=p: x[list(p)], ends=(p,))
        bulges: dict[int, int] = {}
        for k, (p, q) in enumerate(ends):
            seg = b["segments"][k] if k < len(b["segments"]) else {"line_to": None}
            full = f"{name}.seg_{k + 1}"
            if "line_to" in seg:
                self.entities[full] = Entity(
                    "line", lambda x, p=p, q=q: (x[list(p)], x[list(q)]), ends=(p, q), path=name
                )
                continue
            g = _bulge(pts[k], np.array(seg["through"], float), pts[k + 1])
            bulges[k] = w = self.u.add(g, f"{full} (curvature)", 2)

            def center(x: np.ndarray, p=p, q=q, w=w) -> np.ndarray:
                return _arc(x[list(p)], x[list(q)], x[w])[1]

            self.entities[full] = Entity(
                "circle", lambda x, p=p, q=q, w=w: _arc(x[list(p)], x[list(q)], x[w])[1:],
                center=center, ends=(p, q), path=name, turn=-1 if g > 0 else 1,
            )  # fmt: skip
            self.entities[f"{full}.center"] = Entity("point", center)

        def outline(x: np.ndarray) -> np.ndarray:
            out = []
            for k, (p, q) in enumerate(ends):
                out.append(x[list(p)])
                if k in bulges:
                    out.append(_arc(x[list(p)], x[list(q)], x[bulges[k]])[0])
            return np.array(out)

        def put(x: np.ndarray, s: dict) -> None:
            s["path"]["start"] = _out(x[list(at[0])])
            for k, seg in enumerate(s["path"]["segments"]):
                p, q = ends[k]
                seg["line_to" if "line_to" in seg else "arc_to"] = _out(x[list(q)])
                if k in bulges:
                    seg["through"] = _out(_arc(x[list(p)], x[list(q)], x[bulges[k]])[0])

        self.paths.append(outline)
        self.put.append(put)

    # ---- entities ----
    def find(self, ref: Any, where: str) -> Entity:
        if not isinstance(ref, str):
            raise CadError(f"{where}: {ref!r} is not an entity name.",
                           f"Entities: {self._known()}.")  # fmt: skip
        if ref.startswith("face:"):
            kind, *data = self.external(ref[5:])
            value = tuple(data)
            return Entity(kind, lambda x: value, ref,
                          (lambda x: value[0]) if kind == "circle" else None)  # fmt: skip
        if ref not in self.entities:
            raise CadError(f"{where}: no entity {ref!r} in this sketch.",
                           f"Entities: {self._known()}; or 'face:<face of the part>'.")  # fmt: skip
        return self.entities[ref]

    def _known(self) -> list[str]:
        return [k for k in self.entities if "/" not in k][:40]


def _out(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return [round(float(c), 9) + 0.0 for c in v]
    return round(float(v), 9) + 0.0


# ---- equations -----------------------------------------------------------------------------
def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _along(line: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    d = line[1] - line[0]
    return d / (np.hypot(*d) + 1e-12)


def _off(p: np.ndarray, line: tuple[np.ndarray, np.ndarray]) -> float:
    """Signed distance from a line, positive on its left (inside a rectangle)."""
    return _cross(_along(line), p - line[0])


def _sign(v: float) -> float:
    return -1.0 if v < -1e-9 else 1.0


def _contact(model: Model, ents: list[Entity]) -> list[int] | None:
    """Unknowns of the point two entities share: a common end, or an end put on the circle."""
    if len(ents) != 2:
        return None
    a, b = (set(e.ends) | model.on.get(e.name, set()) for e in ents)
    return next((list(p) for p in sorted(a & b)), None)


def equations(model: Model, kind: str, raw: Any, where: str, x0: np.ndarray,
              scale: float) -> Callable[[np.ndarray], list[float]]:  # fmt: skip
    """The residual of one constraint. Where there are several solutions (side of a line,
    inner or outer tangency), the one nearest to the values given is chosen here, once."""

    def bad(why: str = "") -> CadError:
        return CadError(f"{where}: {why or f'{raw!r} does not fit {kind}'}.",
                        f"{kind} takes {CONSTRAINTS[kind]}.")  # fmt: skip

    number = kind in ("distance", "radius", "angle")
    items = list(raw) if isinstance(raw, list) else [raw]
    value = 0.0
    if number:
        value = items.pop() if items else None
        if not isinstance(value, int | float) or isinstance(value, bool) or not value >= 0:
            raise bad(f"the last item must be a number >= 0, got {value!r}")
    ents = [model.find(r, where) for r in items]
    kinds = [e.kind for e in ents]

    def is_(*wanted: str) -> bool:
        return kinds == list(wanted)

    def point(e: Entity) -> Callable[[np.ndarray], np.ndarray]:
        if e.kind == "point":
            return e.at
        if e.center is None:
            raise bad(f"{e.name!r} is a line, a point is needed")
        return e.center

    f = [e.at for e in ents]
    if kind in ("horizontal", "vertical"):
        k = 1 if kind == "horizontal" else 0
        if is_("line"):
            return lambda x: [(f[0](x)[1] - f[0](x)[0])[k]]
        if len(ents) == 2 and "line" not in kinds:
            a, b = map(point, ents)
            return lambda x: [(b(x) - a(x))[k]]
    elif kind in ("parallel", "perpendicular", "angle") and is_("line", "line"):
        if kind == "parallel":
            return lambda x: [scale * _cross(_along(f[0](x)), _along(f[1](x)))]
        if kind == "perpendicular":
            return lambda x: [scale * float(_along(f[0](x)) @ _along(f[1](x)))]

        def turn(x: np.ndarray) -> float:
            a, b = _along(f[0](x)), _along(f[1](x))
            return math.atan2(_cross(a, b), float(a @ b))

        want = math.radians(value)
        options = [s * want + k * math.pi for s in (1, -1) for k in (-1, 0, 1)]
        best = min(options, key=lambda o: abs(math.sin((turn(x0) - o) / 2)))
        return lambda x: [scale * 2 * math.sin((turn(x) - best) / 2)]
    elif kind == "tangent" and (shared := _contact(model, ents)) and "circle" in kinds:
        # They meet at a known point: the radius there is square to the line (or in line with the
        # other radius). The distance form has no slope at the solution in this case.
        # An angle, and not a dot product, so that the other side is not a solution too.
        if kinds[0] == "line":
            f.reverse()

        def corner(x: np.ndarray) -> float:
            a = x[shared] - f[0](x)[0]
            b = _along(f[1](x)) if "line" in kinds else x[shared] - f[1](x)[0]
            return math.atan2(_cross(a, b), float(a @ b))

        options = (math.pi / 2, -math.pi / 2) if "line" in kinds else (0.0, math.pi)
        best = min(options, key=lambda o: abs(math.sin((corner(x0) - o) / 2)))
        if ents[0].path and ents[0].path == ents[1].path:  # smooth, never a cusp
            turns = ents[0].turn * ents[1].turn
            turn = ents[0].turn + ents[1].turn
            best = math.pi / 2 * turn if "line" in kinds else (0.0 if turns > 0 else math.pi)
        return lambda x: [scale * 2 * math.sin((corner(x) - best) / 2)]
    elif kind == "tangent" and is_("circle", "line"):
        return equations(model, kind, items[::-1], where, x0, scale)
    elif kind == "tangent" and is_("line", "circle"):
        s = _sign(_off(f[1](x0)[0], f[0](x0)))
        return lambda x: [s * _off(f[1](x)[0], f[0](x)) - f[1](x)[1]]
    elif kind == "tangent" and is_("circle", "circle"):

        def gap(x: np.ndarray, inner: bool) -> float:
            (a, r), (b, q) = f[0](x), f[1](x)
            return float(np.hypot(*(b - a))) - (abs(r - q) if inner else r + q)

        inner = abs(gap(x0, True)) < abs(gap(x0, False))
        return lambda x: [gap(x, inner)]
    elif kind == "coincident" and len(ents) == 2:
        if kinds[0] != "point":
            ents.reverse()
            kinds.reverse()
            f.reverse()
        if is_("point", "point"):
            return lambda x: list(f[1](x) - f[0](x))
        if is_("point", "line"):
            return lambda x: [_off(f[0](x), f[1](x))]
        if is_("point", "circle"):
            return lambda x: [float(np.hypot(*(f[0](x) - f[1](x)[0]))) - f[1](x)[1]]
    elif kind in ("concentric", "centered") and len(ents) == 2:
        if kind == "concentric" and "circle" not in kinds:
            raise bad()
        a, b = map(point, ents)
        return lambda x: list(b(x) - a(x))
    elif kind == "symmetric" and len(ents) == 3 and kinds[2] == "line":
        a, b = map(point, ents[:2])

        def mirror(x: np.ndarray) -> list[float]:
            p, q, line = a(x), b(x), f[2](x)
            out = [_off(p, line) + _off(q, line), float((q - p) @ _along(line))]
            return [*out, f[0](x)[1] - f[1](x)[1]] if kinds[:2] == ["circle"] * 2 else out

        return mirror
    elif kind == "equal" and is_("line", "line"):
        return lambda x: [
            float(np.hypot(*np.subtract(*f[0](x))) - np.hypot(*np.subtract(*f[1](x))))
        ]
    elif kind == "equal" and is_("circle", "circle"):
        return lambda x: [f[0](x)[1] - f[1](x)[1]]
    elif kind == "radius" and is_("circle"):
        return lambda x: [f[0](x)[1] - value]
    elif kind == "distance" and is_("line"):
        return lambda x: [float(np.hypot(*np.subtract(*f[0](x)))) - value]
    elif kind == "distance" and len(ents) == 2:
        if is_("line", "line"):

            def off(x: np.ndarray) -> float:
                a, b = f[0](x), f[1](x)
                return _off((b[0] + b[1]) / 2, a)

            s = _sign(off(x0))
            return lambda x: [s * off(x) - value,
                              scale * _cross(_along(f[0](x)), _along(f[1](x)))]  # fmt: skip
        if "line" in kinds:
            k = kinds.index("line")
            p, line = point(ents[1 - k]), f[k]
            s = _sign(_off(p(x0), line(x0)))
            return lambda x: [s * _off(p(x), line(x)) - value]
        a, b = map(point, ents)
        return lambda x: [float(np.hypot(*(b(x) - a(x)))) - value]
    raise bad()


# ---- resolution ----------------------------------------------------------------------------
class _System:
    def __init__(self, model: Model, constraints: list[Any]) -> None:
        self.model = model
        self.x0 = np.array(model.u.values)
        spans = [np.ptp([e.at(self.x0) for e in model.entities.values()
                         if e.kind == "point"], axis=0).max(),
                 *(self.x0[i] for i in model.u.sizes)]  # fmt: skip
        self.scale = max(1.0, float(max(spans)))
        self.said, self.parts = [], []
        turned: set[str] = set()
        known = model.entities
        for c in constraints:
            pair = c.get("coincident") if isinstance(c, dict) else None
            if isinstance(pair, list) and all(isinstance(e, str) and e in known for e in pair):
                for a, b in (pair, pair[::-1]) if len(pair) == 2 else ():
                    if known[a].kind == "point" and known[a].ends:
                        model.on.setdefault(b, set()).update(known[a].ends)
        for k, c in enumerate(constraints, 1):
            if not isinstance(c, dict) or len(c) != 1 or next(iter(c)) not in CONSTRAINTS:
                raise CadError(f"constraints[{k - 1}]: unknown constraint {c!r}.",
                               "Each one is an object with one key among"
                               f" {list(CONSTRAINTS)}.")  # fmt: skip
            (kind, raw), where = *c.items(), f"constraint {k} ({next(iter(c))})"
            self.said.append(f"constraint {k} {c}")
            self.parts.append(equations(model, kind, raw, where, self.x0, self.scale))
            if kind in ("horizontal", "vertical", "parallel", "perpendicular", "angle"):
                refs = raw if isinstance(raw, list) else [raw]
                turned |= {r.split(".")[0] for r in refs if isinstance(r, str)
                           and r in known and known[r].kind == "line"}  # fmt: skip
        # The angle of a rectangle or polygon is fixed unless a constraint is about directions.
        fixed = {i for name, i in model.u.turns.items() if name not in turned}
        self.free = [i for i in range(len(self.x0)) if i not in fixed]

    def residual(self, x: np.ndarray, which: list[int] | None = None) -> np.ndarray:
        parts = self.parts if which is None else [self.parts[k] for k in which]
        return np.array([r for f in parts for r in f(x)], float)

    def jacobian(self, x: np.ndarray, free: list[int], which: list[int] | None = None):
        out = []
        for i in free:
            h = 1e-6 * max(1.0, abs(x[i]))
            a, b = x.copy(), x.copy()
            a[i] -= h
            b[i] += h
            out.append((self.residual(b, which) - self.residual(a, which)) / (2 * h))
        return np.array(out).T

    def _good(self, x: np.ndarray, which: list[int] | None) -> bool:
        if not np.all(np.isfinite(x)) or np.abs(x - self.x0).max() > 20 * self.scale:
            return False  # "parallel at infinity" is not a solution
        if any(x[i] < 1e-6 for i in self.model.u.sizes):
            return False
        if any(x[i] * self.x0[i] <= 0 for i, k in enumerate(self.model.u.order) if k == 2):
            return False  # an arc keeps the side it was drawn on
        for outline in self.model.paths:
            p = outline(x)
            if np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).min() < 1e-6:
                return False
        return bool(np.abs(self.residual(x, which)).max(initial=0.0) < TOL)

    def solve(self, free: list[int], which: list[int] | None = None, tries: int = 1):
        """A solution near the values given, moving only `free`; None if there is none."""
        if self._good(self.x0, which):
            return self.x0.copy()
        if not free:
            return None
        rng = np.random.default_rng(0)
        low, high = np.full(len(self.x0), -np.inf), np.full(len(self.x0), np.inf)
        low[self.model.u.sizes] = 1e-7
        for i, k in enumerate(self.model.u.order):
            if k == 2:  # an arc keeps the side it was drawn on
                low[i], high[i] = (1e-4, np.inf) if self.x0[i] > 0 else (-np.inf, -1e-4)

        def full(y: np.ndarray) -> np.ndarray:
            x = self.x0.copy()
            x[free] = y
            return x

        for k in range(tries):
            # A start exactly on a singular point (two coincident points) is moved a little.
            y = self.x0[free] + rng.uniform(-1, 1, len(free)) * (self.scale * 0.02 * k)
            y = np.clip(y, low[free] + 1e-6, high[free] - 1e-6)
            sol = least_squares(lambda y: self.residual(full(y), which), y,
                                jac=lambda y: self.jacobian(full(y), free, which),
                                bounds=(low[free], high[free]),
                                xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=100)  # fmt: skip
            x = full(sol.x)
            if self._good(x, which):
                return x
        return None


def solve(contours: list[dict], names: list[str], constraints: list[Any],
          external: Callable[[str], tuple]) -> tuple[list[dict], dict[str, Any]]:  # fmt: skip
    """Contours that respect the constraints, and a report."""
    model = Model(contours, names, external)
    s = _System(model, constraints)
    if s.solve(s.free, tries=4) is None:
        raise _conflict(s)
    # Hold what the agent wrote, one value at a time, as long as a solution remains.
    free = list(s.free)
    for i in sorted(s.free, key=lambda i: (model.u.order[i], i)):
        rest = [j for j in free if j != i]
        if s.solve(rest) is not None:
            free = rest
    x = s.solve(free, tries=4)
    if x is None:
        x = s.solve(s.free, tries=4)
    for outline in model.paths:
        if _area(outline(x)) * _area(outline(s.x0)) <= 0:
            raise CadError("The constraints can only be met by turning a path over.",
                           "Give points closer to the final shape.")  # fmt: skip
    out = copy.deepcopy(contours)
    for put, spec, name in zip(model.put, out, names, strict=True):
        put(x, spec)
        spec["name"] = name
    jac = s.jacobian(x, s.free)
    rank = _rank(jac)
    report: dict[str, Any] = {"solved_contours": out, "degrees_of_freedom": len(s.free) - rank}
    if rank < len(s.free):
        null = np.linalg.svd(jac)[2][rank:]
        loose = np.linalg.norm(null, axis=0) > 1e-5
        report["not_fixed_by_constraints"] = list(
            dict.fromkeys(model.u.names[i] for i, v in zip(s.free, loose, strict=True) if v)
        )
    sized = [i for i in model.u.sizes if abs(x[i] - s.x0[i]) > 1e-6]
    if sized:
        report["sizes_changed"] = {
            f"{model.u.names[i]}{'' if 'size' not in model.u.names[i] else _which(model, i)}":
            f"{s.x0[i]:.6g} -> {x[i]:.6g}" for i in sized}  # fmt: skip
    redundant, done, start = [], 0, 0
    for k, f in enumerate(s.parts):
        start += len(f(x))
        now = _rank(jac[:start])
        if now == done:
            redundant.append(s.said[k])
        done = now
    if redundant:
        report["redundant"] = redundant
    return out, report


def _which(model: Model, i: int) -> str:
    return "[0]" if model.u.names[i + 1] == model.u.names[i] else "[1]"


def _rank(m: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(m, tol=1e-5)) if m.size else 0


def _area(p: np.ndarray) -> float:
    q = np.roll(p, -1, axis=0)
    return float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum() / 2)


def _conflict(s: _System) -> CadError:
    """A smallest set of constraints that cannot hold together."""
    keep = list(range(len(s.parts)))
    for k in list(keep):
        rest = [j for j in keep if j != k]
        if rest and s.solve(s.free, rest, tries=2) is None:
            keep = rest
    listed = "; ".join(s.said[k] for k in keep)
    arcs = any("seg_" in s.said[k] and "tangent" in s.said[k] for k in keep)
    hint = " An arc keeps the side it was drawn on: check its 'through' point." if arcs else ""
    if len(keep) == 1:
        return CadError(f"This constraint cannot be met: {listed}.",
                        "Check the entities and the value, or give contours closer to the"
                        " wanted shape." + hint)  # fmt: skip
    return CadError(f"These {len(keep)} constraints contradict each other: {listed}.",
                    "Nothing was drawn. Remove or change one of them; if they do agree, give"
                    " contours closer to the wanted shape." + hint)  # fmt: skip
