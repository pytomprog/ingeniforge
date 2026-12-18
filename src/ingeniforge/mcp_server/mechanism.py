"""Motions of an assembly: what moves with what, and the values that close a loop.

Numbers only, no CAD shape. Every free motion of a joint is a screw: a turn about an axis, a slide
along a direction, or both (a thread). An instance is carried by a chain of them, the outermost
first. Screws are written where they are at the `base` values; a body is then moved by the product
of the screws of its chain, each turned or pushed by how much its value differs from its base.

What ties values together is an equation: a closing joint (two bodies of different chains must
meet) or a relation (a gear). Some values are set, the others are found by Newton's method,
following the motion step by step so as to stay on the same side (elbow up or down).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

Key = tuple[str, str]  # (instance, motion)
CLOSED = 1e-5  # mm, what is left in a closed loop
STEP = 5.0  # degrees, or mm: largest move at once


@dataclass
class Screw:
    direction: np.ndarray
    center: np.ndarray | None  # None: a slide
    pitch: float = 0.0  # mm per degree

    def by(self, value: float) -> np.ndarray:
        out = np.eye(4)
        if self.center is None:
            out[:3, 3] = self.direction * value
            return out
        a, d = np.radians(value), self.direction
        k = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
        r = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
        out[:3, :3] = r
        out[:3, 3] = self.center - r @ self.center + d * self.pitch * value
        return out


def inverse(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


@dataclass
class Closing:
    """Body a must be on body b, but for the turns and slides that the joint leaves."""

    name: str
    a: list[Key]  # chains
    b: list[Key]
    gap: np.ndarray  # 4 x 4, from where a must be to where it is, at the base values
    center: np.ndarray
    turn: str  # "none", "axis" or "all"
    axis: np.ndarray | None
    slides: list[np.ndarray]
    size: float = 100.0  # mm: how much an angle counts
    between: tuple[str, str] = ("", "")
    sliding: tuple[str, ...] = ()  # names of the slides
    limits: dict[str, list[float]] | None = None

    @property
    def keys(self) -> set[Key]:
        return set(self.a) ^ set(self.b)  # what carries both changes nothing

    def left(self, moved: Callable[[list[Key]], np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(turn, shift) from where a should be to where it is, seen from b."""
        d = inverse(moved(self.b)) @ moved(self.a) @ self.gap
        return d[:3, :3], d[:3, :3] @ self.center + d[:3, 3] - self.center

    def errors(self, moved: Callable[[list[Key]], np.ndarray]) -> np.ndarray:
        r, u = self.left(moved)
        u = u - sum(((u @ s) * s for s in self.slides), np.zeros(3))
        if self.turn == "all":
            return u
        bad = (
            r @ self.axis - self.axis
            if self.turn == "axis"
            else Rotation.from_matrix(r).as_rotvec()
        )
        return np.concatenate([u, bad * self.size])

    def values(self, moved: Callable[[list[Key]], np.ndarray]) -> tuple[float | None, list[float]]:
        """(angle, slides) of the joint itself, once closed."""
        r, u = self.left(moved)
        angle = None
        if self.turn == "axis":
            x = np.cross(self.axis, np.eye(3)[np.argmin(np.abs(self.axis))])
            angle = float(np.degrees(np.arctan2(np.cross(x, r @ x) @ self.axis, x @ r @ x)))
        return angle, [float(u @ s) for s in self.slides]


@dataclass
class Relation:
    """follower = rule(driver), like two gears."""

    name: str
    driver: Key
    follower: Key
    rule: Callable[[float], float]

    @property
    def keys(self) -> set[Key]:
        return {self.driver, self.follower}


class Linkage:
    """Values tied together by some equations, and how to find those that are not set."""

    def __init__(self, keys: list[Key], base: dict[Key, float], screws: dict[Key, Screw],
                 closings: list[Closing], relations: list[Relation],
                 fixed: Iterable[Key] = (), first: Iterable[Key] = ()):  # fmt: skip
        """keys: in the order of the steps. fixed: set by a formula. first: those to find rather
        than the others."""
        self.keys, self.screws = keys, screws
        self.closings, self.relations = closings, relations
        self.base = np.array([base[k] for k in keys], float)
        self.at = {k: i for i, k in enumerate(keys)}
        self.loose = [i for i, k in enumerate(keys) if k not in set(fixed)]
        self.found = self._choose([self.at[k] for k in first if k in self.at])
        self.set = [i for i in range(len(keys)) if i not in self.found]

    # ---- geometry ----
    def mover(self, q: np.ndarray) -> Callable[[list[Key]], np.ndarray]:
        """Displacement of what a chain carries, from the base values to q."""
        done: dict[Key, np.ndarray] = {}

        def moved(chain: list[Key]) -> np.ndarray:
            out = np.eye(4)
            for k in chain:
                if k in self.at:
                    if k not in done:
                        i = self.at[k]
                        done[k] = self.screws[k].by(q[i] - self.base[i])
                    out = out @ done[k]
            return out

        return moved

    def errors(self, q: np.ndarray) -> np.ndarray:
        moved = self.mover(q)
        rows = [c.errors(moved) for c in self.closings]
        for r in self.relations:
            rows.append([q[self.at[r.follower]] - r.rule(q[self.at[r.driver]])])
        return np.concatenate(rows)

    def slopes(self, q: np.ndarray, which: list[int], now: np.ndarray) -> np.ndarray:
        out = np.empty((len(now), len(which)))
        for n, i in enumerate(which):
            p = q.copy()
            p[i] += 1e-4
            out[:, n] = (self.errors(p) - now) / 1e-4
        return out

    def _choose(self, first: list[int]) -> list[int]:
        """As many values to find as the equations can give, the last made first."""
        # A little aside: at a dead point some motions look as if they did nothing.
        shake = np.random.default_rng(0).uniform(0.5, 2, (2, len(self.keys)))
        slopes = []
        for s in shake:
            q = self.base + s
            slopes.append(self.slopes(q, list(range(len(self.keys))), self.errors(q)))
        self.rank, out = 0, []
        for i in [*first, *(i for i in reversed(self.loose) if i not in first)]:
            if i in self.loose:
                rank = min(int(np.linalg.matrix_rank(s[:, [*out, i]], tol=1e-5)) for s in slopes)
                if rank > len(out):
                    out.append(i)
        self.rank = max(int(np.linalg.matrix_rank(s, tol=1e-5)) for s in slopes)
        return sorted(out)

    def closed_after_a_turn(self, i: int) -> bool:
        """Is one turn of a value the same position as none? Not for a screw, nor a gear that then
        turns by a part of a turn."""
        if self.screws[self.keys[i]].pitch:
            return False
        q = self.base.copy()
        for r in self.relations:  # they are lines: a step of 360 moves the followers as much
            if r.driver == self.keys[i]:
                by = r.rule(q[i] + 360) - r.rule(q[i])
                turns = self.screws[r.follower].center is not None
                if abs(by) > 1e-6 and not (turns and abs(by % 360) < 1e-6):
                    return False
        return True

    # ---- solving ----
    def closed(self, q: np.ndarray) -> bool:
        return bool(np.abs(self.errors(q)).max(initial=0) < CLOSED)

    def correct(self, q: np.ndarray, which: list[int] | None = None, tries: int = 60
                ) -> tuple[np.ndarray, bool]:  # fmt: skip
        """Levenberg-Marquardt on the values to find, or on `which`."""
        which = self.found if which is None else which
        q, damp = q.copy(), 1e-6
        now = self.errors(q)
        for _ in range(tries):
            if np.abs(now).max(initial=0) < CLOSED / 100 or not which:
                break
            j = self.slopes(q, which, now)
            a, g = j.T @ j, j.T @ now
            for _ in range(12):
                step = np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), -g)
                step *= min(1.0, 40 / (np.abs(step).max() + 1e-12))
                p = q.copy()
                p[which] += step
                new = self.errors(p)
                if new @ new < now @ now:
                    damp = max(damp / 10, 1e-12)
                    break
                damp *= 10
            else:
                break
            small = now @ now - new @ new < 1e-14 * (now @ now)
            q, now = p, new
            if small:
                break
        return q, bool(np.abs(now).max(initial=0) < CLOSED)

    def first_close(self, q: np.ndarray) -> np.ndarray | None:
        """From a guess that may be far: the nearest way to close, then others."""
        turns = [i for i in self.found if self.screws[self.keys[i]].center is not None]
        for by in (0, 30, -30, 75, -75, 120, -120, 180):
            for only in [turns] if not by else [*([i] for i in turns), turns]:
                p = q.copy()
                p[only] += by
                p, ok = self.correct(p)
                if ok:
                    return p
        return None

    def follow(self, q: np.ndarray, target: dict[int, float]) -> tuple[np.ndarray, bool]:
        """From the closed position q to other values of those that are set. Where it stops if it
        cannot go on, and False."""
        far = max((abs(v - q[i]) for i, v in target.items()), default=0)
        steps = max(1, int(np.ceil(far / STEP))) if self.closings else 1
        start, last, done = q.copy(), q, 0.0
        before: np.ndarray | None = None  # the position before, to go on in the same direction
        size = 1.0 / steps
        while done < 1 - 1e-12:
            to = min(1.0, done + size)
            p = last.copy()
            if before is not None and before[1] > 0:
                p = last + (last - before[0]) * (to - done) / before[1]
            for i, v in target.items():
                p[i] = v if to == 1 else start[i] + (v - start[i]) * to
            p, ok = self.correct(p)
            jump = np.abs(p - last)[self.found].max(initial=0) if self.closings else 0
            if ok and (jump < 60 or not self.closings):
                before, last, done = (last, to - done), p, to
                continue
            size /= 4
            if size * far < 1e-3 or size < 1e-7:
                return last, False
        return last, True
