"""Where a wire can pass among the parts, and the shape it takes. Numbers only, no CAD shape.

The surfaces of the parts are points with a normal (`surface_points`), in groups that move as one
piece. A grid gives the shortest way around them; a chain of points with the real length of the
wire is then relaxed: it keeps its length, bends as little as it can and stays off the parts.
A real wire never falls twice in the same way: the shape is an estimate, the lengths are not.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
from build123d import Shape
from scipy.linalg import solveh_banded
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ingeniforge.kernel.cached import per_shape
from ingeniforge.kernel.measure import triangles

PITCH = 1.0  # mm between the points of a surface
CELLS = 1_200_000  # of the grid
COARSE = 1.5  # mm: side of a cell, more for a large object
AROUND = 20.0  # mm: how far out of the object a wire may go
SHORTEST = 1.0  # mm: least length that a wire goes straight out of a pin
STEP = 1.0  # mm between the points of a settled wire
PULL = 0.9  # of its length: a wire has no more than it needs
LIMIT = 20.0  # weight of the smallest radius
HOLD = 0.05  # weight of the lines of a tidy wire
STIFF = 1.0  # weight of going straight
OFF_PARTS = 0.3  # mm between a wire and a part
FAN = 2.5  # mm after the straight ends, where wires on the same pin part from each other
NEAR = 1.8  # price of a cell against a part
TRIED = 400_000  # cells, before giving up
SQUARE = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
BESIDE = 18.0  # mm: how far from the two ends a tidy wire looks for its way first
CORNER = 12.0  # cells: how much longer a way may be to have one corner less
MOVES = [d for d in product((-1, 0, 1), repeat=3) if any(d)]


@per_shape
def surface_points(shape: Shape) -> tuple[np.ndarray, np.ndarray]:
    """Points all over the surface, PITCH apart at most, and the normals, outwards."""
    points, normals = [], []
    for f in shape.faces():
        v, tri = triangles(f, 0.1, 0.4)
        if not len(tri):
            continue
        t = v[tri]
        sides = np.linalg.norm(t[:, [1, 2, 0]] - t, axis=2)  # ab, bc, ca
        first = np.argmax(sides, axis=1)
        a, b, c = (t[np.arange(len(t)), (first + k) % 3] for k in range(3))
        n = np.cross(b - a, c - a)
        twice = np.linalg.norm(n, axis=1)
        keep = twice > 1e-9
        a, b, c, n, twice = a[keep], b[keep], c[keep], n[keep], twice[keep]
        long = sides.max(axis=1)[keep]
        # rows from the longest side to the opposite corner
        nu = np.ceil(long / (0.8 * PITCH)).astype(int) + 1
        nv = np.ceil(twice / long / (0.8 * PITCH)).astype(int) + 1
        of = np.repeat(np.arange(len(a)), nu * nv)
        rank = np.arange(len(of)) - np.repeat(np.cumsum(nu * nv) - nu * nv, nu * nv)
        s = (rank % nu[of]) / (nu[of] - 1)
        r = (rank // nu[of]) / (nv[of] - 1)
        points.append(a[of] + (b - a)[of] * (s * (1 - r))[:, None] + (c - a)[of] * r[:, None])
        normals.append((n / twice[:, None])[of])
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 3))
    p, n = np.concatenate(points), np.concatenate(normals)
    # thin triangles give many points at the same place: one for each small box and direction
    key = np.concatenate([np.round(p / (PITCH * 0.3)), np.round(n)], axis=1).astype(np.int64)
    _, one = np.unique(key, axis=0, return_index=True)
    return p[one], n[one]


def put(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:3, :3].T + m[:3, 3]


@dataclass
class Group:
    """Parts that always move together, where they are at rest."""

    points: np.ndarray
    normals: np.ndarray
    owner: np.ndarray  # index in names
    names: list[str]
    tree: cKDTree = field(init=False)

    def __post_init__(self) -> None:
        self.tree = cKDTree(self.points)


class Scene:
    """The parts in one position. moved: the displacement of each group from rest."""

    def __init__(self, groups: list[Group], moved: list[np.ndarray] | None = None):
        self.groups = groups
        self.moved = moved or [np.eye(4) for _ in groups]
        self.back = [np.linalg.inv(m) for m in self.moved]
        self._grid: Grid | None = None

    def near(self, p: np.ndarray, reach: float, skip: int | None = None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
        """For each point: distance to the nearest surface point (inf beyond reach), that point,
        its normal, and (group, owner)."""
        best = np.full(len(p), np.inf)
        at, normal = np.zeros((len(p), 3)), np.zeros((len(p), 3))
        who = np.full((len(p), 2), -1)
        for i, g in enumerate(self.groups):
            if i == skip:
                continue
            d, k = g.tree.query(put(self.back[i], p), distance_upper_bound=reach)
            hit = d < best
            if hit.any():
                k = k[hit]
                best[hit] = d[hit]
                at[hit] = put(self.moved[i], g.points[k])
                normal[hit] = g.normals[k] @ self.moved[i][:3, :3].T
                who[hit, 0], who[hit, 1] = i, g.owner[k]
        return best, at, normal, who

    def name(self, who: np.ndarray) -> str:
        return self.groups[who[0]].names[who[1]]

    def crossed(self, path: np.ndarray, every: bool = False) -> list[tuple[str, np.ndarray]]:
        """The surfaces that a line goes through: whose, and where. One place for each part, or
        all of them in order (several near the same place) if `every`."""
        if len(path) < 2:  # a short wire, all within the leads near its pins
            return []
        p = resample(path, step=PITCH / 2)
        middle = (p[1:] + p[:-1]) / 2
        d, at, n, who = self.near(middle, 1.5 * PITCH)
        hit = np.isfinite(d)
        a = np.einsum("ij,ij->i", p[:-1] - at, n)
        b = np.einsum("ij,ij->i", p[1:] - at, n)
        hit &= a * b <= 0
        hit &= np.abs(a - b) > 1e-9
        through = p[:-1] + (p[1:] - p[:-1]) * (a / np.where(a == b, 1, a - b))[:, None]
        hit &= np.linalg.norm(through - at, axis=1) < 0.75 * PITCH
        if every:
            return [(self.name(who[k]), through[k]) for k in np.flatnonzero(hit)]
        out: dict[str, np.ndarray] = {}
        for k in np.flatnonzero(hit):
            out.setdefault(self.name(who[k]), through[k])
        return list(out.items())

    def way_out(self, p: np.ndarray, clear: float, ways: list[np.ndarray], first: bool,
                least: float) -> tuple[np.ndarray, float, list[str]]:  # fmt: skip
        """Direction in which a wire leaves a pin, how far it goes straight, and what is in the way
        if there is no free direction. ways: those allowed; the first one is taken if it can be,
        when `first`. Where there is little room (under a board), it turns sooner."""
        steps = np.arange(0.5, 12.5, 0.5)
        found, blocked = [], []
        for rank, d in enumerate(ways):
            free = ~np.isfinite(self.near(p + d * steps[:, None], clear)[0])
            walls = self.crossed(np.array([p + d * 0.8, p + d * steps[-1]]))
            if walls:
                free &= steps < min(float((x - p) @ d) for _, x in walls) - 0.2
                blocked.append(walls[0][0])
            far = steps[free & (steps >= least)][:1]
            near = steps[free & (steps >= SHORTEST)][-1:]
            if not len(far) and not len(near):
                continue
            length = float(far[0] if len(far) else near[0])
            if first and rank == 0:
                return d, length, []
            found.append((length + rank * 0.01 + (0 if len(far) else 6), rank, d, length))
        if not found:
            return ways[0], least, list(dict.fromkeys(blocked))
        _, _, d, length = min(found, key=lambda f: f[:2])
        return d, length, []

    def grid(self, tunnels: list[tuple[np.ndarray, np.ndarray]], around: Any = None) -> Grid:
        """around: points that the grid must hold too, so that several grids have the same cells."""
        if self._grid is None:
            self._grid = Grid(self, tunnels, around)
        return self._grid


class Grid:
    """The space around the parts in small cells, to find the shortest way."""

    def __init__(self, scene: Scene, tunnels: list[tuple[np.ndarray, np.ndarray]],
                 around: Any = None):  # fmt: skip
        """tunnels: (from, to), kept free: the way out of a pin, a hole chosen for a wire."""
        pts = [put(m, g.points) for g, m in zip(scene.groups, scene.moved, strict=True)]
        ends = np.array([p for t in tunnels for p in t]).reshape(-1, 3)
        every = np.concatenate([*pts, ends, *([around] if around is not None else [])])
        self.lo = every.min(axis=0) - AROUND
        size = every.max(axis=0) + AROUND - self.lo
        self.h = max(COARSE, float(np.cbrt(size.prod() / CELLS)))
        self.shape = tuple(int(x) + 1 for x in np.ceil(size / self.h))  # not numpy: slow
        full = np.zeros(self.shape, bool)
        full[tuple(self.cell(np.concatenate(pts)).T)] = True
        near = binary_dilation(full, np.ones((3, 3, 3), bool))
        for a, b in tunnels:
            line = resample(np.array([a, b]), step=self.h / 3)
            full[tuple(self.cell(line).T)] = False
        self.full = full
        free = ~full
        # a move is allowed when every cell of the box it spans is free
        bits = np.zeros(self.shape, np.int32)
        for i, d in enumerate(MOVES):
            ok = free.copy()
            for part in product(*[(0, x) if x else (0,) for x in d]):
                ok &= self._shifted(free, part)
            bits |= ok.astype(np.int32) << i
        self.bits = bits.ravel()
        self.cost = np.where(near, NEAR, 1.0).ravel()
        nx, ny, nz = self.shape
        self.steps = [(1 << i, (d[0] * ny + d[1]) * nz + d[2], float(np.linalg.norm(d)))
                      for i, d in enumerate(MOVES)]  # fmt: skip
        self._fars = {by: far for _, by, far in self.steps}

    @staticmethod
    def _shifted(a: np.ndarray, by: tuple[int, ...]) -> np.ndarray:
        """a seen from a step away; nothing outside."""
        out = np.zeros_like(a)
        to = tuple(slice(max(0, -d), a.shape[k] - max(0, d)) for k, d in enumerate(by))
        of = tuple(slice(max(0, d), a.shape[k] - max(0, -d)) for k, d in enumerate(by))
        out[to] = a[of]
        return out

    def cell(self, p: np.ndarray) -> np.ndarray:
        c = np.floor((np.atleast_2d(p) - self.lo) / self.h).astype(int)
        return np.clip(c, 0, np.array(self.shape) - 1)

    def open(self, a: np.ndarray, b: np.ndarray, taken: np.ndarray | None = None) -> bool:
        cells = tuple(self.cell(resample(np.array([a, b]), step=self.h / 3)).T)
        if self.full[cells].any():
            return False
        return taken is None or not taken[np.ravel_multi_index(cells, self.shape)].any()

    def way(self, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
        """Shortest way from a to b around the parts, as few straight lines. None: no way."""
        if self.open(a, b):
            return np.array([a, b])
        _, ny, nz = self.shape
        (s, e) = (tuple(int(x) for x in self.cell(p)[0]) for p in (a, b))
        start, end = ((c[0] * ny + c[1]) * nz + c[2] for c in (s, e))

        def left(i: int) -> float:
            x, y, z = i // (ny * nz) - e[0], i // nz % ny - e[1], i % nz - e[2]
            return (x * x + y * y + z * z) ** 0.5

        best, came, done = {start: 0.0}, {start: start}, set()
        heap = [(left(start), start)]
        bits, cost, steps = self.bits, self.cost, self.steps
        while heap and len(done) < TRIED:
            _, i = heapq.heappop(heap)
            if i in done:
                continue
            done.add(i)
            if i == end:
                break
            can, g = int(bits[i]), best[i]
            for bit, by, far in steps:
                if can & bit and (j := i + by) not in done:
                    to = g + far * cost[j]
                    if to < best.get(j, 1e18):
                        best[j], came[j] = to, i
                        heapq.heappush(heap, (to + left(j), j))
        if end not in done:
            return None
        cells, i = [], end
        while i != start:
            cells.append(i)
            i = came[i]
        cells = np.array(cells[::-1][:-1], int)
        xyz = np.stack([cells // (ny * nz), cells // nz % ny, cells % nz], axis=1)
        return self._pulled(np.concatenate([[a], self.lo + (xyz + 0.5) * self.h, [b]]))

    def _left(self, end: np.ndarray, price: np.ndarray, lo: np.ndarray, hi: np.ndarray,
              moves: list[tuple[int, int, int]]
              ) -> np.ndarray:  # fmt: skip
        """What is left to pay from each cell of a block to `end`, corners apart; inf elsewhere."""
        size = tuple(hi - lo)
        _, ny, nz = self.shape
        x, y, z = np.ogrid[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        there = ((x * ny + y) * nz + z).ravel()
        cost, bits, near = price[there], self.bits[there].reshape(size), np.arange(len(there))
        near = near.reshape(size)
        rows, columns, far = [], [], []
        for d in moves:
            by = [slice(max(0, -v), n - max(0, v)) for v, n in zip(d, size, strict=True)]
            to = [slice(max(0, v), n - max(0, -v)) for v, n in zip(d, size, strict=True)]
            ok = (bits[tuple(by)] & (1 << MOVES.index(d))) != 0
            rows.append(near[tuple(to)][ok])  # from the end: the way back
            columns.append(near[tuple(by)][ok])
            far.append(np.full(len(rows[-1]), float(np.linalg.norm(d))))
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        graph = csr_matrix(
            (cost[rows] * np.concatenate(far), (rows, columns)), shape=(len(there), len(there))
        )
        out = np.full(len(price), np.inf)
        out[there] = dijkstra(graph, indices=int(near[tuple(end - lo)]))
        return out

    def _block(self, s: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cells around both ends."""
        reach = int(BESIDE / self.h)
        return (np.maximum(np.minimum(s, e) - reach, 0),
                np.minimum(np.maximum(s, e) + reach + 1, np.array(self.shape)))  # fmt: skip

    def way_beside(self, a: np.ndarray, b: np.ndarray, price: np.ndarray, taken: np.ndarray
                   ) -> np.ndarray | None:  # fmt: skip
        """As `way`, with a price for each cell. taken: the cells of other wires, gone through
        only if they are paid."""
        if self.open(a, b, taken):
            return np.array([a, b])
        flat = np.array([self.shape[1] * self.shape[2], self.shape[2], 1])
        s, e = self.cell(a)[0], self.cell(b)[0]
        left = self._left(e, price, *self._block(s, e), MOVES)
        i, end, cells = int(s @ flat), int(e @ flat), []
        if not np.isfinite(left[i]):
            return self.way(a, b)  # farther, the others not looked at
        while i != end:  # down to the end
            can = int(self.bits[i])
            i = min((i + by for bit, by, _ in self.steps if can & bit),
                    key=lambda j, i=i: left[j] + price[j] * self._far(j - i))  # fmt: skip
            cells.append(i)
        xyz = np.stack(np.unravel_index(np.array(cells[:-1], int), self.shape), axis=1)
        return self._pulled(np.concatenate([[a], self.lo + (xyz + 0.5) * self.h, [b]]), taken)

    def _far(self, by: int) -> float:
        return self._fars[by]

    # ---- square corners ----
    def square(self, a: np.ndarray, b: np.ndarray, price: np.ndarray) -> np.ndarray | None:
        """Way from a to b along X, Y and Z, with few corners. price: of each cell."""
        _, ny, nz = self.shape
        s, e = self.cell(a)[0], self.cell(b)[0]
        start, end = (int(c @ [ny * nz, nz, 1]) for c in (s, e))
        if start == end:
            return np.array([a, b])
        for lo, hi in (self._block(s, e), (np.zeros(3, int), np.array(self.shape))):
            left = self._left(e, price, lo, hi, SQUARE)
            if np.isfinite(left[start]):
                break
        else:
            return None
        plane = ny * nz
        steps = [(k, *self.steps[MOVES.index(d)][:2]) for k, d in enumerate(SQUARE)]
        left, price = left.tolist(), price.tolist()  # faster than arrays here
        best, came, done = {(start, -1): 0.0}, {}, set()
        heap = [(left[start], start, -1)]
        bits, last = self.bits, None
        while heap and len(done) < TRIED:
            _, i, side = heapq.heappop(heap)
            if (i, side) in done:
                continue
            done.add((i, side))
            if i == end:
                last = (i, side)
                break
            can, g = int(bits[i]), best[i, side]
            for k, bit, by in steps:
                if not can & bit or (side >= 0 and k == side ^ 1):
                    continue
                j = i + by
                if (j, k) in done or left[j] == np.inf:
                    continue
                to = g + price[j] + (CORNER if side >= 0 and k != side else 0)
                if to < best.get((j, k), 1e18):
                    best[j, k], came[j, k] = to, (i, side)
                    heapq.heappush(heap, (to + left[j], j, k))
        if last is None:
            return None
        cells = []
        while last is not None:
            cells.append(last[0])
            last = came.get(last)
        c = np.array(cells[::-1], int)
        p = self.lo + (np.stack([c // plane, c // nz % ny, c % nz], axis=1) + 0.5) * self.h
        turn = np.any(np.diff(p[1:], axis=0).round(6) != np.diff(p[:-1], axis=0).round(6), axis=1)
        p = p[np.concatenate([[True], turn, [True]])]
        return self._aligned(p, a, b)

    def _aligned(self, p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Move the first and last straight lines from the middle of the cells to a and b."""
        q = p.copy()
        for k in range(3):
            same = np.isclose(p[:, k], p[0, k])
            first = len(p) if same.all() else int(np.argmin(same))
            q[:first, k] = a[k]
            if first < len(p):
                same = np.isclose(p[:, k], p[-1, k])[::-1]
                q[len(p) - int(np.argmin(same)) :, k] = b[k]
        q = np.concatenate([[a], q[1:-1] if len(q) > 2 else q[:0], [b]])
        if all(self.open(x, y) for x, y in zip(q, q[1:], strict=False)):
            return q
        return np.concatenate([[a], p, [b]])

    def _pulled(self, p: np.ndarray, taken: np.ndarray | None = None) -> np.ndarray:
        """Pull the string: skip the points that the next ones see."""
        out, i = [0], 0
        while i < len(p) - 1:
            lo, hi = i + 1, len(p) - 1
            if not self.open(p[i], p[hi], taken):
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (mid, hi) if self.open(p[i], p[mid], taken) else (lo, mid)
                hi = lo
            out.append(hi)
            i = hi
        return p[out]


# ---- lines ----
def length_of(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def rounded(path: np.ndarray, radius: float) -> np.ndarray:
    """The same line with round corners."""
    keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-6])
    path = path[keep]
    out = [path[0]]
    for a, b, c in zip(path, path[1:], path[2:], strict=False):
        u, v = a - b, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if np.linalg.norm(np.cross(u, v)) < 1e-3 * lu * lv:  # straight on
            continue
        r = min(radius, lu / 2, lv / 2)
        start, end = b + u / lu * r, b + v / lv * r
        for t in np.linspace(0, 1, 6):
            out.append((1 - t) ** 2 * start + 2 * t * (1 - t) * b + t * t * end)
    out = np.array([*out, path[-1]])
    return out[np.concatenate([[True], np.linalg.norm(np.diff(out, axis=0), axis=1) > 0.02])]


def resample(path: np.ndarray, count: int | None = None, step: float = 1.0) -> np.ndarray:
    """Points at equal distances along a line."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if count is None:
        count = int(np.ceil(s[-1] / step)) + 1
    t = np.linspace(0, s[-1], max(count, 2))
    return np.stack([np.interp(t, s, path[:, k]) for k in range(3)], axis=1)


def tightest(path: np.ndarray) -> float:
    """Smallest radius of curvature, the ends apart (they are held straight)."""
    p = resample(path, step=2.0)[3:-3]
    if len(p) < 5:
        return np.inf
    a, b, c = p[:-4:1], p[2:-2], p[4:]
    sides = [np.linalg.norm(x - y, axis=1) for x, y in ((a, b), (b, c), (c, a))]
    twice = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return float((sides[0] * sides[1] * sides[2] / np.maximum(2 * twice, 1e-9)).min())


@dataclass
class Strand:
    """A wire to settle. path: the way found for it."""

    path: np.ndarray
    radius: float
    bend: float  # smallest radius of its curves
    leads: tuple[float, float]  # length held straight at each end
    length: float | None = None  # a real length, to fit in; None: no more than it needs
    held: list[np.ndarray] = field(default_factory=list)  # points it must pass through
    firm: bool = False  # keeps its straight lines (a tidy wire)


def settled(strands: list[Strand], scenes: list[Scene], rounds: int = 240) -> list[np.ndarray]:
    """The shapes of wires that follow their ways: curves no tighter than `bend`, out of the parts
    and out of each other, as far as there is room. scenes: for each wire, what it must avoid.

    Each round, every demand gives the place it would like for the points that do not meet it; a
    linear system then finds the points that satisfy them best together. Curves stay smooth, as
    stiffness is in the system itself."""
    if not strands:
        return []
    now = np.array([length_of(s.path) for s in strands])
    want = np.array([max(a, s.length or 0) for a, s in zip(now, strands, strict=True)])
    real = np.array([s.length is not None for s in strands])
    count = np.maximum(np.ceil(want / STEP).astype(int) + 1, 8)
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    of = np.repeat(np.arange(len(strands)), count)
    rank = np.arange(len(of)) - first[of]
    back = count[of] - 1 - rank  # from the other end
    p = np.concatenate([resample(s.path, n) for s, n in zip(strands, count, strict=True)])
    radius, bend = (np.array([getattr(s, k) for s in strands])[of] for k in ("radius", "bend"))
    firm, leads = np.array([s.firm for s in strands])[of], np.array([s.leads for s in strands])[of]
    ends = np.array([[s.path[0], s.path[-1]] for s in strands])
    ways = np.array([[_unit(s.path[1] - s.path[0]), _unit(s.path[-2] - s.path[-1])]
                     for s in strands])  # fmt: skip
    held = [(first[w] + 1 + int(np.argmin(np.linalg.norm(
                p[first[w] + 1 : first[w] + count[w] - 1] - v, axis=1))), v)
            for w, s in enumerate(strands) for v in s.held]  # fmt: skip
    i1, i2 = np.flatnonzero(back > 0), np.flatnonzero((rank > 0) & (back > 0))
    by_scene = {id(s): (s, np.flatnonzero(np.array([x is s for x in scenes])[of])) for s in scenes}
    # where there is too much wire, it goes to the side its ends point to
    out = np.array([_unit(w[0] + w[1] + [0, 0, 1e-3]) for w in ways])[of]
    swell = np.sin(np.pi * rank / (count[of] - 1))[:, None] * out
    pull = np.array([1.0 if s.firm else PULL for s in strands])
    start = p.copy()
    slack = np.where(real, (want - now) / now, 0)[of]
    best = [(np.inf, p[a : a + n].copy()) for a, n in zip(first, count, strict=True)]
    for k in range(rounds):
        part = k / rounds
        grown = min(1.0, (k + 1) / (0.6 * rounds))
        step = np.diff(p, axis=0)[i1]
        far = np.linalg.norm(step, axis=1)
        has = np.bincount(of[i1], far)
        tight = now + (want - now) * grown
        loose = has * (pull if part < 0.75 else 1.0)
        seg = (np.where(real, tight, loose) / (count - 1))[of]
        even = (has / (count - 1))[of]

        # what each point should be: weights and places
        weight, place = np.full(len(p), 0.03), p * 0.03
        weight[firm] += HOLD  # a tidy wire stays on its lines if it can
        place[firm] += HOLD * start[firm]
        if grown < 1 and slack.any():
            place += 0.03 * swell * np.minimum(0.8, 2 * slack)[:, None]
        end = np.where(rank * even < leads[:, 0] + FAN, 0,
                       np.where(back * even < leads[:, 1] + FAN, 1, -1))  # fmt: skip
        pairs = cKDTree(p).query_pairs(2 * float(radius.max()) + 0.2, output_type="ndarray")
        i, j = pairs[of[pairs[:, 0]] != of[pairs[:, 1]]].T
        v = p[i] - p[j]
        d = np.maximum(np.linalg.norm(v, axis=1), 1e-3)
        over = radius[i] + radius[j] + 0.12 - d
        pin = (end[i] >= 0) & (end[j] >= 0)  # on a pin that they share, they may touch
        pin &= np.linalg.norm(ends[of[i], end[i]] - ends[of[j], end[j]], axis=1) < 1
        ok = (over > 0) & ~pin
        firmness = 0.3 + 3 * part
        push = (v / d[:, None] * over[:, None] / 2)[ok]
        for x, f in ((i[ok], 1), (j[ok], -1)):
            np.add.at(weight, x, firmness)
            np.add.at(place, x, firmness * (p[x] + f * push))
        for s, mine in by_scene.values():
            d, at, normal, _ = s.near(p[mine], 3 * PITCH)
            deep = np.einsum("ij,ij->i", p[mine] - at, normal) < 0  # inside a part
            away = np.where(deep[:, None], normal, (p[mine] - at) / np.maximum(d, 1e-6)[:, None])
            need = np.where(np.isfinite(d), radius[mine] + OFF_PARTS + np.where(deep, d, -d), 0)
            hit = need > 0
            x = mine[hit]
            weight[x] += 2 * firmness
            place[x] += 2 * firmness * (p[x] + away[hit] * np.minimum(need[hit], PITCH)[:, None])
        for side, at in ((0, rank), (1, back)):
            x = np.flatnonzero(at * even <= np.maximum(leads[:, side], 1e-6))
            weight[x] = 1e4
            place[x] = 1e4 * (ends[of[x], side] + ways[of[x], side] * (at[x] * even[x])[:, None])
        for x, v in held:
            weight[x], place[x] = 1e4, 1e4 * v

        # the system: five diagonals, the wires one after the other
        main, next1, next2 = weight, np.zeros(len(p)), np.zeros(len(p))
        link = np.where(real[of[i1]], 8.0, 0.6)
        gap = step * (seg[i1] / np.maximum(far, 1e-9))[:, None] * link[:, None]
        main[i1] += link
        main[i1 + 1] += link
        next1[i1] -= link
        place[i1] -= gap
        place[i1 + 1] += gap
        turn = p[i2 - 1] - 2 * p[i2] + p[i2 + 1]
        most = even[i2] ** 2 / bend[i2]
        size = np.maximum(np.linalg.norm(turn, axis=1), 1e-9)
        for w, f in ((np.full(len(i2), LIMIT), np.minimum(1, most / size)),
                     (np.where(firm[i2], 0.0, STIFF * (1 - part)), np.zeros(len(i2)))):  # fmt: skip
            main[i2 - 1] += w
            main[i2] += 4 * w
            main[i2 + 1] += w
            next1[i2 - 1] -= 2 * w
            next1[i2] -= 2 * w
            next2[i2 - 1] += w
            to = turn * (w * f)[:, None]
            place[i2 - 1] += to
            place[i2] -= 2 * to
            place[i2 + 1] += to
        band = np.zeros((3, len(p)))
        band[2], band[1, 1:], band[0, 2:] = main, next1[:-1], next2[:-2]
        move = solveh_banded(band, place) - p
        # never far at once, so that a surface is not jumped over
        p += move * np.minimum(1, 0.7 * PITCH / np.maximum(np.linalg.norm(move, axis=1), 1e-9))[
            :, None]  # fmt: skip

        if k % 20 == 19 and part < 0.85:
            for w, s in enumerate(strands):
                _unkink(p[first[w] : first[w] + count[w]], s, scenes[w])
        if part > 0.6 and (k % 8 == 7 or k == rounds - 1):
            for w, s in enumerate(strands):
                q = p[first[w] : first[w] + count[w]]
                bad = (100 * len(scenes[w].crossed(q[~_lead(q, s.leads)]))
                       + 10 * max(0, 1 - sharpest(q)[0] / s.bend))  # fmt: skip
                if bad <= best[w][0] + 0.5:  # the last one, unless it is worse
                    best[w] = bad, q.copy()
    return [q for _, q in best]


def _unkink(q: np.ndarray, s: Strand, scene: Scene) -> None:
    """A small loop only gets tighter when a wire is pulled: cut it short, in place."""
    r, x = sharpest(q)
    if r > 0.5 * s.bend:
        return
    c = int(np.argmin(np.linalg.norm(q - x, axis=1)))
    for m in (4, 7, 10):
        a, b = max(c - m, 1), min(c + m, len(q) - 2)
        line = np.linspace(q[a], q[b], b - a + 1)
        if np.linalg.norm(q[b] - q[a]) < 0.6 * (b - a) * STEP and not scene.crossed(line):
            q[a : b + 1] = line
            return


def sharpest(path: np.ndarray) -> tuple[float, np.ndarray]:
    """Smallest radius of a line, seen over 2 mm, and where."""
    q = resample(path, step=0.25)
    if len(q) < 9:
        return np.inf, path[0]
    a, b, c = q[:-8], q[4:-4], q[8:]
    sides = [np.linalg.norm(x - y, axis=1) for x, y in ((a, b), (b, c), (c, a))]
    twice = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    r = sides[0] * sides[1] * sides[2] / np.maximum(2 * twice, 1e-9)
    k = int(np.argmin(r))
    return float(r[k]), b[k]


def _lead(p: np.ndarray, lead: tuple[float, float]) -> np.ndarray:
    """Points near the pins, where a wire is among the pins and the plastic around them."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return (s < lead[0] - 0.01) | (s[-1] - s < lead[1] - 0.01)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)
