"""Label placement for rendered views, in pixels (origin bottom-left). No VTK here.

Two steps:
- anchors: where a label may point, from what is really visible. `face_spots` works on the
  visible pixels of a face, `edge_spots` on the visible samples of an edge.
- placement: `place_labels` puts each label on its entity when it fits there, else beside
  it with a leader line. It minimises a cost (short leaders, that do not run close to each
  other, cross few edges, hide nothing small) under hard rules: labels never overlap and a
  leader never crosses a label or another leader.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

XY = tuple[float, float]
Box = tuple[float, float, float, float]  # x0, y0, x1, y1

LABEL_GAP = 2  # px kept free around each label
FACE_MARGIN = 1  # px of face that must remain visible around a label set on it
MAX_COVER = 0.3  # share of a visible face that its own label may hide
MIN_FACE_CLEARANCE = 2.0  # px from the face border, below which a face is not labelled
MIN_EDGE_RUN = 4  # samples (of 41): about 10 % of the edge must be visible
LEADER_RADII = (16, 24, 34, 46, 60, 76, 94, 114, 136)
LEADER_ANGLES = 24
SWEEPS = 4  # improvement passes after the first greedy placement

# Soft costs; the length of a leader costs 1 per 10 px.
COST_ANCHOR_RANK = 0.8  # per step away from the preferred anchor
COST_LEADER = 2.0  # any leader, against a label set on its entity
COST_COVERS_EDGE = 12.0  # label hiding part of another edge (ambiguous)
COST_COVERS_SMALL = 40.0  # label hiding a whole small face (in proportion if partly)
COST_CROSSES_EDGE = 2.5  # leader running over another edge, per ~3 px
COST_OVER_MODEL = 1.5  # displaced label over the part rather than the background
COST_CROWDED = 9.0  # leaders or dots closer than NEAR px
COST_TIGHT_FACE = 60.0  # label set on a face it does not fit in: last resort
NEAR = 16.0


# ---- anchors ---------------------------------------------------------------------------


def _runs(ok: list[bool], closed: bool) -> list[list[int]]:
    """Index runs of consecutive True values (cyclic when closed), longest first."""
    n = len(ok)
    if closed and all(ok):
        return [list(range(n))]
    start = ok.index(False) if closed and False in ok else 0
    runs: list[list[int]] = [[]]
    for i in ((start + k) % n for k in range(n)):
        if ok[i]:
            runs[-1].append(i)
        elif runs[-1]:
            runs.append([])
    return sorted((r for r in runs if r), key=len, reverse=True)


def edge_spots(xys: list[XY | None], closed: bool) -> list[XY]:
    """Label anchors of an edge from samples evenly spaced along it (None = not visible).

    Best first: the middle of the longest visible run, i.e. the middle of the edge itself
    when it is entirely visible. A fully visible closed edge has no middle: its lowest
    point on screen comes first, then the points around it. Other spots are fallbacks.
    """
    out: list[XY] = []
    for run in _runs([xy is not None for xy in xys], closed):
        n = len(run)
        if n < min(MIN_EDGE_RUN, len(xys)):  # e.g. a hidden edge touching a visible corner
            continue
        if closed and n == len(xys):
            low = min(run, key=lambda i: xys[i][1])
            idx = [(low + round(f * n)) % n for f in (0, 0.125, 0.875, 0.25, 0.75, 0.5)]
        else:
            idx = [run[round(f * (n - 1))] for f in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8)]
        out += [xys[i] for i in idx]
    return list(dict.fromkeys(out))


def _window_sum(mask: np.ndarray, w: int, h: int) -> np.ndarray:
    """Number of True pixels in the (2w+1) x (2h+1) window around each pixel."""
    p = np.pad(mask.astype(np.int64), ((h + 1, h), (w + 1, w))).cumsum(0).cumsum(1)
    a, b = 2 * h + 1, 2 * w + 1
    return p[a:, b:] - p[:-a, b:] - p[a:, :-b] + p[:-a, :-b]


def face_spots(mask: np.ndarray, dim: XY, k: int = 8) -> tuple[list[XY], bool]:
    """Label anchors of a face from its visible pixels (row 0 = bottom), best first.

    Returns (anchors, fits). When a label of size `dim` fits inside a visible region, the
    anchors are places where it does (fits = True). The first anchor is the one nearest to
    the centre of the largest such region, so the label is centred whenever the centre
    belongs to the face; points much closer to the border than possible are avoided. An
    anchor is always on the face: never in a hole, never behind another face.
    """
    if not mask.any():
        return [], False
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    y0, x0 = int(rows[0]), int(cols[0])
    sub = np.pad(mask[y0 : rows[-1] + 1, x0 : cols[-1] + 1], 1)
    regions, n = ndimage.label(sub)
    dist = ndimage.distance_transform_edt(sub)
    w, h = (int(np.ceil(d / 2)) + FACE_MARGIN for d in dim)
    room = _window_sum(sub, w, h) == (2 * w + 1) * (2 * h + 1)
    # A label that would hide much of a small face goes beside it, even if it fits inside.
    fits = bool(room.any()) and dim[0] * dim[1] <= MAX_COVER * sub.sum()
    areas = np.bincount(regions.ravel(), minlength=n + 1)[1:]
    yy, xx = np.indices(sub.shape)
    out: list[XY] = []
    for region in np.argsort(-areas) + 1:
        inside = regions == region
        ok = inside & (room if fits else dist >= MIN_FACE_CLEARANCE)
        if not ok.any():
            continue
        cy, cx = yy[inside].mean(), xx[inside].mean()
        ok &= dist >= 0.6 * dist[ok].max()
        away = np.where(ok, (yy - cy) ** 2 + (xx - cx) ** 2, np.inf)
        while len(out) < k and np.isfinite(away.min()):
            y, x = np.unravel_index(int(np.argmin(away)), away.shape)
            out.append((float(x + x0 - 1), float(y + y0 - 1)))
            away[(yy - y) ** 2 + (xx - x) ** 2 < 24.0**2] = np.inf
    return out, fits


# ---- placement -------------------------------------------------------------------------


@dataclass
class LabelItem:
    """A label to place. `anchors`: visible points of the entity, best first."""

    id: str
    anchors: list[XY]
    dim: XY
    fits: bool = True  # may be set directly on its anchor
    line: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # pixels of an edge


@dataclass(frozen=True)
class PlacedLabel:
    anchor: XY
    center: XY
    box: Box
    leader: bool


def boxes_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _boxes_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a[:, None], b[None]
    return (
        (a[..., 0] < b[..., 2]) & (b[..., 0] < a[..., 2])
        & (a[..., 1] < b[..., 3]) & (b[..., 1] < a[..., 3])
    )  # fmt: skip


def _segments_hit_boxes(p: np.ndarray, q: np.ndarray, box: np.ndarray) -> np.ndarray:
    """(n, m) matrix: does segment p[i]q[i] enter box[j]? (Liang-Barsky clipping)"""
    d = q - p
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)[:, None]
    a = (box[None, :, :2] - p[:, None]) / d
    b = (box[None, :, 2:] - p[:, None]) / d
    lo = np.minimum(a, b).max(axis=2).clip(min=0.0)
    hi = np.maximum(a, b).min(axis=2).clip(max=1.0)
    return lo < hi


def _segments_cross(p, q, r, s) -> np.ndarray:
    """(n, m) matrix: do segments p[i]q[i] and r[j]s[j] cross?"""
    p, q, r, s = p[:, None], q[:, None], r[None], s[None]

    def side(a, b, c):
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (
            c[..., 0] - a[..., 0]
        )

    return (side(p, q, r) * side(p, q, s) < 0) & (side(r, s, p) * side(r, s, q) < 0)


def _points_to_segments(pts: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Distance from pts (..., 2) to each segment r[j]s[j]: shape (..., m)."""
    d = s - r
    v = pts[..., None, :] - r
    t = ((v * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9)).clip(0.0, 1.0)
    return np.linalg.norm(v - t[..., None] * d, axis=-1)


class _Candidates:
    """All positions considered for one label, with the cost that ignores other labels."""

    def __init__(self, item: LabelItem, size, reserved, edge_img, small_img, model):
        w, h = size
        a = np.array(item.anchors, float)
        half = np.array(item.dim) / 2
        t = 2 * np.pi * np.arange(LEADER_ANGLES) / LEADER_ANGLES
        rad = np.array(LEADER_RADII, float)
        # Offsets start from the label border, so that all leaders look equally long.
        off = np.stack(
            [
                np.cos(t) * (rad[:, None] + half[0]),
                np.sin(t) * (rad[:, None] + half[1]),
            ],
            axis=-1,
        ).reshape(-1, 2)
        rank = np.arange(len(a))
        self.anchor = np.vstack([a, np.repeat(a, len(off), axis=0)])
        self.center = np.vstack([a, (a[:, None] + off).reshape(-1, 2)])
        self.leader = np.r_[np.zeros(len(a), bool), np.ones(len(a) * len(off), bool)]
        pad = half + LABEL_GAP
        self.box = np.hstack([self.center - pad, self.center + pad])
        cost = COST_ANCHOR_RANK * np.r_[rank, np.repeat(rank, len(off))].astype(float)
        cost += self.leader * (
            COST_LEADER + np.r_[rank * 0.0, np.tile(np.repeat(rad, len(t)), len(a))] / 10
        )  # noqa: E501
        if not item.fits:
            cost += ~self.leader * COST_TIGHT_FACE
        ok = (
            (self.box[:, 0] >= 0) & (self.box[:, 1] >= 0)
            & (self.box[:, 2] <= w) & (self.box[:, 3] <= h)
            & ~_boxes_overlap(self.box, reserved).any(axis=1)
        )  # fmt: skip
        for name in ("anchor", "center", "leader", "box"):
            setattr(self, name, getattr(self, name)[ok])
        cost = cost[ok]
        if len(cost):
            own = _raster(item.line, size)
            others = np.maximum(edge_img - own, 0)
            covers = self._box_sum(others) > 0
            if item.fits and not len(item.line):  # on its face: it can only graze an edge
                covers &= self.leader
            cost += COST_COVERS_EDGE * covers
            cost += COST_COVERS_SMALL * self._box_sum(small_img)
            cost += COST_OVER_MODEL * self.leader * (
                self._box_sum(model) / np.prod(2 * pad)
            )  # fmt: skip
            # Other edges under the leader, skipping the first pixels around the anchor.
            s = np.linspace(0.0, 1.0, 40)[None, :, None]
            pts = self.anchor[:, None] * (1 - s) + self.center[:, None] * s
            far = np.linalg.norm(pts - self.anchor[:, None], axis=-1) > 3
            near_end = (np.abs(pts - self.center[:, None]) < half).all(axis=-1)
            px = pts.round().astype(int)
            hit = others[px[..., 1].clip(0, h - 1), px[..., 0].clip(0, w - 1)] > 0
            cost += COST_CROSSES_EDGE * self.leader * (hit & far & ~near_end).sum(axis=1)
        self.cost = cost
        # Keep the best ones only: the others never win and cost time.
        keep = np.argsort(cost, kind="stable")[:700]
        for name in ("anchor", "center", "leader", "box", "cost"):
            setattr(self, name, getattr(self, name)[keep])

    def _box_sum(self, img: np.ndarray) -> np.ndarray:
        s = np.pad(img, ((1, 0), (1, 0))).cumsum(0, dtype=float).cumsum(1)
        h, w = img.shape
        x0, y0 = (self.box[:, k].round().astype(int).clip(0, m) for k, m in ((0, w), (1, h)))
        x1, y1 = (self.box[:, k].round().astype(int).clip(0, m) for k, m in ((2, w), (3, h)))
        return s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0]

    def best(self, placed: list[PlacedLabel]) -> tuple[float, PlacedLabel] | None:
        if not len(self.cost):
            return None
        cost, ok = self.cost.copy(), np.ones(len(self.cost), bool)
        if placed:
            boxes = np.array([q.box for q in placed])
            dots = np.array([q.anchor for q in placed if q.leader]).reshape(-1, 2)
            ends = np.array([q.center for q in placed if q.leader]).reshape(-1, 2)
            ok &= ~_boxes_overlap(self.box, boxes).any(axis=1)
            ok &= ~(_segments_hit_boxes(self.anchor, self.center, boxes).any(1) & self.leader)
            if len(dots):
                ok &= ~_segments_hit_boxes(dots, ends, self.box).any(axis=0)
                cross = _segments_cross(self.anchor, self.center, dots, ends).any(axis=1)
                ok &= ~(cross & self.leader)
                s = np.linspace(0.0, 1.0, 9)[None, :, None]
                pts = self.anchor[:, None] * (1 - s) + self.center[:, None] * s
                gap = _points_to_segments(pts, dots, ends).min(axis=1)
                # ... and the other way round: their dots next to this leader.
                for j, dot in enumerate(dots):
                    back = _points_to_segments(dot, self.anchor, self.center)
                    gap[:, j] = np.minimum(gap[:, j], back)
                crowd = (1 - gap / NEAR).clip(min=0.0).sum(axis=1)
                cost += COST_CROWDED * crowd * self.leader
        cost[~ok] = np.inf
        i = int(np.argmin(cost))
        if not np.isfinite(cost[i]):
            return None
        return float(cost[i]), PlacedLabel(
            tuple(map(float, self.anchor[i])), tuple(map(float, self.center[i])),
            tuple(map(float, self.box[i])), bool(self.leader[i]),
        )  # fmt: skip


def _raster(pts: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    img = np.zeros((size[1], size[0]), np.int32)
    if len(pts):
        x = pts[:, 0].round().astype(int).clip(0, size[0] - 1)
        y = pts[:, 1].round().astype(int).clip(0, size[1] - 1)
        np.add.at(img, (y, x), 1)
    return img


def place_labels(
    items: list[LabelItem],
    size: tuple[int, int],
    top_margin: int = 44,
    face_ids: np.ndarray | None = None,
) -> tuple[dict[str, PlacedLabel], list[str]]:
    """Place labels without overlaps; `items` in priority order, most important first.

    face_ids: per pixel, 0 for the background, else 1 + index of the visible face.
    Returns the placed labels and the ids for which there is no acceptable position.
    """
    w, h = size
    reserved = np.array([(0, h - top_margin, w, h), (0, 0, 130, 130)], float)  # banner, triad
    ids = np.zeros((h, w), np.int64) if face_ids is None else face_ids
    count = np.bincount(ids.ravel())
    label_area = np.mean([it.dim[0] * it.dim[1] for it in items]) if items else 1.0
    small = (count > 0) & (count < 6 * label_area)
    small[0] = False
    share = np.where(small, 1.0 / np.maximum(count, 1), 0.0)  # per pixel of a small face
    lines = [it.line for it in items if len(it.line)]
    edge_img = _raster(np.vstack(lines), size) if lines else np.zeros((h, w), np.int32)
    args = (size, reserved, edge_img, share[ids], ids > 0)
    cands = {it.id: _Candidates(it, *args) for it in items}

    # Labels set on their entity first (they have a natural place), leaders around them.
    order = [it.id for it in items if it.fits] + [it.id for it in items if not it.fits]
    order.sort(key=lambda k: k[0] == "E")
    placed: dict[str, PlacedLabel] = {}
    for _ in range(1 + SWEEPS):
        changed = False
        for k in order:
            old = placed.pop(k, None)
            found = cands[k].best(list(placed.values()))
            if found is not None:
                placed[k] = found[1]
            changed |= placed.get(k) != old
        if not changed:
            break
    # Make room for a face that found none by removing the edge labels in its way.
    for it in items:
        if it.id in placed or it.id[0] == "E":
            continue
        faces = {k: q for k, q in placed.items() if k[0] == "F"}
        if (found := cands[it.id].best(list(faces.values()))) is not None:
            placed = {**faces, it.id: found[1]}
            for k in order:
                if k not in placed and (f := cands[k].best(list(placed.values()))):
                    placed[k] = f[1]
    return placed, [it.id for it in items if it.id not in placed]
