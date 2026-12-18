"""Detection of near misses: geometry that is valid but almost certainly not intended.

Validity checks, volume and IoU do not see a 0.3 mm sliver left between a bore and its
keyway, or the two small wedges between a flat arm end and a round hub. Three kinds:

- thin_wall: material thinner than the threshold between two faces;
- narrow_gap: empty space narrower than the threshold between two faces;
- edge_contact: solids or walls that meet only along an edge (zero thickness).

Method for the first two: rays are cast from points sampled on every face, into the
material and into the void. A hit closer than the threshold counts when the two faces are
nearly parallel there (FACING), so that the bottom of a V groove is not reported. Sampling
is seeded: same shape, same result. A defect much smaller than both its faces can be missed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from build123d import Shape
from OCP.BRep import BRep_Tool

from ingeniforge.kernel.measure import mesh_together, rnd, triangles

MAX_THICKNESS = 1.0  # mm
REL_THICKNESS = 0.01  # of the bounding box diagonal
FACING = -0.9  # cosine between the two normals: at most ~25 degrees from parallel
MIN_HITS = 3
SAMPLES = (40, 300)  # per face
MAX_TRIANGLES = 60_000  # beyond this the check is skipped (reported as such)
SLIVER = 0.5  # mm: thinner than this, or tapering to nothing, is never a designed wall
VIEWS = {"top": (0, 0, -1), "bottom": (0, 0, 1), "front": (0, 1, 0), "rear": (0, -1, 0),
         "right": (-1, 0, 0), "left": (1, 0, 0)}  # fmt: skip


@dataclass(frozen=True)
class NearMiss:
    kind: str  # thin_wall | narrow_gap | edge_contact
    faces: tuple[str, ...]
    min_mm: float
    max_mm: float
    center: tuple[float, float, float]
    size: float  # extent of the region, mm
    view: str  # orthographic view in which the region is best seen

    @property
    def tapers(self) -> bool:
        return self.min_mm < 0.15 * self.max_mm

    @property
    def is_defect(self) -> bool:
        """Not a thin wall or gap that somebody could have asked for."""
        return self.kind == "edge_contact" or self.tapers or self.max_mm < SLIVER

    def message(self) -> str:
        at = [rnd(c, 2) for c in self.center]
        if self.kind == "edge_contact":
            return (
                f"Faces {', '.join(self.faces)} meet only along an edge near {at} (zero"
                " thickness): the bodies are neither joined nor apart. Make them overlap, or"
                " separate them clearly."
            )
        a, b = self.faces
        size = (
            f"0 to {rnd(self.max_mm, 2)} mm" if self.tapers
            else f"{rnd(self.min_mm, 2)} to {rnd(self.max_mm, 2)} mm"
            if self.max_mm - self.min_mm > 0.02 else f"{rnd(self.min_mm, 2)} mm"
        )  # fmt: skip
        if self.kind == "thin_wall":
            if not self.is_defect:
                return (
                    f"Thin wall: {size} of material between {a} and {b} near {at}. Keep it only"
                    " if the request asks for a wall this thin."
                )
            more = rnd(self.max_mm + 1, 1)  # through the sliver, and 1 mm into the void
            return (
                f"{size} of material REMAINS between {a} and {b} near {at}. If a cut was meant to"
                " open into the neighbouring hole or pocket, it does NOT: this sliver still"
                f" separates them. LENGTHEN the cut by at least {more:g} mm on that side"
                " (edit_step), so that it starts inside the void. Do not just shift it: its other"
                " end would move too and change a dimension. A centered size: size"
                f" + {more:g} and center moved by {more / 2:g} toward the void. A depth: start"
                f" {more:g} mm earlier, depth + {more:g}."
            )
        if not self.is_defect:
            return (
                f"Narrow gap: {size} between {a} and {b} near {at}. Keep it only if the request"
                " asks for a clearance this small."
            )
        return (
            f"A gap of {size} REMAINS between {a} and {b} near {at}. If they were meant to touch,"
            " they do NOT. Extend one at least 1 mm into the other (edit_step or undo); a flat"
            " end placed exactly at the radius of a round body leaves such a gap."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "faces": list(self.faces),
            "thickness_mm": [rnd(self.min_mm, 3), rnd(self.max_mm, 3)],
            "message": self.message(),
            "look_at": {
                "views": [self.view],
                "focus": [rnd(c, 2) for c in self.center],
                "focus_size": rnd(max(4 * self.size, 6 * self.max_mm, 1.0), 2),
            },
        }


def threshold(shape: Shape) -> float:
    return min(MAX_THICKNESS, REL_THICKNESS * shape.bounding_box().diagonal)


def _mesh(shape: Shape, tol: float):
    """Triangles (n, 3, 3), unit normals pointing out of the material, face index."""
    tris, owner = [], []
    done = mesh_together(list(shape.faces()), tol, 0.1)
    for i, face in enumerate(shape.faces()):
        pts, idx = triangles(face, tol, 0.1, done)
        if len(idx):
            tris.append(pts[idx])
            owner.append(np.full(len(idx), i))
    tri, own = np.concatenate(tris), np.concatenate(owner)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    keep = area > 1e-9
    return tri[keep], n[keep] / (2 * area[keep, None]), own[keep], area[keep]


def _sample(tri, area, own, thr):
    """Points on every face, area-weighted: (points, triangle index)."""
    rng = np.random.default_rng(0)
    pts, src = [], []
    for f in np.unique(own):
        t = np.flatnonzero(own == f)
        a = area[t]
        n = int(np.clip(a.sum() / thr**2, *SAMPLES))
        pick = t[rng.choice(len(t), n, p=a / a.sum())]
        r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
        w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
        pts.append((tri[pick] * w[..., None]).sum(axis=1))
        src.append(pick)
    return np.concatenate(pts), np.concatenate(src)


def _neighbours(p) -> np.ndarray:
    """Order in which points that follow each other are close (Z-order curve, 1024 cells a side)."""
    span = np.ptp(p, axis=0).max() or 1.0
    cell = np.minimum((p - p.min(axis=0)) / span * 1024, 1023).astype(np.int64)
    code = np.zeros(len(p), np.int64)
    for bit in range(10):
        for k in range(3):
            code |= ((cell[:, k] >> bit) & 1) << (3 * bit + k)
    return np.argsort(code, kind="stable")


def _first_hits(p, d, tri, reach):
    """Nearest triangle hit within `reach` along each ray: (distance, triangle) or (inf, -1)."""
    dist, which = np.full(len(p), np.inf), np.full(len(p), -1)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    order = _neighbours(p)
    for s in range(0, len(p), 128):
        rays = order[s : s + 128]
        q, u = p[rays], d[rays]
        end = q + u * reach
        a, b = np.minimum(q, end)[:, None], np.maximum(q, end)[:, None]
        # The rays are short and close together: few triangles are around them all.
        around = (lo <= b.max(axis=0) + 1e-6) & (hi >= a.min(axis=0) - 1e-6)
        near = np.flatnonzero(around.all(axis=1))
        i, j = np.nonzero(((lo[near] <= b + 1e-6) & (hi[near] >= a - 1e-6)).all(axis=2))
        if not len(i):
            continue
        j = near[j]
        h = np.cross(u[i], e2[j])  # Moller-Trumbore
        det = (e1[j] * h).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        t0 = q[i] - tri[j, 0]
        v = (t0 * h).sum(1) * inv
        g = np.cross(t0, e1[j])
        w = (u[i] * g).sum(1) * inv
        t = (e2[j] * g).sum(1) * inv
        ok &= (v > -1e-9) & (w > -1e-9) & (v + w < 1 + 1e-9) & (t > 1e-5) & (t < reach)
        for ray, k, tt in zip(rays[i[ok]], j[ok], t[ok], strict=True):
            if tt < dist[ray]:
                dist[ray], which[ray] = tt, k
    return dist, which


def _best_view(normal, lo, hi, box_lo, box_hi) -> str:
    """Orthographic view that looks along the defect, from the side where it surfaces."""

    def key(name):
        look = np.array(VIEWS[name], float)
        k = int(np.argmax(np.abs(look)))
        depth = lo[k] - box_lo[k] if look[k] > 0 else box_hi[k] - hi[k]
        return (abs(look @ normal) > 0.5, round(float(depth), 3))

    return min(VIEWS, key=key)


def find_near_misses(shape: Shape, limit: float | None = None) -> list[NearMiss] | None:
    """Near misses of a shape, thinnest first, edge contacts last; None if too complex."""
    thr = limit or threshold(shape)
    tri, nrm, own, area = _mesh(shape, min(0.01, thr / 20))
    if len(tri) > MAX_TRIANGLES:
        return None
    box = shape.bounding_box()
    box_lo, box_hi = np.array(tuple(box.min)), np.array(tuple(box.max))
    p, src = _sample(tri, area, own, thr)
    out = []
    for kind, sign in (("thin_wall", -1.0), ("narrow_gap", 1.0)):
        d = sign * nrm[src]
        dist, hit = _first_hits(p, d, tri, thr)
        ok = hit >= 0
        ok &= (nrm[src] * nrm[hit]).sum(1) < FACING
        a, b = own[src], own[hit]
        ok &= a != b
        for pair in sorted({tuple(sorted(x)) for x in zip(a[ok], b[ok], strict=True)}):
            g = np.flatnonzero(ok & (np.minimum(a, b) == pair[0]) & (np.maximum(a, b) == pair[1]))
            if len(g) < MIN_HITS or dist[g].max() < 0.01:  # the latter: plain contact
                continue
            mid = p[g] + d[g] * dist[g, None] / 2
            lo, hi = mid.min(axis=0), mid.max(axis=0)
            view = _best_view(nrm[src[g]].mean(axis=0), lo, hi, box_lo, box_hi)
            k = int(np.argmax(np.abs(VIEWS[view])))
            center = (lo + hi) / 2
            span = np.delete(hi - lo, k).max()  # extent on screen
            # Look at the end of the region that faces the camera.
            center[k] = lo[k] if VIEWS[view][k] > 0 else hi[k]
            out.append(NearMiss(kind, (f"F{pair[0]}", f"F{pair[1]}"), float(dist[g].min()),
                                float(dist[g].max()), tuple(map(float, center)), float(span),
                                view))  # fmt: skip
    out += _edge_contacts(shape, box_lo, box_hi)
    return sorted(out, key=lambda m: (m.kind == "edge_contact", m.min_mm, m.faces))


def _edge_contacts(shape: Shape, box_lo, box_hi) -> list[NearMiss]:
    edges = shape.edges()
    index = {e: i for i, e in enumerate(edges)}
    owners: list[list[int]] = [[] for _ in edges]
    for i, face in enumerate(shape.faces()):
        for e in face.edges():
            j = index.get(e)
            if j is not None and not BRep_Tool.IsClosed_s(e.wrapped, face.wrapped):
                owners[j].append(i)
    out = []
    for e, own in zip(edges, owners, strict=True):
        if len(set(own)) > 2:
            c = np.array(tuple(e.position_at(0.5)))
            t = np.array(tuple(e.tangent_at(0.5)))
            view = max(VIEWS, key=lambda v: round(abs(float(np.dot(VIEWS[v], t))), 6))
            faces = tuple(f"F{i}" for i in sorted(set(own)))
            out.append(NearMiss("edge_contact", faces, 0.0, 0.0, tuple(map(float, c)), 0.0, view))
    return out
