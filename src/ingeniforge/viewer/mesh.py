"""Triangles, edges and names of a model, as JSON for the page."""

from __future__ import annotations

import base64
import math
from typing import Any

import numpy as np
from build123d import Shape
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

from ingeniforge.kernel.measure import bbox, mesh_together, summary
from ingeniforge.kernel.render import _sample_edge, _seam_flags, _tessellate


def _b64(a: np.ndarray, kind: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=kind).tobytes()).decode()


def _normals(pts: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Vertex normals, smooth inside one face (vertices are not shared between faces)."""
    a, b, c = (pts[tri[:, k]] for k in range(3))
    flat = np.cross(b - a, c - a)
    out = np.zeros_like(pts)
    for k in range(3):
        np.add.at(out, tri[:, k], flat)
    size = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(size > 0, size, 1)


def part_mesh(shape: Shape, face_names: list[str], edge_names: list[str]) -> dict[str, Any]:
    """Mesh of one part. The shape is copied first: meshing must not touch the model."""
    copy = Shape.cast(BRepBuilderAPI_Copy(shape.wrapped, True, False).Shape())
    faces, edges = copy.faces(), copy.edges()
    size = math.hypot(*tuple(copy.bounding_box().size))
    pos, nrm, idx, fid, n = [], [], [], [], 0
    done = mesh_together(list(faces), max(size * 5e-4, 1e-3), 0.15)
    for i, face in enumerate(faces):
        pts, tri = _tessellate(face, max(size * 5e-4, 1e-3), 0.15, done)
        if not len(tri):
            continue
        pos.append(pts)
        nrm.append(_normals(pts, tri))
        idx.append(tri + n)
        fid.append(np.full(len(pts), i))
        n += len(pts)
    seams = _seam_flags(copy, faces, edges)
    seg, eid = [np.zeros((0, 3))], [np.zeros(0)]
    for i, edge in enumerate(edges):
        if seams[i] or edge.length < 1e-9:
            continue
        line = _sample_edge(edge)
        pairs = np.stack([line[:-1], line[1:]], axis=1).reshape(-1, 3)
        seg.append(pairs)
        eid.append(np.full(len(pairs), i))
    return {
        "pos": _b64(np.vstack(pos), "<f4"),
        "nrm": _b64(np.vstack(nrm), "<f4"),
        "idx": _b64(np.vstack(idx), "<u4"),
        "fid": _b64(np.concatenate(fid), "<u4"),
        "seg": _b64(np.vstack(seg), "<f4"),
        "eid": _b64(np.concatenate(eid), "<u4"),
        "faces": face_names,
        "edges": edge_names,
        "bbox": bbox(shape),
        "volume": summary(shape)["volume"],
    }
