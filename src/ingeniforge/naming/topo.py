"""Names carried by the faces of a shape, and how they follow it through operations.

A shape carries `names`: one tuple of names per face, in the order of `shape.faces()`. The
first is the one shown; the others are faces merged into it (two coplanar faces united by a
boolean). Names live on the shape object, so undo and snapshots need no extra work.

After an operation, names come from the OCCT history (Modified / Generated / IsRemoved,
which build123d records on its results). When an operation leaves no history (shell,
intersection), a face takes the name of the input face it lies on (geometric fallback).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from build123d import Face, Shape, Vertex
from build123d.topology.history import ShapeHistory
from OCP.TopAbs import TopAbs_FACE

Names = list[tuple[str, ...]]
TOL = 1e-3


def set_names(shape: Shape, names: Sequence[Sequence[str]]) -> Shape:
    # The wrapped object is kept too: build123d copies attributes onto derived shapes, and
    # copied names would be wrong there.
    shape._cad_names = (shape.wrapped, [tuple(n) for n in names])
    return shape


def get_names(shape: Shape) -> Names | None:
    held = getattr(shape, "_cad_names", None)
    if held is None or held[0] is not shape.wrapped:
        return None
    return held[1]


def copy_names(source: Shape, target: Shape, rename=lambda n: n) -> Shape:
    """Names of a moved, rotated or mirrored copy (same faces, same order)."""
    names = get_names(source)
    if names is not None:
        set_names(target, [tuple(rename(n) for n in ns) for ns in names])
    return target


def inner_point(face: Face) -> tuple[np.ndarray, np.ndarray]:
    """A point of the face away from its holes, and the normal there."""
    verts, tris = face.tessellate(0.05, 0.2)
    pts = np.array([tuple(v) for v in verts], float)[np.asarray(tris, int)]
    n = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    i = int(np.argmax(np.linalg.norm(n, axis=1)))
    on, _ = face.closest_points(Vertex(*pts[i].mean(axis=0)))  # triangles cut across curves
    return np.array(tuple(on)), np.array(tuple(face.normal_at(on)))


def _add(out: list[list[str]], i: int, names: Iterable[str]) -> None:
    out[i] += [n for n in names if n not in out[i]]


def track(result: Shape, inputs: Sequence[Shape], fallback: bool = True) -> Shape:
    """Name the faces of `result` from those of the named `inputs` (first input first)."""
    faces = result.faces()
    index = {f: i for i, f in enumerate(faces)}
    out: list[list[str]] = [[] for _ in faces]
    hist = ShapeHistory.of(result)
    for shape in inputs:
        for face, names in zip(shape.faces(), get_names(shape) or [], strict=False):
            images = [face]
            if hist is not None:
                images = [Face(w) for w in hist.modified(face.wrapped)]
                if not images and not hist.is_removed(face.wrapped):
                    images = [face]
            for image in images:
                if image in index:
                    _add(out, index[image], names)
    if fallback:
        _by_geometry(faces, out, inputs)
    return set_names(result, out)


def _by_geometry(faces, out: list[list[str]], inputs: Sequence[Shape], shift: float = 0.0,
                 prefix: str = "") -> None:  # fmt: skip
    """Fill the empty entries: name of the input face found at the same place.

    With `shift`, look that far behind the face instead (inner wall of a shell)."""
    for i, face in enumerate(faces):
        if out[i]:
            continue
        p, n = inner_point(face)
        probe = Vertex(*(p - shift * n))
        best = None
        for shape in inputs:
            for f, names in zip(shape.faces(), get_names(shape) or [], strict=False):
                d = f.distance_to(probe)
                if names and d < TOL and (best is None or d < best[0] - TOL):
                    q = np.array(tuple(f.normal_at(tuple(p - shift * n))))
                    if abs(q @ n) > 0.95:
                        best = (d, names)
        if best:
            _add(out, i, [prefix + x for x in best[1]])


def track_shell(result: Shape, base: Shape, thickness: float, feature: str) -> Shape:
    """Outer faces keep their names, inner walls are called <feature>.<outer face>."""
    faces = result.faces()
    out: list[list[str]] = [[] for _ in faces]
    _by_geometry(faces, out, [base])
    _by_geometry(faces, out, [base], shift=thickness, prefix=f"{feature}.")
    return fill(set_names(result, out), feature, "face")


def track_edges(result: Shape, base: Shape, edges: Sequence, feature: str) -> Shape:
    """Fillet or chamfer: base names, plus <feature>.<k> for the face made on the k-th edge."""
    track(result, [base], fallback=False)
    out = [list(n) for n in get_names(result)]
    index = {f: i for i, f in enumerate(result.faces())}
    hist = ShapeHistory.of(result)
    if hist is not None:
        made = {i for i, names in enumerate(out) if not names}
        for k, edge in enumerate([*edges, *(e for e in base.edges() if e not in edges)], 1):
            for w in hist.generated(edge.wrapped):
                i = index.get(Face(w)) if w.ShapeType() == TopAbs_FACE else None
                if i in made and not out[i]:
                    out[i].append(f"{feature}.{k}")
    return fill(set_names(result, out), feature, "corner")


def fill(shape: Shape, feature: str, role: str) -> Shape:
    """Name what is left: <feature>.<role>_<k>.

    Numbered by position: the kernel gives these faces in an order that can change from one
    run to the next, and a replayed step must find the same face under the same name."""
    names, faces = get_names(shape), shape.faces()
    left = [i for i, n in enumerate(names) if not n]
    if len(left) > 1:
        box = shape.bounding_box()
        mid, half = np.array(tuple(box.center())), np.maximum(np.array(tuple(box.size)) / 2, 1e-6)

        def place(i: int) -> tuple:
            c = np.array(tuple(faces[i].center()))  # coarse first: sizes may change
            return (*(np.round((c - mid) / half, 1) + 0.0), *(np.round(c, 3) + 0.0))

        left.sort(key=place)
    for k, i in enumerate(left, 1):
        names[i] = (f"{feature}.{role}_{k}",)
    return set_names(shape, names)


# ---- names of a new body ---------------------------------------------------------------
GLOBAL_ROLES = {(0, 1): "right", (0, -1): "left", (1, 1): "back", (1, -1): "front",
                (2, 1): "top", (2, -1): "bottom"}  # fmt: skip


def _plane_normal(face: Face) -> np.ndarray | None:
    if face.geom_type.name != "PLANE":
        return None
    return np.array(tuple(face.normal_at(face.center())))


def global_role(normal: np.ndarray) -> str | None:
    k = int(np.argmax(np.abs(normal)))
    if abs(normal[k]) < 1 - 1e-6:
        return None
    return GLOBAL_ROLES[k, 1 if normal[k] > 0 else -1]


def name_body(
    body: Shape,
    feature: str,
    axis: np.ndarray | None = None,
    sides: Sequence[tuple[str, Sequence[float]]] = (),
    caps: tuple[str, str] | None = None,
) -> Shape:
    """Names for a body just built.

    - axis: extrusion direction. Its two end faces are named by global side (top, left...)
      when the axis is a global one, else start / end. `caps` forces the two names.
    - sides: (role, a point on that face); for lateral faces, in construction order.
    Without either, a box gets its six global sides.
    """
    faces = body.faces()
    roles: list[str | None] = [None] * len(faces)
    for role, point in sides:
        v = Vertex(*point)
        free = [i for i, r in enumerate(roles) if r is None]
        if free:
            d, i = min((faces[i].distance_to(v), i) for i in free)
            if d < 0.01:
                roles[i] = role
    for i, face in enumerate(faces):
        n = _plane_normal(face)
        if roles[i] or n is None or (axis is not None and abs(abs(n @ axis) - 1) > 1e-6):
            continue
        if caps is not None and axis is not None:
            roles[i] = caps[1] if n @ axis > 0 else caps[0]
        else:
            roles[i] = global_role(n) or (
                None if axis is None else "end" if n @ axis > 0 else "start"
            )
    left = [i for i, r in enumerate(roles) if r is None]
    for k, i in enumerate(left, 1):
        roles[i] = "side" if len(left) == 1 else f"side_{k}"
    return set_names(body, [(f"{feature}.{r}",) for r in roles])
