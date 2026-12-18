"""Results kept for the last shapes looked at, so that a part is analysed once.

An imported part can have thousands of faces: listing them takes a while, and several tools need
the same lists. A result belongs to one kernel shape: moving or changing a part gives another one,
so nothing here has to be cleared.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
from build123d import Edge, Face, Shape

KEPT = 400  # shapes
KEPT_ITEMS = 400_000  # faces, edges... in the lists kept: about ten boards of 5000 faces
_items = 0
_carried: dict[str, Callable[[Any, np.ndarray], Any]] = {}
_store: OrderedDict[int, tuple[Any, dict[str, Any]]] = OrderedDict()


def kept(shape: Shape, what: str, make: Callable[[], Any]) -> Any:
    """`make()`, computed once for this shape. The result must not be modified."""
    global _items
    key = id(shape.wrapped)  # kept alive by the store: the id cannot be used again
    if key not in _store:
        _store[key] = (shape.wrapped, {})
    _store.move_to_end(key)
    values = _store[key][1]
    if what not in values:
        made = make()
        values[what] = made
        _items += _size(made)
        while len(_store) > 1 and (len(_store) > KEPT or _items > KEPT_ITEMS):
            _, old = _store.popitem(last=False)[1]
            _items -= sum(map(_size, old.values()))
        return made
    return values[what]


def _size(value: Any) -> int:
    return len(value) if isinstance(value, list) else 1


def per_shape(
    fn: Callable[[Shape], Any] | None = None,
    *,
    moved: Callable[[Any, np.ndarray], Any] | None = None,
) -> Any:
    """Decorator: a function of one shape, computed once for each.

    moved(value, matrix): the value once the shape is moved or turned; see `carry`."""
    if fn is None:
        return functools.partial(per_shape, moved=moved)
    what = f"{fn.__module__}.{fn.__qualname__}"
    if moved is not None:
        _carried[what] = moved

    @functools.wraps(fn)
    def once(shape: Shape) -> Any:
        return kept(shape, what, lambda: fn(shape))

    return once


def carry(source: Shape, target: Shape) -> None:
    """Give `target`, which is `source` moved or turned, what is known of `source`.

    Does nothing when they are not the same kernel shape at two places."""
    if not source.wrapped.IsPartner(target.wrapped) or id(source.wrapped) not in _store:
        return
    if source.wrapped.Orientation() != target.wrapped.Orientation():
        return
    matrix = place_of(target.wrapped) @ np.linalg.inv(place_of(source.wrapped))
    known = dict(_store[id(source.wrapped)][1])
    for what, moved in _carried.items():
        if what in known:
            kept(target, what, functools.partial(moved, known[what], matrix))


def place_of(wrapped: Any) -> np.ndarray:
    """Where a kernel shape is put: a 4x4 matrix."""
    t, matrix = wrapped.Location().Transformation(), np.eye(4)
    matrix[:3] = [[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)]
    return matrix


def same(value: Any, matrix: np.ndarray) -> Any:
    return value


def points(value: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return value @ matrix[:3, :3].T + matrix[:3, 3]


@per_shape
def faces_of(shape: Shape) -> list[Face]:
    return list(shape.faces())


@per_shape
def edges_of(shape: Shape) -> list[Edge]:
    return list(shape.edges())
