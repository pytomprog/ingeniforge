"""Session: the model state an agent works on (named parts + operation history).

Every mutation goes through `_commit`, which snapshots the previous parts mapping so
that `undo()` and `revert_to(step)` are exact. build123d shapes are treated as
immutable values: operations produce new shapes, so snapshots can share references.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from build123d import Shape

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import interference, summary
from ingeniforge.kernel.report import shape_report

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


_relations: OrderedDict[tuple[int, int], tuple[Any, Any, dict[str, Any]]] = OrderedDict()


def _relation(a: Shape, b: Shape) -> dict[str, Any]:
    """interference of two parts, found once while neither changes or moves."""
    key = (id(a.wrapped), id(b.wrapped))  # the ids stay taken: both shapes are kept
    if key not in _relations:
        _relations[key] = (a.wrapped, b.wrapped, interference(a, b))
        while len(_relations) > 500:
            _relations.popitem(last=False)
    _relations.move_to_end(key)
    return _relations[key][2]


@dataclass(frozen=True)
class OpRecord:
    """One entry of the operation history."""

    step: int
    op: str
    part: str
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "op": self.op, "part": self.part, "params": dict(self.params)}


class Session:
    """Named parts plus a linear, undoable operation history."""

    def __init__(self) -> None:
        self._parts: dict[str, Shape] = {}
        self._history: list[OpRecord] = []
        self._snapshots: list[dict[str, Shape]] = []

    # ---- read access -------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        return list(self._parts)

    @property
    def history(self) -> list[OpRecord]:
        return list(self._history)

    def get(self, name: str) -> Shape:
        try:
            return self._parts[name]
        except KeyError:
            raise CadError(
                f"No part named {name!r}.",
                f"Existing parts: {self.names}." if self._parts else "Create a part first.",
            ) from None

    def around(self, step: int) -> tuple[Mapping[str, Shape], Mapping[str, Shape]]:
        """Parts just before and just after a step of the current history."""
        after = self._snapshots[step] if step < len(self._snapshots) else self._parts
        return self._snapshots[step - 1], after

    # ---- mutations -----------------------------------------------------------------
    def add_part(self, name: str, shape: Shape, op: str = "add", **params: Any) -> Shape:
        if not NAME_RE.match(name):
            raise CadError(
                f"Invalid part name {name!r}.",
                "Use lowercase letters, digits and '_', starting with a letter (max 40 chars),"
                " e.g. 'base_plate'.",
            )
        if name in self._parts:
            raise CadError(
                f"Part {name!r} already exists.",
                "Pick another name, or use an operation that modifies the existing part.",
            )
        self._check_shape(shape, name)
        return self._commit(name, shape, op, params)

    def replace_part(self, name: str, shape: Shape, op: str, **params: Any) -> Shape:
        """Store the result of an operation applied to an existing part."""
        self.get(name)
        self._check_shape(shape, name)
        return self._commit(name, shape, op, params)

    def remove_part(self, name: str) -> None:
        self.get(name)
        self._snapshots.append(dict(self._parts))
        del self._parts[name]
        self._history.append(OpRecord(len(self._history) + 1, "remove", name))

    def put(self, name: str, shape: Shape) -> None:
        """Another shape for a part, without a step: only between freeze and restore."""
        self._parts = {**self._parts, name: shape}

    def note(self, op: str, **params: Any) -> OpRecord:
        """A history step that changes no part (a sketch)."""
        self._snapshots.append(dict(self._parts))
        self._history.append(OpRecord(len(self._history) + 1, op, "", params))
        return self._history[-1]

    def undo(self) -> OpRecord:
        """Revert the last operation; returns the undone record."""
        if not self._history:
            raise CadError("Nothing to undo.", "The history is empty.")
        self._parts = self._snapshots.pop()
        return self._history.pop()

    def revert_to(self, step: int) -> list[OpRecord]:
        """Revert to the state right after `step` (0 = empty session)."""
        if not 0 <= step <= len(self._history):
            raise CadError(
                f"Step {step} does not exist.",
                f"Valid steps: 0..{len(self._history)} (0 = empty session).",
            )
        undone = []
        while len(self._history) > step:
            undone.append(self.undo())
        return undone

    def freeze(self) -> tuple:
        """Whole state, to be given back to `restore`. Shapes are immutable, the snapshot
        mappings are not: after an undo, the current parts are one of them."""
        return dict(self._parts), list(self._history), [dict(s) for s in self._snapshots]

    def restore(self, state: tuple) -> None:
        self._parts, self._history = dict(state[0]), list(state[1])
        self._snapshots = [dict(s) for s in state[2]]

    # ---- queries -------------------------------------------------------------------
    def interferences(self) -> list[dict[str, Any]]:
        """Pairwise relation of all parts (overlap / touching / clear)."""
        out = []
        for a, b in combinations(self.names, 2):
            out.append({"parts": [a, b], **_relation(self._parts[a], self._parts[b])})
        return out

    def state_report(self, detail: str = "summary", parts: list[str] | None = None) -> dict:
        """Whole-session report. detail "summary" omits face/edge lists."""
        names = parts if parts is not None else self.names
        report: dict[str, Any] = {
            "units": "mm",
            "frame": "global, right-handed, Z up",
            "step": len(self._history),
            "parts": {n: shape_report(self.get(n), detail) for n in names},
        }
        if len(self._parts) > 1:
            report["interferences"] = self.interferences()
        return report

    def part_summary(self, name: str) -> dict[str, Any]:
        return summary(self.get(name))

    # ---- internals -----------------------------------------------------------------
    def _commit(self, name: str, shape: Shape, op: str, params: Mapping[str, Any]) -> Shape:
        self._snapshots.append(dict(self._parts))
        self._parts[name] = shape
        self._history.append(OpRecord(len(self._history) + 1, op, name, dict(params)))
        return shape

    @staticmethod
    def _check_shape(shape: Shape, name: str) -> None:
        if (
            shape is None
            or not isinstance(shape, Shape)
            or shape.wrapped is None
            or shape.wrapped.IsNull()
            or not shape.faces()
        ):
            raise CadError(
                f"Operation on {name!r} produced an empty shape.",
                "Check dimensions and positions: the operation removed everything or did"
                " not intersect the part.",
            )
