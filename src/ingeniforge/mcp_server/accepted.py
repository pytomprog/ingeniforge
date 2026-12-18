"""Thin walls and narrow gaps that are wanted: said once, or not at all.

A bought part is drawn as it is, down to its 0.2 mm lenses: nobody makes it, so a thin wall is
not a defect of the design. For the other parts, `accept_warnings` tells that a detail is meant.
Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import re
from typing import Any

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.near_miss import NearMiss
from ingeniforge.mcp_server.history import _rename_refs
from ingeniforge.naming.topo import get_names

ALL = "*"
SAME = 0.05  # mm: a wall that much thinner than one already known is news


class AcceptedOps:
    """Mixin for CadToolbox (uses self._accepted: replaced, never modified)."""

    def _register_accepted(self) -> None:
        self._add("accept_warnings",
          "Thin walls, narrow gaps and edge contacts of a part are meant: stop warning about them."
          " Only for details you have checked, never to silence a doubt. Not needed for parts whose"
          " line in set_materials says 'buy' or 'have': they are not warned about. Still listed by"
          " check_validity, as accepted.",
          {"part": {"type": "string"},
           "features": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                        "description": "Names of the features concerned, their repetitions"
                        " included (default: the whole part)."},
           "accept": {"type": "boolean", "description": "false: warn again."}},
          ["part"], self.t_accept_warnings)  # fmt: skip

    def t_accept_warnings(self, part: str, features: list[str] | None = None,
                          accept: bool = True) -> dict:  # fmt: skip
        self.session.get(part)
        if features:
            known = {c.feature for c in self._live_calls().values()
                     if c.feature and c.rec.part == part}  # fmt: skip
            if unknown := [f for f in features if f not in known]:
                raise CadError(f"No feature {unknown} in {part!r}.", f"Features: {sorted(known)}.")
        was = self._accepted.get(part, [])
        wanted = features or [ALL]
        if accept:
            now = [ALL] if ALL in [*was, *wanted] else list(dict.fromkeys([*was, *wanted]))
        elif features and ALL in was:
            raise CadError(f"The whole part {part!r} is accepted.",
                           "Call it without `features`, then accept the others.")  # fmt: skip
        else:
            now = [f for f in was if features and f not in features]
        rest = {p: f for p, f in self._accepted.items() if p != part}
        self._accepted = {**rest, part: now} if now else rest
        found = self._near_misses(part) or []
        left = self._unwanted(part, found)
        return {"part": part, "accepted": now, "silenced": len(found) - len(left),
                "still_reported": len(left)}  # fmt: skip

    # ---- internals ----
    def _bought(self, part: str) -> bool:
        return any(r["status"] != "make" and part in self._parts_of(k, r)
                   for k, r in self._materials.items())  # fmt: skip

    def _unwanted(self, part: str, found: list[NearMiss]) -> list[NearMiss]:
        """Without the near misses that are wanted."""
        fine = self._accepted.get(part, [])
        if ALL in fine or self._is_around(part):
            return []
        if self._bought(part):  # bodies that do not really touch are still a mistake
            found = [
                m for m in found
                if m.kind == "edge_contact" or (m.kind == "narrow_gap" and m.tapers)
            ]  # fmt: skip
        if fine:
            roots = self._roots()
            sides = [(m, self._sides(self.session.get(part), m, roots)) for m in found]
            found = [m for m, names in sides if not names & set(fine)]
        return found

    def _roots(self) -> dict[str, str]:
        """{repetition: the feature it repeats}."""
        calls, out = self._live_calls(), {}
        for c in calls.values():
            first = calls.get(c.args.get("feature_step"))
            if c.feature and first is not None and first.feature:
                out[c.feature] = out.get(first.feature, first.feature)
        last = self.session.history[-1] if self.session.history else None
        if last is not None and last.step not in calls and self._feature:  # being made now
            first = calls.get(last.params.get("feature_step"))
            if first is not None and first.feature:
                out[self._feature] = out.get(first.feature, first.feature)
        return out

    @staticmethod
    def _sides(shape: Any, m: NearMiss, roots: dict[str, str]) -> frozenset[str]:
        """The features on both sides of a near miss, a copy counting as its original."""
        names = get_names(shape) or []
        out = set()
        for f in m.faces:
            i = int(f[1:])
            full = names[i][0] if i < len(names) and names[i] else f
            head = re.split(r"[.#]", full)[0]
            out |= {roots.get(head, head)}
        return frozenset(out)

    def _rename_accepted(self, part: str | None, feature: str | None, to: str) -> None:
        if part is not None:
            self._accepted = {to if p == part else p: f for p, f in self._accepted.items()}
        else:
            self._accepted = {p: _rename_refs(f, feature, to) for p, f in self._accepted.items()}
