"""Warning given when an added body blocks a hole, pocket or slot cut earlier.

Mixed into CadToolbox (see tools.py). The voids come from the session history, so undone
cuts are ignored. Voids made before their part was moved or rotated are not followed.
"""

from __future__ import annotations

from typing import Any

from build123d import Shape

from ingeniforge.kernel.measure import rnd, vec
from ingeniforge.kernel.refill import Refill, find_refills, solids_of
from ingeniforge.mcp_server.advanced import PLANES

MAX_REFILLS = 3  # earlier cuts spelled out per operation


class RefillOps:
    """Mixin for CadToolbox (uses self.session)."""

    def _cut_axis(self, rec: Any) -> tuple[float, float, float] | None:
        """Direction of a cut, None when it has none (revolve, sweep, combine...)."""
        from ingeniforge.mcp_server.tools import unit

        seen = set()
        while "feature_step" in rec.params and rec.step not in seen:
            seen.add(rec.step)
            if rec.op.startswith("circular_pattern"):
                return None
            rec = self.session.history[rec.params["feature_step"] - 1]
        op = rec.op.split(":")[0]
        if op in ("extrude_profile", "loft"):
            plane = rec.params.get("plane") or rec.params["profile"]["plane"]
            axis = [0.0, 0.0, 0.0]
            axis[PLANES[plane][2]] = 1.0
            return tuple(axis)
        raw = {"hole_circle": "axis"}.get(op, "direction")
        if op not in ("hole", "hole_circle", "extrude_circle", "extrude_rectangle",
                      "extrude_polygon"):  # fmt: skip
            return None
        return tuple(float(c) for c in unit(rec.params[raw]))

    def _voids(self, part: str) -> list[tuple[Any, Shape, list[Shape]]]:
        """(record, part just after, void solids) of the cuts still in the history of a part."""
        out: list[tuple[Any, Shape, list[Shape]]] = []
        for rec in self.session.history:
            if rec.part != part:
                continue
            if rec.op in ("remove", "move_part", "rotate_part"):
                out = []
            elif rec.op.endswith(":cut") or rec.op == "shell":
                before, after = (parts[part] for parts in self.session.around(rec.step))
                cached = self._void_cache.get(rec.step)
                if cached is None or cached[0] is not rec:
                    cached = (rec, solids_of(before - after))
                    self._void_cache[rec.step] = cached
                out.append((rec, after, cached[1]))
        return out

    def _refill_warnings(self, part: str, added: Shape, existing: Shape) -> list[str]:
        """Warnings for the voids of `part` that `added` blocks and `existing` did not."""
        found = []
        for rec, after, voids in self._voids(part):
            axis = self._cut_axis(rec)
            hits = [r for v in voids for r in find_refills(v, after, added, existing, axis)]
            if hits:
                self._filled.append((part, rec.step))
                if (part, rec.step) not in self._told:  # edit_step: said when it was made
                    found.append(_message(part, rec, hits))
        if len(found) > MAX_REFILLS:
            rest = len(found) - MAX_REFILLS
            found = found[:MAX_REFILLS] + [f"... and {rest} more earlier cut(s) blocked."]
        return found


def _message(part: str, rec: Any, hits: list[Refill]) -> str:
    op = rec.op.split(":")[0]
    size = f", diameter {rec.params['diameter']:g}" if "diameter" in rec.params else ""
    if op == "extrude_circle":
        size = f", radius {rec.params['radius']:g}"
    r = max(hits, key=lambda h: h.volume)
    more = f" and {len(hits) - 1} other place(s)" if len(hits) > 1 else ""
    return (
        f"This add fills back the void cut in {part!r} at step {rec.step} ({op}{size}):"
        f" {rnd(sum(h.volume for h in hits), 1)} mm^3, blocking about {100 * r.section:.0f} % of"
        f" its section between {vec(r.box_min, 2)} and {vec(r.box_max, 2)}{more}. If it must stay"
        " open, make the same cut again now, or undo and add the material before cutting."
    )
