"""Variants: an instance may give its own values to the parameters of its part.

A variant is not another part: it is the same steps, run again with other values. So changing the
part changes its variants, and faces keep their names. It is known by a name that says what it is:
'rail[length=300]'.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from build123d import Shape

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.formulas import computed, key_of, names_in
from ingeniforge.mcp_server.history import PART_ARGS

KEPT = 60  # variants, the last ones used
WORD = re.compile(r"[a-z][a-z0-9_]*")


def _words(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield from WORD.findall(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _words(v)
    elif isinstance(value, list):
        for v in value:
            yield from _words(v)


class VariantOps:
    """Mixin for CadToolbox (uses self._params, self._run, self.session)."""

    def _init_variants(self) -> None:
        # {name: (what it was made from, shape, warnings)}
        self._variants: OrderedDict[str, tuple[Any, Shape, list[str]]] = OrderedDict()

    def _shape(self, model: str) -> Shape:
        """A part, or a variant of it made by _variant."""
        if model in self._variants and model not in self.session.names:
            return self._variants[model][1]
        return self.session.get(model)

    @contextmanager
    def _holding(self, part: str, model: str) -> Iterator[None]:
        """A variant in place of its part, to look at it with the same code."""
        if model == part:
            yield
            return
        state = self.session.freeze()
        try:
            self.session.put(part, self._shape(model))
            yield
        finally:
            self.session.restore(state)

    # ---- the values of one instance ----
    def _own_values(self, placed: str, given: dict[str, Any] | None) -> dict[str, dict[str, float]]:
        """{part: {parameter: value}} from {'length': 300}, or {'rail.length': 300} in a group."""
        if not given:
            return {}
        groups, inside, todo = self._groups(), [], [placed]
        while todo:
            p = todo.pop()
            if p in groups:
                todo += groups[p]
            else:
                inside.append(p)
        out: dict[str, dict[str, float]] = {}
        for name, value in given.items():
            key = name if "." in name or placed in groups else f"{placed}.{name}"
            part, _, own = key.rpartition(".")
            if part not in inside or key not in self._params:
                can = [k for k in self._params if k.rpartition(".")[0] in inside]
                can = can if placed in groups else [k.rpartition(".")[2] for k in can]
                hint = f"Its own parameters: {can}." if can else "It has no parameter of its own."
                if name in self._params:
                    hint = (f"{name!r} belongs to the whole project. Make a parameter of the part"
                            " that follows it, and give this one here. " + hint)  # fmt: skip
                elif not can:
                    hint += " Make one with set_parameters: 'part.name'."
                raise CadError(f"`parameters`: {name!r} is not a parameter of {placed!r}.", hint)
            out.setdefault(part, {})[own] = float(value)
        return out

    def _params_with(self, own: dict[str, dict[str, float]]) -> dict[str, dict]:
        changed = {f"{p}.{k}": v for p, values in own.items() for k, v in values.items()}
        return {k: {**p, "value": changed[k]} if k in changed else p
                for k, p in self._params.items()}  # fmt: skip

    # ---- making one ----
    def _slice(self, part: str) -> list[tuple[int, Any]]:
        """The steps that make a part: its own and those of the sketches and parts they use."""
        live = self._live_calls()
        parts = {c.rec.part for c in live.values()} | set(self.session.names)
        named = {c.feature for c in live.values() if c.feature}
        wanted, steps, out = {part}, set(), []
        for s, c in sorted(live.items(), reverse=True):
            if c.tool in ("add_instance", "create_group", "add_joint", "link_motions"):
                continue
            if c.rec.part not in wanted and c.feature not in wanted and s not in steps:
                continue
            out.append((s, c))
            wanted |= {w for k, v in c.args.items() if k not in PART_ARGS for w in _words(v)
                       if w in parts or w in named}  # fmt: skip
            wanted |= {c.args[k] for k in PART_ARGS if c.args.get(k)}
            if c.args.get("feature_step"):
                steps.add(c.args["feature_step"])
        return out[::-1]

    def _variant(self, part: str, own: dict[str, float]) -> str:
        """Name of the part with these values, made if needed. The part itself if it has them."""
        now = self._value_of()
        own = {k: v for k, v in own.items() if now[f"{part}.{k}"] != v}
        if not own:
            return part
        params = self._params_with({part: own})
        try:
            values = self._value_of(params)
        except CadError as e:
            raise CadError(f"as a variant: {e.cause}", e.hint) from None
        model = f"{part}[{', '.join(f'{k}={own[k]:.10g}' for k in sorted(own))}]"
        steps = self._slice(part)
        used = {
            key_of(n, self._scope(c.tool, c.args), params)
            for _, c in steps
            for _, v in computed(c.args)
            for n in names_in(v.text)
        }
        mark = ([c for _, c in steps], {k: values[k] for k in used if k})
        held = self._variants.get(model)
        if held and held[0][1] == mark[1] and len(held[0][0]) == len(mark[0]) and all(
            a is b for a, b in zip(held[0][0], mark[0], strict=True)
        ):  # fmt: skip
            self._variants.move_to_end(model)
            return model
        shape, warnings = self._make_variant(part, own, params, steps)
        self._variants[model] = (mark, shape, warnings)
        self._variants.move_to_end(model)
        while len(self._variants) > KEPT:
            self._variants.popitem(last=False)
        return model

    def _make_variant(self, part: str, own: dict[str, float], params: dict[str, dict],
                      steps: list[tuple[int, Any]]) -> tuple[Shape, list[str]]:  # fmt: skip
        """Run the steps of the part again with its values, then leave the model as it was."""
        before, replaying, told = self._freeze(), self._replaying, self._told
        said = ", ".join(f"{k} = {v:g}" for k, v in own.items())
        warnings: list[str] = []
        try:
            self._params, self._replaying, self._told = params, True, []

            def changes(c: Any) -> bool:
                new = dict(computed(self._with_numbers(c.tool, c.args)))
                return any(new[k] != v for k, v in computed(c.args))

            first = next((s for s, c in steps if changes(c)), None)
            if first is None:
                return self.session.get(part), []
            self._waiting, self._floor = [], 0
            self.session.revert_to(first - 1)
            now = {s: s for s, _ in steps if s < first}
            for s, c in steps:
                if s < first:
                    continue
                try:
                    out = self._run(c.tool, self._renumbered(c.args, now), c.feature)
                except Exception as e:
                    cause = e.cause if isinstance(e, CadError) else f"{type(e).__name__}: {e}"
                    raise CadError(
                        f"{part!r} cannot be made with {said}: step {s} ({c.feature or c.tool}):"
                        f" {cause}",
                        "Change the value, or the step so that it follows the parameter.",
                    ) from None
                now[s] = len(self.session.history)
                warnings += out.get("warnings", [])
            return self.session.get(part), warnings
        finally:
            self._restore(before)
            self._replaying, self._told = replaying, told
