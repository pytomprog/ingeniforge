"""Named parameters, of the project ('d_screw') or of one part ('support.length').

A formula in a step of `support` writes its own parameters without prefix. A parameter of a part
may be a formula on those of the project, not the other way. They are not steps: they hold for the
whole history, and changing one replays the steps from the first that uses it.

Mixed into CadToolbox (see tools.py). Numbers and formulas: formulas.py.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.formulas import (
    FUNCTIONS,
    TAKEN,
    Count,
    Length,
    as_text,
    change_texts,
    compute,
    computed,
    evaluate,
    key_of,
    names_in,
    replace_name,
    with_text,
)

KEY = re.compile(r"^(?:([a-z][a-z0-9_]{0,39})\.)?([a-z][a-z0-9_]{0,29})$")
UNITS = ("mm", "deg", "count", "ratio")
FIELDS = ("value", "unit", "about", "min", "max")
PROJECT_STEPS = ("add_instance", "create_group", "add_joint", "link_motions")  # their `part` is
# what they place, not what they change
NOT_FORMULAS = ("ids_step", "feature_step")  # numbers of steps
DESCRIPTION = (
    "Create, change or remove named parameters, then rebuild what uses them, once for all the"
    " changes of the call. Wherever a modelling tool takes a number (sizes, points, distances of"
    " `at`, values of `constraints`, counts, joints) it also takes a formula as text: 'length',"
    " 'spacing / 2 + 3', 'floor(length / 50)'. Operations: + - * / **, " + ", ".join(FUNCTIONS)
    + ", pi; degrees. Names: 'd_screw' is shared by the whole project; 'support.length' belongs to"
    " the part `support`, whose steps simply write 'length' (elsewhere: 'support.length')."
    " Make the 3 to 8 sizes of each part that the user may want to adjust (length, hole diameter,"
    " spacing, thickness), before its first step, and tell the user which ones; not every number."
    " One instance of a part may have its own values: `parameters` of add_instance."
    " To make a size of an existing part adjustable: create the parameter, then edit_step with"
    " the formula. get_state lists them. Nothing changes if a step cannot be rebuilt."
)  # fmt: skip


def _number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


class ParameterOps:
    """Mixin for CadToolbox (uses self._params, self._calls, self._replay)."""

    def _register_parameters(self) -> None:
        one = {
            "type": "object", "additionalProperties": False, "properties": {
                "value": {"type": ["number", "string"], "description": "Number or formula."},
                "unit": {"type": "string", "enum": list(UNITS)},
                "about": {"type": "string", "description": "What it sets, in a few words."},
                "min": {"type": "number"}, "max": {"type": "number"}},
        }  # fmt: skip
        self._add("set_parameters", DESCRIPTION,
          {"set": {"type": "object", "minProperties": 1,
                   "description": "{'d_screw': {'value': 4, 'unit': 'mm', 'about': 'screws'},"
                   " 'support.width': {'value': 'support.spacing + 4 * d_screw'}}. For an existing"
                   " one, only what changes: {'d_screw': 5}. null removes it: what uses it keeps"
                   " its present value.",
                   "additionalProperties": {"anyOf": [
                       {"type": ["number", "string", "null"]}, one]}}},
          ["set"], self.t_set_parameters, True)  # fmt: skip
        from ingeniforge.mcp_server.history import HISTORY_TOOLS

        for name, tool in self.tools.items():
            if tool.mutates and name not in HISTORY_TOOLS and name != "set_parameters":
                props = tool.schema["properties"]
                tool.shown = {**tool.schema, "properties": {
                    k: v if k in NOT_FORMULAS else with_text(v) for k, v in props.items()
                }}  # fmt: skip

    # ---- values ----
    def _value_of(self, params: dict[str, dict] | None = None) -> dict[str, float]:
        """What every parameter is worth. Raises CadError (loop, limits...)."""
        params = self._params if params is None else params
        done: dict[str, float] = {}
        path: list[str] = []

        def value(key: str) -> float:
            if key in done:
                return done[key]
            if key in path:
                loop = " -> ".join([*path[path.index(key) :], key])
                raise CadError(f"These parameters depend on each other: {loop}.",
                               "Give one of them a number.")  # fmt: skip
            p = params[key]
            raw = p["value"]
            if isinstance(raw, str):
                path.append(key)
                part = key.rpartition(".")[0] or None
                # a parameter of the project sees those of the project only
                seen = params if part else {k: v for k, v in params.items() if "." not in k}
                raw = evaluate(raw, part, seen, value, f"parameter {key!r}")
                path.pop()
            raw = float(raw)
            for side, wrong in (("min", raw < p.get("min", raw)), ("max", raw > p.get("max", raw))):
                if wrong:
                    raise CadError(f"Parameter {key!r} = {raw:g} is beyond its {side}imum"
                                   f" {p[side]:g}.",
                                   f"Change the value, or its '{side}'.")  # fmt: skip
            if p.get("unit") == "count" and raw != int(raw):
                raise CadError(f"Parameter {key!r} is a count, got {raw:g}.",
                               "Give a whole number, or floor(...), ceil(...).")  # fmt: skip
            done[key] = raw
            return raw

        for key in params:
            value(key)
        return done

    @staticmethod
    def _scope(tool: str, args: dict[str, Any]) -> str | None:
        """The part whose parameters need no prefix."""
        part = args.get("part")
        return part if isinstance(part, str) and tool not in PROJECT_STEPS else None

    def _with_numbers(self, tool: str, args: dict[str, Any], part: str | None = None,
                      partial: bool = False,
                      params: dict[str, dict] | None = None) -> dict[str, Any]:  # fmt: skip
        """The arguments with every formula computed now. partial: changes for edit_step."""
        values: dict[str, float] | None = None
        part = part if partial else self._scope(tool, args)

        def make(text: str, where: str, whole: bool) -> Any:
            nonlocal values
            if values is None:
                values = self._value_of(params)
            out = evaluate(text, part, values, values.__getitem__, where)
            if not whole:
                return Length(out, text)
            if out != int(out):
                raise CadError(f"{where}: {text!r} = {out:g} must be a whole number.",
                               "Use floor(...), ceil(...) or round(...).")  # fmt: skip
            return Count(int(out), text)

        props = self.tools[tool].schema["properties"]
        return {k: v if k in NOT_FORMULAS else compute(v, props.get(k), make, f"{tool}().{k}", k)
                for k, v in args.items()}  # fmt: skip

    def _every_call(self) -> list[tuple[int, Any]]:
        return [*self._live_calls().items(), *self._waiting_calls()]

    def _used_by(self) -> dict[str, list[Any]]:
        """For each parameter: the steps and the parameters that use it."""
        out: dict[str, list[Any]] = {k: [] for k in self._params}

        def note(text: str, part: str | None, who: Any) -> None:
            for name in names_in(text):
                key = key_of(name, part, self._params)
                if key and who not in out[key]:
                    out[key].append(who)

        for s, c in self._every_call():
            for _, v in computed(c.args):
                note(v.text, self._scope(c.tool, c.args), s)
        for key, p in self._params.items():
            if isinstance(p["value"], str):
                note(p["value"], key.rpartition(".")[0] or None, key)
        return out

    def _parameter_rows(self) -> dict[str, dict[str, Any]]:
        values, used = self._value_of(), self._used_by()
        rows = {}
        for k, p in self._params.items():
            row = {"value": values[k]}
            if isinstance(p["value"], str):
                row["formula"] = p["value"]
            rows[k] = row | {f: p[f] for f in FIELDS[1:] if f in p} | {"used_by": used[k]}
        return rows

    # ---- the tool ----
    def _changed_params(self, changes: dict[str, Any]) -> dict[str, dict]:
        params = dict(self._params)
        for key, change in changes.items():
            m = KEY.match(key)
            if not m or m[2] in TAKEN:
                raise CadError(
                    f"Invalid parameter name {key!r}.",
                    "Use lowercase letters without accents, digits and '_', not the"
                    " name of a function: 'd_screw'; for a part, 'support.length'.",
                )
            if change is None:
                if key not in params:
                    raise CadError(f"No parameter {key!r}.", f"Parameters: {list(params)}.")
                continue
            new = change if isinstance(change, dict) else {"value": change}
            if unknown := sorted(set(new) - set(FIELDS)):
                raise CadError(f"{key!r}: unknown {unknown}.", f"Valid: {list(FIELDS)}.")
            p = {k: v for k, v in {**params.get(key, {}), **new}.items() if v is not None}
            if "value" not in p:
                raise CadError(f"The parameter {key!r} does not exist yet: it needs a 'value'.")
            if not _number(p["value"]) and not isinstance(p["value"], str):
                raise CadError(f"{key!r}: 'value' must be a number or a formula.")
            if bad := [k for k in ("min", "max") if k in p and not _number(p[k])]:
                raise CadError(f"{key!r}: {bad} must be numbers.")
            if p.setdefault("unit", "mm") not in UNITS:
                raise CadError(f"{key!r}: unit {p['unit']!r} is not known.", f"Valid: {UNITS}.")
            if not isinstance(p.get("about", ""), str):
                raise CadError(f"{key!r}: 'about' must be a text.")
            params[key] = {k: p[k] for k in FIELDS if k in p}
        shared = {k for k in params if "." not in k}
        for key in params:
            if "." in key and key.rpartition(".")[2] in shared:
                raise CadError(
                    f"{key.rpartition('.')[2]!r} would mean both a parameter of the project and"
                    f" {key!r}.", "Give one of them another name.",
                )  # fmt: skip
        return params

    def t_set_parameters(self, set: dict[str, Any]) -> dict:  # noqa: A002 - name of the argument
        before, old, old_values = self._freeze(), self._params, self._value_of()
        try:
            params = self._changed_params(set)
            removed = [k for k, v in set.items() if v is None]
            params = self._without(removed, params, old_values)
            self._params = params
            values = self._value_of()
            out = self._rebuild(before)
        except Exception:
            self._restore(before)
            raise
        changed = {k: {"was": old_values.get(k), "now": v} for k, v in values.items()
                   if old_values.get(k) != v}  # fmt: skip
        if not changed and params == old:
            raise CadError("Nothing changes: the parameters already have these values.",
                           f"Parameters: {old_values}.")  # fmt: skip
        return {"changed": changed, **({"removed": removed} if removed else {}), **out}

    def _without(self, removed: list[str], params: dict[str, dict],
                 values: dict[str, float]) -> dict[str, dict]:  # fmt: skip
        """Parameters and steps where the removed ones are replaced by what they are worth."""
        if not removed:
            return params
        known = self._params

        def settle(text: str, part: str | None) -> str | float:
            for name in names_in(text):
                if (key := key_of(name, part, known)) in removed:
                    v = values[key]
                    if text.strip() == name:
                        return v
                    text = replace_name(text, name, f"{v:.10g}" if v >= 0 else f"({v:.10g})")
            return text if names_in(text) else evaluate(text, None, {}, dict().get, "formula")

        self._settle_calls(settle)
        out = {}
        for k, p in params.items():
            if k not in removed:
                if isinstance(p["value"], str):
                    p = {**p, "value": settle(p["value"], k.rpartition(".")[0] or None)}
                out[k] = p
        return out

    def _settle_calls(self, change: Any) -> None:
        """change(text, part) on the formulas of all the steps. The numbers stay: no replay."""

        def new(c: Any) -> Any:
            if not any(computed(c.args)):
                return c
            part = self._scope(c.tool, c.args)
            return replace(c, args=change_texts(c.args, lambda t: change(t, part)))

        self._calls |= {s: new(c) for s, c in self._live_calls().items()}
        if self._waiting:
            self._waiting = [(s, new(c)) for s, c in self._waiting]

    def _rebuild(self, before: tuple) -> dict[str, Any]:
        """Replay from the first step whose numbers change."""
        live = self._live_calls()

        def changes(c: Any) -> bool:
            new = dict(computed(self._with_numbers(c.tool, c.args)))
            return any(new[k] != v for k, v in computed(c.args))

        first = next((s for s, c in live.items() if changes(c)), None)
        if first is None:
            self._remember("set_parameters", before)
            return {"step": len(self.session.history), "replayed_steps": []}
        items = [(s, live[s]) for s in live if s >= first]
        out = self._replay("set_parameters", items, {s: s for s in live if s < first}, first - 1,
                           state=before)  # fmt: skip
        return {"step": out["step"], "replayed_steps": [s for s, _ in items],
                "parts": out["parts"], "warnings": out["warnings"]}  # fmt: skip

    # ---- other changes of the model ----
    def _rename_part_params(self, old: str, new: str) -> None:
        """Parameters of a renamed part, and the formulas that write its name."""

        def follow(text: str) -> str:
            return re.sub(rf"(?<![\w.]){re.escape(old)}\.(?=[a-z])", f"{new}.", text)

        self._params = {
            (f"{new}.{k.rpartition('.')[2]}" if k.startswith(f"{old}.") else k): (
                {**p, "value": follow(p["value"])} if isinstance(p["value"], str) else p
            )
            for k, p in self._params.items()
        }
        self._settle_calls(lambda text, _: follow(text))

    def _qualified(self, args: dict[str, Any], part: str) -> dict[str, Any]:
        """Arguments of a step of `part`, to be used on another one: 'length' -> 'part.length'."""

        def full(text: str) -> str:
            for name in names_in(text):
                if "." not in name and f"{part}.{name}" in self._params:
                    text = replace_name(text, name, f"{part}.{name}")
            return text

        return change_texts(args, full)

    @staticmethod
    def _lost_formulas(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
        """Formulas that an edit replaced by plain numbers."""
        kept = dict(computed(new))
        flat = as_text(new)
        return [f"{k}: {v.text!r}" for k, v in computed(old) if k not in kept and _at(flat, k)]


def _at(value: Any, path: str) -> bool:
    """Is there still something at this place?"""
    for step in re.findall(r"\[([^\]]*)\]|([^.\[\]]+)", path):
        key = step[0] or step[1]
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return False
    return True
