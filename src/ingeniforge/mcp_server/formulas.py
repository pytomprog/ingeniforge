"""Formulas: 'entraxe / 2 + 3' where a tool expects a number.

A computed number keeps the text it comes from (`Length`, `Count`): everything that reads the
arguments of a step sees a plain number, and only what saves or recomputes them looks at the text.
Formulas are read with `ast` and a closed list of operations, never run by Python.
"""

from __future__ import annotations

import ast
import difflib
import keyword
import math
import operator
import re
from collections.abc import Callable, Iterator, Mapping
from typing import Any

from ingeniforge.kernel.errors import CadError

MAX_TEXT = 300
OPERATORS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}  # fmt: skip


def _round(x: float, n: float = 0) -> float:
    return float(round(x, int(n)))


FUNCTIONS: dict[str, Callable[..., float]] = {
    "min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "floor": math.floor,
    "ceil": math.ceil, "round": _round,
    "sin": lambda a: math.sin(math.radians(a)), "cos": lambda a: math.cos(math.radians(a)),
    "tan": lambda a: math.tan(math.radians(a)),
    "asin": lambda x: math.degrees(math.asin(x)), "acos": lambda x: math.degrees(math.acos(x)),
    "atan": lambda x: math.degrees(math.atan(x)),
}  # fmt: skip
CONSTANTS = {"pi": math.pi}
TAKEN = {*FUNCTIONS, *CONSTANTS, *keyword.kwlist}  # no parameter can have these names
HINT = (
    "A formula uses numbers, names of parameters, + - * / ** ( ) and "
    + ", ".join(FUNCTIONS)
    + ", pi; angles in degrees, decimals with a point. Example: 'entraxe / 2 + 3'."
)


class _Computed:
    """Mixin: an immutable number that knows its formula."""

    text: str

    def __new__(cls, value: float, text: str) -> Any:
        out = super().__new__(cls, value)
        out.text = text
        return out

    def __copy__(self) -> Any:
        return self

    def __deepcopy__(self, memo: Any) -> Any:
        return self

    def __reduce__(self) -> Any:
        return type(self), (self + 0, self.text)


class Length(_Computed, float):
    def __repr__(self) -> str:
        return f"'{self.text}' (= {float(self):g})"


class Count(_Computed, int):
    def __repr__(self) -> str:
        return f"'{self.text}' (= {int(self)})"


def _tree(text: str, where: str) -> ast.expr:
    if len(text) > MAX_TEXT:
        raise CadError(f"The formula of {where} is too long.", f"At most {MAX_TEXT} characters.")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CadError(f"{where}: {text!r} is not a number nor a formula.", HINT) from None


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def key_of(name: str, part: str | None, known: Mapping[str, Any]) -> str | None:
    """The parameter that `name` means in a formula of `part`: its own first, then the project's."""
    if "." not in name and part and f"{part}.{name}" in known:
        return f"{part}.{name}"
    return name if name in known else None


def names_in(text: str) -> set[str]:
    """Names of parameters as they are written in a formula."""
    tree, out = _tree(text, "formula"), set()
    for node in ast.walk(tree):
        name = _name(node)
        if name and name not in FUNCTIONS and name not in CONSTANTS:
            out.add(name)
    inner = {n.partition(".")[0] for n in out if "." in n}  # 'support' of 'support.length'
    return {n for n in out if "." in n or n not in inner or _alone(n, text)}


def _alone(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.(])", text) is not None


def replace_name(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![\w.]){re.escape(old)}(?![\w.(])", lambda _: new, text)


def evaluate(text: str, part: str | None, known: Mapping[str, Any],
             value: Callable[[str], float], where: str) -> float:  # fmt: skip
    """known: the parameters; value(key): what one is worth."""

    def bad(why: str) -> CadError:
        return CadError(f"{where}: formula {text!r}: {why}", HINT)

    def run(node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int | float):
                raise bad(f"{node.value!r} is not a number.")
            return float(node.value)
        if name := _name(node):
            if name in CONSTANTS:
                return CONSTANTS[name]
            key = key_of(name, part, known)
            if key is None:
                raise _unknown(name, part, known, f"{where}: formula {text!r}")
            return float(value(key))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](run(node.operand))
        if isinstance(node, ast.Call) and not node.keywords:
            fn = FUNCTIONS.get(_name(node.func) or "")
            if fn is not None:
                return float(fn(*map(run, node.args)))
            raise bad(f"unknown function {ast.unparse(node.func)!r}.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
            raise bad("a power is written **.")
        raise bad(f"{ast.unparse(node)!r} is not allowed.")

    try:
        out = run(_tree(text, where))
        ok = not isinstance(out, complex) and math.isfinite(out)
    except CadError:
        raise
    except ZeroDivisionError:
        raise bad("division by zero.") from None
    except (ValueError, OverflowError, TypeError, RecursionError) as e:
        raise bad(f"cannot be computed ({e}).") from None
    if not ok:
        raise bad("the result is not a number.")
    return round(out, 10) + 0.0


def _unknown(name: str, part: str | None, known: Mapping[str, Any], where: str) -> CadError:
    own = [k.partition(".")[2] for k in known if part and k.startswith(f"{part}.")]
    names = [*own, *(k for k in known if "." not in k)]
    elsewhere = [k for k in known if k.endswith(f".{name}")]
    near = elsewhere or difflib.get_close_matches(name, [*names, *known], 1, 0.6)
    hint = f"Did you mean {near[0]!r}? " if near else ""
    hint += f"Parameters that can be used here: {names}." if names else ""
    return CadError(f"{where}: no parameter named {name!r}.",
                    (hint + " Make one with set_parameters.").strip())  # fmt: skip


# ---- formulas in the arguments of a tool ----
TEXT_KEYS = {"name", "plane"}  # strings in the contours, sections and segments


def computed(value: Any, where: str = "") -> Iterator[tuple[str, Length | Count]]:
    """Every number that comes from a formula, with its place: ('size.x', Length)."""
    if isinstance(value, _Computed):
        yield where, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from computed(v, f"{where}.{k}" if where else str(k))
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from computed(v, f"{where}[{i}]")


def as_text(value: Any) -> Any:
    """Arguments as they can be given again: formulas as text."""
    if isinstance(value, _Computed):
        return value.text
    if isinstance(value, dict):
        return {k: as_text(v) for k, v in value.items()}
    return [as_text(v) for v in value] if isinstance(value, list) else value


def change_texts(value: Any, change: Callable[[str], str | float]) -> Any:
    """change(text): the new text, or a number to put in place of the formula."""
    if isinstance(value, _Computed):
        new = change(value.text)
        if isinstance(new, str):
            return type(value)(value + 0, new)
        return int(new) if isinstance(value, Count) else float(new)
    if isinstance(value, dict):
        return {k: change_texts(v, change) for k, v in value.items()}
    return [change_texts(v, change) for v in value] if isinstance(value, list) else value


Make = Callable[[Any, str, bool], Any]  # (text or old number, where, whole number?) -> number


def compute(value: Any, schema: Any, make: Make, where: str, key: str = "") -> Any:
    """Copy of an argument where each formula is computed. The schema says where a number is
    expected; `at`, `constraints`, contours... have none: their form is known here."""
    if isinstance(value, _Computed):
        return make(value.text, where, isinstance(value, Count))
    schema = schema if isinstance(schema, dict) else {}
    if isinstance(value, str):
        if "anyOf" in schema:
            kinds = [s.get("type") for s in schema["anyOf"]]
            number = "string" not in kinds and {"number", "integer"} & set(kinds)
            return make(value, where, "number" not in kinds) if number else value
        kind = schema.get("type")
        return make(value, where, kind == "integer") if kind in ("number", "integer") else value
    if key in LOOSE and schema.get("type") in (None, "object", "array"):
        loose = LOOSE[key]
        if not (key == "profile" and "properties" in schema):
            return loose(value, make, where)
    if "anyOf" in schema:
        want = "array" if isinstance(value, list) else "object"
        schema = next((s for s in schema["anyOf"] if s.get("type") == want), {})
    if isinstance(value, dict):
        props, rest = schema.get("properties", {}), schema.get("additionalProperties")
        if schema.get("type") == "array":  # edit_step: {'2': {...}}, some items only
            rest = schema.get("items")
        return {k: compute(v, props.get(k, rest), make, f"{where}.{k}", k)
                for k, v in value.items()}  # fmt: skip
    if isinstance(value, list):
        return [compute(v, schema.get("items"), make, f"{where}[{i}]", key)
                for i, v in enumerate(value)]  # fmt: skip
    return value


def _shape(value: Any, make: Make, where: str) -> Any:
    """Contours, sections, segments: every string is a formula, but for a few keys."""
    if isinstance(value, _Computed):
        return make(value.text, where, isinstance(value, Count))
    if isinstance(value, str):
        return make(value, where, where.endswith(".sides"))
    if isinstance(value, dict):
        return {k: v if k in TEXT_KEYS and isinstance(v, str) else _shape(v, make, f"{where}.{k}")
                for k, v in value.items()}  # fmt: skip
    if isinstance(value, list):
        return [_shape(v, make, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def _at(value: Any, make: Make, where: str) -> Any:
    if not isinstance(value, dict):
        return value
    out = dict(value)
    for k in ("distance_from", "flush_with"):
        if isinstance(out.get(k), dict):
            out[k] = {f: _shape(v, make, f"{where}.{k}[{f}]") for f, v in out[k].items()}
    if "offset" in out:
        out["offset"] = _shape(out["offset"], make, f"{where}.offset")
    if isinstance(out.get("opens_into"), dict) and "depth" in out["opens_into"]:
        into = out["opens_into"]
        depth = _shape(into["depth"], make, f"{where}.opens_into.depth")
        out["opens_into"] = {**into, "depth": depth}
    return out


SIZED = {"distance": (2, 3), "radius": (2,), "angle": (3,)}  # the value is the last item


def _constraints(value: Any, make: Make, where: str) -> Any:
    def one(c: Any, at: str) -> Any:
        if not isinstance(c, dict):
            return c
        out = dict(c)
        for kind, sizes in SIZED.items():
            v = out.get(kind)
            if isinstance(v, list) and len(v) in sizes:
                out[kind] = [*v[:-1], _shape(v[-1], make, f"{at}.{kind}")]
        return out

    if isinstance(value, dict):
        return {k: one(v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, list):
        return [one(v, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def _joints(value: Any, make: Make, where: str) -> Any:
    """Joints inside a group: {part: joint}."""
    moves = ("angle", "offset", "slide", "across", "turn_x", "turn_y", "turn_z", "pitch", "limits")
    if not isinstance(value, dict):
        return value
    return {
        p: {k: _shape(v, make, f"{where}.{p}.{k}") if k in moves else v for k, v in j.items()}
        if isinstance(j, dict) else j
        for p, j in value.items()
    }  # fmt: skip


def _links(value: Any, make: Make, where: str) -> Any:
    """Loops and linked motions inside a group."""
    if not isinstance(value, list):
        return value
    out = []
    for i, link in enumerate(value):
        at = f"{where}[{i}]"
        if isinstance(link, dict):
            link = {k: _shape(v, make, f"{at}.{k}")
                    if k in ("ratio", "per_turn", "offset", "table") else v
                    for k, v in link.items()}  # fmt: skip
            if "joint" in link:
                link["joint"] = _joints({"joint": link["joint"]}, make, at)["joint"]
        out.append(link)
    return out


LOOSE: dict[str, Callable[[Any, Make, str], Any]] = {
    "at": _at, "constraints": _constraints, "contours": _shape, "segments": _shape,
    "section": _shape, "sections": _shape, "profile": _shape, "values": _shape,
    "joints": _joints, "links": _links,
}  # fmt: skip


def with_text(schema: Any) -> Any:
    """The same schema, where each number may also be a text."""
    if isinstance(schema, list):
        return [with_text(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: v if k in ("enum", "required") else with_text(v) for k, v in schema.items()}
    if schema.get("type") in ("number", "integer"):
        out["type"] = [schema["type"], "string"]
    return out
