"""What the parts look like in real life: colours of parts, instances and faces.

Words about the shapes, like the list of materials: not steps of the history. Without a colour,
a part gets the one of its material. Used by the 3D view, by render and by the exports.
Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.history import _rename_refs

FINISHES = ("matte", "satin", "glossy", "metal")
HEX = re.compile(r"#[0-9a-fA-F]{6}")
# name: (colour, French and English words that say it in a material)
COLORS = {
    "black": ("#26282b", "noire?s?|black"), "white": ("#f2f2ee", "blanch?e?s?|white"),
    "grey": ("#8d9297", "grise?s?|gr[ae]y"), "red": ("#c62b28", "rouges?|red"),
    "orange": ("#ee7a1c", "oranges?"), "yellow": ("#f0c61e", "jaunes?|yellow"),
    "green": ("#2f8f4a", "vert|verte?s?|green"), "blue": ("#2463b5", "bleue?s?|blue"),
    "purple": ("#74489c", "violet|violette|purple"), "pink": ("#e78bab", "roses?|pink"),
    "brown": ("#7a5232", "marron|brun|brown"), "beige": ("#d9c7a3", "beige"),
}  # fmt: skip
METAL, CLEAR = {"finish": "metal"}, {"finish": "glossy", "opacity": 0.35}
# The first that matches the material, then the name and title of the line.
MATERIALS = [
    (r"lait+on|brass", {"color": "#c9a44c", **METAL}),
    (r"cuivre|copper", {"color": "#b8734a", **METAL}),
    (r"alumini?um|alu", {"color": "#c3c7cb", **METAL}),
    (r"acier|inox|steel|zinc|metal|m[eé]tal", {"color": "#a3a8ad", **METAL}),
    (r"acryli\w*|plexi\w*|pmma|polycarbonate", {"color": "#cfe3ea", **CLEAR}),
    (r"contreplaqu[eé]|plywood|bois|wood|mdf|h[eê]tre|pin|birch", {"color": "#d3ac78"}),
    (r"tpu|caoutchouc|rubber|pneus?|tyres?|tires?", {"color": "#2b2c2e"}),
    (r"pcb|fr4|circuit|arduino|nano|carte|board|driver", {"color": "#1f6b45", "finish": "satin"}),
    (r"pla|petg|abs|asa|nylon|plasti\w+|r[eé]sine|resin", {"color": "#eceae4", "finish": "satin"}),
]
BY_NAME = [
    (r"vis|[eé]crous?|rondelles?|screws?|nuts?|washers?|bolts?|axes?|shaft|roulements?|bearings?",
     {"color": "#a3a8ad", **METAL}),
]  # fmt: skip
PLAIN = {"color": "#c9ccd0", "finish": "satin"}


def good_look(look: Any) -> bool:
    """Can it be drawn? (a save is a file, it may hold anything)"""
    if not isinstance(look, dict) or set(look) - {"color", "finish", "opacity"}:
        return False
    alpha = look.get("opacity", 1)
    return (
        isinstance(look.get("color"), str)
        and bool(HEX.fullmatch(look["color"]))
        and look.get("finish", "satin") in FINISHES
        and isinstance(alpha, int | float)
        and 0.05 <= alpha <= 1
    )


def rgb(look: dict[str, Any]) -> list[float]:
    return [round(int(look["color"][i : i + 2], 16) / 255, 4) for i in (1, 3, 5)]


def _first(table: list[tuple[str, dict]], text: str) -> dict[str, Any] | None:
    words = text.replace("_", " ")
    return next((x for p, x in table if re.search(rf"\b(?:{p})\b", words, re.I)), None)


class AppearanceOps:
    """Mixin for CadToolbox (uses self._looks: replaced, never modified)."""

    def _register_appearance(self) -> None:
        look = {
            "type": "object", "additionalProperties": False, "properties": {
                "color": {"type": "string",
                          "description": f"'#rrggbb', or one of {', '.join(COLORS)}."},
                "finish": {"type": "string", "enum": list(FINISHES)},
                "opacity": {"type": "number", "minimum": 0.05, "maximum": 1,
                            "description": "Below 1: see-through. Whole parts or instances only."}},
        }  # fmt: skip
        self._look_row = look
        self._add("set_appearance",
          "Real colours, for the 'realistic' display of the 3D view, for render with colors"
          " 'realistic', and for STEP and GLB files (whole parts only there). Key: a part"
          " ('chassis'), one instance of it ('chassis_2'), or on a part a feature or a face"
          " ('board:usb_port', its repetitions follow; 'wheel:rim.top'). The most"
          " precise wins. Only what is given changes; null removes. Without a colour, a part looks"
          " like its `material` in set_materials.",
          {"set": {"type": "object", "description": "{'board': {'color': '#1f6b45'}, 'board:usb':"
                   " {'color': 'grey', 'finish': 'metal'}, 'cover': {'color': 'white', 'opacity':"
                   " 0.4}}", "additionalProperties": {"anyOf": [{"type": "null"}, look]}}},
          [], self.t_set_appearance)  # fmt: skip

    def t_set_appearance(self, set: dict[str, Any] | None = None) -> dict:
        from ingeniforge.mcp_server.tools import validate

        looks = dict(self._looks)
        for key, given in (set or {}).items():
            if given is None:
                if key not in looks:
                    raise CadError(f"No colour was given to {key!r}.", f"Given: {list(looks)}.")
                del looks[key]
                continue
            validate(given, self._look_row, f"set.{key}")
            given = dict(given)
            if "color" in given and not HEX.fullmatch(given["color"]):
                name = given["color"].strip().lower()
                if name not in COLORS:
                    raise CadError(f"{key}: unknown colour {given['color']!r}.",
                                   f"Give '#rrggbb' or one of {list(COLORS)}.")  # fmt: skip
                given["color"] = COLORS[name][0]
            part, _, inner = self._target(key)
            if inner and "opacity" in given:
                raise CadError(f"{key}: 'opacity' is for a whole part or instance.",
                               "Make what is see-through a part of its own.")  # fmt: skip
            if inner and not self._faces_called(part, inner):
                heads = sorted({n.split(".")[0] for n in self._names(part).face_names})
                raise CadError(f"{key}: no face or feature {inner!r} on {part!r}.",
                               f"Features that have faces: {heads}.")  # fmt: skip
            base = {} if inner else self._default_look(part)
            looks[key] = {**base, **looks.get(key, {}), **given}
            if "color" not in looks[key]:
                raise CadError(f"{key}: give its 'color'.")
        self._looks = looks
        return self._looks_report()

    # ---- internals ----
    def _target(self, key: str) -> tuple[str, str | None, str | None]:
        """(part, instance, face or feature) that a key names."""
        if key in self.session.names:
            return key, None, None
        if not self._waiting:
            for q in self._placed_leaves():
                if q.name == key:
                    return q.part, key, None
        part, _, inner = key.partition(":")
        if inner and part in self.session.names:
            return part, None, inner
        raise CadError(
            f"No part or instance named {key!r}.",
            f"Parts: {self.session.names}. A face: '<part>:<face or feature>'.",
        )

    def _faces_called(self, part: str, inner: str) -> list[int]:
        return list(self._painted(part, part, {inner: {}}))

    def _painted(self, part: str, model: str, given: dict[str, dict]) -> dict[int, dict]:
        """{face index: look} on `model` (the part or a variant). given: {face or feature: look},
        the most precise wins; the copies of a feature look like it, if nothing else is said."""
        names, roots = self._names(model).face_names, self._roots()
        mine = {c.feature for c in self._live_calls().values() if c.rec.part == part}
        order = sorted(given, key=lambda k: (k.count("."), len(k)))
        follow = [(copy, k) for k in order for copy, first in roots.items()
                  if first == k and copy in mine]  # fmt: skip
        out: dict[int, dict] = {}
        for called, k in [*follow, *((k, k) for k in order)]:
            out |= {
                i: given[k] for i, n in enumerate(names)
                if n == called or n.startswith((f"{called}.", f"{called}#"))
            }  # fmt: skip
        return out

    def _default_look(self, part: str) -> dict[str, Any]:
        """From the list of materials: its material, else what its name says."""
        row = next((r for k, r in self._materials.items() if part in self._parts_of(k, r)), {})
        made_of, title = row.get("material", ""), f"{part} {row.get('title', '')}"
        found = _first(MATERIALS, made_of) or _first(BY_NAME, part) or _first(MATERIALS, title)
        found = {**PLAIN, **(found or _first(BY_NAME, title) or {})}
        said = _first([(words, {"color": c}) for c, words in COLORS.values()], made_of)
        return {**found, **(said or {})}

    def _appearance(self) -> dict[str, Any]:
        """Resolved: {'parts': {part: look}, 'instances': {name: look}, 'faces': {part: {face
        index: look}}}. Keys whose part or face is gone are left out."""
        out: dict[str, Any] = {
            "parts": {p: self._default_look(p) for p in self.session.names},
            "instances": {}, "gone": [],
        }  # fmt: skip
        inside: dict[str, dict[str, dict]] = {}
        for key, look in self._looks.items():
            try:
                part, instance, inner = self._target(key)
            except CadError:
                out["gone"].append(key)
                continue
            if instance:
                out["instances"][instance] = look
            elif inner is None:
                out["parts"][part] = look
            elif self._faces_called(part, inner):
                inside.setdefault(part, {})[inner] = look
            else:
                out["gone"].append(key)
        out["faces"] = {p: self._painted(p, p, x) for p, x in inside.items()}
        out["inside"] = inside
        return out

    def _looks_report(self) -> dict[str, Any]:
        now = self._appearance()
        given = Counter(self._target(k)[0] for k in self._looks if k not in now["gone"])
        out = {
            "given": self._looks,
            "from_the_material": {p: x["color"] for p, x in now["parts"].items() if not given[p]},
        }
        if now["gone"]:
            out["nothing_called"] = now["gone"]
        return out

    def _drawn_looks(self, bodies: list[tuple[str, str | None]]) -> list[tuple]:
        """(colour, finish, opacity) of each face, for (shape, instance) bodies one after the
        other; a shape is a part or one of its variants, 'rail[length=300]'."""
        now, out = self._appearance(), []
        for model, instance in bodies:
            part = model.partition("[")[0]
            base = now["instances"].get(instance) or now["parts"][part]
            own = self._faces_of_model(now, part, model)
            for i in range(len(self._shape(model).faces())):
                x = own.get(i, base)
                out.append((rgb(x), x.get("finish", "satin"), base.get("opacity", 1)))
        return out

    def _faces_of_model(self, now: dict[str, Any], part: str, model: str) -> dict[int, dict]:
        """Faces with a colour of their own, by index; a variant has its own indices."""
        if model == part or part not in now["faces"]:
            return now["faces"].get(part, {})
        return self._painted(part, model, now["inside"][part])

    def _rename_look(self, part: str | None, feature: str | None, to: str) -> None:
        def key(k: str) -> str:
            head, colon, inner = k.partition(":")
            if part is not None:
                return to + colon + inner if head == part else k
            return head + colon + _rename_refs(inner, feature, to) if inner else k

        self._looks = {key(k): v for k, v in self._looks.items()}
