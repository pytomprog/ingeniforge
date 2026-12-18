"""What the parts are in real life: the list of materials, and the explanations of the model.

Not steps of the history: words and numbers next to the shapes. Shown in the 3D view (viewer/),
saved with the model (files.py) and written as a table (export_model, format 'csv').
Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import mass_properties
from ingeniforge.mcp_server.words import say

STATUS = ("make", "buy", "have")
TEXTS = {
    "title": "What it is, for the user: 'TT gear motor 1:48'.",
    "role": "What it does in the object.",
    "process": "How it is made: '3D printing', 'laser cutting'.",
    "material": "'PETG', 'plywood 3 mm'.",
    "reference": "Exact model or manufacturer's number.",
    "supplier": "Where to buy it.",
    "url": "Page of the product, http(s).",
    "datasheet": "Link or file of the datasheet.",
    "cad_source": "Where the shape comes from: STEP file, datasheet, measured, estimated.",
    "currency": "Of the price, as the shop gives it. 'EUR' by default.",
    "note": "What to check or to know.",
    "simple_because": "Why a plain shape is enough for this part.",
}
NUMBERS = {
    "mass": "Grams, each. For a part to make, rather give `density`.",
    "density": "g/cm3 of a part to make, infill included; its mass is computed.",
    "price": "Each.",
    "quantity": "Only for what is not placed in the assembly (screws, wires), or with spares.",
}
PLAIN = 8  # faces: a part with no more is probably still the block of the first mock-up
COLUMNS = {
    "title": "Item", "quantity": "Quantity", "status": "Status", "reference": "Reference",
    "supplier": "Supplier", "price": "Unit price", "currency": "Currency", "url": "Link",
    "process": "Process", "material": "Material", "mass": "Mass (g)", "role": "Role",
    "datasheet": "Datasheet", "cad_source": "Source of the CAD", "parts": "Parts", "note": "Note",
}  # fmt: skip
TICKS = ("connected", "ordered", "received", "file ready", "made")
STATUS_SAID = {"make": "to make", "buy": "to buy", "have": "already there"}


def tick_name(column: str, language: str) -> str:
    return say(column.capitalize(), language) if column in TICKS else column


def table_writer(out: io.StringIO, language: str) -> Any:
    """For a spreadsheet: a French one reads ';' between cells, and decimal commas."""
    return csv.writer(out, delimiter=";" if language == "fr" else ",", lineterminator="\n")


def wire_title(w: dict[str, Any], language: str) -> str:
    """Words for a line of wires to buy (wiring.py)."""
    if w["type"] == "wire":
        words = [say("wire", language).capitalize(), say(w["color"], language), w.get("section")]
    else:
        size = f"{w['length'] / 10:g} cm" if "length" in w else None
        words = [say(w["type"], language).capitalize(), say(w.get("ends", ""), language),
                 w.get("connector"), w.get("section"), size]  # fmt: skip
    return " ".join(x for x in words if x)


class MaterialOps:
    """Mixin for CadToolbox (uses self._materials, self._about: replaced, never modified)."""

    def _register_materials(self) -> None:
        text = {"type": ["string", "null"]}
        row = {
            "type": "object", "additionalProperties": False, "properties": {
                "status": {"type": "string", "enum": list(STATUS)},
                "parts": {"type": "array", "items": {"type": "string"},
                          "description": "Parts of the model it is made of (default: the part of"
                          " the same name, if there is one)."},
                **{k: {**text, "description": v} for k, v in TEXTS.items()},
                **{k: {"type": ["number", "null"], "description": v} for k, v in NUMBERS.items()},
                "detailed": {"type": "boolean", "description": "The shape is final: true to the"
                             " datasheet, or ready to be made and assembled."}},
        }  # fmt: skip
        self._material_row = row
        self._add("set_materials",
          "Keep the list of materials of the object: what each part is in real life, and what has"
          " no shape (screws, wires, batteries). The user sees it in the 3D view, linked to the"
          " parts. Give only what changes; null removes a line or a field. Without `set`, only"
          " reports: quantities (counted in the assembly), prices, total mass and centre of mass,"
          " and what remains `to_finish`: parts missing from the list, not `detailed` yet, or"
          " still plain shapes.",
          {"set": {"type": "object", "description": "{'motor': {'status': 'buy', 'title': 'TT gear"
                   " motor 1:48', 'mass': 30.6, 'price': 4.2, 'url': '...'}, 'screw_m3x12':"
                   " {'status': 'buy', 'title': 'M3 x 12 screw', 'quantity': 4}}",
                   "additionalProperties": {"anyOf": [{"type": "null"}, row]}}},
          [], self.t_set_materials)  # fmt: skip
        lines = {"type": "array", "items": {"type": "string"}}
        self._add("describe_model",
          "Explain the model to the user in the 3D view: a text beside it, and short notes pinned"
          " on parts or instances. For each proposal, its principle, strengths and weaknesses;"
          " later, what they should look at. Only what is given changes.",
          {"title": {"type": "string"},
           "text": {"type": "string", "description": "A few simple sentences."},
           "strengths": lines, "weaknesses": lines,
           "notes": {"type": "array", "description": "Replaces the notes.", "items": {
               "type": "object", "additionalProperties": False, "required": ["on", "text"],
               "properties": {"on": {"type": "string", "description": "Part or instance."},
                              "text": {"type": "string",
                                       "description": "At most 80 characters."}}}}},
          [], self.t_describe_model)  # fmt: skip

    # ---- tools ----
    def t_set_materials(self, set: dict[str, Any] | None = None) -> dict:
        from ingeniforge.mcp_server.tools import validate

        rows = dict(self._materials)
        for key, given in (set or {}).items():
            if given is None:
                if key not in rows:
                    raise CadError(f"No line {key!r}.", f"Lines: {list(rows)}.")
                del rows[key]
                continue
            validate(given, self._material_row, f"set.{key}")
            row = {k: v for k, v in {**rows.get(key, {}), **given}.items() if v is not None}
            if "status" not in row:
                raise CadError(f"{key}: missing 'status'.", "make, buy, or have (already owned).")
            unknown = [p for p in given.get("parts", []) if p not in self.session.names]
            if unknown:
                raise CadError(f"{key}: no part named {unknown}.", f"Parts: {self.session.names}.")
            if around := [p for p in self._parts_of(key, row) if self._is_around(p)]:
                raise CadError(f"{key}: {around} are surroundings, not parts of the object.",
                               "If they are to be made or bought: set_surroundings({'set': {...:"
                               " false}}).")  # fmt: skip
            for k in NUMBERS:
                if k in row and not (math.isfinite(row[k]) and row[k] >= 0):
                    raise CadError(f"{key}: '{k}' must be a positive number.")
            if "url" in row and urlsplit(row["url"]).scheme not in ("http", "https"):
                raise CadError(f"{key}: 'url' must start with https:// or http://.")
            rows[key] = row
        owner: dict[str, str] = {}
        for key, row in rows.items():
            for p in self._parts_of(key, row):
                if p in owner:
                    raise CadError(f"The part {p!r} is in two lines: {owner[p]!r} and {key!r}.",
                                   "Give `parts` so that each part is in one line.")  # fmt: skip
                owner[p] = key
        was = self._materials
        if set:
            self._materials = rows
        try:
            return self._materials_report()
        except CadError:
            self._materials = was
            raise

    def t_describe_model(self, notes: list[dict] | None = None, **given: Any) -> dict:
        about = {**self._about, **given}
        if notes is not None:
            known = list(self.session.names)
            if not self._waiting:
                known += list(self._nodes(self._assembly()))
            for n in notes:
                if n["on"] not in known:
                    raise CadError(f"No part or instance named {n['on']!r}.", f"Names: {known}.")
                if len(n["text"]) > 80:
                    raise CadError(f"The note on {n['on']!r} is too long to be read in the view.",
                                   "At most 80 characters; put the rest in `text`.")  # fmt: skip
            about["notes"] = notes
        if not given and notes is None:
            raise CadError("Nothing to show.", "Give `text`, `strengths`, `weaknesses` or `notes`.")
        self._about = about
        return {"shown": about}

    # ---- internals ----
    def _rename_material(self, old: str, new: str) -> None:
        def line(key: str, row: dict[str, Any]) -> dict[str, Any]:
            parts = row.get("parts") or ([key] if key == old else [])
            return {**row, "parts": [new if p == old else p for p in parts]} if parts else row

        self._materials = {k: line(k, v) for k, v in self._materials.items()}
        if notes := self._about.get("notes"):
            notes = [{**n, "on": new if n["on"] == old else n["on"]} for n in notes]
            self._about = {**self._about, "notes": notes}

    def _parts_of(self, key: str, row: dict[str, Any]) -> list[str]:
        return row.get("parts") or ([key] if key in self.session.names else [])

    def _placed_leaves(self) -> list[Any]:
        if self._waiting:
            return []
        return [q for p in self._assembly() for q in self._leaves(p).values()]

    def _material_rows(self, leaves: list[Any] | None = None) -> list[dict[str, Any]]:
        """The list, with what is counted and computed."""
        count = Counter(q.part for q in (self._placed_leaves() if leaves is None else leaves))
        out = []
        for key, row in self._materials.items():
            parts = [p for p in self._parts_of(key, row) if p in self.session.names]
            full = {"key": key, "title": key, **row, "parts": parts}
            full["quantity"] = row.get("quantity") or max((count[p] for p in parts), default=0) or 1
            if "mass" not in row and "density" in row and parts:
                volume = sum(mass_properties(self.session.get(p))["volume"] for p in parts)
                full["mass"] = round(volume * row["density"] / 1000, 2)
            out.append(full)
        return out

    def _to_finish(self, rows: list[dict[str, Any]], leaves: list[Any]) -> dict[str, Any]:
        listed = {p: r for r in rows for p in r["parts"]}
        used = {q.part for q in leaves} or set(self.session.names)
        names = [p for p in self.session.names if p in used and not self._is_around(p)]
        asked = [p for p in names if p in listed and "simple_because" not in listed[p]]
        faces = {p: len(self.session.get(p).faces()) for p in asked}
        found = {
            "not_in_the_list": [p for p in names if p not in listed],
            "not_detailed": [p for p in asked if not listed[p].get("detailed")],
            "still_plain": [{"part": p, "faces": faces[p]} for p in asked
                            if listed[p].get("detailed") and faces[p] <= PLAIN],
            "no_mass": [r["key"] for r in rows if r["parts"] and "mass" not in r],
            "no_source": [r["key"] for r in rows if r["status"] == "buy"
                          and not ("url" in r or "reference" in r)],
            "no_process": [r["key"] for r in rows if r["status"] == "make"
                           and not ("process" in r and "material" in r)],
        }  # fmt: skip
        return {k: v for k, v in found.items() if v}

    def _balance(self, rows: list[dict[str, Any]], leaves: list[Any]) -> dict[str, Any]:
        """Mass and centre of mass of what is placed, where the joints are now."""
        share: dict[str, float] = {}  # grams of each part
        for r in rows:
            if "mass" in r and r["parts"]:
                volumes = [mass_properties(self.session.get(p))["volume"] for p in r["parts"]]
                for p, v in zip(r["parts"], volumes, strict=True):
                    share[p] = r["mass"] * v / (sum(volumes) or 1)
        total, moment = 0.0, np.zeros(3)
        for q in leaves:
            if q.part in share:
                centre = np.array(mass_properties(self._shape(q.model))["center_of_mass"])
                total += share[q.part]
                moment += share[q.part] * (q.rotation @ centre + q.shift)
        if not total:
            return {}
        return {"placed_mass": round(total, 1),
                "center_of_mass": [round(float(x), 2) for x in moment / total]}  # fmt: skip

    def _materials_report(self) -> dict[str, Any]:
        leaves = self._placed_leaves()
        rows = self._material_rows(leaves)
        price: dict[str, float] = {}
        for r in rows:
            if r["status"] == "buy" and "price" in r:
                money = r.get("currency", "EUR")
                price[money] = round(price.get(money, 0) + r["price"] * r["quantity"], 2)
        shown = ("key", "title", "status", "quantity", "mass")
        out: dict[str, Any] = {"lines": [{k: r[k] for k in shown if k in r} for r in rows]}
        if price:
            out["to_buy"] = price
        if missing := [r["key"] for r in rows if r["status"] == "buy" and "price" not in r]:
            out["no_price"] = missing
        out |= self._balance(rows, leaves)
        if self._circuit["wires"]:
            out["wires_to_cut"] = self._to_cut(self._wire_rows())
        out["to_finish"] = self._to_finish(rows, leaves)
        return out

    def _materials_csv(self, language: str = "en") -> str:
        def cell(k: str, v: Any) -> str:
            if k == "status":
                return say(STATUS_SAID[v], language)
            if isinstance(v, list):
                return ", ".join(v)
            if isinstance(v, int | float):
                return f"{v:.10g}".replace(".", "," if language == "fr" else ".")
            text = str(v)  # never a formula for the spreadsheet
            return "'" + text if text[:1] in ("=", "+", "-", "@") else text

        out = io.StringIO()
        table = table_writer(out, language)
        ticks = list(dict.fromkeys(c for t in ("buy", "make") for c in self._columns(t)))
        table.writerow(
            [
                *(say(h, language) for h in COLUMNS.values()),
                *(tick_name(c, language) for c in ticks),
            ]
        )
        for r in self._material_rows():
            mine = "make" if r["status"] == "make" else "buy"
            boxes = self._done(mine).get(r["key"], [])
            table.writerow([*(cell(k, r[k]) if k in r else "" for k in COLUMNS),
                            *("x" if c in boxes and c in self._columns(mine) else ""
                              for c in ticks)])  # fmt: skip
        for w in self._to_cut(self._wire_rows()) if self._circuit["wires"] else []:
            title = wire_title(w, language)
            row = {"title": title, "quantity": w["count"],
                   "status": "buy", "role": say("wiring", language)}  # fmt: skip
            notes = []
            if "total_mm" in w:
                notes.append(say("estimated total length {0} cm", language,
                                 cell("", w["total_mm"] / 10)))  # fmt: skip
            if "unknown_lengths" in w:
                notes.append(say("{0} to measure", language, w["unknown_lengths"]))
            w_row = {**row, "note": "; ".join(notes)}
            table.writerow([cell(k, w_row[k]) if k in w_row else "" for k in COLUMNS])
        return "﻿" + out.getvalue()
