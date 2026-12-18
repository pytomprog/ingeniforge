"""The wiring as the user sees it: diagram, list of wires, wires in the 3D view, lengths to cut.

Made from the circuit (circuit.py), the checks (circuit_check.py) and the model. The drawing
itself is in wiring_svg.py. Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import io
from collections import Counter
from collections.abc import Iterable
from html import escape
from typing import Any

import numpy as np
from build123d import Compound, Location

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.circuit_check import Checker, Joined, Told, check
from ingeniforge.mcp_server.materials import table_writer, tick_name
from ingeniforge.mcp_server.wiring_svg import (
    COLORS,
    KINDS,
    SIGNALS,
    SUPPLIES,
    Drawing,
    Picture,
    color_of,
)
from ingeniforge.mcp_server.words import LANGUAGES, say, told

HEADS = ("No.", "From", "To", "Colour", "Type", "Size", "Length", "Connector", "Note")
SIDES = {"top": "seen from above", "bottom": "seen from below", "front": "seen from the front",
         "rear": "seen from the back", "left": "seen from the left",
         "right": "seen from the right"}  # fmt: skip


def every(messages: Iterable[str]) -> list[dict[str, str]]:
    """Messages of the checks in all languages, for the 3D view."""
    return [{x: told(m, x) for x in LANGUAGES} for m in messages]


def kind_of(row: dict[str, Any], language: str = "en") -> str:
    name = {"wire": "cut wire"}.get(row["type"], row["type"])
    return f"{say(name, language)} {say(row.get('ends', ''), language)}".strip()


class WiringOps:
    """Mixin for CadToolbox (reads self._circuit; keeps the pictures in self._pictures)."""

    # ---- where things are ----
    def _pin_point(self, place: Any, at: str | list[float]) -> np.ndarray:
        """Where a pin is, in the object. place: the instance (assembly.py)."""
        q, local = place, at
        if isinstance(at, str):
            path, part, face = self._leaf(place.part, at)
            q = place.inside[path] if path else place
            shape = self._shape(q.model)
            found = self._names(q.model).find_faces(face)
            faces = shape.faces()
            local = np.mean([tuple(faces[i].bounding_box().center()) for i in found], axis=0)
        return q.rotation @ np.array(local, float) + q.shift

    def _wire_point(self, nodes: dict[str, Any], at: str | list[float]) -> dict[str, Any]:
        """A point the wire passes through: global, or 'instance:face' and it follows it."""
        if not isinstance(at, str):
            return {"on": None, "at": [float(x) for x in at]}
        name = max((n for n in nodes if at.startswith(f"{n}:")), key=len, default=None)
        if name is None:
            raise CadError(f"{at!r} is not on an instance.", "Write 'chassis_1:trou.side', or a"
                           f" point [x, y, z]. Instances: {list(nodes)}.")  # fmt: skip
        point = self._pin_point(nodes[name], at[len(name) + 1 :])
        return {"on": name, "at": [float(x) for x in point]}

    def _wire_run(self, nodes: dict[str, Any], wire: dict[str, Any]) -> dict[str, Any]:
        """Path and length of a wire in the object; nothing if one of its ends is not drawn."""
        from ingeniforge.mcp_server.circuit import pins_of

        path, rough = [], False
        for end in (wire["from"], wire["to"]):
            name, _, pin = end.partition(".")
            place = nodes.get(self._circuit["components"][name].get("instance"))
            if place is None:
                return {}
            at = pins_of(self._circuit["components"], name)[pin].get("at")
            if at is None:  # the middle of the component
                rough, whole = True, self._body_of(place, place.location())
                point = np.array(tuple(whole.bounding_box().center()))
            else:
                try:
                    place, at = self._place_of(nodes, place, at)
                    point = self._pin_point(place, at)
                except (CadError, KeyError):
                    return {
                        "lost": Told(
                            f"{end}: its place {at!r} is no longer on {place.name}.",
                            f"{end} : sa place n'est plus sur {place.name}.",
                        )
                    }
            path.append({"on": place.name, "at": [float(x) for x in point]})
        try:
            path[1:1] = [self._wire_point(nodes, at) for at in wire.get("via", [])]
        except (CadError, KeyError) as e:
            return {"lost": Told(f"Path of the wire {wire['from']} - {wire['to']}: {e}",
                                 f"Le fil {wire['from']} - {wire['to']} passe par un endroit"
                                 " qui n'existe plus.")}  # fmt: skip
        return {"path": path, **({"rough": True} if rough else {})}

    def _body_of(self, place: Any, where: Location) -> Compound:
        """The component alone, with what a group holds. where: puts the instance."""
        base, out = place.location().inverse(), []
        for q in self._leaves(place).values():
            out.append(self._shape(q.model).moved(where * base * q.location()))
        return Compound(children=out)

    # ---- colours and kinds ----
    def _wire_rows(self, nodes: dict[str, Any] | None = None, quick: bool = False
                   ) -> list[dict[str, Any]]:  # fmt: skip
        """Each wire with its colour, its kind, its potential in the drawing and its length.
        nodes: the instances where they are, if they are known already."""
        from ingeniforge.mcp_server.circuit import pins_of

        parts, wires = self._circuit["components"], self._circuit["wires"]
        c = Checker({n: {**p, "pins": pins_of(parts, n)} for n, p in parts.items()}, wires)
        drawn = Joined()  # by wires alone: a switch must not look like a wire
        for w in wires:
            drawn.join(w["from"], w["to"])
        given = {c.nets.root(w["from"]): w["color"] for w in reversed(wires) if "color" in w}
        kinds, colors = self._kinds_of(c), {}
        taken = [color_of(v)[0] for v in given.values()]
        for net, kind in kinds.items():
            if net in given:
                colors[net] = given[net]
                continue
            choice = {"ground": ("black",), "supply": SUPPLIES}.get(kind, SIGNALS)
            uses = Counter(taken)
            colors[net] = min(choice, key=lambda x: uses[COLORS[x]])
            taken.append(COLORS[colors[net]])
        nodes = self._wired_nodes() if nodes is None else nodes
        out = []
        runs = [self._wire_run(nodes, w) for w in wires]
        routes = self._routes(nodes, runs, [kinds[c.nets.root(w["from"])] for w in wires], quick)
        for i, w in enumerate(map(self._wire, wires)):
            net = c.nets.root(w["from"])
            color, name = color_of(w.get("color", colors[net]))
            row = {"n": i + 1, "from": w["from"], "to": w["to"], "kind": kinds[net],
                   "color": color, "color_name": name,
                   "net": f"{drawn.root(w['from'])} {color}"}  # fmt: skip
            row |= {k: w[k] for k in ("type", "style", "group", "ends", "section", "connector",
                                      "note") if k in w}  # fmt: skip
            row |= {"length": w["length"]} if "length" in w else {}
            out.append(row | runs[i] | routes[i])
        return out

    @staticmethod
    def _kinds_of(c: Checker) -> dict[str, str]:
        """{potential: ground, supply, power or signal}."""
        kinds: dict[str, str] = {}
        for w in c.wires:
            net = c.nets.root(w["from"])
            if net in kinds:
                continue
            roles = {c.role(p) for p in c.net(net)}
            supply = any("volts" in c.pins[p] for p in c.net(net, "power_out"))
            kinds[net] = (
                "ground" if "ground" in roles
                else "supply" if supply or {"power_out", "power_in"} <= roles
                else "power" if roles & {"load", "power_out"}
                else "signal"
            )  # fmt: skip
        return kinds

    def _kinds(self) -> list[str]:
        """The kind of each wire."""
        from ingeniforge.mcp_server.circuit import pins_of

        parts, wires = self._circuit["components"], self._circuit["wires"]
        c = Checker({n: {**p, "pins": pins_of(parts, n)} for n, p in parts.items()}, wires)
        kinds = self._kinds_of(c)
        return [kinds[c.nets.root(w["from"])] for w in wires]

    def _wired_nodes(self) -> dict[str, Any]:
        drawn = any("instance" in c for c in self._circuit["components"].values())
        if not drawn or self._waiting:
            return {}
        made = [p for p in self._assembly() if not self._only_around(p)]
        return self._nodes(made)

    def _to_cut(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Wires to buy: by colour and section for those that are cut, with the total length; by
        kind and length for the others."""
        groups: dict[tuple, list[dict]] = {}
        for r in rows:
            kind, section = r["type"], r.get("section", "")
            if kind == "wire":
                key = (kind, r["color_name"], section, "", 0)
            else:
                ends = " ".join(sorted(r.get("ends", "").split("-"), reverse=True))
                key = (kind, r.get("connector", ""), section, ends, r.get("length", 0))
            groups.setdefault(key, []).append(r)
        out = []
        for (kind, name, section, ends, length), mine in groups.items():
            row: dict[str, Any] = {"type": kind, "count": len(mine)}
            row |= {"section": section} if section else {}
            if kind != "wire":
                row |= {"connector": name} if name else {}
                row |= {"ends": "-".join(ends.split())} if ends else {}
                row |= {"length": length} if length else {"unknown_lengths": len(mine)}
                out.append(row)
                continue
            known = [r["length"] for r in mine if "length" in r]
            row |= {"color": name} | ({"total_mm": sum(known)} if known else {})
            if len(known) < len(mine):
                row["unknown_lengths"] = len(mine) - len(known)
            out.append(row)
        return out

    def _paths_said(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """How the wires pass, for the language model."""
        drawn = [r for r in rows if "shape" in r]
        out: dict[str, Any] = {"problems": [p for r in drawn for p in r["problems"]]}
        if self._wire_changes:
            out["changes_to_parts"] = self._wire_changes
        far = {f"{r['from']} - {r['to']}": r["detour"] for r in drawn if "detour" in r}
        if far:
            out["go_far_around"] = far
        out["lengths_mm"] = {f"{r['from']} - {r['to']}": r.get("length") for r in drawn}
        if off := [p for r in drawn for p in r.get("pins", [])]:
            out["pins_to_correct"] = off
        out["tidy"] = [f"{r['from']} - {r['to']}" for r in drawn if r["style"] == "tidy"]
        if moving := [f"{r['from']} - {r['to']}" for r in drawn if r["moves"]]:
            out["follow_a_motion"] = moving
        far = {}
        for r in drawn:
            if "detour" in r:
                far[f"{r['from']} - {r['to']}"] = r["detour"]
        if far:
            out["go_far_around"] = far
        out["note"] = ("Ways around the parts, then smooth curves: an estimate, a real wire falls"
                       " as it likes. Parts and wires are designed together. First make the small"
                       " `changes_to_parts` that are right (a hole, a notch, higher spacers, a"
                       " guide), then `via`, or the wire. Ask before moving a component. The other"
                       " wires are free. Tidy ones are for components fixed on the same board"
                       " before it goes in the object: `mounted_on` says it. Touching is not an"
                       " electrical fault between insulated wires. Each motion is checked alone,"
                       " at some positions.")  # fmt: skip
        return out

    # ---- diagram ----
    def _picture(self, name: str, pins: dict[str, dict], place: Any, looks: list,
                 nodes: dict[str, Any]) -> Picture:  # fmt: skip
        """The component as it is modelled, seen from the side where its pins are."""
        from ingeniforge.kernel.render import PRESET_VIEWS, snapshot

        c = self._circuit["components"][name]
        here = place.location()
        body = self._body_of(place, Location())
        leaves = list(self._leaves(place).values())
        points = {}
        for p, pin in pins.items():
            if "at" in pin:
                try:
                    world = Location(
                        tuple(self._pin_point(*self._place_of(nodes, place, pin["at"])))
                    )
                except (CadError, KeyError):
                    continue  # told by check_circuit
                points[p] = np.array(tuple((here.inverse() * world).position))
        side = c.get("view") or self._best_side(name, points)
        spec = PRESET_VIEWS[side]
        ups = [spec.up_unit, spec.right_unit, -spec.up_unit, -spec.right_unit]
        middle = np.array(tuple(body.bounding_box().center()))
        if "turn" in c:  # clockwise: what was on the left comes on top
            up = ups[(4 - c["turn"] // 90) % 4]
        else:
            up = self._best_up(
                name, spec.look_unit, ups, {p: x - middle for p, x in points.items()}
            )
        second = c.get("second_view")
        key = (tuple(id(self._shape(q.model)) for q in leaves), repr(looks), tuple(up),
               tuple(spec.look), second,
               repr(sorted((k, v.tolist()) for k, v in points.items())))  # fmt: skip
        held = self._pictures.get(name)
        if held is None or held[0] != key:
            png, size, found = snapshot(body, spec.look_unit, up, looks, points)
            made = Picture(png, *size, found, SIDES[side])
            if second:
                other, grey = PRESET_VIEWS[second], [((0.8, 0.8, 0.8), f, o) for _, f, o in looks]
                box = np.array(tuple(body.bounding_box().size))
                lying = box @ np.abs(other.right_unit) >= box @ np.abs(other.up_unit)
                top = other.up_unit if lying else other.right_unit  # wider than tall
                png, size, _ = snapshot(body, other.look_unit, top, grey, {}, 200)
                made.second = Picture(png, *size, {}, SIDES[second])
            held = self._pictures[name] = (key, made, [self._shape(q.model) for q in leaves])
        return held[1]

    def _best_side(self, name: str, points: dict[str, np.ndarray]) -> str:
        """From above, unless two wired pins are then one behind the other."""
        from ingeniforge.kernel.render import PRESET_VIEWS

        used = {w[k] for w in self._circuit["wires"] for k in ("from", "to")}
        p = np.array([x for pin, x in points.items() if f"{name}.{pin}" in used])
        if len(p) < 2:
            return "top"

        def apart(side: str) -> float:
            spec = PRESET_VIEWS[side]
            flat = np.stack([p @ spec.up_unit, p @ spec.right_unit], axis=1)
            d = np.linalg.norm(flat[:, None] - flat[None], axis=2) + 1e9 * np.eye(len(p))
            return float(d.min())

        found = {s: min(apart(s), 8.0) for s in ("top", "bottom", "left", "right", "front", "rear")}
        if found["top"] >= 4 or max(found.values()) < 2 * found["top"]:
            return "top"
        # seen apart, then on the side of the viewer
        deep = {s: round(float((p @ PRESET_VIEWS[s].look_unit).mean()), 2) for s in found}
        return max(found, key=lambda s: (round(found[s], 2), -deep[s]))

    def _best_up(self, name: str, look: np.ndarray, ups: list[np.ndarray],
                 points: dict[str, np.ndarray]) -> np.ndarray:  # fmt: skip
        """Turn the picture so that the pins are spread from top to bottom, and those wired to the
        right on the right."""
        from ingeniforge.mcp_server.circuit import pins_of
        from ingeniforge.mcp_server.wiring_svg import column_of

        parts = self._circuit["components"]
        column = {n: column_of({**c, "pins": pins_of(parts, n)}) for n, c in parts.items()}
        away: dict[str, int] = {}
        for w in self._circuit["wires"]:
            for a, b in ((w["from"], w["to"]), (w["to"], w["from"])):
                owner, _, pin = a.partition(".")
                if owner == name and pin in points:
                    away[pin] = away.get(pin, 0) + column[b.partition(".")[0]] - column[name]
        if not away:
            return ups[0]
        pts = np.array([points[p] for p in away])  # from the middle of the component
        weight = np.sign(list(away.values()))

        def score(up: np.ndarray) -> float:
            tall, wide = pts @ up, pts @ np.cross(look, up)
            return 3 * float(np.ptp(tall)) - float(np.ptp(wide)) + 3 * float(np.mean(wide * weight))

        return max(ups, key=lambda u: round(score(u), 6))  # the first one if equal

    def _wiring(self, quick: bool = False, language: str = "en") -> dict[str, Any] | None:
        """All that the page and the files show. None without a wired circuit. quick: the paths may
        be those found before a part changed (`old_paths`)."""
        from ingeniforge.mcp_server.circuit import pins_of

        raw, wires = self._circuit["components"], self._circuit["wires"]
        if not wires:
            return None
        parts = {n: {**c, "pins": pins_of(raw, n)} for n, c in raw.items()}
        found, rows = check(parts, wires), self._wire_rows(nodes := self._wired_nodes(), quick)
        places = {n: nodes[c["instance"]] for n, c in parts.items() if c.get("instance") in nodes}
        bodies = [(n, q) for n, p in places.items() for q in self._leaves(p).values()]
        looks, mine, at = self._drawn_looks([(q.model, q.name) for _, q in bodies]), {}, 0
        for n, q in bodies:  # the faces of all come one after the other
            count = len(self._shape(q.model).faces())
            mine.setdefault(n, []).extend(looks[at : at + count])
            at += count
        pictures = {n: self._picture(n, parts[n]["pins"], p, mine[n], nodes)
                    for n, p in places.items()}  # fmt: skip
        found["to_check"] += dict.fromkeys(r["lost"] for r in rows if "lost" in r)
        bad, unsure = len(found["errors"]), len(found["to_check"])
        notes, titles = {}, {}
        for x in LANGUAGES:
            notes[x] = (
                say("DO NOT CONNECT: errors to correct ({0}).", x, bad) if bad
                else say("Not checked: {0}. See the list before you connect.", x, unsure) if unsure
                else ""
            )  # fmt: skip
            titles[x] = say("Wiring", x) + (say(": ", x) + self.project if self.project else "")
        note, title = notes[language], titles[language]
        order = list(KINDS)
        rows_told = [{**r, "kind_name": kind_of(r), "problems": every(r["problems"])}
                for r in rows]  # fmt: skip
        return {
            "svg": Drawing(parts, rows, pictures, language).svg(title, note, bool(bad)),
            "title": titles,
            "modules": {n: {k: c.get(k) for k in ("title", "material", "instance")}
                        for n, c in raw.items()},
            "rows": sorted(rows_told, key=lambda r: order.index(r["kind"])),
            "note": notes,
            "old_paths": self._routes_old,
            "zones": self._zones_shown(nodes),
            "paths": every(p for r in rows for p in r["problems"]),
            **{k: every(found[k]) for k in ("errors", "to_check", "remarks")},
        }  # fmt: skip

    def _zones_shown(self, nodes: dict[str, Any]) -> list[dict[str, Any]]:
        """The places kept free of wires, as triangles for the 3D view."""
        out = []
        for name, z in self._circuit.get("keep_out", {}).items():
            q, (points, sides) = nodes.get(z.get("on")), self._zone_shape(z).tessellate(0.5, 0.3)
            p = np.array([tuple(v) for v in points])
            p = p if q is None else p @ q.rotation.T + q.shift
            out.append({"name": name, "on": q and q.name, "points": np.round(p, 2).tolist(),
                        "sides": [list(s) for s in sides],
                        "wires": z.get("wires"), "except": z.get("except")})  # fmt: skip
        return out

    # ---- files ----
    def _wiring_to_export(self, language: str = "en") -> dict[str, Any]:
        out = self._wiring(language=language)
        if out is None:
            raise CadError("There is no wiring.", "Use set_circuit, then connect_pins.")
        if out["errors"]:
            raise CadError("The wiring has errors, so it is not written: somebody could plug it."
                           f" {' '.join(self.t_check_circuit()['errors'][:3])}",
                           "Correct it, then check_circuit.")  # fmt: skip
        return out

    def _wires_csv(self, language: str = "en") -> str:
        out = io.StringIO()
        w = table_writer(out, language)
        w.writerow([say(h, language) for h in (*HEADS[:6], "Length (mm)", *HEADS[7:])])
        for r in self._wiring_to_export()["rows"]:
            cells = [r["n"], r["from"], r["to"], say(r["color_name"], language),
                     kind_of(r, language), r.get("section", ""),
                     r.get("length", ""), r.get("connector", ""), r.get("note", "")]  # fmt: skip
            w.writerow(["'" + x if str(x)[:1] in ("=", "+", "-", "@") else x for x in cells])
        return "﻿" + out.getvalue()

    def _wiring_html(self, language: str = "en") -> str:
        """One page to print: diagram, wires to tick, what was not checked."""
        d = self._wiring_to_export(language)
        lines, kind = [], None
        columns, done = self._columns("wires"), self._done("wires")
        for r in d["rows"]:
            if r["kind"] != kind:
                kind = r["kind"]
                wide = len(HEADS) + len(columns)
                lines.append(
                    f"<tr class='kind'><th colspan='{wide}'>{say(KINDS[kind], language)}</th></tr>"
                )
            length = ("≈ " if r.get("rough") else "") + f"{r['length']} mm" if "length" in r else ""
            more = [r.get("section", ""), length, r.get("connector", ""), r.get("note", "")]
            cells = [str(r["n"]), r["from"], r["to"], None, kind_of(r, language), *more]
            wire = f"{r['from']}>{r['to']}"
            swatch = (
                f"<i style='background:{r['color']}'></i>{escape(say(r['color_name'], language))}"
            )
            lines.append(
                f"<tr data-wire='{r['n'] - 1}'>"
                + "".join(
                    f"<td><input type='checkbox' data-box='{escape(f'{wire}|{c}')}'"
                    f" aria-label='{say('Wire {0}', language, r['n'])}{say(': ', language)}"
                    f"{escape(tick_name(c, language))}'"
                    f"{' checked' if c in done.get(wire, []) else ''}></td>"
                    for c in columns
                )
                + "".join(f"<td>{swatch if x is None else escape(x)}</td>" for x in cells)
                + "</tr>"
            )

        def listed(title: str, items: list[dict]) -> str:
            rows = "".join(f"<li>{escape(x[language])}</li>" for x in items)
            return f"<h2>{say(title, language)}</h2><ul>{rows}</ul>" if items else ""

        names = [*(tick_name(c, language) for c in columns), *(say(h, language) for h in HEADS)]
        heads = "".join(f"<th>{escape(h)}</th>" for h in names)
        return (
            PAGE.replace("@TITLE", escape(d["title"][language]))
            .replace("@HEADS", heads)
            .replace("@ROWS", "".join(lines))
            .replace("@MORE", listed("Paths of the wires, to correct", d["paths"])
                     + listed("Not checked yet", d["to_check"])
                     + listed("Precautions", d["remarks"]))
            .replace("@LANG", language)
            .replace("@PRINT", say("Print or save as PDF", language))
            .replace("@FIRST", say("Before the first power-up", language))
            .replace("@CARE", say(": ", language) + say(CARE, language))
            .replace("@SVG", d["svg"])
        )  # fmt: skip


CARE = (
    "batteries out, connect and tick each wire; check with a multimeter that there is no short"
    " circuit between + and ground; check the polarity; then put the batteries in. This diagram"
    " does not guarantee that the circuit is safe."
)
PAGE = """<!DOCTYPE html>
<html lang="@LANG"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>@TITLE</title>
<style>
  body { margin: 0 auto; padding: 16px; max-width: 1400px; font: 14px/1.4 system-ui, sans-serif; color: #1f2933; }
  .draw { overflow-x: auto; } svg { max-width: 100%; height: auto; }
  table { border-collapse: collapse; width: 100%; } td, th { border: 1px solid #cfd6dd; padding: 4px 8px; text-align: left; }
  .kind th { background: #eef1f4; } i { display: inline-block; width: 12px; height: 12px; border: 1px solid #5b6875; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
  tbody tr:hover td, tr.on td { background: #fdf6e8; } svg.one .wire { opacity: .15; } svg.one .wire.on { opacity: 1; }
  button { font: inherit; padding: 4px 12px; } .first { background: #fdf6e8; border: 1px solid #d9a25f; padding: 8px 12px; border-radius: 6px; }
  @page { size: A4 landscape; margin: 10mm; }
  @media print { button { display: none; } body { padding: 0; font-size: 11px; } .draw svg { max-height: 185mm; } .draw { break-after: page; overflow: visible; } tr, li { break-inside: avoid; } * { print-color-adjust: exact; -webkit-print-color-adjust: exact; } }
</style></head><body>
<button onclick="print()">@PRINT</button>
<div class="draw">@SVG</div>
<p class="first"><strong>@FIRST</strong>@CARE</p>
<table><thead><tr>@HEADS</tr></thead><tbody>@ROWS</tbody></table>
@MORE
<script>
"use strict";
const svg = document.querySelector("svg"), title = document.title;
for (const row of document.querySelectorAll("tr[data-wire]")) {
  const wire = svg.querySelector(`.wire[data-wire="${row.dataset.wire}"]`);
  for (const box of row.querySelectorAll("input")) { // ticked in the project when it was written, or here since
    const key = `${title}:${box.dataset.box}`;
    try { const was = localStorage.getItem(key); if (was) box.checked = was === "1"; } catch (e) { /* not kept */ }
    box.onchange = () => { try { localStorage.setItem(key, box.checked ? "1" : "0"); } catch (e) { /* not kept */ } };
  }
  const show = (on) => { svg.classList.toggle("one", on); wire.classList.toggle("on", on); row.classList.toggle("on", on); };
  row.onmouseenter = () => show(true); row.onmouseleave = () => show(false);
  wire.onmouseenter = () => show(true); wire.onmouseleave = () => show(false);
}
</script></body></html>
"""  # noqa: E501
