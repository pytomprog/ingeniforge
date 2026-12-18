"""The wiring of the object: components with their pins and limits, and wires between pins.

Not steps of the history: words and numbers next to the shapes, like the list of materials. The
data are neutral (components, pins, wires), so that a drawing or the file of another program can be
made from them. The checks are in circuit_check.py. Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import math
import re
from typing import Any

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.circuit_check import Told, check
from ingeniforge.mcp_server.wire_route import GENDERS
from ingeniforge.mcp_server.wiring_svg import COLORS, known_color

NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")
ROLES = {
    "power_in": "takes its supply here",
    "power_out": "supplies others: battery +, regulator output, motor output of a driver",
    "ground": "0 V, battery -",
    "input": "signal read by the component",
    "output": "signal given by the component",
    "io": "pin of a microcontroller, or bus line: both ways",
    "load": "one of the two ends of a motor, LED, heater...",
    "passive": "switch, fuse, connector: see `through`; resistor: see `ohms`",
}
RANGE = {
    "anyOf": [
        {"type": "number"},
        {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
    ]
}
MA = {"type": ["number", "null"], "minimum": 0}
POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
PIN = {
    "type": "object", "additionalProperties": False, "properties": {
        "role": {"type": "string", "enum": list(ROLES),
                 "description": "As used here. " + "; ".join(f"{k}: {v}" for k, v in ROLES.items())
                 + "."},
        "volts": {**RANGE, "description": "Supplied (power_out, high level of output or io), or"
                  " accepted [min, max] (power_in, load, input). A battery: [empty, full]."},
        "high_from": {"type": "number", "description": "input, io: volts from which it reads 1."},
        "draws": {**MA, "description": "power_in, load: mA in normal use. A load: on one end."},
        "peak": {**MA, "description": "power_in, load: mA at worst (motor blocked)."},
        "max_current": {**MA, "description": "mA it can supply, or carry for a passive pin."},
        "from": {"type": "string", "description": "power_out: the power_in pin of the same"
                 " component it is made from (regulator, motor driver)."},
        "efficiency": {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
                       "description": "With `from`: of a switching converter."},
        "can": {"type": "array", "items": {"type": "string"},
                "description": "Functions it offers: digital_in, digital_out, analog_in, pwm, sda,"
                " scl, tx, rx, interrupt..."},
        "needs": {"type": "string", "description": "Function the pin at the other end must offer:"
                  " 'pwm' for the speed input of a driver, 'analog_in' for an analog sensor."},
        "estimated": {"type": "boolean", "description": "A value here is a guess, or is to be"
                      " compared with the real board."},
        "at": {"anyOf": [{"type": "string"}, {"type": "null"}, POINT], "description": "Where the"
               " wire really arrives: a face, 'pin_row.3.top' (follows the part), also on another"
               " instance, 'socket_1:tails.3.bottom', when the wire goes to the socket or the board"
               " that holds the component; or [x, y, z] in the workshop, the true place: never"
               " moved to avoid a message. For a row of pins, use `rows`."},
        "out": {"type": ["string", "null"], "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z", None],
                "description": "Side to which the wire leaves the pin, axes of the part in the"
                " workshop. If not given: straight out of the face, never towards the pins next to"
                " it."},
        "optional": {"type": "boolean", "description": "May stay without a wire."},
        "note": {"type": "string"}},
}  # fmt: skip
TEXT = {"type": ["string", "null"]}
ROW = {
    "type": "object", "additionalProperties": False, "required": ["pins", "first"], "properties": {
        "pins": {"type": "array", "items": TEXT, "minItems": 1, "description": "Names in order from"
                 " `first`; null for a place without a name."},
        "first": {"anyOf": [{"type": "string"}, POINT], "description": "Place of the first one, as"
                  " `at`."},
        "last": {"anyOf": [{"type": "string"}, POINT], "description": "Place of the last one..."},
        "along": {"type": "string", "enum": ["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
                  "description": "... or the direction of the row."},
        "pitch": {"type": "number", "exclusiveMinimum": 0, "description": "mm, default 2.54."}},
}  # fmt: skip
SIDES = ["top", "bottom", "front", "rear", "left", "right", None]
COMPONENT = {
    "type": "object", "additionalProperties": False, "properties": {
        "title": TEXT,
        "material": {**TEXT, "description": "Its line in set_materials."},
        "instance": {**TEXT, "description": "Its instance in the assembly, if it is drawn."},
        "source": {**TEXT, "description": "Where the values come from: datasheet, page, file."},
        "like": {**TEXT, "description": "Same pins as this other component (second motor)."},
        "battery": {"type": ["object", "null"], "additionalProperties": False, "properties": {
            "chemistry": {"type": "string", "description": "alkaline, NiMH, LiPo, Li-ion..."},
            "capacity": {"type": "number", "exclusiveMinimum": 0, "description": "mAh"}}},
        "mounted_on": {**TEXT, "description": "Instance or component of the board it is soldered or"
                       " plugged on before that board goes in the object: 'board_1'. Wires between"
                       " components of the same board are tidy, the others are free."},
        "view": {"type": ["string", "null"], "enum": SIDES,
                 "description": "Side of the part shown in the diagram: the one where its pins are"
                 " seen apart. Default: top, or another one if two wired pins are one behind the"
                 " other."},
        "turn": {"type": ["integer", "null"], "enum": [0, 90, 180, 270, None],
                 "description": "Picture turned clockwise, degrees. Default: what crosses least."},
        "second_view": {"type": ["string", "null"], "enum": SIDES,
                        "description": "Another side, small and grey under the picture, to find"
                        " one's way."},
        "rows": {"type": "array", "items": ROW, "description": "Gives `at` to pins in a line:"
                 " [{'pins': ['D12', 'D11', null, 'D9'], 'first': 'socket_1:tail.bottom', 'along':"
                 " '+Y'}]. Each is put on the end of the modelled pin that is there."},
        "through": {"type": ["array", "null"], "description": "Pairs of pins joined inside, when"
                    " on (a switch in its usual position): switch, fuse, connector. [['1', '2']]",
                    "items": {"type": "array", "items": {"type": "string"},
                              "minItems": 2, "maxItems": 2}},
        "ohms": {"type": ["number", "null"], "exclusiveMinimum": 0, "description": "A resistor:"
                 " its value, between its two pins (no `through`)."},
        "note": TEXT,
        "pins": {"type": "object", "description": "{name printed on the board: pin}; only what"
                 " changes; null removes a pin.",
                 "additionalProperties": {"anyOf": [{"type": "null"}, PIN]}}},
}  # fmt: skip
CHOICES = {
        "type": {"type": ["string", "null"], "enum": ["wire", "jumper", "cable", None],
                 "description": "wire (default): cut to length, soldered or screwed; jumper:"
                 " ready-made, plugged on pins, sold in 100, 150, 200 and 300 mm; cable: ready-made"
                 " with its connectors, give its `length`."},
        "ends": {"type": ["string", "null"], "enum": [*GENDERS, None],
                 "description": "Jumper: its end at `from`, then at `to`. Female goes on a pin."},
        "style": {"type": ["string", "null"], "enum": ["auto", "free", "tidy", None],
                  "description": "auto (default): tidy between two components of the same board"
                  " (`mounted_on`), that can be wired on the table; else free. free: a loose"
                  " curve. tidy: along X, Y and Z with round corners, next to the other tidy wires;"
                  " on one wire it is forced, as a default it counts as auto."},
        "length": {"type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 20000,
                   "description": "mm, when it is known: the wires the user has or buys. Else the"
                   " shortest way around the parts, plus slack."},
        "margin": {"type": ["number", "null"], "minimum": 0, "maximum": 2000,
                   "description": "mm added to the length found, over the usual slack."},
        "section": {**TEXT, "description": "'0.25 mm2', 'AWG 24'."},
}  # fmt: skip
WIRE = {
    "type": "object", "additionalProperties": False, "required": ["from", "to"], "properties": {
        "from": {"type": "string", "description": "'component.pin'"},
        "to": {"type": "string", "description": "'component.pin'"},
        "color": {**TEXT, "description": f"{', '.join(COLORS)}, or '#rrggbb'. Chosen if not"
                  " given: red and orange for supplies, black for the ground."},
        "via": {"type": ["array", "null"], "items": {"anyOf": [{"type": "string"}, POINT]},
                "description": "Points it passes through in the object, from `from` to `to`:"
                " 'chassis_1:cable_hole.side' or [x, y, z]. Several wires may have the same point:"
                " they are put side by side there."},
        "group": {**TEXT, "description": "Wires that go together, like a ribbon: 'sensors'. Also a"
                  " name for `keep_out`."},
        **CHOICES,
        "max_current": {**MA, "description": "mA this wire can carry."},
        "connector": TEXT, "note": TEXT},
}  # fmt: skip
FILTER = {"type": "array", "items": {"type": "string"}, "minItems": 1}
ZONE = {
    "type": "object", "additionalProperties": False, "properties": {
        "box": {"type": "object", "additionalProperties": False, "required": ["min", "max"],
                "properties": {"min": POINT, "max": POINT}},
        "cylinder": {"type": "object", "additionalProperties": False,
                     "required": ["from", "to", "radius"], "properties": {
                         "from": POINT, "to": POINT,
                         "radius": {"type": "number", "exclusiveMinimum": 0, "maximum": 250}}},
        "on": {**TEXT, "description": "Instance that it follows; its coordinates are then those of"
               " the part in the workshop. Else those of the object."},
        "wires": {**FILTER, "description": "Only for these wires: 'signal', 'supply', 'power',"
                  " 'ground', 'jumper', a group, a component, 'nano.D5', 'nano.D5 - driver.AIN1'."
                  " Default: all."},
        "except": {**FILTER, "description": "Not for these wires."},
        "note": TEXT},
}  # fmt: skip
DEFAULTS = {"type": "object", "additionalProperties": False, "properties": CHOICES}
ENDS = {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}
EMPTY: dict[str, Any] = {"components": {}, "wires": []}


def ends(wire: dict[str, Any]) -> frozenset[str]:
    return frozenset((wire["from"], wire["to"]))


def pins_of(parts: dict[str, dict], name: str) -> dict[str, dict]:
    """The pins of a component, its own ones over those of the component it is like."""
    own, like = parts[name], parts[name].get("like")
    return {**(parts[like].get("pins", {}) if like else {}), **own.get("pins", {})}


def checked_circuit(data: Any) -> dict[str, Any]:
    """The data of a circuit, refused if something is wrong. Used for a call and for a file."""
    from ingeniforge.mcp_server.tools import validate

    parts, wires = data["components"], data["wires"]
    validate(data.get("defaults", {}), DEFAULTS, "defaults")
    for name, c in parts.items():
        if not NAME.fullmatch(name):
            raise CadError(f"Invalid component name {name!r}.",
                           "Lowercase letters, digits and '_', e.g. 'motor_left'.")  # fmt: skip
        validate(c, COMPONENT, name)
        like = c.get("like")
        if like is not None and (like == name or like not in parts or parts[like].get("like")):
            raise CadError(f"{name}: 'like' must name another component that has its own pins.",
                           f"Components: {[n for n in parts if n != name]}.")  # fmt: skip
        pins = pins_of(parts, name)
        for p, pin in pins.items():
            where = f"{name}.{p}"
            if not p or len(p) > 24 or not p.isprintable() or p != p.strip():
                raise CadError(f"{name}: invalid pin name {p!r}.", "As printed on the board: 'D5'.")
            if pin is None or "role" not in pin:
                raise CadError(f"{where}: missing 'role'.", f"One of {list(ROLES)}.")
            numbers = [x for v in pin.values() for x in (v if isinstance(v, list) else [v])
                       if isinstance(x, float)]  # fmt: skip
            if not all(math.isfinite(x) for x in numbers):
                raise CadError(f"{where}: a value is not a finite number.")
            v = pin.get("volts")
            if isinstance(v, list) and v[0] > v[1]:
                raise CadError(f"{where}: 'volts' must be [min, max], got {v}.")
            if pin.get("peak") is not None and pin["peak"] < (pin.get("draws") or 0):
                raise CadError(f"{where}: 'peak' is less than 'draws'.")
            made = pin.get("from")
            if made is not None and (
                pin["role"] != "power_out" or pins.get(made, {}).get("role") != "power_in"
            ):
                raise CadError(f"{where}: 'from' links a power_out to a power_in of {name}.",
                               f"Pins: {list(pins)}.")  # fmt: skip
        if "ohms" in c and (len(pins) != 2 or c.get("through")):
            raise CadError(f"{name}: a resistor ('ohms') has two pins and no 'through'.")
        for a, b in c.get("through") or []:
            if a == b or a not in pins or b not in pins:
                raise CadError(f"{name}: 'through' joins two of its pins, got {[a, b]}.",
                               f"Pins: {list(pins)}.")  # fmt: skip
    for name, z in data.get("keep_out", {}).items():
        if not NAME.fullmatch(name):
            raise CadError(f"Invalid zone name {name!r}.", "Lowercase letters, digits and '_'.")
        validate(z, ZONE, f"keep_out.{name}")
        if ("box" in z) == ("cylinder" in z):
            raise CadError(f"keep_out.{name}: give `box` or `cylinder`.")
        a, b = (z["box"][k] if "box" in z else z["cylinder"][j]
                for k, j in (("min", "from"), ("max", "to")))  # fmt: skip
        size = [y - x for x, y in zip(a, b, strict=True)]
        if not all(map(math.isfinite, size)) or max(map(abs, size)) > 1000:
            raise CadError(f"keep_out.{name}: 1000 mm at most on each side.")
        if ("box" in z and min(size) < 1) or ("cylinder" in z and math.hypot(*size) < 1):
            raise CadError(f"keep_out.{name}: `min` must be below `max`, 1 mm at least apart.")
    seen = set()
    for w in wires:
        validate(w, WIRE, "wire")
        for end in (w["from"], w["to"]):
            name, _, pin = end.partition(".")
            if name not in parts:
                raise CadError(f"No component {name!r} for the end {end!r} of a wire.",
                               f"Write 'component.pin'. Components: {list(parts)}.")  # fmt: skip
            if pin not in pins_of(parts, name):
                raise CadError(f"{name!r} has no pin {pin!r}.",
                               f"Its pins: {list(pins_of(parts, name))}.")  # fmt: skip
        if "color" in w and not known_color(w["color"]):
            raise CadError(f"Unknown colour {w['color']!r}.", f"{list(COLORS)}, or '#rrggbb'.")
        if len(ends(w)) == 1 or ends(w) in seen:
            raise CadError(
                f"The wire {w['from']} - {w['to']} "
                + ("joins a pin to itself." if len(ends(w)) == 1 else "is there twice.")
            )
        seen.add(ends(w))
    return data


class CircuitOps:
    """Mixin for CadToolbox (uses self._circuit: replaced, never modified)."""

    def _register_circuit(self) -> None:
        self._add("set_circuit",
          "Electronics: declare the components and their pins, from the datasheet of the very model"
          " that is bought. Never invent a limit: leave it out, check_circuit will say that it"
          " could not be checked. Low voltage only (under 50 V DC), ready-made modules and wires."
          " Cells in series are one component."
          " Give only what changes; null removes. Without `set`: the whole circuit.",
          {"set": {"type": "object", "description": "{'driver': {'title': 'DRV8833', 'source':"
                   " '...', 'pins': {'VM': {'role': 'power_in', 'volts': [2.7, 10.8]}, 'AIN1':"
                   " {'role': 'input', 'needs': 'pwm'}, 'AOUT1': {'role': 'power_out', 'from':"
                   " 'VM', 'max_current': 1500}}}, 'motor_right': {'like': 'motor_left'}}",
                   "additionalProperties": {"anyOf": [{"type": "null"}, COMPONENT]}}},
          [], self.t_set_circuit)  # fmt: skip
        self._add("connect_pins",
          "Add or remove wires, each from one pin to another as the user will plug them. A wire"
          " that exists is updated with what is given (color, section...). All or nothing.",
          {"add": {"type": "array", "items": WIRE, "minItems": 1,
                   "description": "[{'from': 'nano.D5', 'to': 'driver.AIN1', 'color': 'yellow'}]"},
           "remove": {"type": "array", "items": ENDS, "minItems": 1,
                      "description": "[['nano.D5', 'driver.AIN1']]"},
           "defaults": {**DEFAULTS, "description": "For all the wires that do not say otherwise:"
                        " {'type': 'jumper', 'ends': 'female-female', 'length': 200}."},
           "keep_out": {"type": "object", "description": "Places where wires must not go, for all"
                        " of them or for some: {'above_wheel': {'box': {'min': [0, 0, 10], 'max':"
                        " [40, 20, 60]}, 'wires': ['signal']}}. null removes one.",
                        "additionalProperties": {"anyOf": [{"type": "null"}, ZONE]}}},
          [], self.t_connect_pins)  # fmt: skip
        self._add("check_circuit",
          "Check the wiring: short circuits, voltages, signal levels, functions of the pins,"
          " currents, common ground, forgotten wires. `errors` must be corrected; `to_check` is"
          " what could not be verified, with the missing value; `remarks` are risks to tell the"
          " user. No error does not mean safe: say what was not verified. Also gives the currents,"
          " the battery life and the free pins.", {}, [], self.t_check_circuit)  # fmt: skip

    # ---- tools ----
    def t_set_circuit(self, set: dict[str, Any] | None = None) -> dict:
        from ingeniforge.mcp_server.tools import validate

        parts, wires = dict(self._circuit["components"]), self._circuit["wires"]
        if set is None:
            return {"circuit": self._circuit}
        placed: dict[str, dict[str, Any]] = {}
        for name, given in set.items():
            if given is None:
                if name not in parts:
                    raise CadError(f"No component {name!r}.", f"Components: {list(parts)}.")
                del parts[name]
                continue
            validate(given, COMPONENT, f"set.{name}")
            rows, given = given.get("rows"), {k: v for k, v in given.items() if k != "rows"}
            old = parts.get(name, {})
            pins = dict(old.get("pins", {}))
            for p, pin in given.get("pins", {}).items():
                if pin is None:
                    if p not in pins:
                        raise CadError(f"{name!r} has no pin {p!r}.", f"Its pins: {list(pins)}.")
                    del pins[p]
                else:
                    merged = {**pins.get(p, {}), **pin}
                    pins[p] = {k: v for k, v in merged.items() if v is not None}
            new = {**old, **{k: v for k, v in given.items() if k != "pins"}, "pins": pins}
            parts[name] = {k: v for k, v in new.items() if v is not None and v != {}}
            self._known_links(name, given)
            if rows:
                placed[name] = self._put_rows(name, parts, rows)
            if any(isinstance((pin or {}).get("at"), str) for pin in pins.values()):
                self._known_places(parts[name])
        gone = [w for w in wires if any(e.partition(".")[0] not in parts for e in ends(w))]
        self._circuit = checked_circuit(
            {**self._circuit, "components": parts, "wires": [w for w in wires if w not in gone]}
        )
        out: dict[str, Any] = {"components": {n: list(pins_of(parts, n)) for n in parts}}
        if gone:
            out["wires_removed"] = [[w["from"], w["to"]] for w in gone]
        if placed:
            out["placed"] = placed
        return {**out, "wires": len(self._circuit["wires"])}

    def _put_rows(self, name: str, parts: dict[str, dict], rows: list[dict]) -> dict[str, Any]:
        """Give their place to the pins of these rows. Returns the places."""
        if self._waiting:
            raise CadError("`rows` needs the parts: some steps wait to be computed.")
        c, found = parts[name], {}
        like = parts.get(c.get("like"), {}).get("pins", {})
        nodes = self._nodes(self._assembly())
        for row in rows:
            for pin in row["pins"]:
                if pin is not None and pin not in c.get("pins", {}) and pin not in like:
                    raise CadError(f"{name} has no pin {pin!r}.", "Declare it in `pins` with its"
                                   " role, in the same call or before.")  # fmt: skip
            found |= self._row(nodes, c.get("instance"), row)
        pins = {**c.get("pins", {})}
        for p, at in found.items():
            pins[p] = {**like.get(p, {}), **pins.get(p, {}), "at": at}
        parts[name] = {**c, "pins": pins}
        return found

    def _zones_met(self) -> dict[str, int]:
        """How many wires each zone stops; told, since a word of a filter may match nothing."""
        rows = self._kinds()
        return {
            name: sum(name in self._kept_out(w, k)
                      for w, k in zip(self._circuit["wires"], rows, strict=True))
            for name in self._circuit["keep_out"]
        }  # fmt: skip

    def t_connect_pins(self, add: list[dict] | None = None,
                       remove: list[list[str]] | None = None,
                       defaults: dict[str, Any] | None = None,
                       keep_out: dict[str, Any] | None = None) -> dict:  # fmt: skip
        if not add and not remove and not defaults and not keep_out:
            raise CadError("Nothing to do.", "Give `add`, `remove`, `defaults` or `keep_out`.")
        wires = {ends(w): w for w in self._circuit["wires"]}
        for pair in remove or []:
            if wires.pop(frozenset(pair), None) is None:
                raise CadError(
                    f"No wire {pair[0]} - {pair[1]}.",
                    f"Wires: {[[w['from'], w['to']] for w in wires.values()]}.",
                )
        asked = [ends(w) for w in add or []]
        if len({*asked}) < len(asked):
            raise CadError("The same wire is given twice in `add`.")
        for w in add or []:
            new = {**wires.get(ends(w), {}), **w}
            wires[ends(w)] = {k: v for k, v in new.items() if v is not None}
        usual = {**self._circuit.get("defaults", {}), **(defaults or {})}
        usual = {k: v for k, v in usual.items() if v is not None}
        zones = dict(self._circuit.get("keep_out", {}))
        for name, z in (keep_out or {}).items():
            if z is None and name not in zones:
                raise CadError(f"No zone {name!r}.", f"Zones: {list(zones)}.")
            zones[name] = z
        zones = {n: {k: v for k, v in z.items() if v is not None}
                 for n, z in zones.items() if z is not None}  # fmt: skip
        now = checked_circuit({**self._circuit, "wires": list(wires.values()), "defaults": usual,
                               "keep_out": zones})  # fmt: skip
        for name in keep_out or {}:
            on = zones.get(name, {}).get("on")
            if on is not None and not self._waiting and on not in self._placed_names():
                raise CadError(f"keep_out.{name}: no instance named {on!r}.",
                               f"Instances: {self._placed_names()}.")  # fmt: skip
        if not self._waiting and any("via" in w for w in add or []):
            nodes = self._nodes(self._assembly())
            for at in (at for w in add or [] for at in w.get("via") or []):
                self._wire_point(nodes, at)  # refused if it is nowhere
        self._circuit = now
        out: dict[str, Any] = {"wires": len(wires), "next": "check_circuit"}
        if zones:
            out["keep_out"] = self._zones_met()
        return out

    def t_check_circuit(self) -> dict:
        parts = self._circuit["components"]
        if not parts:
            raise CadError("There is no circuit.", "Declare the components with set_circuit.")
        out = check({n: {**c, "pins": pins_of(parts, n)} for n, c in parts.items()},
                    self._circuit["wires"])  # fmt: skip
        lost = [n for n, c in parts.items() if c.get("material") not in (None, *self._materials)]
        lost_places = [n for n, c in parts.items()
                       if "instance" in c and not self._waiting
                       and c["instance"] not in self._placed_names()]  # fmt: skip
        if lost:
            out["to_check"].append(
                Told(
                    f"No longer in the list of materials: {', '.join(lost)}.",
                    f"N'est plus dans la liste du matériel : {', '.join(lost)}.",
                )
            )
        if lost_places:
            out["to_check"].append(
                Told(
                    f"No longer in the assembly: {', '.join(lost_places)}.",
                    f"N'est plus dans l'assemblage : {', '.join(lost_places)}.",
                )
            )
        rows = self._wire_rows()
        out["to_check"] += dict.fromkeys(r["lost"] for r in rows if "lost" in r)
        if out["to_check"] and out["result"] == "no error found":
            out["result"] = "incomplete"
        if rows:
            out["wires_to_cut"] = self._to_cut(rows)
            if any("shape" in r for r in rows):
                out["paths"] = self._paths_said(rows)
        if missing := [n for n, c in parts.items() if "material" not in c]:
            out["without_a_line_of_materials"] = missing
        return out

    # ---- internals ----
    def _placed_names(self) -> list[str]:
        return list(self._nodes(self._assembly()))

    def _known_links(self, name: str, given: dict[str, Any]) -> None:
        line, place = given.get("material"), given.get("instance")
        if line is not None and line not in self._materials:
            raise CadError(
                f"{name}: no line {line!r} in the list of materials.",
                f"Lines: {list(self._materials)}. Add it with set_materials.",
            )
        if place is not None and not self._waiting and place not in self._placed_names():
            raise CadError(f"{name}: no instance named {place!r}.",
                           f"Instances: {self._placed_names()}.")  # fmt: skip

    def _known_places(self, component: dict[str, Any]) -> None:
        """Refuse a pin put on a face that the part does not have."""
        if "instance" not in component or self._waiting:
            return
        place = self._nodes(self._assembly()).get(component["instance"])
        nodes = self._nodes(self._assembly()) if place else {}
        for pin in component["pins"].values() if place else ():
            if isinstance(pin.get("at"), str):
                self._pin_point(*self._place_of(nodes, place, pin["at"]))
