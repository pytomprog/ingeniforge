"""Checks of a circuit of modules and wires. Plain computation on declared values: nothing is
guessed. What misses a value is reported as not verified, never as correct.

Wires that touch the same pin are at one potential (a net). The grounds of one component are joined
inside it; switches and fuses count as closed. Currents are added up from the loads to the source.
Not seen: interference, heat, voltage drops when a motor starts, bad contacts, wrong datasheets.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

SIGNAL = ("input", "output", "io")
USERS = ("power_in", "load")
LITHIUM = re.compile(r"li-?\s?(po|ion|fe)|lithium|18650", re.I)
TOLERANCE = 1.1  # a motor a little above its rated voltage runs hotter: a remark
TOO_HIGH = 50  # V, beyond this it is not a matter for these checks
NOT_VERIFIED = (
    "Not verified by these checks: heat, interference, voltage drops when motors start, direction"
    " of the LEDs, quality of the contacts, differences between the real boards and their"
    " datasheets. Before the first power-up: multimeter, polarity, no short circuit."
)


class Joined:
    """Pins joined together (union-find)."""

    def __init__(self) -> None:
        self.up: dict[str, str] = {}

    def root(self, x: str) -> str:
        while self.up.setdefault(x, x) != x:
            x = self.up[x]
        return x

    def join(self, a: str, b: str) -> None:
        self.up[self.root(a)] = self.root(b)


def span(v: Any) -> tuple[float, float] | None:
    return None if v is None else (v[0], v[1]) if isinstance(v, list) else (v, v)


def said(v: tuple[float, float], french: bool = False) -> str:
    between = "à" if french else "to"
    return f"{v[0]:g} V" if v[0] == v[1] else f"{v[0]:g} {between} {v[1]:g} V"


class Told(str):
    """A message for the language model, with `fr`, the same for the user."""

    fr: str

    def __new__(cls, text: str, fr: str) -> Told:
        out = super().__new__(cls, text)
        out.fr = fr
        return out


class Checker:
    def __init__(self, parts: dict[str, dict], wires: list[dict]):
        self.parts, self.wires = parts, wires
        self.pins = {f"{n}.{p}": pin for n, c in parts.items() for p, pin in c["pins"].items()}
        self.links = [(w["from"], w["to"], w) for w in wires]
        self.links += [(f"{n}.{a}", f"{n}.{b}", None)
                       for n, c in parts.items() for a, b in c.get("through", [])]  # fmt: skip
        self.resistors = [
            (*(f"{n}.{p}" for p in c["pins"]), c["ohms"]) for n, c in parts.items() if "ohms" in c
        ]
        self.wired = {e for w in wires for e in (w["from"], w["to"])}
        self.nets = self.joined()
        self.members: dict[str, list[str]] = defaultdict(list)
        for p in self.pins:
            self.members[self.nets.root(p)].append(p)
        self.errors: list[str] = []
        self.unknown: list[str] = []
        self.remarks: list[str] = []

    def joined(self, without: int | None = None) -> Joined:
        nets = Joined()
        for i, (a, b, _) in enumerate(self.links):
            if i != without:
                nets.join(a, b)
        for n, c in self.parts.items():
            grounds = [f"{n}.{p}" for p, pin in c["pins"].items() if pin["role"] == "ground"]
            for g in grounds[1:]:
                nets.join(grounds[0], g)
        return nets

    def role(self, p: str) -> str:
        return self.pins[p]["role"]

    def net(self, p: str, *roles: str) -> list[str]:
        """The pins at the potential of `p` with one of these roles."""
        return [q for q in self.members[self.nets.root(p)] if not roles or self.role(q) in roles]

    @staticmethod
    def owner(p: str) -> str:
        return p.partition(".")[0]

    def behind(self, pins: list[str]) -> list[str]:
        """The loads fed by these pins through a resistor."""
        out: list[str] = []
        for a, b, _ in self.resistors:
            for near, far in ((a, b), (b, a)):
                if near in pins and not self.net(far, "power_out", "ground"):
                    loads = self.net(far, "load")
                    out += loads + [q for p in loads for q in self.other_ends(p, "draws")]
        return [p for p in dict.fromkeys(out) if p not in pins]

    def by_resistor(self, p: str) -> list[tuple[str, str, float]]:
        """The resistors at the potential of `p`: near pin, far pin, ohms."""
        here = self.net(p)
        return [(x, y, r) for a, b, r in self.resistors for x, y in ((a, b), (b, a)) if x in here]

    def check_resistors(self) -> None:
        seen = set()
        for n, c in self.parts.items():
            loads = [f"{n}.{p}" for p, pin in c["pins"].items() if pin["role"] == "load"]
            rows = [(p, *row) for p in loads for row in self.by_resistor(p)]
            if not rows:
                continue
            p, near, far, ohms = rows[0]
            seen |= {self.owner(row[1]) for row in rows}
            feed = self.sources(far) or [s for q in loads if q != p for s in self.sources(q)]
            got = self.supplied(feed[0]) if feed else None
            volts = next(
                (span(self.pins[q]["volts"]) for q in loads if "volts" in self.pins[q]), None
            )
            tops = [self.pins[q].get("peak", self.pins[q].get("draws")) for q in loads]
            top = next((x for x in tops if x), None)
            alone = len({self.owner(q) for q in self.net(p, "load")}) == 1
            if len(rows) > 1 or not alone or got is None or volts is None or top is None:
                self.unknown.append(Told(
                    f"Current of {n} through {self.owner(near)}: not computed (it"
                                    " takes one resistor, one load, the 'volts' of the supply, the"
                                    " 'volts' and 'draws' of the load).",
                    f"Courant de {n} à travers {self.owner(near)} : non calculé (il faut "
                    "une seule résistance, une seule charge, et les tensions et courants "
                    "de l'alimentation et de la charge)."
))  # fmt: skip
                continue
            amount = 1000 * (got[1] - volts[0]) / ohms
            if amount > top * TOLERANCE:
                least = 1000 * (got[1] - volts[0]) / top
                self.errors.append(
                    Told(
                        f"Too much current in {n}: {amount:.0f} mA through"
                        f" {ohms:g} ohms, {top:g} at most. At least {least:.0f} ohms.",
                        f"Trop de courant dans {n} : {amount:.0f} mA à travers {ohms:g} ohms, "
                        f"{top:g} au plus. Il faut au moins {least:.0f} ohms.",
                    )
                )
            elif amount <= 0:
                self.errors.append(
                    Told(
                        f"Voltage too low for {n}: {said(got)}, it needs {said(volts)}.",
                        f"Tension trop basse pour {n} : {said(got, True)}, il faut "
                        f"{said(volts, True)}.",
                    )
                )
        for a, _, _ in self.resistors:
            if self.owner(a) not in seen:
                self.unknown.append(Told(
                    f"{self.owner(a)}: the effect of this resistor on the signals"
                                    " is not computed.",
                    f"{self.owner(a)} : l'effet de cette résistance sur les signaux n'est "
                    "pas calculé."
))  # fmt: skip

    # ---- voltages ----
    def sources(self, p: str) -> list[str]:
        """What supplies the net: power outputs, else the signal pins that drive it."""
        return self.net(p, "power_out") or self.net(p, "output") or self.net(p, "io")

    def supplied(self, p: str, seen: frozenset[str] = frozenset()) -> tuple[float, float] | None:
        """Volts given by a source pin; that of its own supply when nothing else is said."""
        pin = self.pins[p]
        if (v := span(pin.get("volts"))) is not None:
            return v
        if "from" not in pin or p in seen or "efficiency" in pin:
            return None
        feed = self.net(f"{self.owner(p)}.{pin['from']}", "power_out")
        return self.supplied(feed[0], seen | {p}) if feed else None

    def check_supplies(self) -> None:
        for members in self.members.values():
            if len(members) < 2:
                continue
            outs = [p for p in members if self.role(p) == "power_out"]
            grounds = [p for p in members if self.role(p) == "ground"]
            if outs and grounds:
                self.errors.append(Told(
                    f"Short circuit: {', '.join(outs)} joined to the ground"
                                   f" ({', '.join(grounds)}).",
                    f"Court-circuit : {', '.join(outs)} relié à la masse ({', '.join(grounds)})."
))  # fmt: skip
            elif grounds:
                for p in members:
                    if self.role(p) in ("power_in", "output"):
                        self.errors.append(Told(
                    f"{p} ({self.role(p)}) is joined to the ground"
                                           f" ({', '.join(grounds)}).",
                    f"{p} est relié à la masse ({', '.join(grounds)})."
))  # fmt: skip
            if len({self.owner(p) for p in outs}) > 1:
                self.errors.append(
                    Told(
                        f"Several supplies joined together: {', '.join(outs)}.",
                        f"Plusieurs alimentations reliées entre elles : {', '.join(outs)}.",
                    )
                )
        for n, c in self.parts.items():
            loads = [f"{n}.{p}" for p, pin in c["pins"].items() if pin["role"] == "load"]
            if len(loads) > 1 and len({self.nets.root(p) for p in loads}) == 1:
                self.errors.append(
                    Told(
                        f"All the ends of {n} are joined together: nothing passes.",
                        f"Les bornes de {n} sont reliées ensemble : rien ne passe.",
                    )
                )
        for p, pin in self.pins.items():
            v = span(pin.get("volts"))
            if v and max(abs(v[0]), abs(v[1])) > TOO_HIGH:
                self.errors.append(Told(
                    f"{p}: {said(v)} is dangerous and beyond these checks (under"
                                   f" {TOO_HIGH} V DC only). Use a certified module.",
                    f"{p} : {said(v, True)}, c'est dangereux et hors de ces vérifications "
                    f"(moins de {TOO_HIGH} V continu). Utilise un module certifié."
))  # fmt: skip
            if pin["role"] not in USERS or p not in self.wired:
                continue
            if self.net(p, "ground"):  # told above, or the cold end of a load
                continue
            feed = self.sources(p)
            if pin["role"] == "load" and any(map(self.by_resistor, [p, *self.other_ends(p)])):
                continue  # see check_resistors
            if not feed and self.by_resistor(p):
                self.unknown.append(
                    Told(
                        f"{p} is supplied through a resistor: voltage not computed.",
                        f"{p} est alimenté à travers une résistance : tension non calculée.",
                    )
                )
                continue
            if not feed:
                if pin["role"] == "power_in" or not self.other_end_is_fed(p):
                    self.errors.append(
                        Told(
                            f"{p} is wired, but to no supply.",
                            f"{p} a un fil, mais aucune alimentation n'y arrive.",
                        )
                    )
                continue
            got = self.supplied(feed[0])
            if v is None and pin["role"] == "load" and self.other_ends(p, "volts"):
                continue  # said on the other end
            if got is None or v is None:
                missing = feed[0] if got is None else p
                self.unknown.append(
                    Told(
                        f"Voltage of {p}: the 'volts' of {missing} are missing.",
                        f"Tension de {p} : celle de {missing} n'est pas connue.",
                    )
                )
                continue
            here = f"{p} gets {said(got)} from {feed[0]} and accepts {said(v)}"
            ici = f"{p} reçoit {said(got, True)} de {feed[0]} et accepte {said(v, True)}"
            slack = TOLERANCE if pin["role"] == "load" else 1
            if got[1] > v[1] * slack + 1e-9:
                self.errors.append(
                    Told(f"Voltage too high: {here}.", f"Tension trop haute : {ici}.")
                )
            elif got[1] > v[1] + 1e-9:
                self.remarks.append(
                    Told(
                        f"A little above its rated voltage: {here}.",
                        f"Un peu au-dessus de sa tension normale : {ici}.",
                    )
                )
            elif got[0] < v[0] - 1e-9:
                place = self.errors if pin["role"] == "power_in" else self.remarks
                place.append(Told(f"Voltage too low: {here}.", f"Tension trop basse : {ici}."))

    def other_ends(self, p: str, key: str = "") -> list[str]:
        n = self.owner(p)
        return [
            q
            for q in (f"{n}.{x}" for x in self.parts[n]["pins"])
            if q != p and self.role(q) == "load" and (not key or key in self.pins[q])
        ]

    def other_end_is_fed(self, p: str) -> bool:
        """A motor has no + of its own: one end may go to the ground or to a driver."""
        return any(self.sources(q) for q in self.other_ends(p)) and bool(self.net(p, "ground"))

    # ---- signals ----
    def check_signals(self) -> None:
        for members in self.members.values():
            signals = [p for p in members if self.role(p) in SIGNAL]
            if len(members) < 2 or not signals:
                continue
            outs = [p for p in signals if self.role(p) == "output"]
            if len({self.owner(p) for p in outs}) > 1:
                self.errors.append(
                    Told(
                        f"Several outputs on the same wire: {', '.join(outs)}.",
                        f"Plusieurs sorties sur le même fil : {', '.join(outs)}.",
                    )
                )
            drivers = [p for p in members if self.role(p) == "power_out"] or outs
            drivers = drivers or [p for p in signals if self.role(p) == "io"]
            if (
                not drivers
                and not self.by_resistor(members[0])
                and not any(self.role(p) == "ground" for p in members)
            ):
                self.errors.append(
                    Told(
                        f"Nothing drives {', '.join(signals)}.",
                        f"Rien ne commande {', '.join(signals)}.",
                    )
                )
            for p in signals:
                self.check_function(p, members)
                for d in drivers:
                    if d != p and self.role(p) != "output" and self.owner(d) != self.owner(p):
                        self.check_level(d, p)
            self.check_ground(signals)

    def check_level(self, d: str, p: str) -> None:
        got, pin = self.supplied(d), self.pins[p]
        accepts = span(pin.get("volts"))
        if got is None or accepts is None:
            self.unknown.append(Told(
                    f"Signal level from {d} to {p}: the 'volts' of"
                                f" {d if got is None else p} are missing.",
                    f"Niveau du signal de {d} vers {p} : la tension de "
                    f"{d if got is None else p} n'est pas connue."
))  # fmt: skip
        elif got[1] > accepts[1] + 1e-9:
            self.errors.append(Told(
                    f"Signal too high: {d} gives {said(got)}, {p} accepts"
                               f" {accepts[1]:g} V at most.",
                    f"Signal trop haut : {d} donne {said(got, True)}, {p} accepte "
                    f"{accepts[1]:g} V au plus."
))  # fmt: skip
        elif pin.get("needs") != "analog_in" and "high_from" in pin and got[1] < pin["high_from"]:
            self.errors.append(Told(
                    f"Signal too low: {d} gives {got[1]:g} V, {p} reads 1 from"
                               f" {pin['high_from']:g} V.",
                    f"Signal trop bas : {d} donne {got[1]:g} V, {p} lit 1 à partir de "
                    f"{pin['high_from']:g} V."
))  # fmt: skip

    def check_function(self, p: str, members: list[str]) -> None:
        need = self.pins[p].get("needs")
        others = [q for q in members if self.owner(q) != self.owner(p) and self.role(q) in SIGNAL]
        if not need or not others:  # tied to a supply or to the ground: always on or off
            return
        if any(need in self.pins[q].get("can", []) for q in others):
            return
        if blank := [q for q in others if "can" not in self.pins[q]]:
            self.unknown.append(Told(
                    f"{p} needs '{need}': the functions ('can') of"
                                f" {', '.join(blank)} are missing.",
                    f"{p} demande « {need} » : on ne sait pas ce que {', '.join(blank)} "
                    "sait faire."
))  # fmt: skip
        else:
            able = [q for q, x in self.pins.items() if need in x.get("can", [])]
            free = [q for q in able if q not in self.wired]
            self.errors.append(Told(
                    f"{p} needs '{need}', which {', '.join(others)} cannot do."
                               f" Free pins that can: {free or 'none'}.",
                    f"{p} demande « {need} », ce que {', '.join(others)} ne sait pas faire. "
                    f"Broches libres qui conviennent : {', '.join(free) or 'aucune'}."
))  # fmt: skip

    def check_ground(self, signals: list[str]) -> None:
        grounds = {}
        for n in dict.fromkeys(self.owner(p) for p in signals):
            mine = [q for q in (f"{n}.{x}" for x in self.parts[n]["pins"])
                    if self.role(q) == "ground"]  # fmt: skip
            if mine:
                grounds[n] = self.nets.root(mine[0])
        if len(set(grounds.values())) > 1:
            text = Told(
                f"No common ground between {', '.join(grounds)}, which exchange signals.",
                f"Pas de masse commune entre {', '.join(grounds)}, qui échangent des signaux.",
            )
            if text not in self.errors:
                self.errors.append(text)

    # ---- currents ----
    def drawn(self, pins: list[str], key: str, seen: frozenset[str]) -> tuple[float, list[str]]:
        """mA taken by the power inputs and loads among `pins`, and those that are not known."""
        total, blank = 0.0, []
        for p in pins:
            pin = self.pins[p]
            if pin["role"] not in USERS:
                continue
            own = pin.get(key, pin.get("draws"))
            made = [f"{self.owner(p)}.{x}" for x, q in self.parts[self.owner(p)]["pins"].items()
                    if q.get("from") == p.partition(".")[2]]  # fmt: skip
            if own is not None:
                total += own
            elif pin["role"] == "load" and self.other_ends(p, "draws"):
                pass  # counted at its other end
            elif not made:
                blank.append(p)
            for out in made:
                amount, more = self.given(out, key, seen)
                blank += more
                if not amount:
                    continue
                rate = self.conversion(out, p)
                if rate is None:
                    blank.append(out)
                else:
                    total += amount * rate
        return total, blank

    def given(self, out: str, key: str = "draws",
              seen: frozenset[str] = frozenset()) -> tuple[float, list[str]]:  # fmt: skip
        """mA that a source must supply."""
        if out in seen:
            return 0.0, [out]
        pins = [q for q in self.net(out) if q != out]
        pins += self.behind(self.net(out))
        if self.pins[out]["role"] == "power_out":  # a load between two outputs of one driver
            pins += [q for p in self.net(out, "load") for q in self.other_ends(p, "draws")
                     if q not in pins and self.lower_end(p, out)]  # fmt: skip
        return self.drawn(pins, key, seen | {out})

    def lower_end(self, p: str, out: str) -> bool:
        """The declared current is on the other end, and that end hangs on no other supply of
        another component: this source carries it too."""
        far = [s for q in self.other_ends(p, "draws") for s in self.net(q, "power_out")]
        return not far

    def conversion(self, out: str, feed: str) -> float | None:
        """mA taken at the input for 1 mA at the output."""
        pin = self.pins[out]
        if "volts" not in pin and "efficiency" not in pin:
            return 1.0  # a driver or a switch: the voltage of its own supply
        up = self.net(feed, "power_out")
        into, gives = (self.supplied(up[0]) if up else None), self.supplied(out)
        if "efficiency" in pin:
            if into is None or gives is None or into[0] <= 0:
                return None
            return gives[1] / into[0] / pin["efficiency"]
        if into is not None and gives is not None and gives[1] > into[0] + 1e-9:
            return None  # raises the voltage: takes more current than it gives
        return 1.0  # linear regulator

    def check_currents(self) -> dict[str, Any]:
        shown: dict[str, Any] = {}
        for p, pin in self.pins.items():
            fed = self.net(p, *USERS) + self.behind(self.net(p))
            signal = pin["role"] in ("output", "io")
            if pin["role"] != "power_out" and not (signal and fed and self.sources(p)[0] == p):
                continue
            if len(self.net(p)) < 2:
                continue
            (normal, blank), (worst, _) = self.given(p), self.given(p, "peak")
            if not fed and not normal:
                continue
            row = {"draws": round(normal), "at_worst": round(worst)}
            top = pin.get("max_current")
            if top is not None:
                row["max"] = top
            if blank:
                row["incomplete"] = sorted(set(blank))
                self.unknown.append(Told(
                    f"Current from {p}: unknown for {', '.join(row['incomplete'])}"
                                    " ('draws', or 'efficiency' of a converter).",
                    f"Courant fourni par {p} : inconnu pour {', '.join(row['incomplete'])}."
))  # fmt: skip
            shown[p] = row
            if top is None:
                self.unknown.append(Told(
                    f"Current from {p}: its 'max_current' is missing"
                                    f" ({row['at_worst']} mA at worst).",
                    f"Courant fourni par {p} : son maximum n'est pas connu "
                    f"({row['at_worst']} mA au pire)."
))  # fmt: skip
            elif normal > top:
                self.errors.append(Told(
                    f"Too much current: {p} supplies {normal:.0f} mA in normal use,"
                                   f" {top:g} at most.",
                    f"Trop de courant : {p} fournit {normal:.0f} mA en usage normal, "
                    f"{top:g} au plus."
))  # fmt: skip
            elif worst > top:
                self.remarks.append(Told(
                    f"At worst (motors blocked), {p} would supply {worst:.0f} mA,"
                                    f" {top:g} at most: a protection must limit it.",
                    f"Au pire (moteurs bloqués), {p} fournirait {worst:.0f} mA, {top:g} au "
                    "plus : il faut une protection qui limite."
))  # fmt: skip
        self.check_links()
        return shown

    def check_links(self) -> None:
        """Wires, switches and fuses: what passes when they are the only way to the loads."""
        for i, (a, b, wire) in enumerate(self.links):
            where = f"The wire {a} - {b}" if wire else f"{self.owner(a)} ({a} - {b})"
            lieu = f"Le fil {a} - {b}" if wire else where
            tops = [wire.get("max_current")] if wire else [
                self.pins[x].get("max_current") for x in (a, b)]  # fmt: skip
            top = min((t for t in tops if t is not None), default=None)
            if wire and top is None:
                continue
            nets = self.joined(without=i)
            side = {x: [p for p in self.pins if nets.root(p) == nets.root(x)] for x in (a, b)}
            fed = [x for x in (a, b) if any(self.role(p) == "power_out" for p in side[x])]
            if nets.root(a) == nets.root(b) or len(fed) != 1:
                if top is not None or wire is None:
                    self.unknown.append(
                        Told(
                            f"{where}: the current that passes is not known.",
                            f"{lieu} : le courant qui passe n'est pas connu.",
                        )
                    )
                continue
            far = side[b if fed[0] == a else a]
            far = [*far, *self.behind(far)]
            far += [q for p in far if self.role(p) == "load" for q in self.other_ends(p, "draws")
                    if q not in far]  # fmt: skip
            (normal, blank), (worst, _) = (self.drawn(far, k, frozenset())
                                           for k in ("draws", "peak"))  # fmt: skip
            if top is None:
                self.unknown.append(Told(
                    f"{where} carries {worst:.0f} mA at worst: its 'max_current'"
                                    " is missing.",
                    f"{lieu} : {worst:.0f} mA au pire, mais son maximum n'est pas connu."
))  # fmt: skip
            elif normal > top:
                self.errors.append(Told(
                    f"{where} carries {normal:.0f} mA in normal use, {top:g} at"
                                   " most.",
                    f"{lieu} : {normal:.0f} mA en usage normal, {top:g} au plus."
))  # fmt: skip
            elif worst > top:
                self.remarks.append(
                    Told(
                        f"{where} carries {worst:.0f} mA at worst, {top:g} at most.",
                        f"{lieu} : {worst:.0f} mA au pire, {top:g} au plus.",
                    )
                )
            if blank and top is not None and normal <= top:
                self.unknown.append(
                    Told(
                        f"{where}: unknown current of {', '.join(sorted(set(blank)))}.",
                        f"{lieu} : courant inconnu de {', '.join(sorted(set(blank)))}.",
                    )
                )

    # ---- what is forgotten ----
    def check_forgotten(self) -> None:
        for n, c in self.parts.items():
            pins = [f"{n}.{p}" for p in c["pins"]]
            if not pins:
                self.unknown.append(
                    Told(f"{n}: no pin is declared.", f"{n} : aucune broche déclarée.")
                )
            elif not any(p in self.wired for p in pins):
                self.errors.append(Told(f"{n} is not wired.", f"{n} n'a aucun fil."))
                continue
            for role in ("power_in", "load", "passive"):
                for p in pins:
                    if self.role(p) == role and p not in self.wired and not self.spare(p):
                        self.errors.append(
                            Told(f"{p} ({role}) has no wire.", f"{p} n'a pas de fil.")
                        )
            grounds = [p for p in pins if self.role(p) == "ground"]
            if grounds and not any(p in self.wired for p in grounds):
                self.errors.append(
                    Told(
                        f"{n}: its ground ({', '.join(grounds)}) has no wire.",
                        f"{n} : sa masse ({', '.join(grounds)}) n'a pas de fil.",
                    )
                )
            for p in pins:
                if self.role(p) == "input" and p not in self.wired and not self.spare(p):
                    self.remarks.append(
                        Told(
                            f"{p} (input) has no wire: its state is not defined.",
                            f"{p} (entrée) n'a pas de fil : son état n'est pas défini.",
                        )
                    )
            if pins and not (c.get("source") or self.parts.get(c.get("like"), {}).get("source")):
                self.unknown.append(
                    Told(
                        f"{n}: no source for its values.",
                        f"{n} : on ne sait pas d'où viennent ses valeurs.",
                    )
                )
            if guessed := [p for p in pins if self.pins[p].get("estimated")]:
                self.unknown.append(
                    Told(
                        f"Estimated values, to confirm: {', '.join(guessed)}.",
                        f"Valeurs estimées, à confirmer : {', '.join(guessed)}.",
                    )
                )

    def spare(self, p: str) -> bool:
        return bool(self.pins[p].get("optional"))

    def check_batteries(self, currents: dict[str, Any]) -> dict[str, Any]:
        life = {}
        for n, c in self.parts.items():
            if (battery := c.get("battery")) is None:
                continue
            if LITHIUM.search(battery.get("chemistry", "")):
                self.remarks.append(
                    Told(
                        f"{n} is a lithium battery: fire risk. Suitable charger, protection against"
                        " deep discharge and short circuits, never crushed or pierced by a screw.",
                        f"{n} est une batterie au lithium : risque d'incendie. Chargeur adapté, "
                        "protection contre la décharge profonde et le court-circuit, jamais "
                        "écrasée ni percée par une vis.",
                    )
                )
            elif "chemistry" not in battery:
                self.unknown.append(
                    Told(
                        f"{n}: its chemistry is missing (lithium needs precautions).",
                        f"{n} : type de batterie non précisé (le lithium demande des précautions).",
                    )
                )
            outs = [f"{n}.{p}" for p, pin in c["pins"].items() if pin["role"] == "power_out"]
            crossed = {self.owner(a) for p in outs for a, b, w in self.links
                       if w is None and self.nets.root(a) == self.nets.root(p)}  # fmt: skip
            if not crossed and any(len(self.net(p)) > 1 for p in outs):
                self.remarks.append(
                    Told(
                        f"{n}: no switch and no fuse between it and the rest.",
                        f"{n} : ni interrupteur ni fusible entre elle et le reste.",
                    )
                )
            used = [currents[p] for p in outs if p in currents]
            if "capacity" in battery and used and (total := sum(r["draws"] for r in used)):
                whole = not any("incomplete" in r for r in used)
                life[n] = {"hours" if whole else "hours_at_most":
                           round(battery["capacity"] / total, 1)}  # fmt: skip
        return life

    def free(self) -> dict[str, dict[str, list[str]]]:
        """For each microcontroller, the pins left for each function."""
        out: dict[str, dict[str, list[str]]] = {}
        for n, c in self.parts.items():
            rows: dict[str, list[str]] = {}
            for p, pin in c["pins"].items():
                if pin["role"] == "io":
                    for f in pin.get("can", []):
                        rows.setdefault(f, [])
                        if f"{n}.{p}" not in self.wired:
                            rows[f].append(p)
            if rows:
                out[n] = rows
        return out


def check(parts: dict[str, dict], wires: list[dict]) -> dict[str, Any]:
    c = Checker(parts, wires)
    c.check_forgotten()
    c.check_supplies()
    c.check_resistors()
    c.check_signals()
    currents = c.check_currents()
    life = c.check_batteries(currents)
    result = "errors" if c.errors else "incomplete" if c.unknown else "no error found"
    out = {
        "result": result,
        "errors": c.errors,
        "to_check": list(dict.fromkeys(c.unknown)),
        "remarks": c.remarks,
        "currents_mA": currents,
        "free_pins": c.free(),
        "never_verified": NOT_VERIFIED,
    }
    return {**out, "battery_life": life} if life else out
