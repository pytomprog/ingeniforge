"""Drawing of a wiring for a beginner: modules seen from above, coloured wires that end on the pins.

Pure computation, no kernel. Supplies on the left, then the microcontroller, the drivers, and the
motors and sensors on the right. Wires run between the modules, never over them: along a vertical
channel between two columns, and through the gap between two modules to go past a column. Each
potential has its own track, so two wires that overlap are always joined; a dot marks the junction.
"""

from __future__ import annotations

import base64
import re
from collections import defaultdict
from dataclasses import dataclass, field
from html import escape
from itertools import combinations

from ingeniforge.mcp_server.words import LANGUAGES, say

STEP = 24  # px between two pins; the columns are shifted by half of it, so no wires overlap
LANE = 12  # between two wires that go past a column
TRACK = 11  # between two vertical wires
PAD = 12
PIC_W, PIC_H = 170, 330
FONT = "font-family='system-ui, Segoe UI, Arial, sans-serif'"

COLORS = {
    "red": "#d62828", "black": "#22262b", "orange": "#ef7d1a", "yellow": "#f2c318",
    "green": "#2c9a4b", "blue": "#2468c9", "purple": "#8447b5", "brown": "#87532c",
    "pink": "#ee7fae", "cyan": "#24b3c2", "grey": "#8a939c", "white": "#f7f7f2",
}  # fmt: skip
ALSO = {"gray": "grey", "violet": "purple", "turquoise": "cyan",
        **{w[en]: en for w in LANGUAGES.values() for en in COLORS if en in w}}  # fmt: skip
SUPPLIES = ("red", "orange", "pink")
SIGNALS = ("yellow", "green", "blue", "purple", "cyan", "brown", "white", "grey")
KINDS = {"ground": "Grounds", "supply": "Power supply", "power": "Motors and loads",
         "signal": "Signals"}  # fmt: skip


def known_color(name: str) -> bool:
    name = name.lower()
    return name in COLORS or name in ALSO or bool(re.fullmatch(r"#[0-9a-f]{6}", name))


def color_of(name: str) -> tuple[str, str]:
    """(#rrggbb, name)."""
    name = ALSO.get(name.lower(), name.lower())
    return COLORS.get(name, name), name


@dataclass
class Picture:
    """A module seen from above: the image, its size, and where its pins are in it (0 to 1)."""

    png: bytes
    width: float
    height: float
    pins: dict[str, tuple[float, float]] = field(default_factory=dict)
    side: str = ""  # "seen from above"
    second: Picture | None = None  # another side, small and grey


@dataclass
class Card:
    name: str
    title: list[str]
    column: int
    picture: Picture | None
    pins: dict[str, tuple[str, int]] = field(default_factory=dict)  # {pin: (side, row)}
    spare: list[str] = field(default_factory=list)
    x: float = 0
    y: float = 0
    w: float = 0
    rows: int = 1
    labels: tuple[float, float] = (0, 0)

    @property
    def head(self) -> int:
        return 14 + 17 * len(self.title) + 15

    @property
    def shown(self) -> tuple[float, float]:
        if not self.picture:
            return 46, 0
        k = min(PIC_W / self.picture.width, PIC_H / self.picture.height)
        return self.picture.width * k, self.picture.height * k

    @property
    def body(self) -> float:
        return max(self.rows * STEP, self.shown[1])

    @property
    def small(self) -> tuple[float, float]:
        """Size of the second view."""
        p = self.picture.second if self.picture else None
        if p is None:
            return 0, 0
        k = min(80 / p.width, 54 / p.height)
        return p.width * k, p.height * k

    @property
    def under(self) -> float:
        """Height of what is said and shown under the picture."""
        tall = 15 if self.picture and self.picture.side else 0
        return tall + (self.small[1] + 19 if self.small[1] else 0)

    @property
    def h(self) -> float:
        return (
            self.head
            + self.body
            + self.under
            + PAD
            + (15 * len(self.spare) + 3 if self.spare else 0)
        )

    def pin_y(self, pin: str) -> float:
        """From the top of the card, on the grid."""
        first = -(-(self.head + STEP / 2 + (self.body - self.rows * STEP) / 2) // STEP) * STEP
        return first + self.pins[pin][1] * STEP

    def fit(self) -> None:
        sides = [[p for p, (s, _) in self.pins.items() if s == k] for k in ("left", "right")]
        self.labels = tuple(max((7.2 * len(p) + 18 for p in s), default=12) for s in sides)
        wide = max([8.4 * len(t) for t in self.title] + [6.2 * len(t) for t in self.spare])
        self.w = max(sum(self.labels) + self.shown[0], wide + 2 * PAD, 110)


def wrapped(text: str, size: int, most: int) -> list[str]:
    lines = [""]
    for word in text.split():
        if lines[-1] and len(lines[-1]) + len(word) >= size:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    if len(lines) > most:
        lines = [*lines[: most - 1], lines[most - 1] + "…"]
    return [x if len(x) <= size + 6 else x[: size + 5] + "…" for x in lines]


def column_of(part: dict) -> int:
    """0 supply, 1 microcontroller, 2 driver, 3 what acts or measures."""
    roles = [p["role"] for p in part["pins"].values()]
    if "io" in roles and roles.count("io") > 4:
        return 1
    if "load" in roles:
        return 3
    if "power_out" in roles:  # a driver gives what it receives; a supply has its own voltage
        given = any("volts" in p for p in part["pins"].values() if p["role"] == "power_out")
        return 2 if "input" in roles and not given else 0
    if part.get("through"):
        return 0
    return 3


class Drawing:
    """parts: {name: component, with all its pins}. wires: [{from, to, net, color}] where `net`
    names the potential and `color` is #rrggbb."""

    def __init__(self, parts: dict[str, dict], wires: list[dict], pictures: dict[str, Picture],
                 language: str = "en"):  # fmt: skip
        self.language = language
        self.parts, self.wires = parts, wires
        found = {n: column_of(c) for n, c in parts.items()}
        used = sorted(set(found.values()))
        self.partners: dict[str, list[str]] = defaultdict(list)
        for w in wires:
            self.partners[w["from"]].append(w["to"])
            self.partners[w["to"]].append(w["from"])
        self.cards = {}
        for n, c in parts.items():
            card = Card(n, wrapped(c.get("title") or n, 24, 2), used.index(found[n]),
                        pictures.get(n))  # fmt: skip
            free = [p for p in c["pins"] if f"{n}.{p}" not in self.partners]
            card.spare = wrapped(say("free: ", language) + ", ".join(free), 34, 3) if free else []
            self.cards[n] = card
        self.columns: list[list[Card]] = [[] for _ in used]
        for card in self.cards.values():
            self.columns[card.column].append(card)
        for card in self.cards.values():
            self.put_pins(card)
        self.order()
        self.gaps = [[34.0] * (len(c) + 1) for c in self.columns]
        self.tracks: list[dict[tuple, float]] = [{} for _ in range(len(self.columns) + 1)]
        self.channels = [60.0] * (len(self.columns) + 1)
        self.place()
        self.routes = [self.route(w) for w in wires]
        self.lanes()
        self.place()
        self.vertical()
        self.place()

    # ---- pins ----
    def card_of(self, end: str) -> Card:
        return self.cards[end.partition(".")[0]]

    def put_pins(self, card: Card) -> None:
        """Side and row of each wired pin: those of the picture when the pin is known there."""
        wired = [p for p in self.parts[card.name]["pins"] if f"{card.name}.{p}" in self.partners]
        where = card.picture.pins if card.picture else {}
        known = [where[p] for p in wired if p in where]
        spread = max((x for x, _ in known), default=0) - min((x for x, _ in known), default=0)
        sides: dict[str, list[str]] = {"left": [], "right": []}
        for p in wired:
            away = [self.card_of(q).column - card.column for q in self.partners[f"{card.name}.{p}"]]
            toward = sum((d > 0) - (d < 0) for d in away)
            side = "left" if toward < 0 else "right"
            if not toward and card.column == len(self.columns) - 1:
                side = "left"
            if p in where and spread > 0.3:
                side = "left" if where[p][0] < 0.5 else "right"
            sides[side].append(p)
        card.rows = max(1, *map(len, sides.values()))
        if card.picture:
            card.rows = max(card.rows, int(card.shown[1] // STEP))
        for side, pins in sides.items():
            pins.sort(key=lambda p: where.get(p, (0, 2))[1])
            rows: list[int] = []
            for p in pins:
                wanted = int(where[p][1] * card.rows) if p in where else 0
                rows.append(max(wanted, rows[-1] + 1 if rows else 0))
            low = card.rows
            for i in range(len(rows) - 1, -1, -1):  # not below the card
                low = rows[i] = min(rows[i], low - 1)
            if pins and not any(p in where for p in pins):  # in the middle
                rows = [r + (card.rows - len(pins)) // 2 for r in rows]
            card.pins |= {p: (side, r) for p, r in zip(pins, rows, strict=True)}
        card.fit()

    def order(self) -> None:
        """In each column, modules near what they are wired to."""
        for _ in range(4):
            for cards in self.columns:
                self.stack()

                def height(card: Card) -> float:
                    ys = [self.pin_at(q)[1] for p in card.pins
                          for q in self.partners[f"{card.name}.{p}"]
                          if self.card_of(q) is not card]  # fmt: skip
                    return sum(ys) / len(ys) if ys else card.y

                heights = {c.name: height(c) for c in cards}
                cards.sort(key=lambda c: heights[c.name])

    def stack(self) -> None:
        for cards in self.columns:
            y = -sum(c.h + 34 for c in cards) / 2
            for c in cards:
                c.y, y = y, y + c.h + 34

    def pin_at(self, end: str) -> tuple[float, float]:
        card, pin = self.card_of(end), end.partition(".")[2]
        return card.x + (card.w if card.pins[pin][0] == "right" else 0), card.y + card.pin_y(pin)

    # ---- place ----
    def place(self) -> None:
        tall = [sum(g) + sum(c.h for c in cards)
                for g, cards in zip(self.gaps, self.columns, strict=True)]  # fmt: skip
        self.height, x = max(tall), 0.0
        self.left: list[float] = []  # of each channel
        for k, (gaps, cards) in enumerate(zip(self.gaps, self.columns, strict=True)):
            self.left.append(x)
            x += self.channels[k]
            wide, y = max(c.w for c in cards), (self.height - tall[k]) / 2
            for gap, c in zip(gaps, cards, strict=False):
                c.x = x + (wide - c.w) / 2
                c.y = -(-(y + gap) // STEP) * STEP + (STEP / 2 if k % 2 else 0)
                y = c.y + c.h
            self.height = max(self.height, y + gaps[-1])
            x += wide
        self.left.append(x)
        self.width = x + self.channels[-1]

    def gap_top(self, column: int, gap: int) -> float:
        cards = self.columns[column]
        if gap:
            return cards[gap - 1].y + cards[gap - 1].h
        return cards[0].y - self.gaps[column][0]

    # ---- routes ----
    def channel(self, end: str) -> int:
        card = self.card_of(end)
        return card.column + (card.pins[end.partition(".")[2]][0] == "right")

    def route(self, w: dict) -> list[int]:
        """The gap taken in each column that is passed, from left to right."""
        a, b = sorted((w["from"], w["to"]), key=self.channel)
        start, end = self.pin_at(a)[1], self.pin_at(b)[1]
        best = {-1: (0.0, start, [])}
        for c in range(self.channel(a), self.channel(b)):
            after = {}
            for g in range(len(self.gaps[c])):
                y = self.gap_top(c, g) + self.gaps[c][g] / 2
                cost, _, way = min(
                    ((s[0] + abs(y - s[1]), s[1], s[2]) for s in best.values()), key=lambda s: s[0]
                )
                after[g] = (cost, y, [*way, g])
            best = after
        return min(best.values(), key=lambda s: s[0] + abs(end - s[1]))[2]

    def lanes(self) -> None:
        """One lane for each potential in a gap; the gap grows with them."""
        self.lane: dict[tuple, int] = {}
        count: dict[tuple, int] = defaultdict(int)
        for w, way in zip(self.wires, self.routes, strict=True):
            for c, g in enumerate(way, min(self.channel(w["from"]), self.channel(w["to"]))):
                if (c, g, w["net"]) not in self.lane:
                    self.lane[c, g, w["net"]] = count[c, g]
                    count[c, g] += 1
        for (c, g), n in count.items():
            self.gaps[c][g] = max(34, (n + 2) * LANE + 10)

    def lane_y(self, c: int, g: int, net: str) -> float:
        # Never level with a pin, nor with a lane of the next column.
        first = -(-(self.gap_top(c, g) + 8) // LANE) * LANE
        return first + self.lane[c, g, net] * LANE + (4 if c % 2 else 8)

    def stops(self, w: dict) -> list[tuple[int, float, float]]:
        """(channel, height where it comes in, height where it goes out), from left to right."""
        a, b = sorted((w["from"], w["to"]), key=self.channel)
        k, y, out = self.channel(a), self.pin_at(a)[1], []
        way = self.routes[next(i for i, v in enumerate(self.wires) if v is w)]
        for c, g in enumerate(way, k):
            lane = self.lane_y(c, g, w["net"])
            out.append((c, y, lane))
            y = lane
        return [*out, (k + len(way), y, self.pin_at(b)[1])]

    def vertical(self) -> None:
        """A track for each potential in each channel, ordered to cross as little as possible."""
        self.arms: list[dict[str, dict[str, set[float]]]] = [
            defaultdict(lambda: {"left": set(), "right": set()}) for _ in self.channels
        ]
        for w in self.wires:
            first, last = sorted((w["from"], w["to"]), key=self.channel)
            stops = self.stops(w)
            for i, (k, y0, y1) in enumerate(stops):
                arms = self.arms[k][w["net"]]
                here = self.card_of(first).column < k  # the pin is on the left of its channel
                arms["left" if i or here else "right"].add(y0)
                there = self.card_of(last).column < k
                arms["left" if i == len(stops) - 1 and there else "right"].add(y1)
        for k, arms in enumerate(self.arms):
            nets = sorted(arms, key=lambda n: min(arms[n]["left"] | arms[n]["right"]))
            spans = {n: (min(v["left"] | v["right"]), max(v["left"] | v["right"]))
                     for n, v in arms.items()}  # fmt: skip

            def crossed(a: str, b: str, arms=arms, spans=spans) -> int:
                """Crossings when a is on the left of b."""
                return sum(spans[a][0] < y < spans[a][1] for y in arms[b]["left"]) + sum(
                    spans[b][0] < y < spans[b][1] for y in arms[a]["right"])  # fmt: skip

            cost = {(a, b): crossed(a, b) for a in nets for b in nets if a != b}
            better = True
            while better:  # put each one where it crosses least
                better = False
                for n in list(nets):
                    rest = [m for m in nets if m != n]
                    costs = [sum(cost[m, n] for m in rest[:i]) + sum(cost[n, m] for m in rest[i:])
                             for i in range(len(rest) + 1)]  # fmt: skip
                    i = min(range(len(costs)), key=costs.__getitem__)
                    if costs[i] < costs[nets.index(n)]:
                        nets, better = [*rest[:i], n, *rest[i:]], True
            self.tracks[k] = {n: 20 + i * TRACK for i, n in enumerate(nets)}
            self.channels[k] = max(24, 40 + (len(nets) - 1) * TRACK) if nets else 14

    def path(self, w: dict) -> list[tuple[float, float]]:
        a, b = sorted((w["from"], w["to"]), key=self.channel)
        pts = [self.pin_at(a)]
        for k, y0, y1 in self.stops(w):
            x = self.left[k] + self.tracks[k][w["net"]]
            pts += [(x, y0), (x, y1)]
        return [*pts, self.pin_at(b)]

    # ---- SVG ----
    def svg(self, title: str = "", note: str = "", bad: bool = False) -> str:
        top = 46 + (20 if note else 0)
        width, height = max(self.width, 420), self.height + top
        out = [
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width:.0f} {height:.0f}'"
            f" width='{width:.0f}' height='{height:.0f}' {FONT} font-size='13'>",
            f"<rect width='{width:.0f}' height='{height:.0f}' fill='#fff'/>",
            f"<text class='title' x='14' y='28' font-size='18' font-weight='600'"
            f" fill='#1f2933'>{escape(title)}</text>",
        ]
        if note:
            shade = "#a3261b" if bad else "#8a3b00"
            out.append(f"<text class='note' x='14' y='48' fill='{shade}'>{escape(note)}</text>")
        out.append(f"<g transform='translate(0 {top})'>")
        out += [self.drawn_card(c) for c in self.cards.values()]
        nets: dict[str, list[int]] = defaultdict(list)
        for i, w in enumerate(self.wires):
            nets[w["net"]].append(i)
        for net, mine in nets.items():
            paths = {i: rounded(self.path(self.wires[i])) for i in mine}
            out += [f"<path d='{d}' fill='none' stroke='#fff' stroke-width='7'/>"
                    for d in paths.values()]  # fmt: skip
            for i, d in paths.items():
                color = self.wires[i]["color"]
                ends = escape(f"{self.wires[i]['from']} → {self.wires[i]['to']}")
                out.append(
                    f"<g class='wire' data-wire='{i}'><title>{ends}</title>"
                    f"<path d='{d}' fill='none' stroke='{darker(color)}' stroke-width='3.8'/>"
                    f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2.4'/></g>"
                )
            for k, arms in enumerate(self.arms):  # junctions
                if net in arms:
                    ys = arms[net]["left"] | arms[net]["right"]
                    x = self.left[k] + self.tracks[k][net]
                    both = arms[net]["left"] & arms[net]["right"] if len(ys) > 1 else set()
                    dots = {y for y in ys if min(ys) < y < max(ys)} | both
                    out += [f"<circle cx='{x:.1f}' cy='{y:.1f}' r='3.6'"
                            f" fill='{darker(self.wires[mine[0]]['color'])}'/>"
                            for y in sorted(dots)]  # fmt: skip
        out += [self.drawn_pins(c) for c in self.cards.values()]
        return "\n".join([*out, "</g></svg>"])

    def drawn_card(self, c: Card) -> str:
        out = [f"<g class='module' data-module='{c.name}'><rect x='{c.x:.1f}' y='{c.y:.1f}'"
               f" width='{c.w:.1f}' height='{c.h:.1f}' rx='8' fill='#f6f8fa'"
               " stroke='#b8c2cc'/>"]  # fmt: skip
        mid, y = c.x + c.w / 2, c.y + 21
        for line in c.title:
            out.append(f"<text x='{mid:.1f}' y='{y:.1f}' text-anchor='middle' font-weight='600'"
                       f" font-size='14' fill='#1f2933'>{escape(line)}</text>")  # fmt: skip
            y += 17
        out.append(f"<text x='{mid:.1f}' y='{y - 3:.1f}' text-anchor='middle' font-size='11'"
                   f" fill='#5b6875'>{escape(c.name)}</text>")  # fmt: skip
        if c.picture:
            x, y, w, h = self.picture_box(c)
            data = base64.b64encode(c.picture.png).decode()
            out.append(f"<rect x='{x - 3:.1f}' y='{y - 3:.1f}' width='{w + 6:.1f}'"
                       f" height='{h + 6:.1f}' rx='4' fill='#fff'/><image x='{x:.1f}' y='{y:.1f}'"
                       f" width='{w:.1f}' height='{h:.1f}'"
                       f" href='data:image/png;base64,{data}'/>")  # fmt: skip
            out.append(self.drawn_under(c, x + w / 2))
        for i, line in enumerate(c.spare):
            y = c.y + c.h - 15 * (len(c.spare) - i) + 4
            out.append(f"<text class='free' x='{mid:.1f}' y='{y:.1f}' text-anchor='middle'"
                       f" font-size='11' fill='#5b6875'>{escape(line)}</text>")  # fmt: skip
        return "".join([*out, "</g>"])

    def drawn_under(self, c: Card, mid: float) -> str:
        """Which side is shown, and the second view."""

        def said(text: str, y: float) -> str:
            text = escape(say(text, self.language))
            return (f"<text class='side' x='{mid:.1f}' y='{y:.1f}' text-anchor='middle'"
                    f" font-size='10' fill='#8a949e'>{text}</text>")  # fmt: skip

        y, (w, h) = c.y + c.head + c.body + 13, c.small
        out = [said(c.picture.side, y)] if c.picture.side else []
        if c.picture.second:
            data = base64.b64encode(c.picture.second.png).decode()
            out.append(f"<image x='{mid - w / 2:.1f}' y='{y + 4:.1f}' width='{w:.1f}'"
                       f" height='{h:.1f}' opacity='.7' href='data:image/png;base64,{data}'/>"
                       + said(c.picture.second.side, y + h + 16))  # fmt: skip
        return "".join(out)

    def picture_box(self, c: Card) -> tuple[float, float, float, float]:
        w, h = c.shown
        spare = c.w - sum(c.labels) - w
        return c.x + c.labels[0] + spare / 2, c.y + c.head + (c.body - h) / 2, w, h

    def drawn_pins(self, c: Card) -> str:
        """Names of the pins at the edge of the card, and a line to the pin on the picture."""
        out, color = [], {}
        for w in self.wires:
            color[w["from"]] = color[w["to"]] = w["color"]
        for p, (side, _) in c.pins.items():
            x, y = self.pin_at(f"{c.name}.{p}")
            shade, way = color[f"{c.name}.{p}"], 1 if side == "left" else -1
            if c.picture and p in c.picture.pins:
                bx, by, bw, bh = self.picture_box(c)
                px, py = bx + c.picture.pins[p][0] * bw, by + c.picture.pins[p][1] * bh
                start = x + way * (c.labels[side == "right"] - 4)
                line = f"M{start:.1f} {y:.1f}L{px:.1f} {py:.1f}"
                out.append(f"<path d='{line}' stroke='#fff' stroke-width='3.4' opacity='.8'/>"
                           f"<path d='{line}' stroke='{darker(shade)}' stroke-width='1.8'/>"
                           f"<circle cx='{px:.1f}' cy='{py:.1f}' r='3' fill='{shade}'"
                           " stroke='#fff'/>")  # fmt: skip
            out.append(
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.5' fill='{shade}'"
                f" stroke='{darker(shade)}'/><text x='{x + way * 10:.1f}' y='{y + 4.5:.1f}'"
                f" text-anchor='{'start' if way > 0 else 'end'}' font-weight='600'"
                f" font-size='12.5' fill='#1f2933'>{escape(p)}</text>"
            )
        return "".join(out)

    def overlaps(self) -> list[tuple[str, str]]:
        """Potentials drawn one over the other; there must be none."""
        lines = defaultdict(list)
        for w in self.wires:
            pts = self.path(w)
            for p, q in zip(pts, pts[1:], strict=False):
                if p != q:
                    lines[w["net"]].append((min(p, q), max(p, q)))
        bad = []
        for a, b in combinations(lines, 2):
            for p, q in lines[a]:
                for r, s in lines[b]:
                    flat = p[1] == q[1] == r[1] == s[1] and min(q[0], s[0]) > max(p[0], r[0])
                    tall = p[0] == q[0] == r[0] == s[0] and min(q[1], s[1]) > max(p[1], r[1])
                    if flat or tall:
                        bad.append((a, b))
        return bad


def darker(color: str) -> str:
    return "#" + "".join(f"{int(int(color[i : i + 2], 16) * 0.62):02x}" for i in (1, 3, 5))


def rounded(pts: list[tuple[float, float]], r: float = 6) -> str:
    """The path through these points, with rounded corners."""
    clean = [pts[0]]
    for p in pts[1:]:
        if p != clean[-1]:
            clean.append(p)
    out = [f"M{clean[0][0]:.1f} {clean[0][1]:.1f}"]
    for a, b, c in zip(clean, clean[1:], clean[2:], strict=False):
        before = abs(a[0] - b[0]) + abs(a[1] - b[1])
        after = abs(c[0] - b[0]) + abs(c[1] - b[1])
        k = min(r, before / 2, after / 2)
        p = [b[i] + (a[i] - b[i]) / before * k for i in (0, 1)]
        q = [b[i] + (c[i] - b[i]) / after * k for i in (0, 1)]
        out.append(f"L{p[0]:.1f} {p[1]:.1f}Q{b[0]:.1f} {b[1]:.1f} {q[0]:.1f} {q[1]:.1f}")
    return "".join([*out, f"L{clean[-1][0]:.1f} {clean[-1][1]:.1f}"])
