"""Diagram of a wiring, its files, and the wires in the object."""

import copy
import json
import random
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_circuit import PARTS, WIRES, ok, toolbox, wires

from ingeniforge.mcp_server.circuit import pins_of
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.wiring_svg import Drawing, Picture, color_of, known_color

SVG = "{http://www.w3.org/2000/svg}"


def box(tb, part, feature, centre, size, **more):
    x, y, z = size
    args = {"part": part, "name": feature, "mode": "new", "base_center": centre,
            "direction": "+Z", "size": {"x": x, "y": y}, "distance": z, **more}  # fmt: skip
    ok(tb, "extrude_rectangle", **args)


@pytest.fixture
def lamp(tmp_path):
    """A battery and a fan, 100 mm apart, on a plate with a hole."""
    tb = toolbox(tmp_path)
    box(tb, "plate", "base", [0, 0, 0], (200, 60, 4))
    ok(tb, "extrude_circle", part="plate", name="hole", mode="cut", base_center=[0, 20, 0],
       direction="+Z", radius=3, distance=4)  # fmt: skip
    box(tb, "cell", "can", [-50, 0, 4], (20, 30, 10))
    box(tb, "cell", "plus", [-50, 10, 14], (2, 2, 2), mode="add")
    box(tb, "cell", "minus", [-50, -10, 14], (2, 2, 2), mode="add")
    box(tb, "fan", "body", [50, 0, 4], (20, 20, 10))
    for n in ("plate", "cell", "fan"):
        ok(tb, "add_instance", part=n, name=f"{n}_1")
    src = {"source": "datasheet"}
    ok(tb, "set_circuit", set={
        "cell": {**src, "instance": "cell_1", "title": "Pile <9 V>", "pins": {
            "+": {"role": "power_out", "volts": 9, "max_current": 500, "at": "plus.top"},
            "-": {"role": "ground", "at": "minus.top"}}},
        "fan": {**src, "instance": "fan_1", "pins": {
            "+": {"role": "load", "volts": [5, 12], "draws": 100, "at": [40, 5, 14]},
            "-": {"role": "load", "at": [40, -5, 14]}}}})  # fmt: skip
    ok(tb, "connect_pins", add=wires("cell.+ fan.+", "cell.- fan.-"))
    return tb


def drawing(pairs, pictures=None):
    parts = {n: {**c, "pins": pins_of(PARTS, n)} for n, c in PARTS.items()}
    rows = [{**w, "net": w["from"], "color": "#d62828"} for w in wires(*pairs)]
    return Drawing(parts, rows, pictures or {})


def test_two_wires_never_lie_one_over_the_other():
    ends = [f"{n}.{p}" for n in PARTS for p in pins_of(PARTS, n)]
    rng = random.Random(4)
    for _ in range(40):
        rng.shuffle(ends)
        count = rng.randint(1, len(ends) // 2)
        d = drawing([f"{a} {b}" for a, b in zip(ends[:count], ends[count:], strict=False)])
        assert d.overlaps() == []
        cards = [(c.x, c.y, c.x + c.w, c.y + c.h) for c in d.cards.values()]
        for w in d.wires:  # nor over a module
            pts = d.path(w)
            for p, q in zip(pts, pts[1:], strict=False):
                for x0, y0, x1, y1 in cards:
                    flat = min(p[0], q[0]) < x1 - 1 and max(p[0], q[0]) > x0 + 1
                    assert not (flat and min(p[1], q[1]) < y1 - 1 and max(p[1], q[1]) > y0 + 1)


def test_pins_are_on_their_side_of_the_picture():
    pins = {"D4": (0.1, 0.1), "D5": (0.1, 0.5), "GND": (0.9, 0.2), "5V": (0.9, 0.8)}
    d = drawing(WIRES, {"nano": Picture(b"", 18, 45, pins)})
    card = d.cards["nano"]
    assert card.pins["D5"][0] == "left" and card.pins["GND"][0] == "right"
    assert card.pins["GND"][1] < card.pins["5V"][1]


def test_a_switch_is_not_drawn_as_a_wire(tmp_path):
    tb = toolbox(tmp_path)
    ok(tb, "set_circuit", set=copy.deepcopy(PARTS))
    ok(tb, "connect_pins", add=wires(*WIRES))
    rows = {(r["from"], r["to"]): r for r in tb._wiring()["rows"]}
    before, after = rows["battery.+", "switch.1"], rows["switch.2", "driver.VM"]
    assert before["net"] != after["net"] and before["color_name"] == after["color_name"] == "red"
    assert rows["battery.-", "driver.GND"]["color_name"] == "black"
    assert rows["regulator.VOUT", "nano.5V"]["color_name"] == "orange"
    assert rows["driver.AOUT1", "motor_left.1"]["kind"] == "power"
    assert rows["nano.D5", "driver.AIN1"]["kind"] == "signal"


def test_colours():
    assert color_of("rouge") == color_of("red") == ("#d62828", "red")
    assert known_color("#12ab9F") and not known_color("red'/>")


def test_lengths_follow_the_object(lamp):
    rows = lamp._wiring()["rows"]
    assert rows[1]["length"] == 130  # 96 mm with its straight ends, 10 % more, 20 mm for the ends
    ok(lamp, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "via": ["plate_1:hole.side"]}])
    row = next(r for r in lamp._wiring()["rows"] if r["from"] == "cell.+")
    assert [p["on"] for p in row["path"]] == ["cell_1", "plate_1", "fan_1"]
    assert row["path"][1]["at"] == pytest.approx([0, 20, 2], abs=0.1) and row["length"] > 130
    assert ok(lamp, "check_circuit")["wires_to_cut"]
    ok(lamp, "edit_step",
       step=next(i for i, c in lamp._live_calls().items() if c.args.get("name") == "fan_1"),
       params={"position": [100, 0, 0]})  # fmt: skip
    assert lamp._wiring()["rows"][1]["length"] > 200


def test_the_picture_of_the_module(lamp):
    root = ET.fromstring(lamp._wiring()["svg"])
    images = list(root.iter(f"{SVG}image"))
    assert len(images) == 2 and images[0].get("href").startswith("data:image/png;base64,iVBOR")
    picture = lamp._pictures["cell"][1]
    assert picture.height == pytest.approx(30, rel=0.02)
    assert abs(picture.pins["+"][1] - picture.pins["-"][1]) == pytest.approx(20 / 30, rel=0.02)
    held = lamp._pictures["cell"]
    lamp._wiring()
    assert lamp._pictures["cell"] is held  # not drawn again


def test_places_that_do_not_exist(lamp):
    for tool, args in [
        ("set_circuit", {"set": {"cell": {"pins": {"+": {"at": "nothing.top"}}}}}),
        ("connect_pins", {"add": [{**wires("cell.+ fan.+")[0], "via": ["plate_1:nothing"]}]}),
        ("connect_pins", {"add": [{**wires("cell.+ fan.+")[0], "via": ["nowhere:hole.side"]}]}),
        ("connect_pins", {"add": [{**wires("cell.+ fan.+")[0], "color": "red'/>"}]}),
    ]:
        assert not lamp.call(tool, args)["ok"], args
    plus = next(i for i, c in lamp._live_calls().items() if c.feature == "plus")
    ok(lamp, "delete_step", steps=[plus])
    out = lamp._wiring()  # still shown
    assert any("cell.+" in x["fr"] for x in out["to_check"])


def test_files(lamp, tmp_path):
    FileTools(lamp, tmp_path / "out")
    out = ok(lamp, "export_model", name="cablage", folder="projets/lampe",
             formats=["html", "svg", "wires"], language="fr")  # fmt: skip
    folder = tmp_path / "out" / "projets" / "lampe"
    assert sorted(p.name for p in folder.iterdir()) == [
        "cablage.csv", "cablage.html", "cablage.svg"]  # fmt: skip
    assert len(out["files"]) == 3
    page = (folder / "cablage.html").read_text(encoding="utf-8")
    assert page.count("type='checkbox'") == 2 and "Pile &lt;9 V&gt;" in page
    assert not re.search("@[A-Z]+@?", page.partition("<body>")[0].replace("@page", ""))
    assert "Avant la première mise sous tension" in page and "Câblage" in page
    ET.parse(folder / "cablage.svg")
    ok(lamp, "export_model", name="wiring", formats=["html", "wires"])
    page = (tmp_path / "out" / "exports" / "wiring.html").read_text(encoding="utf-8")
    assert "Before the first power-up" in page and not re.search("[éèàçê]", page)
    table = (folder / "cablage.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == 3 and "130" in table[2]
    assert not lamp.call("export_model", {"name": "cablage", "formats": ["svg", "step"]})["ok"]


def test_a_wrong_wiring_is_not_written(lamp, tmp_path):
    FileTools(lamp, tmp_path / "out")
    ok(lamp, "connect_pins", add=wires("cell.+ cell.-"))
    out = lamp.call("export_model", {"name": "cablage", "formats": ["html"]})
    assert not out["ok"] and "Short circuit" in out["error"]
    assert "DO NOT CONNECT" in lamp._wiring()["svg"]  # shown in the page, with the errors
    assert json.dumps(lamp._wiring())


def test_wires_in_the_list_of_materials(lamp, tmp_path):
    FileTools(lamp, tmp_path / "out")
    out = ok(lamp, "set_materials", set={"fan": {"status": "buy", "title": "Ventilateur"}})
    assert {w["color"]: w["total_mm"] for w in out["wires_to_cut"]} == {"red": 130, "black": 130}
    ok(lamp, "export_model", name="liste", formats=["csv"], language="fr")
    text = (tmp_path / "out" / "exports" / "liste.csv").read_text(encoding="utf-8")
    assert "Fil rouge;1" in text and "13 cm" in text


def test_side_turn_and_second_view(lamp):
    """Two pins one behind the other from above: another side is shown, and it is said."""
    picture = lambda: lamp._pictures[name][1]  # noqa: E731
    name = next(n for n, c in lamp._circuit["components"].items() if "instance" in c)
    svg = lamp._wiring()["svg"]
    assert "seen from above" in svg and picture().second is None
    shape = picture().width, picture().height
    for turn in (0, 90):
        ok(lamp, "set_circuit", set={name: {"turn": turn, "view": "front", "second_view": "left"}})
        svg = lamp._wiring()["svg"]
        shape, before = (picture().width, picture().height), shape
    assert "seen from the front" in svg and "seen from the left" in svg and picture().second.png
    assert shape == pytest.approx(before[::-1])
    points = {"a": np.array([0.0, 0, 0]), "b": np.array([0.0, 0, 9])}
    lamp._circuit = {**lamp._circuit, "wires": [{"from": f"{name}.a", "to": f"{name}.b"}]}
    assert lamp._best_side(name, points) in ("left", "right", "front", "rear")
    assert lamp._best_side(name, {**points, "b": np.array([0.0, 5, 9])}) == "top"
