"""Real colours, details that are meant, and repetition by name."""

import json

import numpy as np
import pytest
from PIL import Image

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.viewer.client import ViewerClient


@pytest.fixture
def tb(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True)
    FileTools(tb, tmp_path)
    box(tb, "board", "pcb", [0, 0, 0], 40, 20, 2, mode="new")
    return tb


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], (tool, r)
    return r


def no(tb, tool, **args):
    r = tb.call(tool, args)
    assert not r["ok"], (tool, r)
    return f"{r['error']} {r.get('hint')}"


def box(tb, part, name, at, x, y, h, mode="add", direction="+Z"):
    return ok(tb, "extrude_rectangle", part=part, mode=mode, name=name, direction=direction,
              distance=h, base_center=at, size={"x": x, "y": y})  # fmt: skip


def faces(tb, part):
    """{face name: its own colour}"""
    names = tb._names(part).face_names
    return {names[i]: x["color"] for i, x in tb._appearance()["faces"].get(part, {}).items()}


# ---- colours ----
def test_the_most_precise_colour_wins(tb):
    box(tb, "board", "chip", [-15, 0, 2], 3, 3, 1)
    ok(tb, "linear_pattern", part="board", feature="chip", direction="+X", count=3, spacing=10,
       name="chips")  # fmt: skip
    ok(tb, "set_appearance", set={"board": {"color": "green"}, "board:chip": {"color": "black"},
                                  "board:chips.3": {"color": "red"},
                                  "board:chip.top": {"color": "#FFFFFF"}})  # fmt: skip
    got = faces(tb, "board")
    assert got["chip.left"] == "#26282b" and got["chip.top"] == "#FFFFFF"
    assert got["chips.2.left"] == "#26282b" and got["chips.3.left"] == "#c62b28"  # copies follow
    assert "pcb.top" not in got and tb._appearance()["parts"]["board"]["color"] == "#2f8f4a"
    r = ok(tb, "set_appearance", set={"board:chip": None, "board:chips.3": {"finish": "metal"}})
    assert r["given"]["board:chips.3"] == {"color": "#c62b28", "finish": "metal"}


def test_colour_from_the_material(tb):
    def colour():
        return tb._appearance()["parts"]["board"]

    plain = colour()
    for material, color in (("PLA", "#eceae4"), ("PLA noir", "#26282b"), ("aluminium", "#c3c7cb"),
                            ("contreplaqué 3 mm", "#d3ac78"), ("TPU", "#2b2c2e")):  # fmt: skip
        ok(tb, "set_materials", set={"board": {"status": "make", "material": material}})
        assert colour()["color"] == color, material
    ok(tb, "set_materials", set={"board": {"material": "acrylique 3 mm"}})
    assert colour()["opacity"] < 1
    ok(tb, "set_appearance", set={"board": {"color": "red"}})  # keeps what the material says
    assert colour() == {"color": "#c62b28", "finish": "glossy", "opacity": 0.35}
    ok(tb, "set_appearance", set={"board": None})
    ok(tb, "set_materials", set={"board": None})
    assert colour() == plain


def test_refused_colours(tb):
    was = tb._looks
    for key, look, word in (
        ("gone", {"color": "red"}, "gone"),
        ("board:gone", {"color": "red"}, "pcb"),
        ("board", {"color": "reddish"}, "rrggbb"),
        ("board:pcb", {"color": "red", "opacity": 0.5}, "whole part"),
        ("board:pcb", {"finish": "metal"}, "color"),
        ("board", {"color": "red", "shine": 1}, "shine"),
        ("board", None, "No colour"),
    ):
        assert word in no(tb, "set_appearance", set={key: look})
    assert tb._looks is was


def test_colours_follow_names_saves_and_files(tb, tmp_path):
    ok(tb, "add_instance", part="board", name="a")
    ok(tb, "add_instance", part="board", name="b", position=[0, 50, 0])
    ok(tb, "set_appearance", set={"b": {"color": "blue"}, "board:pcb.top": {"color": "red"}})
    ok(tb, "rename", part="board", to="card")
    ok(tb, "rename", feature="pcb", to="plate")
    assert faces(tb, "card") == {"plate.top": "#c62b28"}
    ok(tb, "save_model", name="v1")
    ok(tb, "export_model", name="all", formats=["step", "glb"], assembly=True)
    assert "COLOUR_RGB" in (tmp_path / "exports/all.step").read_text()
    other = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True)
    FileTools(other, tmp_path)
    ok(other, "load_model", name="v1")
    assert other._looks == tb._looks
    data = json.loads((tmp_path / "saves/v1.json").read_text())
    data["looks"]["card"] = {"color": "url(x)"}
    (tmp_path / "saves/bad.json").write_text(json.dumps(data))
    assert "readable" in no(other, "load_model", name="bad", replace=True)
    sent = ViewerClient._looks(tb, {})
    assert sent["instances"]["b"]["color"] == "#2463b5" and list(sent["faces"]) == ["card"]
    ok(tb, "edit_step", step=1, params={"size": {"x": 30, "y": 20}})
    assert faces(tb, "card") == {"plate.top": "#c62b28"}


def test_a_colour_whose_face_is_gone_is_told(tb):
    box(tb, "board", "chip", [0, 0, 2], 3, 3, 1)
    ok(tb, "set_appearance", set={"board:chip": {"color": "black"}})
    ok(tb, "undo")
    r = ok(tb, "set_appearance")
    assert r["nothing_called"] == ["board:chip"] and faces(tb, "board") == {}


def test_realistic_render(tb):
    ok(tb, "add_instance", part="board", name="a")

    def seen(opacity):
        ok(tb, "set_appearance", set={"a": {"color": "#ff0000", "opacity": opacity}})
        r = ok(tb, "render", assembly=True, colors="realistic", views=["top"])
        pixels = np.asarray(Image.open(r["images"][0]).convert("RGB")).astype(int)
        return pixels[pixels.shape[0] // 2, pixels.shape[1] // 2]

    solid, clear = seen(1), seen(0.3)
    assert solid[0] > 200 and solid[1] < 80 and clear[1] > solid[1] + 60
    ok(tb, "render", part="board", colors="realistic")


# ---- repetition ----
def test_repeat_by_name(tb):
    """Calls sent together: one refused, and the step numbers that were guessed are wrong."""
    ok(tb, "extrude_circle", part="board", mode="cut", name="pad", base_center=[-15, 0, 2],
       direction="-Z", radius=1, distance=1)  # fmt: skip
    row = {"part": "board", "direction": "+X", "count": 2}
    assert "['pcb', 'pad']" in no(tb, "linear_pattern", **row, feature="gone", spacing=5)
    r = ok(tb, "linear_pattern", **row, feature="pad", spacing=10, direction2="+X", count2=2,
           spacing2=3, name="pairs")  # fmt: skip
    holes = {n.split(".")[1] for n in tb._names("board").face_names if n.startswith("pairs.")}
    assert len(holes) == 3  # pairs along the same line
    assert tb._live_calls()[r["step"]].args["feature_step"] == 2
    assert "same place" in no(tb, "linear_pattern", **row, feature="pad", spacing=3,
                              direction2="+X", count2=2, spacing2=3)  # fmt: skip
    ok(tb, "delete_step", steps=[r["step"]])
    ok(tb, "mirror", part="board", plane="YZ", feature="pad")


def test_only_the_features_of_the_part_are_proposed(tb):
    box(tb, "other", "block", [0, 50, 0], 5, 5, 5, mode="new")
    said = no(tb, "linear_pattern", part="other", feature_step=9, direction="+X", count=2,
              spacing=9)  # fmt: skip
    assert "block" in said and "pcb" not in said


# ---- warnings ----
def thin(tb, name="slot", x=-19.0):
    """A cut that leaves 0.3 mm at the edge of the board."""
    return tb.call("extrude_rectangle", {
        "part": "board", "mode": "cut", "name": name, "direction": "-Z", "distance": 2,
        "base_center": [x, 0, 2], "size": {"x": 1.4, "y": 10}})["warnings"]  # fmt: skip


def test_a_detail_is_said_once(tb):
    (said,) = thin(tb)
    assert "DEFECT TO FIX" in said
    again = ok(tb, "mirror", part="board", plane="YZ", feature="slot", name="slot_2")
    assert again["warnings"] == []  # the same detail, repeated
    (short,) = ok(tb, "edit_step", step=1, params={"distance": 1.9})["warnings"]
    assert short.startswith("Not changed by this edit") and "slot" in short
    (worse,) = ok(tb, "edit_step", step=2, params={"base_center": [-19.15, 0, 2]})["warnings"]
    assert "DEFECT TO FIX" in worse  # thinner than before


def test_accepted_details(tb):
    assert thin(tb)
    assert "['pcb', 'slot']" in no(tb, "accept_warnings", part="board", features=["gone"])
    r = ok(tb, "accept_warnings", part="board", features=["slot"])
    assert r["silenced"] == 1 and r["still_reported"] == 0
    ok(tb, "mirror", part="board", plane="YZ", feature="slot", name="slot_2")
    checked = ok(tb, "check_validity", part="board")["parts"]["board"]
    assert checked["accepted_near_misses"] == 2 and checked["near_misses"] == []
    ok(tb, "rename", feature="slot", to="vent")
    assert tb._accepted == {"board": ["vent"]}
    ok(tb, "delete_step", steps=[3])
    assert thin(tb, "other", 19.0)  # another one is still reported
    r = ok(tb, "accept_warnings", part="board", features=["vent"], accept=False)
    assert r["accepted"] == [] and r["still_reported"] == 2


def test_bought_parts_are_drawn_as_they_are(tb):
    ok(tb, "set_materials", set={"board": {"status": "buy"}})
    assert thin(tb) == []
    ok(tb, "set_materials", set={"board": {"status": "make"}})
    assert ok(tb, "check_validity", part="board")["parts"]["board"]["near_misses"]
