"""Groups whose parts move inside, groups in groups, and measures between instances."""

import pytest
from test_assembly import boxes, no, ok
from test_joints import tb  # noqa: F401 - fixture: base (pin, post), arm (bore), block

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.viewer.client import ViewerClient

PIN = {"type": "revolute", "against": ["bar.bottom", "base:slab.top"],
       "axis": ["bore.side", "base:pin.side"], "limits": {"angle": [-60, 120]}}  # fmt: skip


@pytest.fixture
def unit(tb):  # noqa: F811
    """Two units: a base and the arm that turns on it, the second one with its arm at 60."""
    ok(tb, "delete_step", steps=[8])
    ok(tb, "create_group", name="unit", parts=["arm", "base"], joints={"arm": PIN})  # step 8
    ok(tb, "add_instance", part="unit")
    ok(tb, "add_instance", part="unit", position=[200, 0, 0], values={"arm": {"angle": 60}})
    return tb


def inner(tb, instance):  # noqa: F811
    rows = ok(tb, "get_assembly")["instances"]
    return next(r for r in rows if r["name"] == instance)["inner_joints"]


def box(tb, instance, part):  # noqa: F811
    b = tb._instance_bodies(tb._assembly())[instance][part].bounding_box()
    return [*b.min, *b.max]


def test_each_instance_has_its_own_values(unit):
    assert box(unit, "unit_1", "arm") == pytest.approx([-10, -8, 10, 50, 8, 18], abs=1e-4)
    assert box(unit, "unit_2", "arm")[4] > 45  # end of the bar, at 60 degrees
    (arm,) = inner(unit, "unit_2")
    assert arm == {"name": "unit_2:arm", "joint": "revolute", "on": "unit_2:base",
                   "free": {"angle": {"value": 60, "limits": [-60, 120]}}}  # fmt: skip
    ok(unit, "edit_step", step=10, params={"values": {"arm": {"angle": -30}}})
    assert inner(unit, "unit_2")[0]["free"]["angle"]["value"] == -30
    assert inner(unit, "unit_1")[0]["free"]["angle"]["value"] == 0
    # The stops belong to the group: both instances, and the one out of them is named.
    said = no(unit, "edit_step", step=8, params={"joints": {"arm": {"limits": {"angle": [0, 90]}}}})
    assert "unit_2" in said and "outside its limits" in said
    ok(unit, "undo")
    assert inner(unit, "unit_2")[0]["free"]["angle"]["value"] == 60


def test_what_hangs_on_a_part_that_moves_inside(unit):
    ok(unit, "add_instance", part="block", joint={
        "type": "fixed", "against": ["cube.bottom", "unit_1:arm:bar.right"]})  # fmt: skip
    assert box(unit, "block_1", "block") == pytest.approx([50, -3, 11, 56, 3, 17], abs=1e-4)
    ok(unit, "edit_step", step=9, params={"values": {"arm": {"angle": 90}}})
    assert box(unit, "block_1", "block") == pytest.approx([-3, 50, 11, 3, 56, 17], abs=1e-4)
    (hit,) = ok(unit, "get_assembly")["overlaps"]  # the post
    assert hit["instances"] == ["unit_1:base", "unit_1:arm"] or hit["instances"] == [
        "unit_1:arm", "unit_1:base"]  # fmt: skip


def test_motion_inside_a_group(unit):
    r = ok(unit, "check_motion", instance="unit_1:arm", steps=18)
    assert r["moves"] == ["unit_1:arm"]
    (hit,) = r["collisions"]
    assert hit["instances"] == ["unit_1:arm", "unit_1:base"]
    assert hit["where"][0]["from"] + hit["where"][0]["to"] == pytest.approx(180, abs=0.3)
    assert unit.move_instances({"unit_1:arm": {"angle": 90}}) == [["unit_1:base", "unit_1:arm"]]
    assert unit._live_calls()[9].args["values"] == {"arm": {"angle": 90}}
    ok(unit, "undo")
    assert inner(unit, "unit_1")[0]["free"]["angle"]["value"] == 0


def test_group_in_a_group(unit):
    ok(unit, "create_group", name="robot", parts=["unit", "block"], joints={"block": {
        "type": "slider", "against": ["cube.bottom", "unit:arm:bar.top"], "direction": "+X",
        "limits": {"slide": [-15, 15]}}})  # fmt: skip
    ok(unit, "add_instance", part="robot", position=[0, 300, 0],
       values={"unit:arm": {"angle": 90}, "block": {"slide": 10}})  # fmt: skip
    # The bar is now along Y, and the slide, seen on the arm, with it.
    at = box(unit, "robot_1", "block")
    assert [at[0], at[3], at[2]] == pytest.approx([-3, 3, 18], abs=1e-4)
    assert (at[1] + at[4]) / 2 == pytest.approx(300 + 20 + 10, abs=1e-3)
    assert [q["name"] for q in inner(unit, "robot_1")] == ["robot_1:unit:arm", "robot_1:block"]
    r = ok(unit, "get_assembly")
    assert r["quantities"] == {"base": 3, "arm": 3, "block": 1}
    assert r["groups"]["unit"]["quantity"] == 3 and r["groups"]["robot"]["quantity"] == 1
    r = ok(unit, "check_motion", instance="robot_1:unit:arm", range=[-60, 60], steps=6)
    assert r["moves"] == ["robot_1:unit:arm", "robot_1:block"] and r["free_everywhere"]


def test_rename_ids_save_and_view(unit, tmp_path):
    FileTools(unit, tmp_path)
    was = boxes(unit)
    k = unit._names("base").face_names.index("slab.top")
    ok(unit, "edit_step", step=8, params={"joints": {"arm": {
        "against": ["bar.bottom", f"base:F{k}"], "angle": 5}}})  # fmt: skip
    assert unit._live_calls()[8].args["joints"]["arm"]["against"][1] == "base:slab.top"
    ok(unit, "undo")
    ok(unit, "rename", part="arm", to="lever")
    ok(unit, "rename", feature="pin", to="axle")
    args = unit._live_calls()[8].args
    assert args["parts"] == ["lever", "base"]
    assert args["joints"]["lever"]["axis"] == ["bore.side", "base:axle.side"]
    assert unit._live_calls()[10].args["values"] == {"lever": {"angle": 60}} and boxes(unit) == was
    ok(unit, "save_model", name="two")
    other = CadToolbox(workdir=tmp_path / "w", named=True, relations=True, assembly=True)
    FileTools(other, tmp_path)
    ok(other, "load_model", name="two")
    assert boxes(other) == was
    drawn, nodes = ViewerClient._instances(unit)
    assert [d["name"] for d in drawn] == ["unit_1:base", "unit_1:lever", "unit_2:base",
                                          "unit_2:lever"]  # fmt: skip
    assert [(n["name"], n["on"]) for n in nodes[:3]] == [
        ("unit_1", None), ("unit_1:base", "unit_1"), ("unit_1:lever", "unit_1:base")]  # fmt: skip


def test_refused(unit):
    g = {"name": "g", "parts": ["arm", "base", "block"]}
    assert "not in the group" in no(unit, "create_group", name="g", parts=["base", "block"],
                                    joints={"arm": PIN})  # fmt: skip
    assert "another part of the group" in no(unit, "create_group", **g, joints={"arm": {
        "type": "fixed", "against": ["bar.bottom", "unit_1:base:slab.top"]}})  # fmt: skip
    assert "hang on each other" in no(unit, "create_group", **g, joints={
        "arm": {"type": "fixed", "against": ["bar.bottom", "block:cube.top"]},
        "block": {"type": "fixed", "against": ["cube.bottom", "arm:bar.top"]}})  # fmt: skip
    assert "'axis' is missing" in no(unit, "create_group", **g, joints={
        "arm": {"type": "revolute", "against": ["bar.bottom", "base:slab.top"]}})  # fmt: skip
    assert "type" in no(unit, "create_group", **g, joints={"arm": {"against": ["a", "base:b"]}})
    assert "no joint 'base'" in no(unit, "add_instance", part="unit", values={"base": {"angle": 1}})
    assert "does not free" in no(unit, "add_instance", part="unit", values={"arm": {"slide": 1}})
    assert "outside its limits" in no(unit, "add_instance", part="unit",
                                      values={"arm": {"angle": 121}})  # fmt: skip
    assert "nothing moves inside" in no(unit, "add_instance", part="block",
                                        values={"arm": {"angle": 1}})  # fmt: skip
    assert "cannot hang by it" in no(unit, "add_instance", part="unit", joint={
        "type": "fixed", "against": ["arm:bar.top", "unit_1:base:slab.bottom"]})  # fmt: skip
    assert "can move apart" in no(unit, "add_instance", part="arm", joint={
        "type": "revolute", "against": ["bar.bottom", "unit_1:arm:bar.top"],
        "axis": ["bore.side", "unit_1:base:pin.side"]})  # fmt: skip


def test_measure_between_instances(unit):
    r = ok(unit, "measure", a="unit_1:base:slab.right", b="unit_2:base:slab.left")
    assert r["parallel_plane_gap"] == 100 and r["angle_deg"] == 180
    r = ok(unit, "measure", a="unit_1:base:pin.side", b="unit_2:base:pin.side")
    assert r["axes"] == {"distance": 200, "angle_deg": 0} and r["min_distance"] == 190
    r = ok(unit, "measure", a="unit_1:arm:bar.right", b="unit_2:arm:bar.right")
    assert r["angle_deg"] == 60
    assert ok(unit, "measure", a="unit_1", b="unit_2")["min_distance"] > 50
    assert ok(unit, "measure", a="unit_1:arm", b=[0, 0, 0])["min_distance"] >= 10
    ok(unit, "edit_step", step=9, params={"values": {"arm": {"angle": 90}}})
    r = ok(unit, "measure", a="unit_1:arm", b="unit_1:base")
    assert r["min_distance"] == 0 and r["overlap_volume"] > 100
    said = no(unit, "measure", a="unit_1", b="base")
    assert "not the same space" in said
    assert "which part of 'unit_1'" in no(unit, "measure", a="unit_1:slab.top", b="unit_2")
    assert ok(unit, "measure", a="arm", b="base")["min_distance"] > 0  # the workshop, as before


def test_an_old_group_still_works(tb):  # noqa: F811
    """Saved before the inner joints: no `joints` in the call."""
    ok(tb, "create_group", name="pair", parts=["arm", "block"])
    assert "joints" not in tb._live_calls()[9].args
    ok(tb, "add_instance", part="pair")
    assert "inner_joints" not in ok(tb, "get_assembly")["instances"][1]
