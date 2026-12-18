"""Groups: parts placed together, kept as they are in the workshop."""

import pytest
from build123d import import_step
from test_assembly import boxes, no, ok

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.viewer.client import ViewerClient


@pytest.fixture
def tb(tmp_path):
    """A motor, its support drawn from the motor's face, and a floor."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    ok(tb, "extrude_circle", part="motor", mode="new", name="can", base_center=[0, 0, 10],
       direction="+Z", radius=10, distance=30)  # fmt: skip
    ok(tb, "extrude_rectangle", part="support", mode="new", name="foot",
       on_face="motor:can.bottom", base_center=[0, 0, 10], size={"x": 40, "y": 40},
       distance=10)  # fmt: skip
    ok(tb, "extrude_rectangle", part="floor", mode="new", name="slab", base_center=[0, 0, -100],
       direction="-Z", size={"x": 200, "y": 100}, distance=5)  # fmt: skip
    return tb


def grouped(tb):
    ok(tb, "create_group", name="drive", parts=["motor", "support"])
    ok(tb, "add_instance", part="floor")
    for x in (-50, 50):
        ok(tb, "add_instance", part="drive", joint={
            "type": "slider", "against": ["support:foot.bottom", "floor_1:slab.top"],
            "direction": "+X", "slide": x})  # fmt: skip
    return tb


def test_a_group_is_placed_twice_and_stays_together(tb):
    grouped(tb)
    r = ok(tb, "get_assembly")
    assert r["quantities"] == {"floor": 1, "motor": 2, "support": 2}
    assert r["groups"] == {"drive": {"parts": ["motor", "support"], "quantity": 2}}
    assert r["contacts"] == [["floor_1", "drive_1"], ["floor_1", "drive_2"]] and not r["overlaps"]
    bodies = tb._instance_bodies(tb._assembly())
    for b in (bodies["drive_1"], bodies["drive_2"]):
        assert b["motor"].distance_to(b["support"]) == pytest.approx(0, abs=1e-6)
    b = boxes(tb)
    assert b["drive_1"][0::3] == pytest.approx([-70, -30], abs=1e-4)
    assert b["drive_2"][0::3] == pytest.approx([30, 70], abs=1e-4)


def test_the_support_follows_its_motor_in_every_instance(tb):
    grouped(tb)
    ok(tb, "edit_step", step=1, params={"base_center": [0, 0, 25], "radius": 14})
    for b in list(tb._instance_bodies(tb._assembly()).values())[1:]:
        assert b["motor"].distance_to(b["support"]) == pytest.approx(0, abs=1e-6)
        assert pytest.approx(28, abs=1e-3) == b["motor"].bounding_box().size.X


def test_an_instance_on_a_part_of_a_group(tb):
    grouped(tb)
    r = ok(tb, "add_instance", part="motor", name="extra", joint={
        "type": "revolute", "against": ["can.bottom", "drive_1:motor:can.top"],
        "axis": ["can.side", "drive_1:motor:can.side"]})  # fmt: skip
    assert "overlaps" not in r["placed"]
    assert ok(tb, "get_assembly")["quantities"]["motor"] == 3
    said = no(tb, "add_instance", part="motor", joint={
        "type": "fixed", "against": ["can.bottom", "drive_1:can.top"]})  # fmt: skip
    assert "which part of the group 'drive'" in said and "support" in said


def test_ids_rename_undo_save_and_parts_of_the_group(tb, tmp_path):
    FileTools(tb, tmp_path)
    grouped(tb)
    was = boxes(tb)
    k = tb._names("support").face_names.index("foot.bottom")
    ok(tb, "edit_step", step=6, params={"joint": {
        "against": [f"support:F{k}", "floor_1:slab.top"], "angle": 0}})  # fmt: skip
    assert tb._live_calls()[6].args["joint"]["against"][0] == "support:foot.bottom"
    ok(tb, "rename", part="support", to="bracket")
    ok(tb, "rename", feature="foot", to="base")
    assert boxes(tb) == was
    ok(tb, "save_model", name="two")
    other = CadToolbox(workdir=tmp_path / "w", named=True, relations=True, assembly=True)
    FileTools(other, tmp_path)
    ok(other, "load_model", name="two")
    assert boxes(other) == was
    ok(tb, "edit_step", step=4, params={"parts": ["bracket", "motor", "floor"]})
    assert ok(tb, "get_assembly")["quantities"]["floor"] == 3
    ok(tb, "undo")
    assert boxes(tb) == was


def test_export_and_view(tb, tmp_path):
    FileTools(tb, tmp_path)
    grouped(tb)
    ok(tb, "export_model", name="all", formats=["step"], assembly=True)
    back = import_step(tmp_path / "exports" / "all.step")
    assert len(back.solids()) == 5
    drive = next(c for c in back.children if c.label == "drive_2")
    assert sorted(c.label for c in drive.children) == ["motor", "support"]
    rows, _ = ViewerClient._instances(tb)
    assert [r["name"] for r in rows] == ["floor_1", "drive_1:motor", "drive_1:support",
                                         "drive_2:motor", "drive_2:support"]  # fmt: skip


def test_refused(tb):
    assert "No part named" in no(tb, "create_group", name="g", parts=["motor", "nut"])
    assert "twice" in no(tb, "create_group", name="g", parts=["motor", "motor"])
    assert "name of a part" in no(tb, "create_group", name="motor", parts=["motor", "floor"])
    grouped(tb)
    assert "name of a group" in no(tb, "create_group", name="drive", parts=["motor", "floor"])
    assert "name of a group" in no(tb, "add_instance", part="motor", name="drive")
    assert "'drive'" in no(tb, "delete_part", part="motor")
    assert "already used" in no(tb, "rename", part="motor", to="drive")
    assert "name of a group" in no(tb, "extrude_circle", part="drive", mode="new",
        base_center=[0, 0, 500], direction="+Z", radius=3, distance=3)  # fmt: skip


def test_collision_of_a_group(tb):
    grouped(tb)
    r = ok(tb, "check_motion", instance="drive_1", range=[-50, 50], steps=20)
    (hit,) = r["collisions"]
    assert hit["instances"] == ["drive_1", "drive_2"]
    assert hit["where"][0]["from"] == pytest.approx(10, abs=0.1)  # 40 mm wide, the other at 50
