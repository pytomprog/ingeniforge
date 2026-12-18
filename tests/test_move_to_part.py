"""move_to_part: separate features from a part without redrawing them."""

import pytest
from test_assembly import no, ok

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    """As in a user's trial: a motor with its shaft, and an arm drawn from the shaft."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    ok(tb, "extrude_rectangle", part="motor", mode="new", name="can", base_center=[0, 0, 0],
       direction="-Z", size={"x": 40, "y": 40}, distance=40)  # fmt: skip
    ok(tb, "extrude_circle", part="motor", mode="add", name="boss", on_face="can.top",
       at={"centered_on": ["can.left", "can.right"]}, base_center=[0, 0, 0], radius=11,
       distance=2)  # fmt: skip
    ok(tb, "extrude_circle", part="motor", mode="add", name="shaft", on_face="boss.top",
       at={"coaxial_with": "boss.side"}, radius=2.5, distance=22)  # fmt: skip
    ok(tb, "extrude_rectangle", part="motor", mode="cut", name="flat", on_face="shaft.top",
       distance=20, size={"x": 1, "y": 4},
       at={"coaxial_with": "shaft.side", "offset": [-2.5, 0, 0]})  # fmt: skip
    ok(tb, "extrude_rectangle", part="arm", mode="new", name="bar", base_center=[20, 0, 10],
       direction="+Z", size={"x": 60, "y": 10}, distance=5)  # fmt: skip
    ok(tb, "hole", part="arm", name="bore", on_face="bar.top", diameter=5, through=True,
       at={"coaxial_with": "motor:shaft.side"})  # fmt: skip
    ok(tb, "chamfer", part="motor", name="tip", edges=["shaft.top/shaft.side"], distance=0.3)
    ok(tb, "fillet", part="motor", name="round", edges=["can.left/can.front"], radius=3)
    return tb


def volume(tb, part):
    return sum(s.volume for s in tb.session.get(part).solids())


def test_the_shaft_becomes_a_part(tb):
    whole, arm = volume(tb, "motor"), tb.session.get("arm").bounding_box()
    r = ok(tb, "move_to_part", steps=[3, 4, 7], to="shaft_part")
    assert r["from"] == "motor" and set(r["parts"]) == {"motor", "shaft_part"}
    assert volume(tb, "motor") + volume(tb, "shaft_part") == pytest.approx(whole, abs=1e-3)
    live = tb._live_calls()
    assert live[3].args["mode"] == "new" and live[3].args["on_face"] == "motor:boss.top"
    assert live[3].args["at"] == {"coaxial_with": "motor:boss.side"}
    assert live[4].args["on_face"] == "shaft.top"  # moved with it: no prefix
    assert live[6].args["at"] == {"coaxial_with": "shaft_part:shaft.side"}  # the arm follows
    assert pytest.approx(arm.max.X) == tb.session.get("arm").bounding_box().max.X
    # Everything is still linked: a taller boss carries the shaft.
    ok(tb, "edit_step", step=2, params={"distance": 5})
    assert pytest.approx(5, abs=1e-3) == tb.session.get("shaft_part").bounding_box().min.Z


def test_undo_and_back_again(tb):
    before = tb.session.get("motor")
    ok(tb, "move_to_part", steps=[3, 4, 7], to="axle")
    ok(tb, "undo")
    assert tb.session.get("motor") is before and "axle" not in tb.session.names


def test_into_a_part_that_exists(tb):
    ok(tb, "extrude_circle", part="arm", mode="add", name="knob", on_face="bar.top",
       base_center=[45, 0, 15], radius=3, distance=4)  # fmt: skip
    ok(tb, "extrude_circle", part="motor", mode="add", name="stub", on_face="can.bottom",
       base_center=[0, 0, -40], radius=3, distance=4)  # fmt: skip
    ok(tb, "move_to_part", steps=[10], to="arm")
    assert len(tb.session.get("arm").solids()) == 2  # said by the warnings of the step
    assert "stub.side" in tb._names("arm").face_names


def test_refused(tb):
    assert "adds no material" in no(tb, "move_to_part", steps=[4, 7], to="axle")
    assert "several parts" in no(tb, "move_to_part", steps=[3, 5], to="axle")
    assert "starts the part" in no(tb, "move_to_part", steps=[5], to="motor")
    assert "already on" in no(tb, "move_to_part", steps=[3], to="motor")
    assert "made at step 5" in no(tb, "move_to_part", steps=[3], to="arm")
    # The chamfer of the shaft would stay on the motor, without its edge.
    assert "step 7" in no(tb, "move_to_part", steps=[3, 4], to="axle")
    ok(tb, "add_instance", part="motor")
    assert "not a feature" in no(tb, "move_to_part", steps=[9], to="axle")
    said = no(tb, "edit_step", step=3, params={"part": "axle"})
    assert "move_to_part" in said


def test_a_plane_cut_in_two_is_still_a_plane(tb):
    """A user's trial: a ring groove left two pieces of boss.top, and the joint was refused."""
    ok(tb, "move_to_part", steps=[3, 4, 7], to="axle")
    ok(tb, "create_sketch", name="groove", plane="XY", offset=2, contours=[
        {"name": "o", "circle": {"radius": 5.5}},
        {"name": "i", "hollow": True, "circle": {"radius": 4}}])  # fmt: skip
    ok(tb, "extrude_sketch", part="motor", mode="cut", name="ring", sketch="groove",
       side="negative", distance=0.8)  # fmt: skip
    ok(tb, "add_instance", part="motor")
    r = ok(tb, "add_instance", part="axle", joint={
        "type": "revolute", "against": ["shaft.bottom", "motor_1:boss.top"],
        "axis": ["shaft.side", "motor_1:boss.side"]})  # fmt: skip
    assert r["placed"]["displacement"] == pytest.approx([0, 0, 0], abs=1e-6)


def test_faces_on_several_planes_are_named_with_their_place(tb):
    ok(tb, "linear_pattern", part="motor", name="steps_", feature_step=2, direction="+X",
       count=2, spacing=9)  # fmt: skip
    ok(tb, "add_instance", part="motor")
    said = no(tb, "add_instance", part="arm", joint={
        "type": "fixed", "against": ["bar.bottom", "motor_1:can.*"]})  # fmt: skip
    assert "several faces" in said and "centered at" in said
