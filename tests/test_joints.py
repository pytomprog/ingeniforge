"""Joints that move: revolute, slider, cylindrical, their stops and collisions."""

import pytest
from test_assembly import boxes, no, ok

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    """A base with a round pin and a post, an arm with a bore, a small block."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    ok(tb, "extrude_rectangle", part="base", mode="new", name="slab", base_center=[0, 0, 0],
       direction="+Z", size={"x": 100, "y": 100}, distance=10)  # fmt: skip
    ok(tb, "extrude_circle", part="base", mode="add", name="pin", on_face="slab.top",
       base_center=[0, 0, 10], radius=5, distance=30)  # fmt: skip
    ok(tb, "extrude_rectangle", part="base", mode="add", name="post", on_face="slab.top",
       base_center=[0, 40, 10], size={"x": 10, "y": 10}, distance=30)  # fmt: skip
    ok(tb, "extrude_rectangle", part="arm", mode="new", name="bar", base_center=[220, 0, 0],
       direction="+Z", size={"x": 60, "y": 10}, distance=8)  # fmt: skip
    ok(tb, "extrude_circle", part="arm", mode="add", name="eye", base_center=[200, 0, 0],
       direction="+Z", radius=8, distance=8)  # fmt: skip
    ok(tb, "hole", part="arm", name="bore", entry_point=[200, 0, 8], direction="-Z",
       diameter=10, through=True)  # fmt: skip
    ok(tb, "extrude_rectangle", part="block", mode="new", name="cube", base_center=[0, 200, 0],
       direction="+Z", size={"x": 6, "y": 6}, distance=6)  # fmt: skip
    ok(tb, "add_instance", part="base")
    return tb


def on_pin(kind, **more):
    return {"type": kind, "against": ["bar.bottom", "base_1:slab.top"],
            "axis": ["bore.side", "base_1:pin.side"], **more}  # fmt: skip


def joint(tb, **change):
    return ok(tb, "edit_step", step=9, params={"joint": change})


def test_revolute_turns_about_its_axis(tb):
    r = ok(tb, "add_instance", part="arm", joint=on_pin("revolute", limits={"angle": [-60, 60]}))
    assert r["placed"]["free"] == {"angle": {"value": 0, "limits": [-60, 60]}}
    assert "overlaps" not in r["placed"]
    assert boxes(tb)["arm_1"] == pytest.approx([-10, -8, 10, 50, 8, 18], abs=1e-4)
    arm = tb.session.get("arm")
    joint(tb, angle=30)
    b = boxes(tb)["arm_1"]
    assert b[4] == pytest.approx(50 / 2 + 5 * 3**0.5 / 2, abs=1e-4)  # end of the bar, at 30 deg
    assert b[2::3] == pytest.approx([10, 18], abs=1e-4)
    assert tb.session.get("arm") is arm
    assert "outside its limits" in no(tb, "edit_step", step=9, params={"joint": {"angle": 61}})
    joint(tb, limits={"angle": None}, angle=-90)
    assert boxes(tb)["arm_1"][1] == pytest.approx(-50, abs=1e-4)


def test_what_it_carries_moves_with_it(tb):
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    r = ok(tb, "add_instance", part="block",
           joint={"type": "fixed", "against": ["cube.bottom", "arm_1:bar.right"]})  # fmt: skip
    assert r["placed"]["bbox"]["min"] == pytest.approx([50, -3, 11], abs=1e-4)
    joint(tb, angle=90)
    assert boxes(tb)["block_1"] == pytest.approx([-3, 50, 11, 3, 56, 17], abs=1e-4)


def test_slider_on_an_axis_and_cylindrical(tb):
    ok(tb, "add_instance", part="arm", joint=on_pin("slider", offset=5, limits={"offset": [0, 22]}))
    assert boxes(tb)["arm_1"][2::3] == pytest.approx([15, 23], abs=1e-4)
    free = ok(tb, "get_assembly")["instances"][1]["free"]
    assert free == {"offset": {"value": 5, "limits": [0, 22]}}
    joint(tb, type="cylindrical", angle=-90, offset=20)
    assert boxes(tb)["arm_1"] == pytest.approx([-8, -50, 30, 8, 10, 38], abs=1e-4)
    assert set(ok(tb, "get_assembly")["instances"][1]["free"]) == {"angle", "offset"}


def test_slider_on_flat_faces(tb):
    drawer = {"type": "slider", "against": ["cube.bottom", "base_1:slab.top"], "direction": "-X",
              "slide": 20, "limits": {"slide": [10, 40]}}  # fmt: skip
    ok(tb, "add_instance", part="block", joint=drawer)
    assert boxes(tb)["block_1"] == pytest.approx([-23, -3, 10, -17, 3, 16], abs=1e-4)
    # The direction belongs to the part that carries: the base turns, the motion too.
    ok(tb, "edit_step", step=8, params={"rotation": {"axis": "Z", "angle": 90}})
    assert boxes(tb)["block_1"] == pytest.approx([-3, -23, 10, 3, -17, 16], abs=1e-4)


REFUSED = [
    (on_pin("revolute", axis=None), "'axis' is missing"),
    (on_pin("slider", direction="+X"), "either 'axis' or 'direction'"),
    (on_pin("slider", axis=None), "either 'axis' or 'direction'"),
    (on_pin("slider", axis=None, direction="+Z"), "is not in the plane"),
    (on_pin("revolute", slide=3), "are for a slider"),
    (on_pin("revolute", limits={"offset": [0, 5]}), "does not free its ['offset']"),
    (on_pin("revolute", limits={"angle": [5, -5]}), "Bad limits"),
    (on_pin("revolute", angle=50, limits={"angle": [0, 40]}), "outside its limits"),
    (on_pin("fixed", limits={"angle": [0, 40]}), "does not free"),
]


@pytest.mark.parametrize("wrong,said", REFUSED)
def test_refused_joints(tb, wrong, said):
    wrong = {k: v for k, v in wrong.items() if v is not None}
    assert said in no(tb, "add_instance", part="arm", joint=wrong)


def test_collisions_on_the_way(tb):
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    before = tb.session.history
    r = ok(tb, "check_motion", instance="arm_1", steps=24)
    assert not r["free_everywhere"] and r["range"] == [0, 360] and len(r["collisions"]) == 1
    (hit,) = r["collisions"]
    assert hit["instances"] == ["arm_1", "base_1"]
    (zone,) = hit["where"]
    # The post is at Y from 35 to 45, 10 mm wide like the bar: they meet around 90 degrees.
    assert zone["from"] + zone["to"] == pytest.approx(180, abs=0.3)
    # First contact: the side of the bar reaches the near corner (5, 35) of the post.
    import math

    first = math.degrees(math.atan2(35, 5) - math.asin(5 / math.hypot(5, 35)))
    assert zone["from"] == pytest.approx(first, abs=0.2)
    assert tb.session.history == before
    assert ok(tb, "check_motion", instance="arm_1", range=[-60, 60], steps=12)["free_everywhere"]


def test_a_carried_part_can_be_the_one_that_collides(tb):
    ok(tb, "add_instance", part="arm", joint=on_pin("cylindrical", offset=31))
    ok(tb, "add_instance", part="block", joint={
        "type": "fixed", "against": ["cube.bottom", "arm_1:bar.bottom"], "offset": 2})  # fmt: skip
    r = ok(tb, "check_motion", instance="arm_1", motion="angle", range=[0, 180], steps=18)
    assert r["free_everywhere"] and r["moves"] == ["arm_1", "block_1"]
    r = ok(tb, "check_motion", instance="arm_1", motion="offset", range=[0, 31], steps=10)
    assert [c["instances"] for c in r["collisions"]] == [["block_1", "base_1"]]
    assert r["collisions"][0]["where"][0]["to"] == pytest.approx(8, abs=0.1)


def test_motion_needs_something_that_moves(tb):
    assert "no joint" in no(tb, "check_motion", instance="base_1")
    ok(tb, "add_instance", part="arm", joint=on_pin("cylindrical"))
    assert "two ways" in no(tb, "check_motion", instance="arm_1")
    assert "has no limits" in no(tb, "check_motion", instance="arm_1", motion="offset")
    assert "No instance" in no(tb, "check_motion", instance="arm")
    joint(tb, limits={"angle": [0, 45]})
    said = no(tb, "check_motion", instance="arm_1", motion="angle", range=[0, 90])
    assert "beyond the limits" in said


def test_overlap_is_said_when_placing(tb):
    r = ok(tb, "add_instance", part="arm", joint=on_pin("revolute", angle=90))
    assert r["placed"]["overlaps"]["base_1"] > 100


def test_render_of_the_assembly(tb):
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    r = ok(tb, "render", assembly=True, views=["iso", "top"])
    assert r["instances"] == ["base_1", "arm_1"] and len(r["images"]) == 2
    assert "not both" in no(tb, "render", assembly=True, part="arm")
