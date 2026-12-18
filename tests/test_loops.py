"""Loops of joints, linked motions, ball, planar and screw joints."""

import json
import math

import pytest
from test_assembly import no, ok

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True)


PARTS = {"piston": "block", "one": "crank", "two": "crank", "rack": "crank", "nut": "crank",
         "tile": "crank"}  # fmt: skip


def face(instance, name):
    """'rod_1', 'b.side' -> 'rod_b.side': a feature has one name in the whole model."""
    return f"{PARTS.get(instance, instance.removesuffix('_1'))}_{name}"


def bar(tb, part, length, z=0):
    """A link along X: a hole at each end, `length` apart."""
    ok(tb, "extrude_rectangle", part=part, mode="new", name=f"{part}_body",
       direction="+Z", distance=4, base_center=[0, 0, z],
       size={"x": f"{length} + 10", "y": 8})  # fmt: skip
    for name, side in (("a", "-"), ("b", "")):
        ok(tb, "hole", part=part, name=f"{part}_{name}", diameter=4, through=True, direction="-Z",
           entry_point=[f"{side}({length}) / 2", 0, z + 4])  # fmt: skip


def base(tb, length=60, rail=False):
    """A ground plate with two pins, `length` apart."""
    ok(tb, "extrude_rectangle", part="base", mode="new", name="plate", direction="+Z", distance=5,
       base_center=[0, 0, -5], size={"x": 400, "y": 200})  # fmt: skip
    for name, x in (("p", 0), ("q", length)):
        ok(tb, "hole", part="base", name=name, diameter=4, through=True, direction="-Z",
           entry_point=[x, 0, 0])  # fmt: skip
    ok(tb, "add_instance", part="base", name="ground")


def pin(own, other, kind="revolute", **more):
    """'rod:a' turns on 'crank_1:b'."""
    (part, a), (inst, b) = own.split(":"), other.split(":")
    top, hole = ("plate.top", b) if inst in ("ground", "base") else (
        face(inst, "body.top"), face(inst, b))  # fmt: skip
    return {"type": kind, "against": [face(part, "body.bottom"), f"{inst}:{top}"],
            "axis": [face(part, f"{a}.side"), f"{inst}:{hole}.side"], **more}  # fmt: skip


def close(tb, a, b, **more):
    """Last pin, between two bars: 'rod_1:b', 'rocker_1:b'."""
    (i, h), (j, k) = a.split(":"), b.split(":")
    joint = {"type": "revolute",
             "against": [f"{i}:{face(i, 'body.bottom')}", f"{j}:{face(j, 'body.top')}"],
             "axis": [f"{i}:{face(i, h)}.side", f"{j}:{face(j, k)}.side"],
             **more.pop("joint", {})}  # fmt: skip
    return {"joint": joint, **more}


def values(tb):
    out = {}
    for r in ok(tb, "get_assembly")["instances"]:
        for k, v in r.get("free", {}).items():
            out[r["name"]] = v["value"]
            assert k
    return out


def four_bars(tb, crank=20, rod=60, rocker=50, ground=60, **start):
    base(tb, ground)
    bar(tb, "crank", crank)
    bar(tb, "rod", rod)
    bar(tb, "rocker", rocker)
    ok(tb, "add_instance", part="crank", name="crank_1",
       joint=pin("crank:a", "ground:p", angle=start.get("crank_1", 0)))  # fmt: skip
    ok(tb, "add_instance", part="rocker", name="rocker_1",
       joint=pin("rocker:a", "ground:q", angle=start.get("rocker_1", 60)))  # fmt: skip
    ok(tb, "add_instance", part="rod", name="rod_1",
       joint=pin("rod:a", "crank_1:b", angle=start.get("rod_1", 0)))  # fmt: skip


def step_of(tb, name):
    return next(s for s, c in tb._live_calls().items() if c.args.get("name") == name)


def turn_to(tb, name, angle):
    return tb.call("edit_step", {"step": step_of(tb, name), "params": {"joint": {"angle": angle}}})


def gap(tb, a, b):
    def ref(x):
        inst, _, hole = x.rpartition(":")
        return f"{inst}:{face(inst.rpartition(':')[2], hole)}.side"

    return ok(tb, "measure", a=ref(a), b=ref(b))["axes"]["distance"]


def test_four_bars_turn_together(tb):
    four_bars(tb)
    out = ok(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b"))
    link = out["links"][0]
    assert link["set"] == ["crank_1 angle"] and link["found"] == ["rocker_1 angle", "rod_1 angle"]
    assert link["closes"] == ["rod_1", "rocker_1"]
    for angle in (40, 130, 220, 310, 360):
        assert turn_to(tb, "crank_1", angle)["ok"]
        assert gap(tb, "rod_1:b", "rocker_1:b") < 1e-4
        # law of cosines, always on the same side
        d = math.sqrt(20**2 + 60**2 - 2 * 20 * 60 * math.cos(math.radians(angle)))
        aside = math.atan2(
            -20 * math.sin(math.radians(angle)), 60 - 20 * math.cos(math.radians(angle))
        )
        top = math.acos((50**2 + d**2 - 60**2) / (2 * 50 * d))
        assert values(tb)["rocker_1"] == pytest.approx(
            math.degrees(math.pi + aside - top), abs=2e-3
        )
    assert values(tb)["crank_1"] == 360


def test_the_other_side_is_chosen_by_the_angle_given(tb):
    four_bars(tb)
    ok(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b"))
    up = values(tb)["rocker_1"]
    turn_to(tb, "rocker_1", -60)
    assert values(tb)["rocker_1"] == pytest.approx(-up, abs=1e-3)
    ok(tb, "undo")
    assert values(tb)["rocker_1"] == pytest.approx(up, abs=1e-3)


def test_positions_that_cannot_be(tb):
    four_bars(tb, crank=60, rod=40, crank_1=50)
    ok(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b"))
    was = values(tb)
    out = turn_to(tb, "crank_1", 150)
    assert not out["ok"] and "crank_1 angle = 150" in out["error"]
    assert "97.18" in out["hint"]  # acos(-1/8)
    assert values(tb) == was
    out = ok(tb, "check_motion", instance="crank_1")
    assert out["range"][1] == pytest.approx(97.18, abs=0.02)
    assert "cannot_go_beyond" in out and sorted(out["moves_with_it"]) == [
        "rocker_1 angle",
        "rod_1 angle",
    ]


def test_a_loop_that_asks_too_much(tb):
    four_bars(tb)
    said = no(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b", joint={"offset": 3}))
    assert "whatever the position" in said and "3 mm" in said and "cylindrical" in said
    ok(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b", joint={"type": "cylindrical"}))
    assert "does not move by itself" in no(tb, "link_motions", driver="ground", follower="rod_1")
    said = no(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b", joint={"angle": 10}))
    assert "found" in said
    said = no(tb, "add_joint", **close(tb, "rod:b", "rocker_1:b"))
    assert "is not a face of an instance" in said


def test_driver_limits_and_a_rigid_loop(tb):
    four_bars(tb, rocker_1=110)
    ok(tb, "add_joint", **close(tb, "rod_1:b", "rocker_1:b", driver="rocker_1"))
    assert values(tb)["rocker_1"] == 110
    assert turn_to(tb, "rocker_1", 100)["ok"]
    assert values(tb)["rocker_1"] == 100
    ok(tb, "edit_step", step=step_of(tb, "link_1"), params={"driver": None})
    ok(
        tb,
        "edit_step",
        step=step_of(tb, "rocker_1"),
        params={"joint": {"limits": {"angle": [90, 120]}}},
    )
    out = turn_to(tb, "crank_1", 180)
    assert not out["ok"] and "beyond its limits [90, 120]" in out["error"]
    # a second bar between the same two makes a triangle
    ok(tb, "edit_step", step=step_of(tb, "rocker_1"), params={"joint": {"limits": None}})
    bar(tb, "brace", 45)
    ok(tb, "add_instance", part="brace", name="brace_1", joint=pin("brace:a", "ground:p", angle=20))
    out = ok(tb, "add_joint", joint={"type": "cylindrical",
             "against": ["brace_1:brace_body.bottom", "rocker_1:rocker_body.top"],
             "axis": ["brace_1:brace_b.side", "rocker_1:rocker_b.side"]})  # fmt: skip
    assert "rigid" in out["links"][-1].get("note", "") or out["links"][-1]["set"] == []


def piston(tb, **limits):
    """Crank 20, rod 70, a block that slides along X on the plate."""
    ok(tb, "set_parameters", set={"crank.r": 20, "rod.l": 70, "turn": {"value": 0, "unit": "deg"}})
    base(tb)
    bar(tb, "crank", "crank.r")
    bar(tb, "rod", "rod.l")
    ok(tb, "extrude_rectangle", part="block", mode="new", name="block_body",
       direction="+Z", distance=4, base_center=[0, 0, 0], size={"x": 20, "y": 20})  # fmt: skip
    ok(tb, "hole", part="block", name="block_a", entry_point=[0, 0, 4], direction="-Z", diameter=4,
       through=True)  # fmt: skip
    ok(tb, "add_instance", part="crank", name="crank_1", joint=pin("crank:a", "ground:p"))
    ok(tb, "add_instance", part="rod", name="rod_1", joint=pin("rod:a", "crank_1:b"))
    ok(tb, "add_instance", part="block", name="piston",
       joint={"type": "slider", "against": ["block_body.bottom", "ground:plate.top"],
              "direction": "+X", "slide": 80, **limits})  # fmt: skip
    ok(tb, "add_joint", **close(tb, "rod_1:b", "piston:a"))


def reach(angle, r=20, l=70):  # noqa: E741
    a = math.radians(angle)
    return r * math.cos(a) + math.sqrt(l**2 - (r * math.sin(a)) ** 2)


def test_crank_and_slider_with_parameters(tb):
    piston(tb)
    assert values(tb)["piston"] == pytest.approx(90, abs=1e-3)
    for angle in (90, 180, 300):
        turn_to(tb, "crank_1", angle)
        assert values(tb)["piston"] == pytest.approx(reach(angle), abs=1e-3)
    ok(tb, "edit_step", step=step_of(tb, "crank_1"), params={"joint": {"angle": "turn"}})
    out = ok(tb, "set_parameters", set={"turn": 60, "crank.r": 25})
    assert out["found"]["piston"]["slide"] == pytest.approx(reach(60, 25), abs=1e-3)
    assert "With crank_1 angle = 60" in no(tb, "set_parameters", set={"rod.l": 10})
    assert values(tb)["piston"] == pytest.approx(reach(60, 25), abs=1e-3)


def test_collisions_all_along_a_loop(tb):
    piston(tb)
    ok(tb, "extrude_rectangle", part="wall", mode="new", name="w", direction="+Z", distance=20,
       base_center=[95, 0, 0], size={"x": 10, "y": 30})  # fmt: skip
    ok(tb, "add_instance", part="wall", name="wall_1")
    out = ok(tb, "check_motion", instance="crank_1", range=[0, 180], steps=18)
    hit = next(c for c in out["collisions"] if set(c["instances"]) == {"piston", "wall_1"})
    to = hit["where"][0]["to"]  # the block is 20 long: free when its middle is before 80
    assert reach(to) == pytest.approx(80, abs=0.1)
    assert "found from the others" in no(tb, "check_motion", instance="piston")
    with pytest.raises(CadError):
        tb.move_instances({"piston": {"slide": 70}})
    hits = tb.move_instances({"crank_1": {"angle": 90}})
    assert ["piston", "wall_1"] not in hits
    assert values(tb)["piston"] == pytest.approx(reach(90), abs=1e-3)


def test_undo_delete_save_and_load(tb, tmp_path):
    from ingeniforge.mcp_server.files import FileTools

    FileTools(tb, tmp_path / "out")
    piston(tb)
    turn_to(tb, "crank_1", 100)
    ok(tb, "save_model", name="m")
    was = values(tb)
    ok(tb, "load_model", name="m", replace=True)
    assert values(tb) == pytest.approx(was, abs=1e-3)
    ok(tb, "rename", part="rod", to="link")
    assert values(tb) == pytest.approx(was, abs=1e-3)
    said = tb.call("delete_step", {"steps": [step_of(tb, "piston")]})
    assert not said["ok"] and "add_joint" in said["error"]
    ok(tb, "delete_step", steps=[step_of(tb, "link_1")])
    assert "links" not in ok(tb, "get_assembly")
    ok(tb, "undo")
    assert values(tb) == pytest.approx(was, abs=1e-3)


def test_a_mechanism_in_a_group(tb):
    base(tb)
    for name, length in (("crank", 20), ("rod", 60), ("rocker", 50)):
        bar(tb, name, length)
    ok(tb, "delete_step", steps=[step_of(tb, "ground")])
    ok(tb, "create_group", name="unit", parts=["base", "crank", "rod", "rocker"],
       joints={"crank": pin("crank:a", "base:p"), "rocker": pin("rocker:a", "base:q", angle=60),
               "rod": pin("rod:a", "crank:b")},
       links=[close(tb, "rod:b", "rocker:b")])  # fmt: skip
    ok(tb, "add_instance", part="unit", name="one")
    ok(tb, "add_instance", part="unit", name="two", position=[0, 300, 0],
       values={"crank": {"angle": 90}})  # fmt: skip
    assert gap(tb, "one:rod:b", "one:rocker:b") < 1e-4
    assert gap(tb, "two:rod:b", "two:rocker:b") < 1e-4
    tb.move_instances({"one:crank": {"angle": 200}})
    assert gap(tb, "one:rod:b", "one:rocker:b") < 1e-4
    ok(tb, "check_motion", instance="two:crank", steps=12)
    ok(tb, "rename", part="rod", to="link")
    m = ok(tb, "measure", a="two:link:rod_b.side", b="two:rocker:rocker_b.side")
    assert m["axes"]["distance"] < 1e-4


# ---- linked motions ----
def two_wheels(tb, **second):
    base(tb)
    bar(tb, "crank", 20)
    ok(tb, "add_instance", part="crank", name="one", joint=pin("crank:a", "ground:p", angle=10))
    ok(tb, "add_instance", part="crank", name="two", joint=pin("crank:a", "ground:q", **second))


def test_gears(tb):
    two_wheels(tb, angle=50)
    ok(tb, "link_motions", driver="one", follower="two", ratio=-0.5)
    assert values(tb) == {"one": 10, "two": 50}  # meshed as they were
    turn_to(tb, "one", 730)
    assert values(tb)["two"] == pytest.approx(50 - 360)
    assert "already follows" in no(tb, "link_motions", driver="one", follower="two", ratio=-0.7)
    assert "one of" in no(tb, "link_motions", driver="one", follower="two")
    out = ok(tb, "check_motion", instance="one", steps=12)
    assert out["moves_with_it"] == ["two angle"]


def test_rack_and_cam(tb):
    piston_like = {"type": "slider", "against": ["crank_body.bottom", "ground:plate.top"],
                   "direction": "+X", "slide": 5, "limits": {"slide": [0, 50]}}  # fmt: skip
    two_wheels(tb)
    ok(tb, "add_instance", part="crank", name="rack", joint=piston_like)
    ok(tb, "link_motions", driver="one", follower="rack", per_turn=36)
    turn_to(tb, "one", 110)
    assert values(tb)["rack"] == pytest.approx(15)
    out = turn_to(tb, "one", 800)
    assert not out["ok"] and "beyond its limits" in out["error"]
    out = ok(tb, "check_motion", instance="one", range=[-200, 900], steps=12)
    assert out["range"] == pytest.approx([-40, 460], abs=0.1)
    ok(tb, "delete_step", steps=[step_of(tb, "link_1")])
    table = [[0, 0], [90, 12], [180, 12], [270, 0], [360, 0]]
    ok(tb, "link_motions", driver="one", follower="rack", table=table)
    for angle, high in ((90, 12), (135, 12), (315, 0), (405, 6)):
        turn_to(tb, "one", angle)
        assert values(tb)["rack"] == pytest.approx(high, abs=1e-3)
    assert "come back" in no(tb, "edit_step", step=step_of(tb, "link_1"),
                             params={"table": [[0, 0], [90, 12], [360, 5]]})  # fmt: skip


# ---- other joints ----
def test_screw(tb):
    base(tb)
    bar(tb, "crank", 20)
    ok(tb, "add_instance", part="crank", name="nut",
       joint=pin("crank:a", "ground:p", "screw", pitch=1.5, angle=720,
                 limits={"angle": [0, 3600]}))  # fmt: skip
    low = lambda: ok(tb, "get_assembly")["instances"][1]["bbox"]["min"][2]  # noqa: E731
    assert low() == pytest.approx(3)
    tb.move_instances({"nut": {"angle": 360}})
    assert low() == pytest.approx(1.5)
    assert "pitch" in no(
        tb, "add_instance", part="crank", joint=pin("crank:a", "ground:p", "screw")
    )


def test_planar(tb):
    base(tb)
    bar(tb, "crank", 20)
    ok(tb, "add_instance", part="crank", name="tile",
       joint={"type": "planar", "against": ["crank_body.bottom", "ground:plate.top"],
              "direction": "+X", "slide": 10, "across": 20, "angle": 90})  # fmt: skip
    box = ok(tb, "get_assembly")["instances"][1]["bbox"]
    assert box["size"] == pytest.approx([8, 30, 4], abs=1e-3)
    assert box["center"][:2] == pytest.approx([10, 20], abs=1e-3)
    tb.move_instances({"tile": {"angle": 0, "across": -5}})
    box = ok(tb, "get_assembly")["instances"][1]["bbox"]
    assert box["size"][0] == pytest.approx(30) and box["center"][1] == pytest.approx(-5)
    out = ok(tb, "check_motion", instance="tile", motion="angle", steps=4)
    assert out["free_everywhere"]


def ball(tb, part, length):
    """A rod along Z with a ball at its foot."""
    ok(tb, "revolve_profile", part=part, mode="new", name=f"{part}_ball", axis_point=[0, 0, 0],
       axis_direction="+Z",
       profile={"plane": "XZ", "start": [0, -5],
                "segments": [{"arc_to": [0, 5], "through": [5, 0]},
                             {"line_to": [0, -5]}]})  # fmt: skip
    ok(tb, "extrude_circle", part=part, mode="add", name=f"{part}_rod", base_center=[0, 0, 0],
       direction="+Z", radius=2, distance=length)  # fmt: skip


def socket(tb):
    """A block with a spherical hollow in its top, at 40 mm from the ground."""
    ok(tb, "extrude_rectangle", part="socket", mode="new", name="foot", base_center=[0, 0, 0],
       direction="+Z", distance=40, size={"x": 30, "y": 30})  # fmt: skip
    ok(tb, "revolve_profile", part="socket", mode="cut", name="hollow", axis_point=[0, 0, 0],
       axis_direction="+Z",
       profile={"plane": "XZ", "start": [0, 34],
                "segments": [{"arc_to": [0, 46], "through": [6, 40]},
                             {"line_to": [0, 34]}]})  # fmt: skip
    ok(tb, "add_instance", part="socket", name="ground")


def test_ball_joint_and_its_cone(tb):
    socket(tb)
    ball(tb, "stick", 50)
    joint = {"type": "ball", "center": ["stick_ball.seg_1", "ground:hollow.seg_1"],
             "limits": {"tilt": [0, 35]}}  # fmt: skip
    out = ok(tb, "add_instance", part="stick", name="stick_1", joint={**joint, "turn_y": 30})
    tip = out["placed"]["bbox"]["max"]
    assert tip[0] == pytest.approx(50 * math.sin(math.pi / 6) + 2 * math.cos(math.pi / 6), abs=0.01)
    said = no(tb, "edit_step", step=step_of(tb, "stick_1"),
              params={"joint": {"turn_x": 30}})  # fmt: skip
    assert "tilts by 41.4" in said  # cos = cos(30)^2
    tb.move_instances({"stick_1": {"turn_y": 0, "turn_x": -30, "turn_z": 200}})
    assert ok(tb, "get_assembly")["instances"][1]["bbox"]["max"][1] > 20
    assert "center" in no(tb, "add_instance", part="stick", joint={"type": "ball"})
    out = ok(tb, "check_motion", instance="stick_1", motion="turn_z", steps=4)
    assert out["unit"] == "deg"


def test_a_rod_with_two_balls_closes_a_loop_in_space(tb):
    """Two levers that turn about axes at a right angle, linked by a rod with ball ends."""
    socket(tb)
    ball(tb, "rod", 60)
    ok(tb, "revolve_profile", part="rod", mode="add", name="end", axis_point=[0, 0, 0],
       axis_direction="+Z",
       profile={"plane": "XZ", "start": [0, 55],
                "segments": [{"arc_to": [0, 65], "through": [5, 60]},
                             {"line_to": [0, 55]}]})  # fmt: skip
    ok(tb, "extrude_rectangle", part="cart", mode="new", name="cart_body", base_center=[0, 0, 0],
       direction="+Z", distance=10, size={"x": 14, "y": 14})  # fmt: skip
    ok(tb, "revolve_profile", part="cart", mode="add", name="knob", axis_point=[0, 0, 0],
       axis_direction="+Z",
       profile={"plane": "XZ", "start": [0, 15],
                "segments": [{"arc_to": [0, 5], "through": [5, 10]},
                             {"line_to": [0, 15]}]})  # fmt: skip
    ok(tb, "add_instance", part="cart", name="cart_1",
       joint={"type": "planar", "against": ["cart_body.bottom", "ground:foot.top"],
              "slide": 30, "across": 20})  # fmt: skip
    ok(tb, "add_instance", part="rod", name="rod_1",
       joint={"type": "ball", "center": ["rod_ball.seg_1", "cart_1:knob.seg_1"]})  # fmt: skip
    ok(tb, "add_instance", part="cart", name="cart_2",
       joint={"type": "slider", "against": ["cart_body.bottom", "ground:foot.top"],
              "direction": "+X", "slide": 80})  # fmt: skip
    out = ok(tb, "add_joint", driver="cart_1",
             joint={"type": "ball",
                    "center": ["rod_1:end.seg_1", "cart_2:knob.seg_1"]})  # fmt: skip
    assert "cart_2 slide" in out["links"][0]["found"]
    assert values(tb)["cart_2"] == pytest.approx(30 + math.sqrt(60**2 - 20**2), abs=1e-3)
    tb.move_instances({"cart_1": {"across": 48}})
    assert values(tb)["cart_2"] == pytest.approx(30 + 36, abs=1e-3)


def test_the_page_gets_the_path_of_the_loop(tb):
    from ingeniforge.viewer.client import ViewerClient

    piston(tb)
    sent = []
    viewer = ViewerClient(1, autostart=False)
    viewer._request = lambda *a: sent.append(a) or {"app": "ingeniforge-viewer", "version": 1}
    viewer._ensure = lambda: None
    viewer.update(tb)
    model = json.loads(sent[-1][2])
    (row,) = model["linked"]
    assert (row["name"], row["motion"], row["whole"]) == ("crank_1", "angle", True)
    n = len(row["at"]) // 4
    assert row["follow"]["piston"]["slide"][n] == pytest.approx(reach(row["at"][n]), abs=1e-3)
