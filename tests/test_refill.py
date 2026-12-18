"""Warning when an added body blocks a void cut earlier (seen in an evaluation/017/021)."""

import math

import pytest

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path)


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def circle(tb, part, mode, z, radius, distance, direction="+Z", at=None):
    return ok(tb, "extrude_circle", part=part, mode=mode, base_center=at or [0, 0, z],
              direction=direction, radius=radius, distance=distance)  # fmt: skip


def box(tb, part, mode, center, x, y, distance):
    return ok(tb, "extrude_rectangle", part=part, mode=mode, base_center=center,
              direction="+Z", size={"x": x, "y": y}, distance=distance)  # fmt: skip


def drill(tb, part, diameter, z=0, at=None):
    return ok(tb, "hole", part=part, entry_point=at or [0, 0, z], direction="+Z",
              diameter=diameter, through=True)  # fmt: skip


def refills(r):
    return [w for w in r["warnings"] if "fills back" in w]


def star(teeth, tip, root):
    pts = [
        [(tip if i % 2 == 0 else root) * f(math.pi * i / teeth) for f in (math.cos, math.sin)]
        for i in range(2 * teeth)
    ]
    return {"start": pts[0], "segments": [{"line_to": p} for p in pts[1:]]}


def test_t3_010_gear_added_around_a_drilled_hub(tb):
    circle(tb, "g", "new", 0, 7, 55)
    drill(tb, "g", 6)
    box(tb, "g", "cut", [4, 0, 0], 2, 3, 55)
    r = ok(tb, "extrude_profile", part="g", mode="add", distance=8,
           profile={"plane": "XY", "offset": 2, **star(24, 27, 22)})  # fmt: skip
    bore, keyway = refills(r)
    assert "step 2 (hole, diameter 6)" in bore and "100 %" in bore and "cut again" in bore
    assert "step 3 (extrude_rectangle)" in keyway


def test_keyway_cut_radially_is_followed_along_the_bore(tb):
    circle(tb, "g", "new", 0, 7, 55)
    drill(tb, "g", 6)
    ok(tb, "extrude_rectangle", part="g", mode="cut", base_center=[2, 0, 27.5], direction="+X",
       size={"y": 3, "z": 55}, distance=3)  # fmt: skip
    assert len(refills(circle(tb, "g", "add", 2, 20, 8))) == 2


def test_t3_017_second_pipe_blocks_the_first(tb):
    circle(tb, "c", "new", 0, 15, 100, "+X", [-50, 0, 0])
    circle(tb, "c", "cut", 0, 12, 100, "+X", [-50, 0, 0])
    r = circle(tb, "c", "add", -50, 15, 100)
    assert len(refills(r)) == 1 and "step 2 (extrude_circle, radius 12)" in refills(r)[0]


def test_t3_021_groove_island_closes_the_bore_but_not_the_groove(tb):
    circle(tb, "f", "new", 0, 40, 16)
    drill(tb, "f", 32)
    circle(tb, "f", "cut", 14, 25, 2)
    (w,) = refills(circle(tb, "f", "add", 14, 19, 2))
    assert "step 2 (hole, diameter 32)" in w and "14.0]" in w


def test_drilling_after_the_add_is_silent(tb):
    circle(tb, "g", "new", 0, 7, 55)
    assert not refills(circle(tb, "g", "add", 2, 20, 8))
    assert not refills(drill(tb, "g", 6))


def test_hub_and_spokes_inside_a_rim_are_silent(tb):
    circle(tb, "w", "new", 0, 50, 8)
    drill(tb, "w", 88)
    assert not refills(circle(tb, "w", "add", 0, 15, 12))
    assert not refills(box(tb, "w", "add", [29, 0, 0], 32, 8, 8))


def test_standoff_in_a_pocket_is_silent_but_filling_it_is_not(tb):
    box(tb, "b", "new", [0, 0, 0], 60, 40, 20)
    box(tb, "b", "cut", [0, 0, 5], 50, 30, 15)
    assert not refills(circle(tb, "b", "add", 5, 4, 20))
    assert len(refills(box(tb, "b", "add", [0, 0, 5], 50, 30, 5))) == 1


def test_boss_next_to_a_hole_is_silent(tb):
    box(tb, "b", "new", [0, 0, 0], 60, 40, 10)
    drill(tb, "b", 8, at=[-20, 0, 0])
    assert not refills(circle(tb, "b", "add", 0, 5, 20, at=[20, 0, 10]))


def test_one_of_several_holes_and_half_blocked(tb):
    box(tb, "b", "new", [0, 0, 0], 80, 80, 10)
    ok(tb, "hole_circle", part="b", center=[0, 0, 10], axis="-Z", pitch_diameter=50, count=4,
       diameter=8, through=True)  # fmt: skip
    (w,) = refills(box(tb, "b", "add", [25, 1, 0], 10, 8, 10))  # y -3..5: most of the hole
    assert "hole_circle" in w and "other place" not in w


def test_undone_cuts_and_already_filled_voids_are_ignored(tb):
    circle(tb, "g", "new", 0, 7, 55)
    drill(tb, "g", 6)
    tb.call("undo", {})
    circle(tb, "g", "cut", 45, 3, 10)  # same step number, another void
    assert not refills(circle(tb, "g", "add", 2, 20, 8))
    assert len(refills(circle(tb, "g", "add", 40, 20, 10))) == 1
    assert not refills(circle(tb, "g", "add", 40, 25, 10))


def test_combine_with_a_drilled_part(tb):
    circle(tb, "gear", "new", 0, 20, 8)
    drill(tb, "gear", 6)
    circle(tb, "hub", "new", -10, 7, 30)
    r = ok(tb, "combine", part="hub", tool_part="gear", mode="add")
    assert len(refills(r)) == 1 and "'gear'" in refills(r)[0]


def test_repeated_hole_is_followed(tb):
    box(tb, "b", "new", [0, 0, 0], 100, 20, 10)
    drill(tb, "b", 6, at=[-40, 0, 0])
    ok(tb, "linear_pattern", part="b", feature_step=2, direction="+X", count=3, spacing=40)
    (w,) = refills(circle(tb, "b", "add", 0, 6, 10, at=[40, 0, 0]))
    assert "step 3 (linear_pattern)" in w


def test_rib_up_to_the_axis_of_a_bore(tmp_path):
    """Exactly half of the bore is blocked (a user's support); said again when steps are moved."""
    from ingeniforge.mcp_server.tools import CadToolbox

    tb = CadToolbox(workdir=tmp_path, named=True)
    barrel = {"part": "p", "mode": "new", "base_center": [0, 0, 60], "direction": "+X",
              "radius": 27.5, "distance": 45}  # fmt: skip
    bore = {"part": "p", "entry_point": [0, 0, 60], "direction": "+X", "diameter": 30,
            "through": True}  # fmt: skip
    rib = {"part": "p", "mode": "add", "base_center": [22.5, 0, 0], "direction": "+Z",
           "size": {"x": 15, "y": 55}, "distance": 60}  # fmt: skip
    for tool, args in (("extrude_circle", barrel), ("hole", bore)):
        assert tb.call(tool, args)["ok"]
    assert "fills back the void" in " ".join(tb.call("extrude_rectangle", rib)["warnings"])
    assert tb.call("move_step", {"step": 2, "after": 3})["warnings"] == []
    r = tb.call("move_step", {"step": 3, "after": 1})
    assert "fills back the void" in " ".join(r["warnings"])
