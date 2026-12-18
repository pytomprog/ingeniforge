"""Feedback added after the home v2 campaign: what the agents misread or never saw there."""

import math

import pytest
from build123d import Box, Pos, Sphere

from ingeniforge.kernel.measure import closed_cavities
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture(params=[False, True], ids=["B3", "B4"])
def tb(request, tmp_path):
    return CadToolbox(workdir=tmp_path, named=request.param)


def ok(tb, tool, **args):
    r = tb.call(tool, args if tool in ("undo", "edit_step") else {"part": "p", **args})
    assert r["ok"], (tool, r)
    return r


def box(tb, x=80, y=60, z=30):
    return ok(tb, "extrude_rectangle", mode="new", base_center=[0, 0, 0], direction="+Z",
              size={"x": x, "y": y}, distance=z)  # fmt: skip


def cylinder(tb, mode, r, d, at, axis="+Z"):
    return ok(tb, "extrude_circle", mode=mode, base_center=at, direction=axis, radius=r, distance=d)


# ---- edges used by fillet and chamfer (V02) --------------------------------------------
def test_fillet_shows_the_edges_it_used(tb):
    box(tb)
    r = ok(tb, "fillet", radius=4, edge_filter={"parallel_to": "+Z"})
    assert len(r["edges"]) == 4
    for e in r["edges"]:
        assert e["direction"] == "parallel to Z" and e["length"] == 30
        assert abs(e["middle"][0]) == 40 and abs(e["middle"][1]) == 30
        assert all(f.startswith("plane facing") for f in e["between"])
    assert ("name" if tb.named else "id") in r["edges"][0]
    ok(tb, "undo")
    top = ok(tb, "fillet", radius=2, edge_filter={"extreme": "max_z", "type": "line"})["edges"]
    assert {e["direction"] for e in top} == {"parallel to X", "parallel to Y"}
    assert all("plane facing +Z" in e["between"] for e in top)


def test_chamfer_shows_the_rim_it_used(tb):
    cylinder(tb, "new", 25, 30, [0, 0, 0])
    (e,) = ok(tb, "chamfer", distance=1, edge_filter={"extreme": "max_z"})["edges"]
    assert e["center"] == [0, 0, 30] and e["radius"] == 25
    assert set(e["between"]) == {"plane facing +Z", "cylinder of radius 25"}


# ---- slivers (V01) ---------------------------------------------------------------------
def keyway(tb, start):
    cylinder(tb, "new", 25, 30, [0, 0, 0])
    cylinder(tb, "cut", 8, 30, [0, 0, 0])
    size, at = {"x": 10.3 - start, "y": 5}, [(start + 10.3) / 2, 0, 0]
    return ok(tb, "extrude_rectangle", mode="cut", base_center=at, direction="+Z", size=size,
              distance=30)["warnings"]  # fmt: skip


def test_keyway_that_does_not_open_is_a_defect(tb):
    found = keyway(tb, 8)
    assert found and all(w.startswith("DEFECT TO FIX") for w in found)
    assert "material REMAINS" in found[0] and "it does NOT" in found[0]
    assert not any("meet only along" in w for w in found)  # same defect, said once


def test_keyway_started_inside_the_bore_is_clean(tb):
    assert keyway(tb, 0) == []


def test_wall_that_may_be_wanted_is_only_mentioned(tb):
    box(tb)
    cut = {"mode": "cut", "direction": "+Z", "size": {"x": 20, "y": 20}, "distance": 30}
    ok(tb, "extrude_rectangle", base_center=[-10.4, 0, 0], **cut)
    found = ok(tb, "extrude_rectangle", base_center=[10.4, 0, 0], **cut)["warnings"]
    assert found and all(w.startswith("Possible near miss: Thin wall") for w in found)


# ---- closed cavities (V05) ---------------------------------------------------------------
def test_groove_cut_with_a_full_disc_is_a_closed_cavity(tb):
    cylinder(tb, "new", 10, 110, [0, 0, 0], "+X")
    (w,) = cylinder(tb, "cut", 8.5, 3, [104, 0, 0], "+X")["warnings"]
    assert w.startswith("CLOSED CAVITY") and "revolve_profile" in w
    (c,) = ok(tb, "check_validity")["parts"]["p"]["closed_cavities"]
    assert c["volume"] == pytest.approx(3 * math.pi * 8.5**2, abs=0.01)
    assert c["min"][0] == 104 and c["max"][0] == 107
    # Not repeated by later operations, and gone once something opens it.
    assert ok(tb, "chamfer", distance=1, edge_filter={"extreme": "max_x"})["warnings"] == []
    ok(tb, "hole", entry_point=[105.5, 0, 10], direction="-Z", diameter=2, depth=5)
    assert "closed_cavities" not in ok(tb, "check_validity")["parts"]["p"]


def test_a_cavity_is_reported_once(tb):
    box(tb)
    cut = {"mode": "cut", "direction": "+Z", "size": {"x": 40, "y": 30}, "distance": 10}
    assert len(ok(tb, "extrude_rectangle", base_center=[0, 0, 10], **cut)["warnings"]) == 1
    assert cylinder(tb, "add", 4, 8, [0, 0, 8])["warnings"] == []  # smaller, not new


def test_open_shapes_have_no_cavity(tb):
    box(tb)
    cylinder(tb, "cut", 8, 30, [0, 0, 0])
    r = ok(tb, "hole", entry_point=[25, 0, 30], direction="-Z", diameter=6, depth=10)
    assert r["warnings"] == [] and closed_cavities(tb.session.get("p")) == []


def test_each_cavity_is_counted():
    shape = Box(40, 20, 20) - Pos(-10, 0, 0) * Sphere(4) - Pos(10, 0, 0) * Box(5, 5, 5)
    assert sorted(c["volume"] for c in closed_cavities(shape)) == pytest.approx(
        [125, 4 / 3 * math.pi * 64], abs=0.01
    )


# ---- get_state ---------------------------------------------------------------------------
def test_get_state_accepts_part(tb):
    box(tb)
    tb.call("extrude_circle", {"part": "q", "mode": "new", "base_center": [0, 0, 90],
                               "direction": "+Z", "radius": 3, "distance": 5})  # fmt: skip
    assert list(tb.call("get_state", {"part": "p"})["state"]["parts"]) == ["p"]
    both = tb.call("get_state", {"part": "q", "parts": ["p", "q"], "detail": "full"})
    assert set(both["state"]["parts"]) == {"p", "q"}
    assert set(tb.call("get_state", {})["state"]["parts"]) == {"p", "q"}
    assert not tb.call("get_state", {"part": "nope"})["ok"]


# ---- second campaign: start point, counterbores, warnings of edit_step ---------------------
def test_extrusions_say_what_they_span(tb):
    r = cylinder(tb, "new", 25, 30, [0, 0, 0])
    assert r["spans"] == "this body goes from X=-25 to X=25, Y=-25 to Y=25, Z=0 to Z=30"
    r = ok(tb, "extrude_rectangle", mode="cut", base_center=[5.15, 0, 15], direction="+X",
           size={"y": 5, "z": 30}, distance=10.3)  # fmt: skip
    assert "X=5.15 to X=15.45" in r["spans"]  # V01: the model believed X=0 to X=10.3
    r = ok(tb, "edit_step", step=2, params={"base_center": [0, 0, 15]})
    assert "X=0 to X=10.3" in r["replayed"][0]["spans"]
    r = ok(tb, "hole", entry_point=[-15, 0, 30], direction="-Z", diameter=4, depth=5)
    assert "spans" not in r


@pytest.mark.parametrize("first", ["hole", "counterbore"])
def test_counterbore_in_either_order(tb, first):
    box(tb)
    at = {"entry_point": [10, 5, 30], "direction": "-Z"}
    steps = [{"diameter": 7, "through": True}, {"diameter": 12, "depth": 3}]
    for s in steps if first == "hole" else steps[::-1]:
        ok(tb, "hole", **at, **s)
    want = 80 * 60 * 30 - math.pi * (3.5**2 * 27 + 6**2 * 3)
    assert tb.session.get("p").volume == pytest.approx(want)


def test_counterbored_hole_circle(tb):
    box(tb)
    at = {"center": [0, 0, 30], "axis": "-Z", "pitch_diameter": 40, "count": 4}
    ok(tb, "hole_circle", **at, diameter=5, through=True)
    ok(tb, "hole_circle", **at, diameter=9, depth=4)
    want = 80 * 60 * 30 - 4 * math.pi * (2.5**2 * 26 + 4.5**2 * 4)
    assert tb.session.get("p").volume == pytest.approx(want)


def test_blind_hole_elsewhere_in_the_void_is_still_refused(tb):
    box(tb)
    ok(tb, "hole", entry_point=[10, 5, 30], direction="-Z", diameter=12, through=True)
    for at in ([11, 5, 30], [10, 5, 20]):  # off axis, then inside the hole
        r = tb.call("hole", {"part": "p", "entry_point": at, "direction": "-Z", "diameter": 14,
                             "depth": 3})  # fmt: skip
        assert not r["ok"] and "not on the surface" in r["error"]


def test_edit_step_only_warns_about_the_final_state(tb):
    """V05 in B3: a neck cut out, then added back. Every edit repeated both warnings."""
    cylinder(tb, "new", 10, 110, [0, 0, 0], "+X")
    assert "disjoint" in cylinder(tb, "cut", 10, 3, [104, 0, 0], "+X")["warnings"][0]
    (w,) = cylinder(tb, "add", 8.5, 3, [104, 0, 0], "+X")["warnings"]
    assert "fills back" in w
    assert ok(tb, "edit_step", step=1, params={"distance": 120})["warnings"] == []
    r = ok(tb, "edit_step", step=2, params={"base_center": [114, 0, 0]})  # the neck stays behind
    assert any("disjoint" in w for w in r["warnings"])
    r = ok(tb, "edit_step", step=3, params={"base_center": [114, 0, 0]})
    assert r["warnings"] == []


def test_edit_step_repeats_a_defect_that_is_still_there(tb):
    keyway(tb, 8)
    r = ok(tb, "edit_step", step=1, params={"distance": 40})
    assert any(w.startswith("DEFECT TO FIX") for w in r["warnings"])
    r = ok(tb, "edit_step", step=3, params={"base_center": [5.15, 0, 0], "size": {"x": 10.3}})
    assert r["warnings"] == []


def test_edit_step_reports_a_void_newly_filled(tb):
    box(tb)
    ok(tb, "hole", entry_point=[0, 0, 30], direction="-Z", diameter=10, through=True)
    cylinder(tb, "add", 6, 10, [25, 0, 25])
    r = ok(tb, "edit_step", step=3, params={"base_center": [0, 0, 25]})
    assert any("fills back" in w for w in r["warnings"])


# ---- home_v3: through holes -------------------------------------------------------------------
def walls(tb):
    """Two 10 mm walls facing each other along X, joined by a base."""
    ok(tb, "extrude_rectangle", mode="new", base_center=[0, 0, 0], direction="+Z",
       size={"x": 60, "y": 40}, distance=40)  # fmt: skip
    ok(tb, "extrude_rectangle", mode="cut", base_center=[0, 0, 10], direction="+Z",
       size={"x": 40, "y": 60}, distance=40)  # fmt: skip


SIDES = [(-30, "+X", 2), (-20, "+X", 1), (20, "+X", 1), (20, "-X", 1), (-25, "+X", 2),
         (-40, "+X", 2)]  # fmt: skip


@pytest.mark.parametrize("x,direction,n", SIDES)
def test_through_hole_leaves_what_is_behind(tb, x, direction, n):
    walls(tb)
    before = tb.session.get("p").volume
    r = ok(tb, "hole", entry_point=[x, 0, 25], direction=direction, diameter=6, through=True)
    assert before - tb.session.get("p").volume == pytest.approx(n * 10 * 9 * math.pi)
    if n == 1:
        assert r["warnings"] == []
    else:
        (w,) = r["warnings"]
        assert "2 separate walls" in w and "undo and use depth" in w


def test_through_hole_pointing_out_of_the_part(tb):
    walls(tb)
    r = tb.call("hole", {"part": "p", "entry_point": [30, 0, 25], "direction": "+X",
                         "diameter": 6, "through": True})  # fmt: skip
    assert not r["ok"] and "behind" in r["error"] and "[-1.0, 0.0, 0.0]" in r["hint"]


def test_through_hole_from_a_curved_face(tb):
    """From the bore outwards: the wall curls behind the entry point and is cut entirely."""
    cylinder(tb, "new", 20, 40, [0, 0, 0])
    cylinder(tb, "cut", 10, 40, [0, 0, 0])
    r = ok(tb, "hole", entry_point=[10, 0, 20], direction="+X", diameter=8, through=True)
    assert r["warnings"] == [] and r["part_summary"]["solids"] == 1
    probe = tb.session.get("p").solids()[0]
    assert not any(probe.is_inside((x, 3.9, 20)) for x in (9.3, 15, 19))
    assert probe.is_inside((-15, 0, 20))


def test_bolt_circle_warns_once_about_other_walls(tb):
    walls(tb)
    at = {"center": [-30, 0, 25], "axis": "+X", "pitch_diameter": 16, "count": 4, "diameter": 4}
    (w,) = ok(tb, "hole_circle", **at, through=True)["warnings"]
    assert w.startswith("4 of 4 holes")
    assert ok(tb, "edit_step", step=3, params={"diameter": 5})["warnings"] == []
