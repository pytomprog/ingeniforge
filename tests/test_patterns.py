"""Loft, polygon, mirror, patterns, booleans and transforms (analytic references)."""

import math

import pytest
from shape_checks import run_checks

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path)


def ok(tb, name, **args):
    r = tb.call(name, args)
    assert r["ok"], r
    return r


def err(tb, name, **args):
    step = len(tb.session.history)
    r = tb.call(name, args)
    assert not r["ok"], r
    assert len(tb.session.history) == step  # atomic
    return r["error"] + " | " + (r["hint"] or "")


def vol(r):
    return r["part_summary"]["volume"]


def plate(tb, part="p", x=100, y=60, z=10, mode="new", at=(0, 0, 0)):
    return ok(tb, "extrude_rectangle", part=part, mode=mode, base_center=list(at),
              direction="+Z", size={"x": x, "y": y}, distance=z)  # fmt: skip


def rect(off, w, h):
    return {"offset": off, "rectangle": {"center": [0, 0], "size": [w, h]}}


def circ(off, r):
    return {"offset": off, "circle": {"center": [0, 0], "radius": r}}


# ---- loft and polygon ------------------------------------------------------------------


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_loft_frustums(tb, plane):
    # Pyramid frustum 40x20 -> 20x10 over 30: h/3 (A1 + A2 + sqrt(A1 A2)).
    r = ok(tb, "loft", part="f", mode="new", plane=plane, sections=[rect(5, 40, 20), rect(35, 20, 10)])  # noqa: E501  # fmt: skip
    assert vol(r) == pytest.approx(10 * (800 + 200 + 400), rel=1e-6)
    r = ok(tb, "loft", part="c", mode="new", plane=plane, sections=[circ(0, 10), circ(30, 5)])
    assert vol(r) == pytest.approx(math.pi * 10 * (100 + 25 + 50), rel=1e-4)
    k = {"XY": 2, "XZ": 1, "YZ": 0}[plane]
    assert r["part_summary"]["bbox"]["min"][k] == pytest.approx(0, abs=1e-5)
    assert r["part_summary"]["bbox"]["max"][k] == pytest.approx(30, abs=1e-5)


def test_loft_rectangle_to_round_adapter(tb):
    plate(tb, "duct", 80, 60, 4)
    r = ok(tb, "loft", part="duct", mode="add", plane="XY", sections=[rect(4, 50, 40), circ(44, 12)])  # noqa: E501  # fmt: skip
    assert r["part_summary"]["solids"] == 1 and r["part_summary"]["valid"]
    r = ok(tb, "extrude_circle", part="duct", mode="add", base_center=[0, 0, 44],
           direction="+Z", radius=12, distance=10)  # fmt: skip
    assert r["part_summary"]["solids"] == 1 and r["warnings"] == []
    added = vol(r) - 80 * 60 * 4 - math.pi * 144 * 10
    # Between the inscribed (round all along) and circumscribed (rectangle) shapes.
    assert math.pi * 144 * 40 < added < 50 * 40 * 40


def test_loft_cut_three_sections(tb):
    plate(tb, z=30)
    r = ok(tb, "loft", part="p", mode="cut", plane="XY", ruled=True,
           sections=[circ(0, 10), circ(15, 5), circ(30, 10)])  # fmt: skip
    assert r["delta"]["volume"] == pytest.approx(-2 * math.pi * 5 * (100 + 25 + 50), rel=1e-4)


def test_loft_errors(tb):
    base = {"part": "x", "mode": "new", "plane": "XY"}
    assert "increasing" in err(tb, "loft", **base, sections=[rect(10, 5, 5), circ(0, 3)])
    assert "offset" in err(tb, "loft", **base, sections=[{"circle": {"radius": 3}}, circ(5, 3)])
    assert "one shape" in err(tb, "loft", **base, sections=[{"offset": 0}, circ(5, 3)])
    assert "radius" in err(tb, "loft", **base, sections=[circ(0, -3), circ(5, 3)])


def test_extrude_polygon(tb):
    r = ok(tb, "extrude_polygon", part="hex", mode="new", base_center=[0, 0, 0], direction="+Z",
           sides=6, across_flats=10, distance=4)  # fmt: skip
    assert vol(r) == pytest.approx(math.sqrt(3) / 2 * 100 * 4, rel=1e-6)
    assert r["part_summary"]["bbox"]["max"][0] == pytest.approx(10 / math.sqrt(3), abs=1e-4)
    assert r["part_summary"]["bbox"]["max"][1] == pytest.approx(5, abs=1e-4)
    common = {"part": "t", "mode": "new", "base_center": [0, 0, 0], "direction": "-X",
              "distance": 2}  # fmt: skip
    r = ok(tb, "extrude_polygon", **common, sides=3, radius=6)
    assert r["part_summary"]["bbox"]["min"][0] == pytest.approx(-2)
    assert r["part_summary"]["bbox"]["max"][1] == pytest.approx(6, abs=1e-4)  # corner at +Y
    common["part"] = "u"
    assert "odd" in err(tb, "extrude_polygon", **common, sides=3, across_flats=6)
    assert "exactly one" in err(tb, "extrude_polygon", **common, sides=6)


# ---- patterns --------------------------------------------------------------------------


def test_circular_pattern_of_a_hole(tb):
    ok(tb, "extrude_circle", part="disc", mode="new", base_center=[0, 0, 0], direction="+Z",
       radius=40, distance=8)  # fmt: skip
    h = ok(tb, "hole", part="disc", entry_point=[28, 0, 8], direction="-Z", diameter=6, through=True)  # noqa: E501  # fmt: skip
    r = ok(tb, "circular_pattern", part="disc", feature_step=h["step"], axis_point=[0, 0, 0],
           axis_direction="+Z", count=6)  # fmt: skip
    assert r["instances"] == 6 and r["step"] == h["step"] + 1
    assert vol(r) == pytest.approx(math.pi * 8 * (1600 - 6 * 9), rel=1e-5)
    at = [[28 * math.cos(math.radians(a)), 28 * math.sin(math.radians(a)), 0] for a in range(0, 360, 60)]  # noqa: E501  # fmt: skip
    checks = run_checks(tb.session.get("disc"), [
        {"kind": "cylinders", "radius": 3, "axis": "Z", "convex": False, "count": 6, "at": at},
    ])  # fmt: skip
    assert checks["all_ok"], checks


def test_gear_from_one_tooth(tb):
    ok(tb, "extrude_circle", part="gear", mode="new", base_center=[0, 0, 0], direction="+Z",
       radius=18, distance=10)  # fmt: skip
    tooth = {"plane": "XY", "start": [17, -2], "segments": [
        {"line_to": [22, -1]}, {"line_to": [22, 1]}, {"line_to": [17, 2]}]}  # fmt: skip
    one = ok(tb, "extrude_profile", part="gear", mode="add", profile=tooth, distance=10)
    r = ok(tb, "circular_pattern", part="gear", feature_step=one["step"], axis_point=[0, 0, 0],
           axis_direction="+Z", count=20)  # fmt: skip
    disc = math.pi * 18**2 * 10
    assert vol(r) - disc == pytest.approx(20 * one["delta"]["volume"], rel=1e-4)
    assert r["part_summary"]["solids"] == 1 and r["warnings"] == []


def test_partial_angle_puts_last_instance_at_angle(tb):
    plate(tb, "bar", 4, 4, 2, at=(20, 0, 0))
    r = ok(tb, "circular_pattern", part="bar", axis_point=[0, 0, 0], axis_direction="+Z",
           count=3, angle=90)  # fmt: skip
    assert r["part_summary"]["solids"] == 3 and "disjoint" in r["warnings"][0]
    box = r["part_summary"]["bbox"]
    assert box["max"][:2] == pytest.approx([22, 22], abs=1e-4)
    assert box["min"][0] == pytest.approx(-2, abs=1e-4)


def test_linear_grid_of_bosses_and_source(tb):
    plate(tb)
    b = ok(tb, "extrude_circle", part="p", mode="add", base_center=[-30, -15, 10],
           direction="+Z", radius=4, distance=12)  # fmt: skip
    r = ok(tb, "linear_pattern", part="p", feature_step=b["step"], direction="+X", count=3,
           spacing=30, direction2="+Y", count2=2, spacing2=30)  # fmt: skip
    assert r["instances"] == 6
    assert vol(r) == pytest.approx(60000 + 6 * math.pi * 16 * 12, rel=1e-5)
    # Same thing by cutting with a separate part.
    ok(tb, "extrude_circle", part="drill", mode="new", base_center=[-30, -15, -1],
       direction="+Z", radius=1.5, distance=30)  # fmt: skip
    r = ok(tb, "linear_pattern", part="p", source="drill", mode="cut", direction="+X", count=3,
           spacing=30, direction2="+Y", count2=2, spacing2=30)  # fmt: skip
    assert r["delta"]["volume"] == pytest.approx(-6 * math.pi * 2.25 * 22, rel=1e-5)
    assert "drill" in r["note"] and "drill" in tb.session.names


def test_pattern_reports_instances_outside(tb):
    plate(tb)
    h = ok(tb, "hole", part="p", entry_point=[-40, 0, 10], direction="-Z", diameter=6, depth=5)
    r = ok(tb, "linear_pattern", part="p", feature_step=h["step"], direction="+X", count=4, spacing=40)  # noqa: E501  # fmt: skip
    assert "Instances [4]" in r["warnings"][0]
    assert "No copy" in err(tb, "linear_pattern", part="p", feature_step=h["step"],
                            direction="+Z", count=2, spacing=500)  # fmt: skip


def test_mirror_part_and_feature(tb):
    plate(tb, "half", 30, 20, 5, at=(15, 0, 0))
    h = ok(tb, "hole", part="half", entry_point=[20, 5, 5], direction="-Z", diameter=4, through=True)  # noqa: E501  # fmt: skip
    m = ok(tb, "mirror", part="half", feature_step=h["step"], plane="XZ")
    assert m["delta"]["volume"] == pytest.approx(-math.pi * 4 * 5, rel=1e-5)
    r = ok(tb, "mirror", part="half", plane="YZ")  # whole part, united
    assert vol(r) == pytest.approx(2 * (3000 - 2 * math.pi * 4 * 5), rel=1e-5)
    assert r["part_summary"]["solids"] == 1
    assert r["part_summary"]["bbox"]["min"][0] == pytest.approx(-30)
    again = ok(tb, "mirror", part="half", plane="YZ")
    assert "Nothing changed" in again["warnings"][0]
    copy = ok(tb, "mirror", part="twin", source="half", mode="new", plane="XY", offset=10)
    assert copy["part"] == "twin"


def test_mirror_new_with_source_keeps_only_documented_instances(tb):
    plate(tb, "a", 10, 10, 5, at=(20, 0, 0))
    r = ok(tb, "mirror", part="pair", source="a", mode="new", plane="YZ")
    assert r["part_summary"]["solids"] == 2  # original and its image


def test_what_to_repeat_errors(tb):
    plate(tb)
    f = ok(tb, "fillet", part="p", radius=2, edge_filter={"parallel_to": "Z"})
    args = {"direction": "+X", "count": 2, "spacing": 10}
    msg = err(tb, "linear_pattern", part="p", feature_step=f["step"], **args)
    assert "cannot be repeated" not in msg.split("|")[0] and "extrude_rectangle" in msg
    plate(tb, "q")
    assert "belongs to part 'q'" in err(tb, "linear_pattern", part="p", feature_step=3, **args)
    assert "not both" in err(tb, "linear_pattern", part="p", feature_step=1, source="q", **args)
    assert "only applies with" in err(tb, "linear_pattern", part="p", mode="cut", **args)
    assert "parallel" in err(tb, "linear_pattern", part="p", **args, direction2="-X", count2=2, spacing2=10)  # noqa: E501  # fmt: skip
    assert "together" in err(tb, "linear_pattern", part="p", **args, count2=2)


def test_undone_or_moved_features_are_not_repeatable(tb):
    plate(tb)
    h = ok(tb, "hole", part="p", entry_point=[-40, 0, 10], direction="-Z", diameter=6, depth=5)
    args = {"part": "p", "feature_step": h["step"], "direction": "+X", "count": 2, "spacing": 20}
    tb.call("undo")
    assert "not a feature" in err(tb, "linear_pattern", **args)
    ok(tb, "fillet", part="p", radius=2, edge_filter={"parallel_to": "Z"})  # reuses the step
    assert "not a feature" in err(tb, "linear_pattern", **args)
    tb.call("undo")
    ok(tb, "hole", part="p", entry_point=[-40, 0, 10], direction="-Z", diameter=6, depth=5)
    ok(tb, "move_part", part="p", vector=[0, 0, 5])
    assert "moved" in err(tb, "linear_pattern", **args)


# ---- booleans and transforms -------------------------------------------------------------


def test_combine(tb):
    plate(tb, "a", 20, 20, 20)
    plate(tb, "b", 20, 20, 20, at=(10, 0, 0))
    for mode, volume in (("add", 12000), ("cut", 4000), ("intersect", 4000)):
        r = ok(tb, "combine", part="a", tool_part="b", mode=mode)
        assert vol(r) == pytest.approx(volume) and "b" in tb.session.names
        tb.call("undo")
    assert "same part" in err(tb, "combine", part="a", tool_part="a", mode="cut")
    assert "Existing parts" in err(tb, "combine", part="a", tool_part="zz", mode="cut")


def test_move_rotate_and_copy(tb):
    plate(tb, "a", 20, 10, 5)
    r = ok(tb, "rotate_part", part="a", axis_point=[0, 0, 0], axis_direction="+Z", angle=90)
    assert r["part_summary"]["bbox"]["size"] == pytest.approx([10, 20, 5], abs=1e-4)
    r = ok(tb, "move_part", part="a", vector=[0, 0, 7], copy_as="b")
    assert r["part"] == "b" and r["part_summary"]["bbox"]["min"][2] == pytest.approx(7)
    assert pytest.approx(0, abs=1e-5) == tb.session.get("a").bounding_box().min.Z
    # Right-hand rule: +X goes to +Y around +Z.
    plate(tb, "c", 2, 2, 2, at=(10, 0, 0))
    r = ok(tb, "rotate_part", part="c", axis_point=[0, 0, 0], axis_direction="+Z", angle=90)
    assert r["part_summary"]["bbox"]["min"][1] == pytest.approx(9, abs=1e-4)
    assert "already exists" in err(tb, "move_part", part="a", vector=[1, 0, 0], copy_as="b")
