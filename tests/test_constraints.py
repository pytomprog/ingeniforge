"""B5: constraints inside a sketch, solved together."""

import math
import random
import time

import numpy as np
import pytest

from ingeniforge.mcp_server.tools import CadToolbox

PLATE = {"name": "outline", "rectangle": {"center": [0, 0], "size": [60, 40]}}
BORE = {"name": "bore", "circle": {"center": [9, 2], "radius": 6}, "hollow": True}


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True, relations=True)


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def no(tb, tool, **args):
    r = tb.call(tool, args)
    assert not r["ok"], r
    return f"{r['error']} {r['hint']}"


def draw(tb, contours, constraints, f=ok, name="s", **kw):
    kw = kw or {"plane": "XY"}
    return f(tb, "create_sketch", name=name, contours=contours, constraints=constraints, **kw)


def solved(r, name):
    c = next(c for c in r["solved_contours"] if c["name"] == name)
    return next(v for k, v in c.items() if k not in ("name", "hollow"))


def test_distances_move_only_the_hole(tb):
    r = draw(tb, [PLATE, BORE], [{"distance": ["bore.center", "outline.u_min", 15]},
                                 {"horizontal": ["bore.center", "outline.center"]}])  # fmt: skip
    assert solved(r, "bore") == {"center": [-15, 0], "radius": 6}
    assert solved(r, "outline")["size"] == [60, 40]
    assert r["degrees_of_freedom"] == 5  # position and size of the plate, radius of the bore
    assert set(r["not_fixed_by_constraints"]) == {"outline.center", "outline.size", "bore.center",
                                                  "bore.radius"}  # fmt: skip
    assert r["step"] == 1  # one step, constraints included


def test_a_size_that_has_to_change_is_said(tb):
    r = draw(tb, [PLATE, BORE], [{"distance": ["bore.center", "outline.u_min", 15]},
                                 {"vertical": ["bore.center", "outline.center"]}])  # fmt: skip
    assert r["sizes_changed"] == {"outline.size[0]": "60 -> 30"}
    assert solved(r, "outline")["angle"] == 0  # its sides are in no constraint


def test_constraints_survive_edits(tb):
    draw(tb, [PLATE, BORE], [{"distance": ["bore.center", "outline.u_min", 15]},
                             {"distance": ["bore.center", "outline.v_min", 10]}])  # fmt: skip
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=5)

    def bore():
        (i,) = tb._names("p").find_faces("extrusion_1.bore.side")
        o = tb.session.get("p").faces()[i].axis_of_rotation.position
        return pytest.approx([o.X, o.Y])

    assert bore() == [-15, -10]
    ok(
        tb,
        "edit_step",
        step=1,
        params={"contours": {"outline": {"rectangle": {"size": [100, 60]}}}},
    )
    assert bore() == [-35, -20]
    second = {"distance": ["bore.center", "outline.v_min", 25]}
    ok(tb, "edit_step", step=1, params={"constraints": {"2": second}})
    assert bore() == [-35, -5]
    ok(tb, "edit_step", step=1, params={"constraints": {"2": None}})
    assert bore() == [-35, 2]  # back to the value written
    assert "No constraint number" in no(
        tb, "edit_step", step=1, params={"constraints": {"7": None}}
    )


def test_slot_with_tangent_arcs(tb):
    """Two lines and two arcs, drawn roughly: the tangencies and the radius give the slot."""
    path = {"name": "slot", "path": {"start": [-20, -4], "segments": [
        {"line_to": [21, -5]}, {"arc_to": [20, 6], "through": [27, 0]},
        {"line_to": [-19, 4]}, {"arc_to": [-20, -4], "through": [-25, 1]}]}}  # fmt: skip
    r = draw(tb, [path], [
        {"horizontal": "slot.seg_1"}, {"horizontal": "slot.seg_3"},
        {"tangent": ["slot.seg_1", "slot.seg_2"]}, {"tangent": ["slot.seg_2", "slot.seg_3"]},
        {"tangent": ["slot.seg_3", "slot.seg_4"]}, {"tangent": ["slot.seg_4", "slot.seg_1"]},
        {"radius": ["slot.seg_2", 5]},
        {"distance": ["slot.seg_2.center", "slot.seg_4.center", 40]},
        {"symmetric": ["slot.seg_2.center", "slot.seg_4.center", "v_axis"]},
        {"distance": ["slot.seg_2.center", "u_axis", 0]},
    ])  # fmt: skip
    assert r["area"] == pytest.approx(40 * 10 + math.pi * 25, abs=0.01)
    assert r["extent_uv"] == [[-25, -5], [25, 5]]
    assert r["degrees_of_freedom"] == 0


def test_belt_outline_tangent_to_two_circles(tb):
    """A line tangent to two circles of different radii."""
    c = [{"name": "a", "circle": {"center": [0, 0], "radius": 20}},
         {"name": "b", "circle": {"center": [60, 0], "radius": 10}},
         {"name": "web", "path": {"start": [2, 19], "segments": [
             {"line_to": [2, -19]}, {"line_to": [61, -9]}, {"line_to": [61, 9]}]}}]  # fmt: skip
    r = draw(tb, c, [{"coincident": ["web.p1", "a"]}, {"coincident": ["web.p4", "b"]},
                     {"tangent": ["web.seg_4", "a"]}, {"tangent": ["web.seg_4", "b"]},
                     {"coincident": ["web.p2", "a"]}, {"coincident": ["web.p3", "b"]},
                     {"tangent": ["web.seg_2", "a"]}, {"tangent": ["web.seg_2", "b"]}])  # fmt: skip
    s = math.asin(10 / 60)
    want = [20 * math.sin(s), 20 * math.cos(s)]
    assert solved(r, "web")["start"] == pytest.approx(want, abs=1e-5)
    assert solved(r, "a") == {"center": [0, 0], "radius": 20}
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=5)
    ok(tb, "edit_step", step=1, params={"contours": {"b": {"circle": {"radius": 14}}}})
    assert tb.session.get("p").is_valid


def test_tangent_circles(tb):
    c = [{"name": "big", "circle": {"center": [0, 0], "radius": 20}},
         {"name": "out", "circle": {"center": [30, 5], "radius": 8}},
         {"name": "inn", "circle": {"center": [10, 0], "radius": 5}, "hollow": True}]  # fmt: skip
    r = draw(tb, c, [{"tangent": ["big", "out"]}, {"tangent": ["inn", "big"]}])
    assert np.linalg.norm(solved(r, "out")["center"]) == pytest.approx(28)
    assert np.linalg.norm(solved(r, "inn")["center"]) == pytest.approx(15)
    assert solved(r, "out")["radius"] == 8 and solved(r, "inn")["radius"] == 5


def test_triangle_angles_and_lengths(tb):
    tri = {"name": "t", "path": {"start": [0, 0], "segments": [
        {"line_to": [38, 3]}, {"line_to": [20, 30]}]}}  # fmt: skip
    r = draw(tb, [tri], [{"horizontal": "t.seg_1"}, {"distance": ["t.seg_1", 40]},
                         {"equal": ["t.seg_1", "t.seg_2"]},
                         {"angle": ["t.seg_1", "t.seg_2", 60]}])  # fmt: skip
    assert solved(r, "t")["start"] == [0, 0]
    assert r["area"] == pytest.approx(math.sqrt(3) / 4 * 1600, abs=0.01)
    r = draw(tb, [tri], [{"perpendicular": ["t.seg_1", "t.seg_2"]},
                         {"parallel": ["t.seg_1", "u_axis"]}], name="s2")  # fmt: skip
    (p2, p3) = (s["line_to"] for s in solved(r, "t")["segments"])
    assert p2[1] == pytest.approx(0, abs=1e-6) and p3[0] == pytest.approx(p2[0], abs=1e-6)


def test_rectangles_and_polygons(tb):
    hexa = {"name": "hex", "polygon": {"center": [1, 1], "sides": 6, "across_flats": 10}}
    r = draw(tb, [PLATE, {**hexa, "hollow": True}], [
        {"centered": ["hex", "outline"]}, {"coincident": ["outline.u_min/v_min", "origin"]},
        {"distance": ["outline.u_min", "outline.u_max", 80]}])  # fmt: skip
    assert solved(r, "outline") == {"center": [40, 20], "size": [80, 40], "angle": 0}
    assert solved(r, "hex")["center"] == [40, 20]
    r = draw(tb, [PLATE, {**hexa, "hollow": True}], [{"parallel": ["hex.side_1", "outline.u_max"]}],
             name="s2")  # fmt: skip
    assert solved(r, "outline")["angle"] == 0  # the first contour keeps its place
    assert solved(r, "hex")["angle"] % 60 == pytest.approx(30, abs=1e-6)


def test_projected_faces(tb):
    """A contour placed from the faces of the part, followed when they move."""
    ok(tb, "extrude_rectangle", part="p", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", size={"x": 80, "y": 40}, distance=10)  # fmt: skip
    ok(tb, "hole", part="p", name="bore", on_face="base.top", diameter=10, through=True)
    c = [{"name": "pad", "circle": {"center": [20, 3], "radius": 5}}]
    r = draw(tb, c, [{"distance": ["pad.center", "face:base.right", 12]},
                     {"horizontal": ["pad.center", "face:bore.side"]}],
             part="p", on_face="base.top")  # fmt: skip
    assert solved(r, "pad")["center"] == [28, 0]
    ok(tb, "extrude_sketch", part="p", mode="add", sketch="s", distance=6, name="boss")
    ok(tb, "rename", feature="base", to="plate")
    assert tb._calls[3].args["constraints"][0] == {
        "distance": ["pad.center", "face:plate.right", 12]
    }
    ok(tb, "edit_step", step=1, params={"size": {"x": 100}})
    (i,) = tb._names("p").find_faces("boss.pad.side")
    assert pytest.approx(38) == tb.session.get("p").faces()[i].axis_of_rotation.position.X


def test_origin_of_a_sketch_by_relations(tb):
    ok(tb, "extrude_rectangle", part="p", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", size={"x": 80, "y": 40}, distance=10)  # fmt: skip
    r = ok(tb, "create_sketch", name="s", part="p", on_face="base.top", contours=[BORE | {
        "hollow": False}], at={"distance_from": {"base.left": 10, "base.front": 10}})  # fmt: skip
    assert r["frame"]["origin"] == [-30, -10, 10] and r["placed"]["origin"] == [-30, -10, 10]
    ok(tb, "edit_step", step=1, params={"distance": 20})
    assert tb._live_sketches()["s"].origin.tolist() == [-30, -10, 20]


def test_contradictions_name_the_culprits(tb):
    text = draw(tb, [PLATE, BORE], [
        {"radius": ["bore", 7]}, {"distance": ["bore.center", "outline.u_min", 15]},
        {"concentric": ["bore", "origin"]}, {"distance": ["bore.center", "v_axis", 5]},
        {"distance": ["bore.center", "outline.v_min", 10]}], no)  # fmt: skip
    assert "These 2 constraints contradict" in text
    assert "constraint 3" in text and "constraint 4" in text
    assert "constraint 1 " not in text and "constraint 5" not in text
    assert tb.session.history == []
    r = draw(tb, [PLATE, BORE], [{"concentric": ["bore", "origin"]},
                                 {"distance": ["bore.center", "v_axis", 0]}])  # fmt: skip
    assert len(r["redundant"]) == 1 and "constraint 2" in r["redundant"][0]


def test_refusals(tb):
    text = draw(tb, [PLATE, BORE], [{"flush": ["bore", "outline"]}], no)
    assert "unknown constraint" in text and "tangent" in text
    assert "no entity 'bore.top'" in draw(
        tb, [PLATE, BORE], [{"distance": ["bore.top", "origin", 3]}], no)  # fmt: skip
    assert "tangent takes" in draw(
        tb, [PLATE, BORE], [{"tangent": ["outline.u_min", "outline.v_min"]}], no)  # fmt: skip
    assert "number >= 0" in draw(tb, [PLATE, BORE], [{"radius": ["bore", -3]}], no)
    draw(tb, [PLATE, BORE], [{"radius": ["bore", 0]}], no)
    draw(tb, [PLATE, BORE], [{"distance": []}], no)
    draw(tb, [PLATE, BORE], [{"distance": [["a"], 1, 2]}], no)
    assert "cannot be met" in draw(
        tb, [PLATE, BORE], [{"perpendicular": ["outline.u_min", "outline.u_max"]}], no)  # fmt: skip


def test_solving_stays_fast(tb):
    t = time.perf_counter()
    test_slot_with_tangent_arcs(tb)
    assert time.perf_counter() - t < 10


def test_rounded_rectangle_from_rough_points(tb):
    """20 constraints, points up to 2 mm off; arcs must not flip to the other side."""
    rnd = random.Random(8)

    def near(u, v):
        return [u + rnd.uniform(-2, 2), v + rnd.uniform(-2, 2)]

    start, segments = near(-32, -25), []
    corners = [
        ((32, -25), (37.7, -22.7), (40, -17)),
        ((40, 17), (37.7, 22.7), (32, 25)),
        ((-32, 25), (-37.7, 22.7), (-40, 17)),
        ((-40, -17), (-37.7, -22.7), None),
    ]
    for a, m, b in corners:
        segments.append({"line_to": near(*a)})
        segments.append({"arc_to": near(*b) if b else start, "through": near(*m)})
    rules = [{"tangent": [f"r.seg_{i}", f"r.seg_{i % 8 + 1}"]} for i in range(1, 9)]
    rules += [{"horizontal": f"r.seg_{i}"} for i in (1, 5)]
    rules += [{"vertical": f"r.seg_{i}"} for i in (3, 7)]
    rules += [
        {"radius": ["r.seg_2", 8]},
        *({"equal": ["r.seg_2", f"r.seg_{i}"]} for i in (4, 6, 8)),
    ]
    rules += [
        {"distance": ["r.seg_1", "r.seg_5", 50]},
        {"distance": ["r.seg_3", "r.seg_7", 80]},
        {"distance": ["origin", "r.seg_1", 25]},
        {"distance": ["origin", "r.seg_7", 40]},
    ]
    r = draw(tb, [{"name": "r", "path": {"start": start, "segments": segments}}], rules)
    assert r["area"] == pytest.approx(4000 - (4 - math.pi) * 64, abs=0.01)
    assert r["degrees_of_freedom"] == 0
