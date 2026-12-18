"""Sketches (create_sketch, extrude_sketch) and constructions on inclined faces."""

import math

import numpy as np
import pytest

from ingeniforge.mcp_server.sketch import plane_axes
from ingeniforge.mcp_server.tools import CadToolbox

PLATE = [
    {"name": "outline", "rectangle": {"size": [60, 40]}},
    {"name": "bore", "hollow": True, "circle": {"radius": 8}},
    {"name": "slot", "hollow": True, "rectangle": {"center": [20, 0], "size": [6, 20]}},
]
PLATE_AREA = 2400 - 64 * math.pi - 120
# Wedge: slope from (60, 10) up to (0, 50) in XZ, 40 wide along Y.
WEDGE = {"part": "p", "mode": "new", "distance": 40, "profile": {
    "plane": "XZ", "start": [0, 0],
    "segments": [{"line_to": p} for p in ([60, 0], [60, 10], [0, 50])]}}  # fmt: skip
SLOPE = math.hypot(60, 40)


@pytest.fixture(params=[False, True], ids=["B3", "B4"])
def tb(request, tmp_path):
    return CadToolbox(workdir=tmp_path, named=request.param)


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], (tool, r)
    return r


def bad(tb, tool, **args):
    steps = len(tb.session.history)
    r = tb.call(tool, args)
    assert not r["ok"], r
    assert len(tb.session.history) == steps
    return f"{r['error']} {r['hint']}"


def volume(tb, part="p"):
    return tb.session.get(part).volume


def slope_ref(tb):
    """The inclined face of the wedge, as each variant designates it."""
    if tb.named:
        return "profile_1.seg_3"
    r = ok(tb, "list_entities", part="p", kind="face")
    return next(
        f["id"] for f in r["entities"] if f.get("normal") and 0.1 < abs(f["normal"][0]) < 0.9
    )


def test_axes_are_global_on_global_planes_and_upslope_on_inclined_ones():
    for n, u, v in [
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ]:
        got = plane_axes(np.array(n, float))
        assert np.allclose(got[0], u) and np.allclose(got[1], v)
    rng = np.random.default_rng(0)
    for n in rng.normal(size=(50, 3)):
        n /= np.linalg.norm(n)
        u, v = plane_axes(n)
        assert np.allclose([u @ n, v @ n, u @ v, u[2]], 0) and v[2] > 0


def test_several_contours_in_one_extrusion(tb):
    r = ok(tb, "create_sketch", name="s", plane="XY", offset=5, contours=PLATE)
    assert r["area"] == pytest.approx(PLATE_AREA, abs=1e-2) and r["regions"] == 1
    assert r["frame"]["origin"] == [0, 0, 5] and r["warnings"] == []
    r = ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=10)
    assert volume(tb) == pytest.approx(10 * PLATE_AREA, rel=1e-6)
    bb = r["part_summary"]["bbox"]
    assert bb["min"] == [-30, -20, 5] and bb["max"] == [30, 20, 15]


def test_island_in_a_hole_follows_the_order(tb):
    ring = [{"circle": {"radius": 20}}, {"hollow": True, "circle": {"radius": 15}},
            {"circle": {"radius": 5}}]  # fmt: skip
    r = ok(tb, "create_sketch", name="s", plane="XY", contours=ring)
    assert r["contours"] == ["circle_1", "circle_2", "circle_3"] and r["regions"] == 2
    assert r["area"] == pytest.approx(math.pi * (400 - 225 + 25), rel=1e-4)
    r = ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=3)
    assert r["part_summary"]["solids"] == 2 and "disjoint" in r["warnings"][0]


def test_every_shape(tb):
    half_disc = {"path": {"start": [-5, 30], "segments": [{"arc_to": [5, 30], "through": [0, 35]}]}}
    contours = [{"rectangle": {"center": [30, 0], "size": [10, 10], "angle": 45}},
                {"polygon": {"sides": 6, "across_flats": 10}},
                {"polygon": {"sides": 3, "radius": 6, "center": [-30, 0], "angle": 90}},
                half_disc]  # fmt: skip
    r = ok(tb, "create_sketch", name="s", plane="XZ", offset=-2, contours=contours)
    hexagon, triangle = 100 * math.sqrt(3) / 2, 36 * 3 * math.sqrt(3) / 4
    assert r["area"] == pytest.approx(100 + hexagon + triangle + 12.5 * math.pi, rel=1e-4)
    assert r["regions"] == 4 and r["extent_uv"][1][0] == pytest.approx(
        30 + 5 * math.sqrt(2), abs=1e-3
    )
    r = ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=4, side="symmetric")
    assert r["part_summary"]["bbox"]["min"][1] == -4 and r["part_summary"]["bbox"]["max"][1] == 0


def test_sketch_on_an_inclined_face(tb):
    ok(tb, "extrude_profile", **WEDGE)
    before = volume(tb)
    r = ok(tb, "create_sketch", name="s", part="p", on_face=slope_ref(tb), contours=[
        {"name": "boss", "rectangle": {"size": [20, 30]}},
        {"name": "eye", "hollow": True, "circle": {"center": [0, 5], "radius": 4}}])  # fmt: skip
    assert r["frame"]["origin"] == [30, 20, 30]
    assert np.allclose(r["frame"]["u"], [0, 1, 0], atol=1e-4)
    assert np.allclose(r["frame"]["v"], [-60 / SLOPE, 0, 40 / SLOPE], atol=1e-4)
    assert np.allclose(r["face_extent_uv"], [[-20, -SLOPE / 2], [20, SLOPE / 2]], atol=1e-3)
    area = 600 - 16 * math.pi
    ok(tb, "extrude_sketch", part="p", mode="add", sketch="s", distance=5)
    assert volume(tb) == pytest.approx(before + 5 * area, rel=1e-5)
    r = ok(tb, "undo") and ok(tb, "extrude_sketch", part="p", mode="cut", sketch="s", distance=5)
    assert r["side"] == "negative"  # into the material
    assert volume(tb) == pytest.approx(before - 5 * area, rel=1e-5)


def test_free_plane_origin_and_u_dir(tb):
    r = ok(tb, "create_sketch", name="s", origin=[10, 0, 0], normal=[1, 0, 1], u_dir="+Y",
           contours=[{"rectangle": {"size": [4, 6]}}])  # fmt: skip
    assert r["frame"]["origin"] == [10, 0, 0] and r["frame"]["u"] == [0, 1, 0]
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=2)
    assert volume(tb) == pytest.approx(48)
    r = ok(tb, "create_sketch", name="t", plane="YZ", offset=7, origin=[0, 3, 4],
           contours=[{"circle": {"radius": 1}}])  # fmt: skip
    assert r["frame"]["origin"] == [7, 3, 4]


def test_sketch_used_twice_and_edited_once(tb):
    ok(tb, "create_sketch", name="s", plane="XY", contours=PLATE)
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=10)
    ok(tb, "extrude_sketch", part="q", mode="new", sketch="s", distance=2, side="negative")
    r = ok(tb, "edit_step", step=1, params={"contours": {"bore": {"circle": {"radius": 5}}}})
    assert [x["step"] for x in r["replayed"]] == [1, 2, 3]
    area = 2400 - 25 * math.pi - 120
    assert volume(tb) == pytest.approx(10 * area) and volume(tb, "q") == pytest.approx(2 * area)
    ok(tb, "edit_step", step=1, params={"contours": {"slot": None}})
    assert volume(tb) == pytest.approx(10 * (area + 120))
    ok(tb, "edit_step", step=1, params={"offset": 3, "contours": PLATE[:1]})
    assert volume(tb) == pytest.approx(24000)
    assert pytest.approx(3) == tb.session.get("p").bounding_box().min.Z


def test_failed_edit_leaves_the_sketch_alone(tb):
    ok(tb, "create_sketch", name="s", plane="XY", contours=PLATE)
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=10)
    msg = bad(tb, "edit_step", step=1, params={"contours": {"bore": {"circle": {"radius": 99}}}})
    assert "unchanged" in msg and "removes the whole sketch" in msg
    assert "Its contours" in bad(tb, "edit_step", step=1, params={"contours": {"x": {}}})
    ok(tb, "extrude_sketch", part="q", mode="new", sketch="s", distance=1)
    assert volume(tb, "q") == pytest.approx(PLATE_AREA)


def test_undo_forgets_the_sketch(tb):
    ok(tb, "create_sketch", name="s", plane="XY", contours=PLATE[:1])
    assert "s" in ok(tb, "get_state")["state"]["sketches"]
    ok(tb, "undo")
    assert "create_sketch" in bad(tb, "extrude_sketch", part="p", mode="new", sketch="s",
                                  distance=1)  # fmt: skip
    ok(tb, "create_sketch", name="s", plane="XZ", contours=PLATE[:1])
    ok(tb, "extrude_sketch", part="p", mode="new", sketch="s", distance=1)
    assert ok(tb, "history")["history"][0]["tool"] == "create_sketch"


@pytest.mark.parametrize("args,words", [
    ({}, "exactly one way"),
    ({"plane": "XY", "normal": "+Z"}, "exactly one way"),
    ({"normal": "+Z"}, "needs an 'origin'"),
    ({"plane": "XY", "name": "Bad name"}, "Invalid sketch name"),
    ({"plane": "XY", "contours": [{"circle": {"radius": -1}}]}, "radius must be a number > 0"),
    ({"plane": "XY", "contours": [{"circle": {"diameter": 4}}]}, "needs the keys ['radius']"),
    ({"plane": "XY", "contours": [{"ellipse": {}}]}, "'rectangle'"),
    ({"plane": "XY", "contours": [{"hollow": True, "circle": {"radius": 4}}]}, "first contour"),
    ({"plane": "XY", "contours": [{"name": "top", "circle": {"radius": 4}}]}, "contour name"),
    ({"plane": "XY", "contours": [{"polygon": {"sides": 5, "across_flats": 4}}]}, "odd"),
    ({"plane": "XY", "contours": [{"path": {"start": [0, 0], "segments": [
        {"line_to": [10, 10]}, {"line_to": [10, 0]}, {"line_to": [0, 10]}]}}]}, "crosses itself"),
])  # fmt: skip
def test_errors_are_explicit(tb, args, words):
    assert words in bad(tb, "create_sketch", **{"name": "s", "contours": PLATE, **args})


def test_useless_contour_is_reported(tb):
    contours = [PLATE[0], {"hollow": True, "circle": {"center": [99, 0], "radius": 3}}]
    r = ok(tb, "create_sketch", name="s", plane="XY", contours=contours)
    assert "removes nothing" in r["warnings"][0]


def test_curved_face_is_refused(tb):
    ok(tb, "extrude_circle", part="p", mode="new", base_center=[0, 0, 0], direction="+Z",
       radius=10, distance=10)  # fmt: skip
    faces = ok(tb, "list_entities", part="p", kind="face", filter={"type": "cylinder"})["entities"]
    msg = bad(tb, "create_sketch", name="s", part="p", on_face=faces[0]["id"], contours=PLATE)
    assert "not a planar face" in msg


def test_other_tools_on_an_inclined_direction(tb):
    ok(tb, "extrude_profile", **WEDGE)
    n, at, before = [40, 0, 60], [30, 20, 30], volume(tb)
    into = [-40, 0, -60]
    common = {"part": "p", "mode": "add", "base_center": at, "direction": n, "distance": 5}
    r = ok(tb, "extrude_rectangle", **common, size={"u": 30, "v": 10})
    assert volume(tb) == pytest.approx(before + 1500, rel=1e-6)
    assert np.allclose(r["size_axes"]["u"], [0, 1, 0])
    assert "'u', 'v'" in bad(tb, "extrude_rectangle", **common, size={"x": 3, "y": 3})
    ok(tb, "undo")
    ok(tb, "extrude_polygon", **common, sides=4, radius=5)
    assert volume(tb) == pytest.approx(before + 250, rel=1e-6)
    ok(tb, "undo")
    r = ok(tb, "hole_circle", part="p", center=at, axis=into, pitch_diameter=20, count=4,
           diameter=4, depth=5)  # fmt: skip
    assert r["hole_centers"][0] == [30, 30, 30]  # 0 degrees is horizontal
    assert volume(tb) == pytest.approx(before - 4 * 5 * 4 * math.pi, rel=1e-5)


# ---- names (B4) ------------------------------------------------------------------------
@pytest.fixture
def b4(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True)


def test_faces_are_named_after_the_contours(b4):
    ok(b4, "create_sketch", name="s", plane="XY", contours=PLATE)
    r = ok(b4, "extrude_sketch", part="p", mode="new", sketch="s", distance=10, name="plate")
    want = {"top", "bottom", "bore.side", *(f"outline.{x}" for x in ("u_min", "u_max", "v_min",
            "v_max")), *(f"slot.{x}" for x in ("u_min", "u_max", "v_min", "v_max"))}  # fmt: skip
    assert set(r["new_faces"]) == {f"plate.{x}" for x in want}
    # A contour alone is the whole contour; the end faces are not mixed with it.
    ok(b4, "chamfer", part="p", distance=1, edges=["plate.top/plate.bore"])
    r = ok(b4, "list_entities", part="p", kind="edge", filter={"name": "plate.top/plate.slot"})
    assert r["count"] == 4


def test_sketch_follows_its_face_and_fillets_follow_the_contour(b4):
    ok(b4, "extrude_rectangle", part="p", mode="new", base_center=[0, 0, 0], direction="+Z",
       size={"x": 80, "y": 60}, distance=10, name="base")  # fmt: skip
    ok(b4, "create_sketch", name="s", part="p", on_face="base.top", contours=[
        {"name": "pad", "rectangle": {"size": [30, 20]}}])  # fmt: skip
    ok(b4, "extrude_sketch", part="p", mode="add", sketch="s", distance=5, name="boss")
    ok(b4, "fillet", part="p", radius=2, edges=["boss.top/boss.pad"])
    ok(b4, "edit_step", edits=[{"step": 1, "params": {"distance": 25, "size": {"x": 100}}},
                               {"step": 2, "params": {"contours": {"pad": {"rectangle": {
                                   "size": [40, 30]}}}}}])  # fmt: skip
    box = b4.session.get("p").bounding_box()
    assert pytest.approx(30) == box.max.Z
    r = ok(b4, "list_entities", part="p", kind="face", filter={"name": "fillet_1"})
    assert r["count"] >= 4 and all(26 < f["center"][2] < 30 for f in r["entities"])


def test_face_id_is_kept_as_a_name(b4):
    ok(b4, "extrude_profile", **WEDGE, name="wedge")
    faces = ok(b4, "list_entities", part="p", kind="face", filter={"name": "wedge.seg_3"})
    ok(b4, "create_sketch", name="s", part="p", on_face=faces["entities"][0]["id"],
       contours=[{"circle": {"radius": 3}}])  # fmt: skip
    assert ok(b4, "history")["history"][1]["args"]["on_face"] == "wedge.seg_3"
    r = ok(b4, "extrude_rectangle", part="p", mode="add", on_face="wedge.seg_3",
           size={"u": 10, "v": 6}, distance=4, name="pad")  # fmt: skip
    assert set(r["new_faces"]) == {
        "pad.u_min", "pad.u_max", "pad.v_min", "pad.v_max", "pad.end"
    }  # fmt: skip


def test_old_face_id_is_flagged_after_an_edit(tmp_path):
    b3 = CadToolbox(workdir=tmp_path)
    ok(b3, "extrude_profile", **WEDGE)
    ok(b3, "create_sketch", name="s", part="p", on_face=slope_ref(b3),
       contours=[{"circle": {"radius": 3}}])  # fmt: skip
    ok(b3, "extrude_sketch", part="p", mode="add", sketch="s", distance=2)
    r = ok(b3, "edit_step", step=1, params={"distance": 50})
    assert any("face ids" in w for w in r["warnings"])
