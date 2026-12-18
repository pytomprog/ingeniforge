"""B5: positions given by relations, kept through edits."""

import math

import pytest

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    t = CadToolbox(workdir=tmp_path, named=True, relations=True)
    ok(t, "extrude_rectangle", part="p", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", size={"x": 80, "y": 40}, distance=10)  # fmt: skip
    return t


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def no(tb, tool, **args):
    r = tb.call(tool, args)
    assert not r["ok"], r
    return f"{r['error']} {r['hint']}"


def hole(tb, at, d=6, f=ok, **kw):
    kw = {"through": True, "on_face": "base.top", **kw}
    return f(tb, "hole", part="p", diameter=d, at=at, **kw)


def point(tb, feature):
    return next(c.point for c in tb._live_calls().values() if c.feature == feature)


def test_hole_stays_centered_when_the_base_grows(tb):
    r = hole(tb, {"centered_on": "base.top"})
    assert r["placed"]["entry_point"] == [0, 0, 10]
    r = ok(tb, "edit_step", step=1, params={"size": {"x": 120}, "base_center": [20, 5, 0]})
    assert point(tb, "hole_1") == [20, 5, 10]
    assert r["replayed"][1]["placed"]["entry_point"] == [20, 5, 10]
    assert ok(tb, "history")["history"][1]["placed_at"] == [20, 5, 10]
    ok(tb, "edit_step", step=1, params={"distance": 15})
    assert point(tb, "hole_1") == [20, 5, 15]


def test_distance_from_sides_and_what_is_free(tb):
    r = hole(tb, {"distance_from": {"base.left": 10, "base.front": 8}})
    assert r["placed"]["entry_point"] == [-30, -12, 10]
    assert "not_fixed_by_relations" not in r["placed"]
    r = hole(tb, {"distance_from": {"base.right": 10}}, entry_point=[3, 7, 0])
    assert r["placed"]["entry_point"] == [30, 7, 10]
    assert r["placed"]["not_fixed_by_relations"] == ["position along Y: kept at 7"]
    r = hole(tb, {"centered_on": ["base.left", "base.right"],
                  "distance_from": {"base.back": 8}}, d=4)  # fmt: skip
    assert r["placed"]["entry_point"] == [0, 12, 10]
    r = hole(tb, {"distance_from": {"base.top/base.left": 20}}, d=4)  # an edge
    assert r["placed"]["entry_point"][0] == -20
    ok(tb, "edit_step", step=1, params={"size": {"x": 100}})
    assert point(tb, "hole_1") == [-40, -12, 10]
    assert point(tb, "hole_2") == [40, 7, 10]


def test_distance_is_measured_on_the_side_of_the_start_face(tb):
    """From a rib standing on the base, the distance goes away from the rib."""
    ok(tb, "extrude_rectangle", part="p", mode="add", name="rib", on_face="base.top",
       size={"x": 6, "y": 40}, distance=20)  # fmt: skip
    r = hole(tb, {"distance_from": {"rib.left": 12}})
    assert r["placed"]["entry_point"][0] == -15
    ok(tb, "fillet", part="p", radius=2, edges=["rib.right/base.top"])
    r = hole(tb, {"distance_from": {"rib.right": 12}})
    assert r["placed"]["entry_point"][0] == 15
    ok(tb, "extrude_rectangle", part="p", mode="cut", name="slot", on_face="base.top",
       size={"x": 4, "y": 10}, distance=5, at={"distance_from": {"base.left": 10}})  # fmt: skip
    wall = "slot.left"  # in a slot, the start face is on the other side of the wall
    assert point(tb, "slot")[0] == -30
    assert hole(tb, {"distance_from": {wall: 3}}, d=1)["placed"]["entry_point"][0] == -35


def test_flush_sides_and_end(tb):
    r = ok(tb, "extrude_rectangle", part="p", mode="add", name="wall", on_face="base.top",
           size={"x": 8, "y": 40}, distance=30, at={"flush_with": "base.left"})  # fmt: skip
    assert r["placed"]["base_center"] == [-36, 0, 10]
    r = ok(tb, "extrude_circle", part="p", mode="add", name="post", on_face="base.top", radius=5,
           at={"flush_with": {"base.right": 2, "wall.top": 5}, "centered_on":
               ["base.front", "base.back"]})  # fmt: skip
    assert r["placed"]["base_center"] == [33, 0, 10] and r["placed"]["distance"] == 25
    ok(tb, "edit_step", step=2, params={"distance": 40})
    assert pytest.approx(50) == tb.session.get("p").bounding_box().max.Z
    (top,) = tb._names("p").find_faces("post.top")
    assert pytest.approx(45) == tb.session.get("p").faces()[top].center().Z
    r = hole(tb, {"flush_with": "base.bottom"}, through=False)
    assert r["placed"]["depth"] == 10
    assert "Keep one" in no(tb, "extrude_circle", part="p", mode="add", on_face="base.top",
                            radius=2, distance=3, at={"flush_with": "wall.top"})  # fmt: skip
    assert "not ahead" in no(tb, "extrude_circle", part="p", mode="add", on_face="base.top",
                             radius=2, at={"flush_with": "base.bottom"})  # fmt: skip
    assert "Missing argument 'distance'" in no(
        tb, "extrude_circle", part="p", mode="add", on_face="base.top", radius=2)  # fmt: skip


def test_coaxial_offset_and_other_part(tb):
    ok(tb, "extrude_circle", part="p", mode="add", name="boss", on_face="base.top", radius=10,
       distance=12, at={"distance_from": {"base.left": 20}})  # fmt: skip
    r = hole(tb, {"coaxial_with": "boss.side"}, on_face="boss.top")
    assert r["placed"]["entry_point"] == [-20, 0, 22]
    r = hole(tb, {"coaxial_with": "boss.side", "offset": [25, 0, 0]}, name="far")
    assert r["placed"]["entry_point"] == [5, 0, 10]
    ok(tb, "edit_step", step=2, params={"at": {"distance_from": {"base.left": 30}}})
    assert point(tb, "hole_1") == [-10, 0, 22] and point(tb, "far") == [15, 0, 10]
    r = ok(tb, "extrude_circle", part="pin", mode="new", base_center=[0, 0, 30], direction="+Z",
           radius=3, distance=20, at={"coaxial_with": "p:hole_1.side"})  # fmt: skip
    assert r["placed"]["base_center"] == [-10, 0, 30]
    assert "leaves the start plane" in hole(tb, {"offset": [0, 0, 1]}, f=no)
    assert "along" in hole(tb, {"coaxial_with": "boss.side"}, f=no, on_face="base.left")
    assert "has no axis" in hole(tb, {"coaxial_with": "base.left"}, f=no)
    assert "not in an existing part" in no(
        tb, "extrude_circle", part="q", mode="new", base_center=[0, 0, 0], direction="+Z",
        radius=3, distance=20, at={"coaxial_with": "boss.side"})  # fmt: skip


def test_symmetric_to_another_hole(tb):
    hole(tb, {"distance_from": {"base.left": 10, "base.front": 8}}, name="a")
    r = hole(tb, {"symmetric_to": {"feature": "a", "about": ["base.left", "base.right"]}}, name="b")
    assert r["placed"]["entry_point"] == [30, -12, 10]
    r = hole(tb, {"symmetric_to": {"feature": "b", "about": "XZ"}}, name="c")
    assert r["placed"]["entry_point"] == [30, 12, 10]
    ok(
        tb,
        "edit_step",
        step=2,
        params={"at": {"distance_from": {"base.left": 15, "base.front": 8}}},
    )
    assert point(tb, "b") == [25, -12, 10] and point(tb, "c") == [25, 12, 10]
    ok(tb, "rename", feature="a", to="first")
    ok(tb, "rename", feature="base", to="plate")
    ok(tb, "edit_step", step=1, params={"size": {"x": 100}})
    assert point(tb, "b") == [35, -12, 10]
    assert "no placed feature" in hole(
        tb, {"symmetric_to": {"feature": "zz", "about": "XZ"}}, f=no, on_face="plate.top"
    )


def hub(tb):
    ok(tb, "extrude_circle", part="h", mode="new", name="hub", base_center=[0, 0, 0],
       direction="+Z", radius=20, distance=15)  # fmt: skip
    ok(tb, "hole", part="h", name="bore", on_face="hub.top", diameter=16, through=True)


def key_top(tb):
    """Y of the bottom of the keyway."""
    (i,) = tb._names("h").find_faces("key.back")
    return tb.session.get("h").faces()[i].center().Y


def test_keyway_follows_the_bore(tb):
    """V01: the groove still opens into the bore, with the same depth, after the edit."""
    hub(tb)
    r = ok(tb, "extrude_rectangle", part="h", mode="cut", name="key", on_face="hub.top",
           size={"x": 5}, at={"flush_with": "hub.bottom", "opens_into": {
               "face": "bore.side", "direction": "+Y", "depth": 2.8}})  # fmt: skip
    assert key_top(tb) == pytest.approx(10.8) and r["warnings"] == []
    assert r["placed"]["size"] == {"x": 5, "y": 10.8} and r["placed"]["distance"] == 15
    for d in (24, 10):
        r = ok(tb, "edit_step", step=3, params={"diameter": d})
        assert key_top(tb) == pytest.approx(d / 2 + 2.8) and r["warnings"] == []
        assert r["parts"]["h"]["solids"] == 1
        bore = tb._names("h").find_faces("bore.side")
        assert all(tb.session.get("h").faces()[i].area < math.pi * d * 15 - 1 for i in bore)
    assert "Leave y out" in no(
        tb, "extrude_rectangle", part="h", mode="cut", on_face="hub.top", size={"x": 5, "y": 3},
        distance=3, at={"opens_into": {"face": "bore.side", "direction": "+Y", "depth": 2}}
    )  # fmt: skip


def test_cut_prolonged_into_the_bore(tb):
    hub(tb)
    r = ok(tb, "extrude_rectangle", part="h", mode="cut", name="key", on_face="hub.top",
           size={"x": 4, "y": 2}, distance=5, at={"offset": [0, 12, 0],
                                                  "opens_into": "bore.side"})  # fmt: skip
    assert key_top(tb) == pytest.approx(13) and r["placed"]["size"]["y"] == 13
    r = ok(tb, "hole", part="h", name="oil", entry_point=[20, 0, 7], direction="-X", diameter=3,
           at={"opens_into": "bore.side"})  # fmt: skip
    assert r["placed"]["depth"] == 20 and r["part_summary"]["solids"] == 1
    assert "do not meet" in no(tb, "hole", part="h", entry_point=[10, 12, 7], direction="-X",
                               diameter=3, at={"opens_into": "bore.side"})  # fmt: skip
    assert "not the wall of a cylindrical hole" in no(
        tb, "hole", part="h", entry_point=[20, 0, 7], direction="-X", diameter=3,
        at={"opens_into": "hub.side"})  # fmt: skip


def test_refusals(tb):
    text = hole(tb, {"concentric": "base.top"}, f=no)
    assert "Unknown relation" in text and "coaxial_with" in text and "opens_into" in text
    text = hole(tb, {"centered_on": "base.top", "distance_from": {"base.left": 10}}, f=no)
    assert "contradict" in text and "30 mm" in text and "centered_on 'base.top'" in text
    r = hole(tb, {"centered_on": "base.top", "distance_from": {"base.left": 40}})  # they agree
    assert r["placed"]["entry_point"] == [0, 0, 10]
    text = no(tb, "edit_step", step=1, params={"size": {"x": 100}})  # no longer
    assert "step 2" in text and "contradict" in text
    assert pytest.approx(80) == tb.session.get("p").bounding_box().size.X
    assert "parallel to the start plane" in hole(tb, {"distance_from": {"base.bottom": 3}}, f=no)
    assert "Closest names" in hole(tb, {"centered_on": "base.tip"}, f=no)
    assert "not parallel" in hole(tb, {"centered_on": ["base.left", "base.front"]}, f=no)
    hole(tb, {}, f=no)


def test_inclined_start_face(tb):
    ok(tb, "extrude_profile", part="w", mode="new", name="wedge", distance=40, side="positive",
       profile={"plane": "XZ", "offset": 0, "start": [0, 0],
                "segments": [{"line_to": [40, 0]}, {"line_to": [0, 30]}]})  # fmt: skip
    slope = "wedge.seg_2"
    r = ok(tb, "hole", part="w", on_face=slope, diameter=4, depth=5,
           at={"centered_on": slope})  # fmt: skip
    assert r["placed"]["entry_point"] == pytest.approx([20, 20, 15])
    # 10 mm from the bottom edge, measured on the slope.
    r = ok(tb, "hole", part="w", on_face=slope, diameter=4, depth=5,
           at={"distance_from": {"wedge.seg_1": 10}})  # fmt: skip
    assert r["placed"]["entry_point"] == pytest.approx([32, 20, 6])


def test_relations_follow_delete_bar_and_save(tb, tmp_path):
    from ingeniforge.mcp_server.files import FileTools

    hole(tb, {"centered_on": "base.top"})
    hole(tb, {"coaxial_with": "hole_1.side"}, d=10, depth=3, through=False)
    assert "confirm=" in no(tb, "delete_step", steps=[2])  # hole_2 depends on it
    ok(tb, "set_insert_point", after=1)
    ok(tb, "edit_step", step=1, params={"size": {"x": 60}, "base_center": [10, 0, 0]})
    ok(tb, "set_insert_point", after="end")
    assert point(tb, "hole_2") == [10, 0, 10]
    FileTools(tb, tmp_path)
    ok(tb, "save_model", name="rel")
    other = CadToolbox(workdir=tmp_path, named=True, relations=True)
    FileTools(other, tmp_path)
    ok(other, "load_model", name="rel")
    ok(other, "edit_step", step=1, params={"base_center": [0, 0, 0]})
    assert point(other, "hole_2") == [0, 0, 10]


def test_ids_are_stored_as_names(tb):
    (i,) = tb._names("p").find_faces("base.left")
    hole(tb, {"distance_from": {f"F{i}": 10}})
    assert tb._calls[2].args["at"] == {"distance_from": {"base.left": 10}}


def test_b4_has_no_relations(tmp_path):
    b4 = CadToolbox(workdir=tmp_path, named=True)
    for t in b4.tools.values():
        assert not {"at", "constraints"} & set(t.schema["properties"])
    assert "distance" in b4.tools["extrude_circle"].schema["required"]
    with pytest.raises(ValueError):
        CadToolbox(workdir=tmp_path, relations=True)


def test_turn_a_keyway_with_edit_step(tb):
    """A user's manual test of 2026-12-15: the edit was refused, the step had to be made again."""

    def into(d):
        return {"opens_into": {"face": "bore.side", "direction": d, "depth": 1.4},
                "flush_with": "link.bottom"}  # fmt: skip

    def back(name, axis):
        (i,) = tb._names("q").find_faces(name)
        return getattr(tb.session.get("q").faces()[i].center(), axis)

    arc = {"name": "p", "path": {"start": [3.3333, 19.7203], "segments": [
        {"line_to": [61.6667, 9.8601]}, {"arc_to": [61.6667, -9.8601], "through": [70, 0]},
        {"line_to": [3.3333, -19.7203]},
        {"arc_to": [3.3333, 19.7203], "through": [-20, 0]}]}}  # fmt: skip
    r = ok(tb, "create_sketch", name="s", plane="XY", contours=[arc])
    assert r["extent_uv"][1][1] == pytest.approx(20, abs=1e-3)  # top of the arc, not its ends
    ok(tb, "extrude_sketch", part="q", mode="new", sketch="s", distance=10, name="link")
    ok(tb, "hole", part="q", name="bore", diameter=6, through=True, on_face="link.top",
       at={"coaxial_with": "link.p.seg_4"})  # fmt: skip
    # No position given: centered on the bore (the face center is elsewhere).
    r = ok(tb, "extrude_rectangle", part="q", name="key", mode="cut", on_face="link.top",
           size={"x": 2.5}, at=into("+Y"))  # fmt: skip
    assert r["placed"]["base_center"] == pytest.approx([0, 2.2, 10], abs=1e-3)
    assert "not_fixed_by_relations" not in r["placed"]
    volume = tb.session.get("q").volume
    step = r["step"]
    edits = (
        {"size": {"y": 2.5}, "at": into("+X")},  # his first call
        {"size": {"x": None, "y": 2.5}, "at": into("+X")},  # his second one
        {"at": into("+X")},  # the width follows
    )
    for params in edits:
        ok(tb, "edit_step", step=step, params=params)
        assert tb._calls[step].args["size"] == {"y": 2.5}
        assert back("key.right", "X") == pytest.approx(4.4, abs=1e-3)
        assert tb.session.get("q").volume == pytest.approx(volume, abs=0.01)
        ok(tb, "undo")
    ok(tb, "edit_step", step=step, params={"at": into("-Y")})
    assert tb._calls[step].args["size"] == {"x": 2.5}
    # The keyway follows its bore when it moves.
    ok(tb, "edit_step", step=step - 1, params={"at": {"offset": [8, 3, 0]}})
    assert point(tb, "key") == pytest.approx([8, 0.8, 10], abs=1e-3)


def test_edit_step_changes_or_removes_any_relation(tb):
    hole(tb, {"centered_on": "base.top", "offset": [5, 0, 0]})
    ok(tb, "edit_step", step=2, params={"at": {"offset": None}})
    assert point(tb, "hole_1") == [0, 0, 10]
    ok(tb, "edit_step", step=2, params={"at": {"centered_on": None, "distance_from": {
        "base.left": 10}}})  # fmt: skip
    assert point(tb, "hole_1") == [-30, 0, 10]
    ok(tb, "edit_step", step=2, params={"at": None, "entry_point": [7, 7, 0]})
    assert point(tb, "hole_1") == [7, 7, 10] and "at" not in tb._calls[2].args
