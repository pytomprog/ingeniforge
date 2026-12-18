"""B4: names given at creation, followed through operations, usable as references."""

import math

import pytest

from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.naming.topo import get_names


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True)


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def box(tb, part="p", mode="new", c=(0, 0, 0), x=40, y=30, h=20, **kw):
    return ok(tb, "extrude_rectangle", part=part, mode=mode, base_center=list(c),
              direction="+Z", size={"x": x, "y": y}, distance=h, **kw)  # fmt: skip


def cyl(tb, part="p", mode="new", c=(0, 0, 0), r=10, h=20, **kw):
    return ok(tb, "extrude_circle", part=part, mode=mode, base_center=list(c),
              direction="+Z", radius=r, distance=h, **kw)  # fmt: skip


def names(tb, part="p"):
    return [n[0] for n in get_names(tb.session.get(part))]


def face(tb, name, part="p"):
    (i,) = tb._names(part).find_faces(name)
    return tb.session.get(part).faces()[i]


def center(f):
    return tuple(round(c, 4) for c in tuple(f.center()))


# ---- creation ----------------------------------------------------------------------------
def test_box_and_cylinder_roles(tb):
    r = box(tb, name="base")
    assert r["feature"] == "base"
    assert sorted(r["new_faces"]) == sorted(
        f"base.{s}" for s in ("top", "bottom", "left", "right", "front", "back")
    )
    assert center(face(tb, "base.top")) == (0, 0, 20)
    assert center(face(tb, "base.front")) == (0, -15, 10)
    assert center(face(tb, "base.right")) == (20, 0, 10)
    r = cyl(tb, part="c")
    assert sorted(r["new_faces"]) == ["cylinder_1.bottom", "cylinder_1.side", "cylinder_1.top"]


def test_profile_segments_keep_the_order_given(tb):
    ok(tb, "extrude_profile", part="p", mode="new", distance=10, name="l",
       profile={"plane": "XZ", "start": [0, 0], "segments": [
           {"line_to": [50, 0]}, {"line_to": [50, 8]}, {"line_to": [8, 8]},
           {"line_to": [8, 40]}, {"line_to": [0, 40]}]})  # fmt: skip
    assert center(face(tb, "l.seg_1")) == (25, 5, 0)
    assert center(face(tb, "l.seg_3")) == (29, 5, 8)
    assert center(face(tb, "l.seg_6")) == (0, 5, 20)  # closing line
    assert center(face(tb, "l.front"))[1] == 0 and center(face(tb, "l.back"))[1] == 10


@pytest.mark.parametrize("angle", [360, 120])
def test_revolve_segments(tb, angle):
    ok(tb, "revolve_profile", part="p", mode="new", axis_point=[0, 0, 0], axis_direction="+Z",
       angle=angle, name="r", profile={"plane": "XZ", "start": [0, 0], "segments": [
           {"line_to": [20, 0]}, {"line_to": [20, 5]}, {"line_to": [8, 5]},
           {"line_to": [8, 30]}, {"line_to": [0, 30]}]})  # fmt: skip
    expected = {f"r.seg_{i}" for i in (1, 2, 3, 4, 5)}
    assert set(names(tb)) == expected | ({"r.start", "r.end"} if angle < 360 else set())
    assert face(tb, "r.seg_2").geom_type.name == "CYLINDER"
    assert face(tb, "r.seg_2").radius == pytest.approx(20)
    assert center(face(tb, "r.seg_3"))[2] == 5


def test_sweep_tube(tb):
    ok(tb, "sweep", part="p", mode="new", section={"circle": {"radius": 5, "inner_radius": 3}},
       path={"start": [0, 0, 0], "segments": [
           {"line_to": [0, 0, 30]},
           {"arc_to": [20, 0, 50], "through": [20 - 20 * math.sqrt(0.5), 0, 30 + 20 * math.sqrt(0.5)]},  # noqa: E501
           {"line_to": [50, 0, 50]}]})  # fmt: skip
    want = {"start", "end"} | {f"{k}_{i}" for k in ("side", "inner") for i in (1, 2, 3)}
    assert set(names(tb)) == {f"sweep_1.{n}" for n in want}
    assert center(face(tb, "sweep_1.end"))[0] == 50


def test_duplicate_and_bad_feature_names(tb):
    box(tb, name="base")
    args = {"part": "p", "entry_point": [0, 0, 20], "direction": "-Z", "diameter": 5,
            "through": True}  # fmt: skip
    assert "already used" in tb.call("hole", {**args, "name": "base"})["error"]
    assert "Invalid feature name" in tb.call("hole", {**args, "name": "F1"})["error"]
    assert ok(tb, "hole", **args)["feature"] == "hole_1"
    tb.call("undo")
    assert ok(tb, "hole", **args)["feature"] == "hole_1"  # number freed by undo


# ---- propagation ---------------------------------------------------------------------------
def test_names_follow_booleans_and_merged_faces(tb):
    box(tb, name="base")
    r = box(tb, mode="add", c=(40, 0, 0), name="ext")  # same height: top faces merge
    assert "ext.top" not in r["new_faces"] and "base.right" in r["removed_faces"]
    assert center(face(tb, "base.top")) == center(face(tb, "ext.top")) == (20, 0, 20)
    r = ok(tb, "hole", part="p", entry_point=[40, 0, 20], direction="-Z", diameter=6, depth=8)
    assert sorted(r["new_faces"]) == ["hole_1.end", "hole_1.side"]
    assert center(face(tb, "hole_1.end")) == (40, 0, 12)


def test_split_face_and_pieces(tb):
    box(tb, name="base")
    box(tb, mode="cut", c=(0, 0, 15), x=10, y=30, h=5, name="slot")
    idx = tb._names("p")
    assert len(idx.find_faces("base.top")) == 2
    left, right = (tb.session.get("p").faces()[idx.find_faces(f"base.top#{k}")[0]] for k in (1, 2))
    assert left.center().X < 0 < right.center().X
    assert center(face(tb, "slot.bottom")) == (0, 0, 15)  # floor of the slot
    assert "no" not in tb.call("measure", {"a": "p:slot.bottom", "b": "p:base.bottom"})


def test_fillet_chamfer_and_shell_names(tb):
    box(tb, name="base")
    r = ok(tb, "fillet", part="p", radius=4, edges=["base.left/base.front", "base.right/base.back"])
    assert sorted(r["new_faces"]) == ["fillet_1.1", "fillet_1.2"]
    f1 = face(tb, "fillet_1.1")
    assert f1.center().X < 0 and f1.center().Y < 0
    r = ok(tb, "shell", part="p", thickness=2, faces=["base.top"], name="cavity")
    assert center(face(tb, "cavity.base.bottom")) == (0, 0, 2)
    assert "cavity.fillet_1.1" in r["new_faces"]
    assert center(face(tb, "base.top"))[2] == 20  # the rim
    assert pytest.approx(-18) == face(tb, "cavity.base.left").center().X


def test_every_face_is_named_once(tb):
    box(tb, name="base")
    ok(tb, "hole_circle", part="p", center=[0, 0, 20], axis="-Z", pitch_diameter=20, count=4,
       diameter=4, through=True)  # fmt: skip
    ok(tb, "chamfer", part="p", distance=0.5, edges=["base.top/holes_1.*.side"])
    box(tb, mode="intersect", c=(0, 0, -1), x=38, y=50, h=50, name="trim")
    shown = tb._names("p").face_names
    assert len(set(shown)) == len(shown) == len(tb.session.get("p").faces())
    assert {"trim.left", "trim.right", "base.front", "holes_1.3.side"} <= set(shown)
    assert not any("face_" in n or "body" in n for n in shown)


def test_pattern_mirror_and_copies(tb):
    box(tb, x=100, name="base")
    ok(tb, "hole", part="p", entry_point=[-40, 0, 20], direction="-Z", diameter=6, through=True)
    ok(tb, "linear_pattern", part="p", feature_step=2, direction="+X", count=3, spacing=20)
    assert {"hole_1.side", "pattern_1.2.side", "pattern_1.3.side"} <= set(names(tb))
    assert pytest.approx(0) == face(tb, "pattern_1.3.side").bounding_box().center().X
    ok(tb, "mirror", part="p", plane="YZ", feature_step=2)
    assert pytest.approx(40) == face(tb, "mirror_1.2.side").bounding_box().center().X
    ok(tb, "move_part", part="p", vector=[0, 100, 0], copy_as="q")
    assert center(face(tb, "q.base.top", "q"))[1] == 100
    ok(tb, "move_part", part="p", vector=[0, 0, 5])
    assert center(face(tb, "base.top"))[2] == 25


# ---- references ------------------------------------------------------------------------------
def test_edge_references(tb):
    box(tb, name="base")
    ok(tb, "hole", part="p", entry_point=[0, 0, 20], direction="-Z", diameter=6, through=True)
    idx = tb._names("p")
    edges = tb.session.get("p").edges()
    (rim,) = idx.find_edges("hole_1.side/base.top")
    assert edges[rim].radius == pytest.approx(3) and edges[rim].arc_center.Z == 20
    assert len(idx.find_edges("base/base")) == 12
    assert len(idx.find_edges("base.top/*")) == 5
    assert len(idx.find_edges("base.top/base")) == 4  # outline only
    with pytest.raises(Exception, match="share no edge"):
        idx.find_edges("base.top/base.bottom")
    r = tb.call("fillet", {"part": "p", "radius": 1, "edges": ["base.tpo/base.left"]})
    assert "base.top" in r["hint"]
    r = tb.call("fillet", {"part": "p", "radius": 1, "edges": ["base.top"]})
    assert "two faces" in r["hint"]


def test_list_entities_by_name(tb):
    box(tb, name="base")
    ok(tb, "hole", part="p", entry_point=[0, 0, 20], direction="-Z", diameter=6, through=True)
    r = ok(tb, "list_entities", part="p", kind="edge",
           filter={"between": ["base.top", "hole_1.side"]})  # fmt: skip
    assert r["count"] == 1 and r["entities"][0]["name"] == "base.top/hole_1.side"
    assert "faces" not in r["entities"][0]
    r = ok(tb, "list_entities", part="p", kind="face", filter={"feature": "hole_1"})
    assert [e["name"] for e in r["entities"]] == ["hole_1.side"]
    r = ok(tb, "list_entities", part="p", kind="face", filter={"normal": "+Z", "extreme": "max_z"})
    assert r["entities"][0]["name"] == "base.top"
    assert "base.top" in ok(tb, "get_state")["state"]["parts"]["p"]["face_names"]


def test_on_face(tb):
    box(tb, name="base")
    r = cyl_on = ok(tb, "extrude_circle", part="p", mode="add", on_face="base.top", radius=5,
                    distance=10, name="boss")  # fmt: skip
    assert cyl_on["placed"] == {"base_center": [0, 0, 20], "direction": "+Z"}
    r = ok(tb, "hole", part="p", on_face="boss.top", entry_point=[0, 0, 0], diameter=4, depth=5)
    assert r["placed"]["entry_point"] == [0, 0, 30] and r["placed"]["direction"] == "-Z"
    r = ok(tb, "extrude_profile", part="p", mode="add", on_face="base.right", distance=5,
           profile={"start": [-5, 0],
                    "segments": [{"line_to": [5, 0]}, {"line_to": [0, 8]}]})  # fmt: skip
    assert r["placed"] == {"plane": "YZ", "offset": 20.0, "side": "positive"}
    assert ok(tb, "bbox", part="p")["max"][0] == 25
    r = tb.call("hole", {"part": "p", "on_face": "boss.side", "diameter": 2, "depth": 1})
    assert "not a planar face" in r["error"]
    r = tb.call("hole", {"part": "p", "diameter": 2, "depth": 1})
    assert "entry_point" in r["error"] and "on_face" in r["hint"]


# ---- upstream edits: the point of B4 -----------------------------------------------------------
def test_edit_keeps_fillets_on_the_right_edges(tb):
    box(tb, name="base", x=70, y=40, h=15)
    ok(tb, "fillet", part="p", radius=2, edges=["base.top/base"])
    for x in (-20, 20):
        ok(tb, "hole", part="p", on_face="base.top", entry_point=[x, 0, 0], diameter=8,
           through=True)  # fmt: skip
    ok(tb, "chamfer", part="p", distance=1, edges=["base.top/hole_1.side", "base.top/hole_2.side"])
    r = ok(tb, "edit_step", edits=[
        {"step": 1, "params": {"distance": 25}},
        {"step": 3, "params": {"entry_point": [-25, 0, 0]}},
        {"step": 4, "params": {"entry_point": [25, 0, 0]}}])  # fmt: skip
    assert r["parts"]["p"]["bbox"]["max"] == [35, 20, 25] and r["step"] == 5
    assert sorted(e["center"][0] for e in r["replayed"][4]["edges"]) == [-25, 25]
    from shape_checks import run_checks

    res = run_checks(tb.session.get("p"), [
        {"kind": "bbox", "min": [-35, -20, 0], "max": [35, 20, 25]},
        {"kind": "cylinders", "radius": 4, "axis": "Z", "convex": False, "count": 2,
         "at": [[-25, 0, 0], [25, 0, 0]]},
        {"kind": "cylinders", "radius": 2, "axis": "X", "convex": True, "count": 2},
        {"kind": "cylinders", "radius": 2, "axis": "Y", "convex": True, "count": 2},
        {"kind": "plane", "normal": "-Z", "coord": 0, "count": 1},
        {"kind": "solids", "count": 1}])  # fmt: skip
    assert res["all_ok"], res


def test_ids_given_by_the_agent_are_stored_as_names(tb):
    """More holes renumber the edges: ids would move, names do not."""
    box(tb, name="base", x=60, y=60, h=10)
    ok(tb, "hole_circle", part="p", center=[0, 0, 10], axis="-Z", pitch_diameter=40, count=4,
       diameter=5, through=True)  # fmt: skip
    rims = ok(tb, "list_entities", part="p", kind="edge",
              filter={"type": "circle", "extreme": "max_z"})["entities"]  # fmt: skip
    ok(tb, "chamfer", part="p", distance=1, edges=[rims[0]["id"]])
    assert ok(tb, "history")["history"][2]["args"]["edges"] == [rims[0]["name"]]
    before = rims[0]["center"]
    r = ok(tb, "edit_step", step=1, params={"size": {"x": 80}})
    assert r["replayed"][2]["edges"][0]["center"] == before


def test_pattern_reference_follows_the_count(tb):
    cyl(tb, name="disc", r=50, h=12)
    ok(tb, "hole_circle", part="p", on_face="disc.top", pitch_diameter=70, count=6, diameter=9,
       center=[0, 0, 0], through=True, name="bolts")  # fmt: skip
    ok(tb, "chamfer", part="p", distance=1, edges=["disc.top/bolts.*.side"])
    r = ok(tb, "edit_step", edits=[{"step": 1, "params": {"distance": 18}},
                                   {"step": 2, "params": {"count": 8}}])  # fmt: skip
    edges = r["replayed"][2]["edges"]
    assert len(edges) == 8 and {e["center"][2] for e in edges} == {18}


def test_failed_edit_changes_nothing(tb):
    box(tb, name="base")
    ok(tb, "hole", part="p", entry_point=[0, 0, 20], direction="-Z", diameter=6, depth=5)
    ok(tb, "fillet", part="p", radius=2, edges=["base.top/base"])
    shape, hist = tb.session.get("p"), tb.session.history
    r = tb.call("edit_step", {"step": 1, "params": {"distance": 30}})
    assert not r["ok"] and "step 2 (hole)" in r["error"] and "`edits`" in r["hint"]
    assert tb.session.get("p") is shape and tb.session.history == hist
    moved = {"step": 2, "params": {"entry_point": [0, 0, 30]}}
    assert ok(tb, "edit_step", edits=[{"step": 1, "params": {"distance": 30}}, moved])
    assert "no argument" in tb.call("edit_step", {"step": 3, "params": {"distance": 1}})["error"]
    assert "change nothing" in tb.call("edit_step", {"step": 3, "params": {"radius": 2}})["error"]
    assert not tb.call("edit_step", {"step": 9, "params": {"radius": 2}})["ok"]


def test_undo_after_edit_and_second_edit(tb):
    box(tb, name="base")
    ok(tb, "hole", part="p", on_face="base.top", diameter=6, through=True)
    ok(tb, "edit_step", step=1, params={"distance": 30})
    ok(tb, "edit_step", step=1, params={"distance": 40})
    assert ok(tb, "bbox", part="p")["max"][2] == 40
    ok(tb, "undo")  # the second edit, as a whole
    assert ok(tb, "bbox", part="p")["max"][2] == 30 and "hole_1.side" in names(tb)
    ok(tb, "undo")
    assert len(tb.session.history) == 2
    ok(tb, "undo")  # then the hole
    assert "hole_1.side" not in names(tb) and len(tb.session.history) == 1


def test_warnings_and_render_use_names(tb):
    cyl(tb, r=30, name="hub")
    ok(tb, "hole", part="p", on_face="hub.top", diameter=12, through=True, name="bore")
    r = box(tb, mode="cut", c=(7.25, 0, 0), x=2.5, y=4, h=20, name="key")
    assert any("bore.side" in w and "key.left" in w for w in r["warnings"])
    r = ok(tb, "render", part="p", views=["iso"], labels="all")
    assert "hub.top" in r["views"][0]["visible_faces"]
    assert "hub.side/hub.top" in r["views"][0]["visible_edges"].values()
    assert ok(tb, "render", part="p", labels=["hub.top/bore.side"])["views"][0]["visible_edges"]


# ---- the same edits without names (B3) -----------------------------------------------------------
def test_b3_edit_warns_about_ids_and_has_no_names(tmp_path):
    tb = CadToolbox(workdir=tmp_path)
    r = box(tb, x=60, y=60, h=10)
    assert "feature" not in r and "name" not in tb.tools["hole"].schema["properties"]
    rims = ok(tb, "list_entities", part="p", kind="edge", filter={"extreme": "max_z"})
    assert "name" not in rims["entities"][0]
    ok(tb, "fillet", part="p", radius=1, edges=[rims["entities"][0]["id"]])
    r = ok(tb, "edit_step", step=1, params={"distance": 20})
    assert any("may now designate other edges" in w for w in r["warnings"])
    assert r["replayed"][1]["edges"] and "name" not in r["replayed"][1]["edges"][0]
    assert ok(tb, "history")["history"][1]["args"]["radius"] == 1
