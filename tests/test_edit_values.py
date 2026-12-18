"""edit_step can change any value of a step, given alone, and says what to do otherwise.

Found by changing every argument of every step of 25 parts and comparing with the same part made
from scratch (2026-12-15), and in a user's manual tests of the same day."""

import pytest

from ingeniforge.mcp_server.editing import merge_args
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True)
    ok(tb, "extrude_rectangle", part="p", mode="new", base_center=[0, 0, 0], direction="+Z",
       distance=20, size={"x": 80, "y": 50}, name="base")  # fmt: skip
    return tb


def ok(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def no(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert not r["ok"], r
    return r["error"] + " " + (r["hint"] or "")


def change(tb, step, **params):
    ok(tb, "edit_step", step=step, params=params)
    return tb._calls[step].args


def test_one_way_replaces_the_other(tb):
    ok(tb, "hole", part="p", on_face="base.top", diameter=6, through=True)
    ok(tb, "extrude_polygon", part="p", mode="add", on_face="base.right", sides=6, across_flats=10,
       distance=5)  # fmt: skip
    ok(tb, "fillet", part="p", radius=1, edges=["base.left/base.front"])
    assert "through" not in change(tb, 2, depth=4)
    assert "depth" not in change(tb, 2, through=True)
    assert "across_flats" not in change(tb, 3, radius=7)
    assert "edges" not in change(tb, 4, edge_filter={"between": ["base.left", "base.back"]})
    ok(tb, "create_sketch", name="s", part="p", on_face="base.top",
       contours=[{"circle": {"radius": 5}}])  # fmt: skip
    args = change(tb, 5, plane="XY", offset=30)
    assert not {"part", "on_face"} & set(args)
    assert "plane" not in change(tb, 5, part="p", on_face="base.top")
    # Both given in the same call: refused, as in a first call.
    assert "either" in no(tb, "edit_step", step=2, params={"depth": 4, "through": True})


def test_one_distance_changed_keeps_the_other(tb):
    """It was lost in silence, and the hole went to the middle of the face."""
    ok(tb, "hole", part="p", on_face="base.top", diameter=6, depth=5,
       at={"distance_from": {"base.right": 10, "base.back": 8}})  # fmt: skip
    change(tb, 2, at={"distance_from": {"base.right": 12}})
    assert tb._calls[2].point == [28, 17, 20]
    # From the face opposite: it replaces the one along the same direction.
    args = change(tb, 2, at={"distance_from": {"base.left": 12}})
    assert args["at"]["distance_from"] == {"base.left": 12, "base.back": 8}
    assert tb._calls[2].point == [-28, 17, 20]
    change(tb, 2, at={"distance_from": {"base.left": None}})
    assert tb._calls[2].point == [0, 17, 20]
    assert "at" not in change(tb, 2, at={"distance_from": {"base.back": None}})


def test_part_of_a_keyway_relation(tb):
    ok(tb, "hole", part="p", on_face="base.top", diameter=10, through=True, name="bore")
    ok(tb, "extrude_rectangle", part="p", mode="cut", on_face="base.top", size={"x": 3}, at={
        "opens_into": {"face": "bore.side", "direction": "+Y", "depth": 1.4},
        "flush_with": "base.bottom"})  # fmt: skip
    args = change(tb, 3, at={"opens_into": {"direction": "+X"}})
    assert args["at"]["opens_into"] == {"face": "bore.side", "direction": "+X", "depth": 1.4}
    assert args["size"] == {"y": 3}
    assert change(tb, 3, at={"opens_into": {"depth": 2}})["at"]["opens_into"]["direction"] == "+X"


def test_turn_a_rectangle(tb):
    for size in ({"y": 50, "z": 30}, {"z": 30}):
        assert change(tb, 1, direction="+X", size=size)["size"] == {"y": 50, "z": 30}
        ok(tb, "undo")


def test_objects_given_partially(tb):
    tube = {"circle": {"radius": 4, "inner_radius": 3}}
    ok(tb, "sweep", part="t", mode="new", section=tube,
       path={"start": [0, 0, 50], "segments": [{"line_to": [0, 0, 90]}]})  # fmt: skip
    assert change(tb, 2, section={"circle": {"radius": 5}})["section"]["circle"] == {
        "radius": 5, "inner_radius": 3}  # fmt: skip
    path = change(tb, 2, path={"segments": [{"line_to": [0, 0, 80]}]})["path"]
    assert path["start"] == [0, 0, 50]
    ok(tb, "create_sketch", name="s", plane="XY",
       contours=[{"name": "o", "circle": {"radius": 5}}])  # fmt: skip
    rect = {"rectangle": {"size": [4, 6]}}
    assert change(tb, 3, contours={"o": rect})["contours"] == [{"name": "o", **rect}]


def test_ids_are_those_of_the_model_shown(tb):
    """F3 or E5 read on the final model, given for an earlier step."""
    ok(tb, "fillet", part="p", radius=2, edges=["base.left/base.front"])
    ok(tb, "hole", part="p", on_face="base.top", diameter=6, through=True)
    names = tb._names("p")
    e = names.edge_names.index("base.back/base.right")
    f = names.face_names.index("base.bottom")
    assert change(tb, 2, edges=[f"E{e}"])["edges"] == ["base.back/base.right"]
    assert change(tb, 3, on_face=f"F{f}", direction=None)["on_face"] == "base.bottom"


def test_several_edits_of_one_step_add_up(tb):
    ok(tb, "edit_step", edits=[{"step": 1, "params": {"size": {"x": 70}}},
                               {"step": 1, "params": {"size": {"y": 40}}}])  # fmt: skip
    assert tb._calls[1].args["size"] == {"x": 70, "y": 40}


def test_messages(tb):
    assert "rename" in no(tb, "edit_step", step=1, params={"name": "x"})
    said = no(tb, "edit_step", step=1, params={"distance": 20})
    assert "change nothing" in said and "'distance': 20" in said
    assert "null removes" in no(tb, "edit_step", step=1, params={"mode": "cut"})


def test_merge_leaves_the_given_arguments_alone():
    args = {"at": {"distance_from": {"a.left": 1}}, "size": {"x": 1, "y": 2}}
    params = {"at": {"distance_from": {"a.left": None, "a.front": 3}}, "size": {"x": None, "z": 4}}
    kept = (repr(args), repr(params))
    assert merge_args(args, params) == {"at": {"distance_from": {"a.front": 3}},
                                        "size": {"y": 2, "z": 4}}  # fmt: skip
    assert (repr(args), repr(params)) == kept


def test_counterbore_on_a_round_wall(tmp_path):
    """A user's motor (2026-12-15): access hole for a set screw, refused twice."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True)
    ok(tb, "extrude_circle", part="p", mode="new", base_center=[0, 0, 0], direction="+Z",
       radius=25, distance=10)  # fmt: skip
    ok(tb, "hole", part="p", entry_point=[0, 0, 10], direction="-Z", diameter=5, through=True,
       name="bore")  # fmt: skip
    radial = {"part": "p", "entry_point": [-25, 0, 5], "direction": "+X"}
    ok(tb, "hole", **radial, diameter=2.5, at={"opens_into": "bore.side"}, name="tap")
    r = ok(tb, "hole", **radial, diameter=3.5, depth=15, at={"coaxial_with": "tap.side"})
    assert r["delta"]["volume"] == pytest.approx(-15 * 3.14159 * (1.75**2 - 1.25**2), rel=0.01)
    ok(tb, "undo")
    for p in ([-28, 0, 5], [-15, 0, 5], [-25, 3, 5]):  # in the air, too deep, beside the axis
        said = no(tb, "hole", **{**radial, "entry_point": p}, diameter=3.5, depth=15)
        assert "not on the surface" in said


def test_flush_with_a_face_behind_the_start(tb):
    said = no(tb, "extrude_circle", part="s", mode="new", base_center=[0, 0, 20], direction="+Z",
              radius=3, distance=6, at={"flush_with": "p:base.top"})  # fmt: skip
    assert "where the feature ends" in said and "distance = 0" not in said


@pytest.mark.slow
def test_faces_of_a_shell_keep_their_names(tb):
    """Their order in the kernel changes from one run to the next."""

    def made():
        shown = tb._names("p").face_names
        faces = tb.session.get("p").faces()
        return {n: [round(c, 3) for c in tuple(f.center())]
                for n, f in zip(shown, faces, strict=True) if n.startswith("cup.")}  # fmt: skip

    ok(tb, "shell", part="p", thickness=2, faces=["base.top"], direction="outward", name="cup")
    first = made()
    assert len(first) > 8
    for _ in range(4):
        ok(tb, "edit_step", step=1, params={"distance": 21})
        ok(tb, "edit_step", step=1, params={"distance": 20})
        assert made() == first
