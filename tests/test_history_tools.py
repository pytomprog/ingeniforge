"""delete_step, move_step, rename, the insertion point, and undo of these changes."""

import re

import pytest

from ingeniforge.mcp_server.tools import CadToolbox

BOX = {"part": "p", "mode": "new", "base_center": [0, 0, 0], "direction": "+Z",
       "size": {"x": 60, "y": 40}, "distance": 10}  # fmt: skip
BORE = {"part": "p", "entry_point": [0, 0, 10], "direction": "-Z", "diameter": 12, "through": True}


def ok(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def no(tb, tool, /, **args):
    """The call is refused and the model does not move."""
    before = [id(r) for r in tb.session.history]
    r = tb.call(tool, args)
    assert not r["ok"], r
    assert [id(r) for r in tb.session.history] == before
    return r["error"] + " " + str(r["hint"])


def cyl(part, x, y, r, h, mode="add", **kw):
    return {"part": part, "mode": mode, "base_center": [x, y, 10], "direction": "+Z",
            "radius": r, "distance": h, **kw}  # fmt: skip


def confirmation(tb, steps):
    return re.search(r"confirm='(\w+)'", no(tb, "delete_step", steps=steps))[1]


def volume(tb, part="p"):
    return tb.session.get(part).volume


def tools(tb):
    return [r["tool"] for r in ok(tb, "history")["history"]]


@pytest.fixture(params=[False, True], ids=["B3", "B4"])
def tb(request, tmp_path):
    return CadToolbox(workdir=tmp_path, named=request.param)


@pytest.fixture
def b4(tmp_path):
    """plate, boss, its fillet, a hole, three more copies of the hole."""
    tb = CadToolbox(workdir=tmp_path, named=True)
    ok(tb, "extrude_rectangle", **BOX, name="plate")
    ok(tb, "extrude_circle", **cyl("p", 0, 0, 8, 12), name="boss")
    ok(tb, "fillet", part="p", radius=1, edges=["boss.side/boss.top"], name="soft")
    ok(tb, "hole", part="p", entry_point=[-25, -15, 10], direction="-Z", diameter=4, through=True)
    ok(tb, "linear_pattern", part="p", feature_step=4, direction="+X", count=3, spacing=25)
    return tb


def test_delete_an_independent_step(tb):
    ok(tb, "extrude_rectangle", **BOX)
    ok(tb, "extrude_circle", **cyl("p", 20, 0, 5, 8))
    ok(tb, "hole", **BORE)
    whole = volume(tb)
    r = ok(tb, "delete_step", steps=[2])
    assert r["deleted_steps"] == [2] and r["renumbered"] == {"3": 2} and r["step"] == 2
    assert tools(tb) == ["extrude_rectangle", "hole"]
    assert whole - volume(tb) == pytest.approx(3.14159 * 25 * 8, rel=1e-4)


def test_delete_lists_the_steps_in_the_way(b4):
    text = no(b4, "delete_step", steps=[2])
    assert "1 other step" in text and "step 3 (soft)" in text and "[2, 3]" in text
    old = re.search(r"confirm='(\w+)'", text)[1]
    text = no(b4, "delete_step", steps=[4])
    assert "step 5" in text and "repeats the feature of step 4" in text
    assert "not valid" in no(b4, "delete_step", steps=[2], confirm=old)  # only the last one
    assert "not valid" in no(b4, "delete_step", steps=[2], confirm="yes")
    code = confirmation(b4, [2])
    assert "not valid" in no(b4, "delete_step", steps=[4], confirm=code)
    ok(b4, "edit_step", step=1, params={"distance": 11, "base_center": [0, 0, -1]})
    assert "not valid" in no(b4, "delete_step", steps=[2], confirm=code)  # the model changed
    ok(b4, "undo")
    r = ok(b4, "delete_step", steps=[2], confirm=confirmation(b4, [2]))
    assert r["deleted_steps"] == [2, 3]
    assert tools(b4) == ["extrude_rectangle", "hole", "linear_pattern"]
    # the pattern still repeats the hole, now step 2, and can still be edited
    assert ok(b4, "history")["history"][2]["args"]["feature_step"] == 2
    ok(b4, "edit_step", step=2, params={"diameter": 6})
    assert volume(b4) == pytest.approx(60 * 40 * 10 - 3 * 3.14159265 * 9 * 10, rel=1e-6)


def test_delete_everything(tb):
    ok(tb, "extrude_rectangle", **BOX)
    ok(tb, "hole", **BORE)
    assert "step 2" in no(tb, "delete_step", steps=[1])
    ok(tb, "delete_step", steps=[1], confirm=confirmation(tb, [1]))
    assert tb.session.names == [] and tb.session.history == []
    ok(tb, "undo")
    assert tools(tb) == ["extrude_rectangle", "hole"]


def test_move_a_hole_after_the_rib_that_filled_it(tb):
    """A user's support: bore drilled first, then filled by the ribs under the cylinder."""
    ok(tb, "extrude_rectangle", **BOX)
    ok(tb, "hole", **BORE)
    ok(tb, "extrude_rectangle", part="p", mode="add", base_center=[0, 0, 0], direction="+Z",
       size={"x": 60, "y": 8}, distance=30)  # fmt: skip
    filled = volume(tb)
    r = ok(tb, "move_step", step=2, after=3)
    assert r["is_now_step"] == 3 and r["renumbered"] == {"3": 2, "2": 3}
    assert tools(tb) == ["extrude_rectangle", "extrude_rectangle", "hole"]
    assert volume(tb) < filled - 8 * 10 * 10
    ok(tb, "undo")
    assert volume(tb) == pytest.approx(filled)


def test_move_refuses_to_break_a_dependency(b4):
    assert "step 3 (soft)" in no(b4, "move_step", step=2, after=5)
    assert "repeats the feature of step 4" in no(b4, "move_step", step=5, after=3)
    assert "No part named" in no(b4, "move_step", step=2, after=0)
    assert "already there" in no(b4, "move_step", step=2, after=1)
    assert "already there" in no(b4, "move_step", step=2, after=2)
    assert "does not exist" in no(b4, "move_step", step=2, after=9)
    assert "do not exist" in no(b4, "move_step", step=9, after=1)
    ok(b4, "move_step", step=4, after=1)  # before the boss: the pattern follows it
    assert ok(b4, "history")["history"][4]["args"]["feature_step"] == 2


def bar(tb, after="end"):
    return ok(tb, "set_insert_point", after=after)


def test_insert_several_steps_one_after_the_other(b4):
    whole = volume(b4)
    r = bar(b4, 1)
    assert [w["step"] for w in r["waiting"]] == [2, 3, 4, 5]
    assert r["insertion_point"]["after_step"] == 1
    assert volume(b4) == pytest.approx(60 * 40 * 10)  # every tool sees the model at the bar
    r = ok(b4, "hole", part="p", on_face="plate.top", entry_point=[0, 15, 10], diameter=3,
           through=True)  # fmt: skip
    assert r["feature"] == "hole_2"  # hole_1 waits
    assert r["insertion_point"]["waiting_steps"] == 4
    ok(
        b4,
        "hole",
        part="p",
        on_face="plate.top",
        entry_point=[10, 15, 10],
        diameter=3,
        through=True,
    )
    h = ok(b4, "history")
    assert [x["step"] for x in h["history"]] == [1, 2, 3]
    assert [(x["step"], x["tool"]) for x in h["waiting"]][0] == (4, "extrude_circle")
    assert h["waiting"][3]["args"]["feature_step"] == 6  # the pattern follows its hole
    r = bar(b4)
    assert r["replayed_steps"] == [4, 5, 6, 7] and "insertion_point" not in r
    assert volume(b4) == pytest.approx(whole - 2 * 3.14159265 * 1.5**2 * 10, rel=1e-6)
    assert ok(b4, "history")["history"][6]["args"]["feature_step"] == 6
    ok(b4, "edit_step", step=6, params={"diameter": 5})  # still editable, pattern included


def test_bar_can_stop_anywhere(b4):
    bar(b4, 0)
    assert b4.session.names == []
    bar(b4, 3)
    assert tools(b4) == ["extrude_rectangle", "extrude_circle", "fillet"]
    bar(b4, 1)
    assert len(b4._waiting) == 4
    bar(b4)
    assert len(b4.session.history) == 5 and b4._waiting == []
    assert "the last one" in no(b4, "set_insert_point", after="end")
    bar(b4, 2)
    assert "already after step 2" in no(b4, "set_insert_point", after=2)
    assert "does not exist" in no(b4, "set_insert_point", after=9)
    assert "Bad insertion point" in no(b4, "set_insert_point", after="last")
    no(b4, "set_insert_point", after=-1)


def test_later_step_that_breaks_is_recoverable(b4):
    bar(b4, 1)
    ok(b4, "extrude_rectangle", part="p", mode="add", base_center=[0, 0, 10], direction="+Z",
       size={"x": 60, "y": 40}, distance=30, name="block")  # fmt: skip
    text = no(b4, "set_insert_point", after="end")  # the boss is now inside the block
    assert "soft" in text and "delete_step the waiting steps" in text
    assert len(b4._waiting) == 4 and len(b4.session.history) == 2
    ok(b4, "undo")
    bar(b4)
    assert len(b4.session.history) == 5
    ok(b4, "undo")  # back to the bar
    assert len(b4._waiting) == 4


def test_delete_waiting_steps(b4):
    bar(b4, 1)
    r = ok(b4, "delete_step", steps=[2, 3])
    assert r["renumbered"] == {"4": 2, "5": 3}
    ok(b4, "undo")
    assert len(b4._waiting) == 4
    ok(b4, "delete_step", steps=[4])
    assert "repeats a feature that was deleted" in no(b4, "set_insert_point", after="end")
    ok(b4, "delete_step", steps=[4])
    bar(b4)
    assert tools(b4) == ["extrude_rectangle", "extrude_circle", "fillet"]


def test_what_is_refused_while_steps_wait(b4):
    bar(b4, 2)
    assert "insertion point" in no(b4, "undo")
    assert "insertion point" in no(b4, "revert_to", step=1)
    assert "wait" in no(b4, "move_step", step=1, after=2)
    assert "wait" in no(b4, "delete_step", steps=[1])
    assert "wait" in no(b4, "rename", feature="boss", to="stud")
    assert "already used" in no(b4, "extrude_circle", **cyl("p", 20, 0, 3, 5), name="soft")
    assert "Later steps wait" in no(b4, "edit_step", step=4, params={"diameter": 5})
    ok(b4, "edit_step", step=2, params={"radius": 9})  # a step before the bar can be edited
    ok(b4, "undo")
    assert len(b4._waiting) == 3
    bar(b4)


def test_save_while_steps_wait(b4, tmp_path):
    """Closing the session in the middle of an insertion loses nothing."""
    from ingeniforge.mcp_server.files import FileTools

    whole = volume(b4)
    files = FileTools(b4, tmp_path)
    bar(b4, 1)
    ok(b4, "hole", part="p", entry_point=[0, 15, 10], direction="-Z", diameter=3, through=True)
    files.autosave()
    bar(b4, 0)
    files.autosave()
    (one,) = files.saves.iterdir()
    other = CadToolbox(workdir=tmp_path, named=True)
    FileTools(other, tmp_path)
    r = ok(other, "load_model", name=one.stem)
    assert r["insertion_point"]["waiting_steps"] == 6 and other.session.names == []
    bar(other)
    assert volume(other) == pytest.approx(whole - 3.14159265 * 1.5**2 * 10, rel=1e-6)
    assert not other.call("load_model", {"name": one.stem})["ok"]


def test_rename_a_part(tb):
    ok(tb, "extrude_rectangle", **BOX)
    ok(tb, "move_part", part="p", vector=[100, 0, 0], copy_as="q")
    ok(tb, "hole", **BORE)
    ok(tb, "rename", part="p", to="base_plate")
    assert tb.session.names == ["base_plate", "q"]
    ok(tb, "edit_step", step=1, params={"distance": 12})
    assert "already used" in no(tb, "rename", part="q", to="base_plate")
    assert "Invalid part name" in no(tb, "rename", part="q", to="Not Good")
    assert "No part named" in no(tb, "rename", part="p", to="z")


def test_rename_a_feature(b4):
    ok(b4, "rename", feature="boss", to="stud")
    names = b4._names("p").face_names
    assert "stud.side" in names and not any(n.startswith("boss") for n in names)
    ok(b4, "edit_step", step=2, params={"radius": 9})  # the fillet follows stud.side/stud.top
    assert "already used" in no(b4, "rename", feature="stud", to="soft")
    assert "No feature named" in no(b4, "rename", feature="boss", to="x")
    assert "Invalid feature name" in no(b4, "rename", feature="stud", to="F1")
    no(b4, "rename", to="x")


def test_undo_takes_back_the_whole_change(b4):
    start = volume(b4)
    records = b4.session.history
    ok(b4, "edit_step", step=1, params={"distance": 8, "base_center": [0, 0, 2]})
    ok(b4, "delete_step", steps=[5])
    ok(b4, "hole", part="p", entry_point=[10, 15, 10], direction="-Z", diameter=3, through=True)
    ok(b4, "undo")  # the hole only
    assert "delete_step" in ok(b4, "undo")["undone"]
    assert len(b4.session.history) == 5
    assert "edit_step" in ok(b4, "undo")["undone"]
    assert b4.session.history == records and volume(b4) == pytest.approx(start)
    ok(b4, "undo")  # then the last step, as usual
    assert len(b4.session.history) == 4


@pytest.mark.slow
def test_saved_model_after_reordering(b4, tmp_path):
    from ingeniforge.mcp_server.files import FileTools

    FileTools(b4, tmp_path)
    ok(b4, "move_step", step=4, after=1)
    ok(b4, "rename", feature="boss", to="stud")
    ok(b4, "save_model", name="a")
    kept = volume(b4)
    assert ok(b4, "load_model", name="a", replace=True)["warnings"] == []
    assert volume(b4) == pytest.approx(kept)
