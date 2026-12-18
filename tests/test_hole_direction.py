"""A blind hole drilled away from the part is refused (evaluation of 2026-12-15, part X03: the
counterbore of a bracket was drilled into the air and the tool answered ok)."""

import pytest

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture(params=[True, False], ids=["bored", "full"])
def tb(request, tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True)
    calls = [
        ("extrude_rectangle", {"mode": "new", "name": "wall", "size": {"x": 60, "y": 12},
                               "distance": 60, "base_center": [0, 19, 10], "direction": "+Z"}),
        ("extrude_circle", {"mode": "add", "name": "boss", "radius": 22, "distance": 10,
                            "base_center": [0, 13, 40], "direction": "-Y"}),
    ]  # fmt: skip
    if request.param:
        calls.append(("hole", {"name": "bore", "diameter": 25, "entry_point": [0, 3, 40],
                               "direction": "+Y", "through": True}))  # fmt: skip
    for tool, args in calls:
        assert tb.call(tool, {"part": "b", **args})["ok"]
    return tb


HOLE = {"part": "b", "diameter": 32, "entry_point": [0, 3, 40], "depth": 4, "name": "cbore"}


def test_away_from_the_part(tb):
    before, steps = tb.session.get("b").volume, len(tb.session.history)
    r = tb.call("hole", {**HOLE, "direction": "-Y"})
    assert not r["ok"] and "goes away from 'b'" in r["error"]
    assert "use direction [0" in r["hint"] and "1" in r["hint"]
    assert tb.session.get("b").volume == before and len(tb.session.history) == steps
    assert tb.call("hole", {**HOLE, "direction": "+Y"})["ok"]


def test_hole_where_the_material_is_already_gone(tb):
    assert tb.call("hole", {**HOLE, "direction": "+Y"})["ok"]
    r = tb.call("hole", {**HOLE, "direction": "+Y", "diameter": 30, "name": "again"})
    assert not r["ok"], r


def test_circle_of_holes_away_from_the_part(tb):
    r = tb.call("hole_circle", {"part": "b", "center": [0, 3, 40], "axis": "-Y", "count": 4,
                                "pitch_diameter": 36, "diameter": 4, "depth": 5})  # fmt: skip
    assert not r["ok"] and "goes away" in r["error"]


def test_edit_that_turns_the_hole_around_is_refused(tb):
    assert tb.call("hole", {**HOLE, "direction": "+Y"})["ok"]
    r = tb.call("edit_step", {"step": len(tb.session.history), "params": {"direction": "-Y"}})
    assert not r["ok"] and "goes away" in r["error"]
