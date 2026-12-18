"""cut_by_plane, draft, section and wall_thickness."""

import math
from pathlib import Path

import pytest
from test_history_tools import BORE, BOX, no, ok, volume

from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture(params=[False, True], ids=["B3", "B4"])
def tb(request, tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=request.param, image_size=(320, 240))
    ok(tb, "extrude_rectangle", **BOX)
    return tb


def test_cut_by_a_global_plane(tb):
    r = ok(tb, "cut_by_plane", part="p", plane="YZ", offset=10, keep="negative")
    assert volume(tb) == pytest.approx(40 * 40 * 10)
    assert r["part_summary"]["bbox"]["max"][0] == pytest.approx(10)
    if tb.named:
        assert r["new_faces"] == ["cut_1.face"]
    ok(tb, "edit_step", step=2, params={"keep": "positive"})
    assert volume(tb) == pytest.approx(20 * 40 * 10)


def test_cut_by_an_inclined_plane_and_split(tb):
    plane = {"origin": [0, 0, 0], "normal": [1, 0, 1]}
    ok(tb, "move_part", part="p", vector=[0, 0, 0], copy_as="q")
    ok(tb, "cut_by_plane", part="p", keep="positive", **plane)
    ok(tb, "cut_by_plane", part="q", keep="negative", **plane)
    assert volume(tb) + volume(tb, "q") == pytest.approx(60 * 40 * 10)
    assert volume(tb) == pytest.approx((30 * 10 + 50) * 40)


def test_cut_refusals(tb):
    assert "no solid" in no(tb, "cut_by_plane", part="p", plane="XY", offset=20, keep="positive")
    no(tb, "cut_by_plane", part="p", plane="XY", offset=20, keep="negative")
    assert "either" in no(tb, "cut_by_plane", part="p", keep="positive")
    assert "either" in no(tb, "cut_by_plane", part="p", keep="positive", plane="XY",
                          origin=[0, 0, 0], normal="+Z")  # fmt: skip
    assert "either" in no(tb, "cut_by_plane", part="p", keep="positive", origin=[0, 0, 0])


def test_draft_narrows_along_the_normal(tb):
    walls = {"perpendicular_to": "+Z", "type": "plane"}
    ok(tb, "draft", part="p", face_filter=walls, plane="XY", angle=5)
    t = 10 * math.tan(math.radians(5))
    top = (60 - 2 * t) * (40 - 2 * t)
    exact = 10 / 6 * (60 * 40 + 4 * (60 - t) * (40 - t) + top)
    assert volume(tb) == pytest.approx(exact, rel=1e-6)
    if tb.named:  # the walls keep their names
        ok(tb, "fillet", part="p", radius=1, edges=["box_1.top/box_1.left"])
    ok(tb, "edit_step", step=2, params={"angle": -5})
    assert volume(tb) > 60 * 40 * 10


def test_draft_refusals(tb):
    top = {"normal": "+Z"}
    assert "parallel to the neutral plane" in no(tb, "draft", part="p", face_filter=top,
                                                 plane="XY", angle=5)  # fmt: skip
    no(tb, "draft", part="p", face_filter=top, plane="XY", angle=0)
    assert "exactly one" in no(tb, "draft", part="p", plane="XY", angle=5)


def test_section_shows_the_inside(tb):
    ok(tb, "hole", **BORE)
    steps = len(tb.session.history)
    r = ok(tb, "section", part="p", plane="XY", offset=5)
    (region,) = r["regions"]
    assert r["area"] == pytest.approx(60 * 40 - math.pi * 36, abs=1e-2)
    assert region["holes"] == [{"circle": {"center": [0, 0, 5], "radius": 6}}]
    assert Path(r["views"][0]["file"]).stat().st_size > 1000
    r = ok(tb, "section", part="p", plane="XZ")
    assert [x["area"] for x in r["regions"]] == pytest.approx([240, 240])
    text = no(tb, "section", part="p", plane="XY", offset=50)
    assert "does not cross" in text and "Z=0" in text
    assert len(tb.session.history) == steps


def test_wall_thickness(tb):
    r = ok(tb, "wall_thickness", part="p")
    assert r["min_thickness"] == pytest.approx(10)
    ok(tb, "shell", part="p", thickness=1.5, face_filter={"normal": "+Z"})
    r = ok(tb, "wall_thickness", part="p", below=2)
    assert r["min_thickness"] == pytest.approx(1.5) and len(r["walls"]) == 5
    assert ok(tb, "wall_thickness", part="p", below=1)["walls"] == []


def test_wall_between_a_bore_and_a_side(tb):
    ok(tb, "hole", part="p", entry_point=[0, 12, 10], direction="-Z", diameter=14, through=True)
    r = ok(tb, "wall_thickness", part="p")
    assert r["min_thickness"] == pytest.approx(1, abs=1e-3)
    if tb.named:
        assert set(r["walls"][0]["between"]) == {"hole_1.side", "box_1.back"}
