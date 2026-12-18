"""Near misses: slivers, narrow gaps, edge-only contacts; and the zoom that shows them."""

import numpy as np
import pytest
from build123d import Box, Cylinder, Pos, Rot

from ingeniforge.kernel.near_miss import find_near_misses
from ingeniforge.kernel.render import read_png, render_views
from ingeniforge.mcp_server.tools import CadToolbox


def hub_with_keyway(start):
    """Disc with a 12 mm bore and a 4 mm wide keyway that starts at x = start."""
    slot = Pos((start + 8.5) / 2, 0, 0) * Box(8.5 - start, 4, 20)
    return Cylinder(30, 20) - Cylinder(6, 20) - slot


def kinds(shape):
    return sorted({m.kind for m in find_near_misses(shape)})


def test_keyway_flush_with_the_round_bore_leaves_a_sliver():
    found = find_near_misses(hub_with_keyway(6.0))  # as in an evaluation
    assert {m.kind for m in found} == {"thin_wall"}
    worst = max(found, key=lambda m: m.max_mm)
    assert worst.tapers and worst.max_mm == pytest.approx(6 - np.sqrt(32), abs=0.05)
    assert worst.view in ("top", "bottom")
    assert np.hypot(*worst.center[:2]) == pytest.approx(6, abs=0.2)


def test_keyway_offset_by_half_a_millimetre():
    found = find_near_misses(hub_with_keyway(6.5))
    assert [m.kind for m in found] == ["thin_wall"]
    assert found[0].min_mm == pytest.approx(0.5, abs=0.02)


def test_open_keyway_is_clean():
    assert find_near_misses(hub_with_keyway(4.0)) == []


def test_arm_end_against_a_round_hub():
    hub = Cylinder(18, 3)
    arm = Rot(0, 0, 45) * Pos(18 + 27.5, 0, 0) * Box(55, 10, 3)  # as in an evaluation
    assert "narrow_gap" in kinds(hub + arm)
    overlapping = Rot(0, 0, 45) * Pos(16 + 28.5, 0, 0) * Box(57, 10, 3)
    assert find_near_misses(hub + overlapping) == []


def test_edge_only_contact():
    two = Box(10, 10, 10) + Pos(10, 10, 0) * Box(10, 10, 10)
    assert "edge_contact" in kinds(two)


def test_intended_shapes_are_clean():
    from build123d import Axis, fillet

    box = Box(40, 30, 20)
    assert find_near_misses(box) == []
    assert find_near_misses(fillet(box.edges().filter_by(Axis.Z), 5)) == []
    v_groove = box - Pos(0, 0, 10) * Rot(45, 0, 0) * Box(40, 8, 8)
    assert find_near_misses(v_groove) == []  # walls at an angle: not a slot


@pytest.mark.slow
def test_reported_once_by_the_tools(tmp_path):
    tb = CadToolbox(workdir=tmp_path)
    tb.call("extrude_circle", {"part": "h", "mode": "new", "base_center": [0, 0, 0],
                               "direction": "+Z", "radius": 30, "distance": 20})  # fmt: skip
    r = tb.call("hole", {"part": "h", "entry_point": [0, 0, 20], "direction": "-Z",
                         "diameter": 12, "through": True})  # fmt: skip
    assert r["warnings"] == []
    cut = {"part": "h", "mode": "cut", "base_center": [7.25, 0, 0], "direction": "+Z",
           "size": {"x": 2.5, "y": 4}, "distance": 20}  # fmt: skip
    r = tb.call("extrude_rectangle", cut)
    assert r["ok"] and any("DEFECT" in w and "REMAINS" in w for w in r["warnings"])
    later = tb.call("fillet", {"part": "h", "radius": 1, "edge_filter": {"radius": 30}})
    assert later["ok"] and later["warnings"] == []
    near = tb.call("check_validity", {"part": "h"})["parts"]["h"]["near_misses"]
    assert near and near[0]["kind"] == "thin_wall"
    shot = tb.call("render", {"part": "h", "labels": "none", **near[0]["look_at"]})
    assert shot["ok"] and "ZOOM" in shot["views"][0]["description"]
    tb.call("undo")
    tb.call("undo")
    r = tb.call("extrude_rectangle", {**cut, "base_center": [6.25, 0, 0], "size": {"x": 4.5, "y": 4}})  # noqa: E501  # fmt: skip
    assert r["ok"] and r["warnings"] == []
    assert tb.call("check_validity", {"part": "h"})["parts"]["h"]["near_misses"] == []


def test_focus_shows_the_sliver(tmp_path):
    part, size = hub_with_keyway(6.0), (640, 480)
    (r,) = render_views(part, tmp_path, views=["top"], size=size, labels="none",
                        focus=[5.9, 1.7, 10], focus_size=1.5)  # fmt: skip
    img = read_png(r.file)[::-1][..., :3].astype(int)
    # At y = 1.7 the wall goes from the bore (x = 5.754) to the keyway (x = 6).
    scale = 480 / 1.5
    for x, material in ((5.65, False), (5.88, True), (6.1, False)):
        px = img[240, round(320 + (x - 5.9) * scale)]
        assert (px.min() < 200) == material, (x, px)


def test_render_focus_size_needs_focus(tmp_path):
    tb = CadToolbox(workdir=tmp_path)
    tb.call("extrude_circle", {"part": "h", "mode": "new", "base_center": [0, 0, 0],
                               "direction": "+Z", "radius": 3, "distance": 2})  # fmt: skip
    assert "focus" in tb.call("render", {"part": "h", "focus_size": 3})["error"]


def test_the_message_says_to_lengthen_the_cut_and_by_how_much(tmp_path):
    """X02: the model shifted the keyway by 0.5 mm, and its bottom with it."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True)

    def run(tool, **args):
        r = tb.call(tool, args)
        assert r["ok"], r
        return r

    run("extrude_circle", part="hub", mode="new", base_center=[0, 0, 0], direction="+Z",
        radius=20, distance=32)  # fmt: skip
    run("hole", part="hub", entry_point=[0, 0, 32], direction="-Z", diameter=20, through=True)
    r = run("extrude_rectangle", part="hub", mode="cut", base_center=[0, 11.4, 0],
            direction="+Z", size={"x": 6, "y": 2.8}, distance=32)  # fmt: skip
    said = next(w for w in r["warnings"] if "REMAINS" in w)  # one on each side of the bore top
    assert "LENGTHEN the cut by at least 1.5 mm" in said and "Do not just shift it" in said
    # As the message says: 1.5 mm longer, the center moved by half of it toward the bore.
    r = run("edit_step", step=3, params={"size": {"y": 4.3}, "base_center": [0, 10.65, 0]})
    assert not [w for w in r["warnings"] if "REMAINS" in w]
    faces = run("list_entities", part="hub", kind="face", filter={"type": "plane"})
    assert "12.8" in str(faces)  # the bottom of the keyway has not moved


def test_neighbours_are_grouped_without_losing_any():
    import numpy as np

    from ingeniforge.kernel.near_miss import _neighbours

    p = np.random.default_rng(1).random((500, 3)) * [100, 1, 10]
    order = _neighbours(p)
    assert sorted(order) == list(range(500))
    step = np.linalg.norm(np.diff(p[order], axis=0), axis=1).mean()
    assert step < 0.2 * np.linalg.norm(np.diff(p, axis=0), axis=1).mean()
