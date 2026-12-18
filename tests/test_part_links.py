"""Parts placed from the faces of other parts, as in a motor assembly (2026-12-15): a lever on
the shaft of a motor, its set screw against the flat of the shaft, a plate on the motor."""

import numpy as np
import pytest

from ingeniforge.kernel.measure import interference
from ingeniforge.mcp_server.tools import CadToolbox


def ok(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert r["ok"], (tool, args, r)
    return r


def no(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert not r["ok"], r
    return r["error"] + " " + (r["hint"] or "")


def status(tb, a, b):
    return interference(tb.session.get(a), tb.session.get(b), 1e-4)["status"]


def box(tb, part):
    b = tb.session.get(part).bounding_box()
    return [round(c, 3) for c in (*tuple(b.min), *tuple(b.max))]


def step_of(tb, feature):
    return next(s for s, c in tb._live_calls().items() if c.feature == feature)


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True, relations=True)


AXIS = {"coaxial_with": "lever:bore.side"}


def assembly(tb, linked=True):
    def circle(part, mode, name, r, **kw):
        ok(tb, "extrude_circle", part=part, mode=mode, name=name, radius=r, **kw)

    circle("lever", "new", "body", 25, base_center=[0, 0, 0], direction="+Z", distance=10)
    ok(tb, "hole", part="lever", name="bore", diameter=5, through=True, on_face="body.top")
    ok(tb, "extrude_rectangle", part="motor", mode="new", name="case", size={"x": 42, "y": 42},
       on_face="lever:body.bottom", distance=40, at={**AXIS, "offset": [0, 0, -10]})  # fmt: skip
    circle("motor", "add", "shaft", 2.5, on_face="case.top", distance=24, at=AXIS)
    flat = {"size": {"x": 1, "y": 4}, "at": {**AXIS, "offset": [-2.5, 0, 0]}}
    ok(tb, "extrude_rectangle", part="lever", mode="add", name="d_bore", on_face="body.top",
       direction="-Z", **{**flat, "at": {**flat["at"], "flush_with": "body.bottom"}})  # fmt: skip
    ok(tb, "extrude_rectangle", part="motor", mode="cut", name="d_shaft", on_face="shaft.top",
       distance=20, **flat)  # fmt: skip
    radial = {"part": "lever", "entry_point": [-25, 0, 5], "direction": "+X"}
    where = "bore.side" if linked else ["body.top", "body.bottom"]
    ok(tb, "hole", **radial, name="tap", diameter=2.5,
       at={"centered_on": where, "opens_into": "bore.side"})  # fmt: skip
    ok(tb, "hole", **radial, name="access", diameter=3.5, depth=15,
       at={"coaxial_with": "tap.side"})  # fmt: skip
    start = (
        {"on_face": "motor:d_shaft.right"} if linked
        else {"base_center": [-2, 0, 5], "direction": "-X"}
    )  # fmt: skip
    circle("screw", "new", "screw_body", 1.25, distance=6, at={"coaxial_with": "lever:tap.side"},
           **start)  # fmt: skip
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="flat", size={"x": 90, "y": 60},
       distance=5, on_face="motor:case.top", at=AXIS)  # fmt: skip
    ok(tb, "hole", part="plate", name="passage", diameter=22, through=True, on_face="flat.top",
       at=AXIS)  # fmt: skip


def contacts(tb):
    return {
        "screw/motor": status(tb, "screw", "motor"), "plate/motor": status(tb, "plate", "motor"),
        "screw/lever": status(tb, "screw", "lever"), "lever/plate": status(tb, "lever", "plate"),
    }  # fmt: skip


GOOD = {"screw/motor": "touching", "plate/motor": "touching", "screw/lever": "touching",
        "lever/plate": "clear"}  # fmt: skip


@pytest.mark.parametrize("move", [[3, 0, 0], [0, 5, 0], [3, -5, 0]])
def test_the_assembly_follows_the_bore(tb, move):
    assembly(tb)
    assert contacts(tb) == GOOD
    assert box(tb, "motor") == [-21, -21, -50, 21, 21, 14]
    assert box(tb, "screw") == [-8, -1.25, 3.75, -2, 1.25, 6.25]
    r = ok(tb, "edit_step", step=2, params={"at": {"centered_on": "body.top", "offset": move}})
    assert not [w for w in r["warnings"] if "CONTACT" in w or "OVERLAP" in w]
    assert contacts(tb) == GOOD
    x, y, _ = move
    assert box(tb, "screw") == [x - 8, y - 1.25, 3.75, x - 2, y + 1.25, 6.25]
    assert box(tb, "plate") == [x - 45, y - 30, -10, x + 45, y + 30, -5]
    # The radial hole starts on the round wall again.
    assert tb._calls[step_of(tb, "tap")].point[0] == pytest.approx(-np.sqrt(625 - y * y), abs=1e-3)


def test_a_thicker_motor_lifts_the_plate(tb):
    assembly(tb)
    ok(tb, "edit_step", step=step_of(tb, "case"), params={"at": {"offset": [0, 0, -8]}})
    assert box(tb, "plate")[2::3] == [-8, -3]


def test_a_lost_contact_is_said(tb):
    """As a user's session made it: the screw placed by a number."""
    assembly(tb, linked=False)
    assert contacts(tb) == GOOD
    r = ok(tb, "edit_step", step=2, params={"at": {"centered_on": "body.top", "offset": [3, 0, 0]}})
    lost = [w for w in r["warnings"] if "CONTACT LOST" in w]
    assert len(lost) == 1 and "'screw'" in lost[0] and "3 mm apart" in lost[0], r["warnings"]
    ok(tb, "undo")
    # Sideways the tapped hole no longer meets the bore: refused, with what to do.
    said = no(tb, "edit_step", step=2,
              params={"at": {"centered_on": "body.top", "offset": [0, 5, 0]}})  # fmt: skip
    assert "do not meet" in said and "centered_on 'bore.side'" in said
    assert contacts(tb) == GOOD


def test_a_new_overlap_is_said(tb):
    ok(tb, "extrude_rectangle", part="a", mode="new", name="a1", size={"x": 10, "y": 10},
       base_center=[0, 0, 0], direction="+Z", distance=10)  # fmt: skip
    ok(tb, "extrude_rectangle", part="b", mode="new", name="b1", size={"x": 10, "y": 10},
       base_center=[0, 0, 10], direction="+Z", distance=10)  # fmt: skip
    r = ok(tb, "edit_step", step=1, params={"distance": 12})
    assert any("OVERLAP" in w and "200 mm^3" in w for w in r["warnings"])
    r = ok(tb, "edit_step", step=1, params={"distance": 12.5})  # not said twice
    assert not any("OVERLAP" in w for w in r["warnings"])


def test_start_on_another_part(tb):
    ok(tb, "extrude_rectangle", part="a", mode="new", name="a1", size={"x": 40, "y": 30},
       base_center=[5, 0, 0], direction="+Z", distance=10)  # fmt: skip
    r = ok(tb, "extrude_circle", part="b", mode="new", name="b1", radius=4, distance=6,
           on_face="a:a1.top")  # fmt: skip
    assert r["placed"] == {"base_center": [5, 0, 10], "direction": "+Z"}
    # Cutting `b` from the face it stands on goes into b, not into a.
    r = ok(tb, "hole", part="b", diameter=2, depth=3, on_face="a:a1.top")
    assert r["placed"]["direction"] == "+Z"
    # An id of that part, kept as a name.
    i = tb._names("a").face_names.index("a1.right")
    ok(tb, "extrude_circle", part="c", mode="new", radius=2, distance=6, on_face=f"a:F{i}")
    assert tb._calls[4].args["on_face"] == "a:a1.right"
    ok(tb, "create_sketch", name="s", on_face="a:a1.top", contours=[{"circle": {"radius": 2}}],
       at={"distance_from": {"a:a1.left": 5, "a:a1.front": 5}})  # fmt: skip
    ok(tb, "extrude_sketch", part="d", mode="new", sketch="s", distance=3)
    assert box(tb, "d") == [-12, -12, 10, -8, -8, 13]
    ok(tb, "edit_step", step=1, params={"distance": 14})
    assert box(tb, "d")[2] == 14 and box(tb, "b")[2] == 14
    ok(tb, "rename", part="a", to="base")
    assert tb._calls[2].args["on_face"] == "base:a1.top"
    ok(tb, "rename", feature="a1", to="block")
    assert tb._calls[2].args["on_face"] == "base:block.top"
    ok(tb, "edit_step", step=1, params={"distance": 16})
    assert box(tb, "b")[2] == 16


def test_order_between_parts(tb):
    for part, x in (("a", 0), ("b", 60)):
        ok(tb, "extrude_rectangle", part=part, mode="new", name=f"{part}1", distance=10,
           size={"x": 20, "y": 20}, base_center=[x, 0, 0], direction="+Z")  # fmt: skip
    said = no(tb, "edit_step", step=1, params={"on_face": "b:b1.top", "direction": None})
    assert "made at step 2" in said and "move_step(step=1, after=2)" in said
    ok(tb, "move_step", step=1, after=2)
    ok(tb, "edit_step", step=2, params={"on_face": "b:b1.top", "base_center": None})
    assert box(tb, "a") == [50, -10, 10, 70, 10, 20]
    said = no(tb, "move_step", step=1, after=2)
    assert "a1" in said and "no part 'b'" in said and "must stay after" in said
    said = no(tb, "delete_step", steps=[1])
    assert "confirm=" in said and "a1" in said
    assert "no part 'z'" in no(tb, "extrude_circle", part="c", mode="new", radius=1, distance=1,
                               on_face="z:b1.top")  # fmt: skip
