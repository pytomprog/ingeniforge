"""Advanced typed operations: profiles, revolve, sweep, shell (reference parts)."""

import math

import pytest
from shape_checks import run_checks

from ingeniforge.mcp_server.tools import CadToolbox

S45 = math.sin(math.pi / 4)


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path)


def elbow_path(bend=30.0, leg=20.0):
    # Vertical leg, 90 deg bend in the XZ plane, horizontal leg along +X.
    return {
        "start": [0, 0, 0],
        "segments": [
            {"line_to": [0, 0, leg]},
            {
                "arc_to": [bend, 0, leg + bend],
                "through": [bend - bend * S45, 0, leg + bend * S45],
            },
            {"line_to": [bend + leg, 0, leg + bend]},
        ],
    }


def test_pipe_elbow_sweep(tb):
    r = tb.call(
        "sweep",
        {
            "part": "elbow",
            "mode": "new",
            "path": elbow_path(),
            "section": {"circle": {"radius": 10, "inner_radius": 8}},
        },
    )
    assert r["ok"], r
    length = 40 + 30 * math.pi / 2
    assert r["path_length"] == pytest.approx(length, rel=1e-6)
    assert r["part_summary"]["volume"] == pytest.approx(math.pi * (100 - 64) * length, rel=1e-4)
    assert r["part_summary"]["bbox"]["max"] == pytest.approx([50, 10, 60])
    assert r["part_summary"]["valid"] and r["warnings"] == []
    shape = tb.session.get("elbow")
    checks = run_checks(
        shape,
        [
            {"kind": "cylinders", "radius": 10, "axis": "Z", "convex": True, "count": 1},
            {"kind": "cylinders", "radius": 8, "axis": "X", "convex": False, "count": 1},
            {"kind": "plane", "normal": "-Z", "coord": 0, "count": 1},
            {"kind": "plane", "normal": "+X", "coord": 50, "count": 1},
        ],
    )
    assert checks["all_ok"], checks


def test_solid_rod_and_kink_warning(tb):
    path = {"start": [0, 0, 0], "segments": [{"line_to": [0, 0, 20]}, {"line_to": [20, 0, 20]}]}
    r = tb.call(
        "sweep", {"part": "rod", "mode": "new", "path": path, "section": {"circle": {"radius": 2}}}
    )
    assert r["ok"]
    assert r["warnings"] and "kink" in r["warnings"][0]


def test_sweep_errors(tb):
    bad = tb.call(
        "sweep",
        {
            "part": "p",
            "mode": "new",
            "path": elbow_path(),
            "section": {"circle": {"radius": 10, "inner_radius": 12}},
        },
    )
    assert not bad["ok"] and "inner_radius" in bad["error"]
    tight = tb.call(
        "sweep",
        {
            "part": "p",
            "mode": "new",
            "path": elbow_path(bend=5),
            "section": {"circle": {"radius": 10}},
        },
    )
    assert not tight["ok"] and "bend radius" in tight["hint"]
    both = tb.call(
        "sweep",
        {
            "part": "p",
            "mode": "new",
            "path": elbow_path(),
            "section": {"circle": {"radius": 1}, "profile": {}},
        },
    )
    assert not both["ok"] and "exactly one key" in both["error"]
    arc = {"start": [0, 0, 0], "segments": [{"arc_to": [0, 0, 10], "through": [0, 0, 5]}]}
    col = tb.call(
        "sweep", {"part": "p", "mode": "new", "path": arc, "section": {"circle": {"radius": 1}}}
    )
    assert not col["ok"] and "collinear" in col["error"]
    assert tb.call("history")["step"] == 0  # nothing committed


def test_sweep_profile_section(tb):
    square = {
        "plane": "XY",
        "offset": 0,
        "start": [-2, -2],
        "segments": [{"line_to": [2, -2]}, {"line_to": [2, 2]}, {"line_to": [-2, 2]}],
    }
    r = tb.call(
        "sweep",
        {
            "part": "bar",
            "mode": "new",
            "path": {"start": [0, 0, 0], "segments": [{"line_to": [0, 0, 30]}]},
            "section": {"profile": square},
        },
    )
    assert r["ok"] and r["part_summary"]["volume"] == pytest.approx(16 * 30)
    off = tb.call(
        "sweep",
        {
            "part": "bar2",
            "mode": "new",
            "path": {"start": [0, 0, 5], "segments": [{"line_to": [0, 0, 30]}]},
            "section": {"profile": square},
        },
    )
    assert not off["ok"] and "not on the profile plane" in off["error"]


VASE = {
    "plane": "XZ",
    "start": [0, 0],
    "segments": [
        {"line_to": [20, 0]},
        {"line_to": [25, 40]},
        {"line_to": [12, 60]},
        {"line_to": [0, 60]},
    ],
}


def frustum(r1, r2, h):
    return math.pi * h * (r1 * r1 + r1 * r2 + r2 * r2) / 3


def test_vase_revolve_and_shell(tb):
    r = tb.call(
        "revolve_profile",
        {
            "part": "vase",
            "mode": "new",
            "profile": VASE,
            "axis_point": [0, 0, 0],
            "axis_direction": "+Z",
        },
    )
    assert r["ok"], r
    solid = frustum(20, 25, 40) + frustum(25, 12, 20)
    assert r["part_summary"]["volume"] == pytest.approx(solid, rel=1e-4)
    assert r["part_summary"]["bbox"]["max"] == pytest.approx([25, 25, 60])
    s = tb.call(
        "shell",
        {"part": "vase", "thickness": 2, "face_filter": {"normal": "+Z", "extreme": "max_z"}},
    )
    assert s["ok"], s
    assert s["part_summary"]["bbox"]["max"] == pytest.approx([25, 25, 60])  # outer size kept
    assert 0.1 * solid < s["part_summary"]["volume"] < 0.4 * solid
    shape = tb.session.get("vase")
    # Open top: the only +Z face at Z=60 is the thin rim (annulus of width ~2 mm).
    rim = run_checks(shape, [{"kind": "plane", "normal": "+Z", "coord": 60, "count": 1}])
    area = rim["results"][0]["got"]["areas"][0]
    assert area < math.pi * 12**2 * 0.5


def test_half_revolve(tb):
    rect = {
        "plane": "XZ",
        "start": [10, 0],
        "segments": [{"line_to": [20, 0]}, {"line_to": [20, 5]}, {"line_to": [10, 5]}],
    }
    r = tb.call(
        "revolve_profile",
        {
            "part": "ring",
            "mode": "new",
            "profile": rect,
            "axis_point": [0, 0, 0],
            "axis_direction": "+Z",
            "angle": 180,
        },
    )
    assert r["ok"]
    assert r["part_summary"]["volume"] == pytest.approx(math.pi * (400 - 100) * 5 / 2, rel=1e-4)


def test_revolve_errors(tb):
    cross = {**VASE, "start": [-5, 0]}
    r = tb.call(
        "revolve_profile",
        {
            "part": "v",
            "mode": "new",
            "profile": cross,
            "axis_point": [0, 0, 0],
            "axis_direction": "+Z",
        },
    )
    assert not r["ok"] and "crosses" in r["error"]
    perp = tb.call(
        "revolve_profile",
        {
            "part": "v",
            "mode": "new",
            "profile": VASE,
            "axis_point": [0, 0, 0],
            "axis_direction": "+Y",
        },
    )
    assert not perp["ok"] and "lie in the plane" in perp["error"]
    off = tb.call(
        "revolve_profile",
        {
            "part": "v",
            "mode": "new",
            "profile": VASE,
            "axis_point": [0, 3, 0],
            "axis_direction": "+Z",
        },
    )
    assert not off["ok"] and "Y coordinate" in off["hint"]


def test_open_tray_with_rounded_corners(tb):
    tb.call(
        "extrude_rectangle",
        {
            "part": "tray",
            "mode": "new",
            "base_center": [0, 0, 0],
            "direction": "+Z",
            "size": {"x": 60, "y": 40},
            "distance": 30,
        },
    )
    tb.call(
        "fillet", {"part": "tray", "radius": 5, "edge_filter": {"type": "line", "parallel_to": "Z"}}
    )
    r = tb.call(
        "shell",
        {"part": "tray", "thickness": 2, "face_filter": {"normal": "+Z", "extreme": "max_z"}},
    )
    assert r["ok"], r
    outer = 60 * 40 * 30 - 4 * (25 - math.pi * 25 / 4) * 30
    inner = (56 * 36 - 4 * (9 - math.pi * 9 / 4)) * 28
    assert r["part_summary"]["volume"] == pytest.approx(outer - inner, rel=1e-4)
    shape = tb.session.get("tray")
    checks = run_checks(
        shape,
        [
            {"kind": "bbox", "min": [-30, -20, 0], "max": [30, 20, 30]},
            {"kind": "cylinders", "radius": 5, "axis": "Z", "convex": True, "count": 4},
            {"kind": "cylinders", "radius": 3, "axis": "Z", "convex": False, "count": 4},
            {"kind": "plane", "normal": "+Z", "coord": 2, "count": 1},  # inner floor
        ],
    )
    assert checks["all_ok"], checks


def test_shell_errors(tb):
    tb.call(
        "extrude_rectangle",
        {
            "part": "b",
            "mode": "new",
            "base_center": [0, 0, 0],
            "direction": "+Z",
            "size": {"x": 20, "y": 20},
            "distance": 10,
        },
    )
    thick = tb.call("shell", {"part": "b", "thickness": 6, "face_filter": {"normal": "+Z"}})
    assert not thick["ok"] and "< 5" in thick["hint"]
    none = tb.call("shell", {"part": "b", "thickness": 1})
    assert not none["ok"] and "exactly one" in none["error"]
    empty = tb.call("shell", {"part": "b", "thickness": 1, "face_filter": {"type": "cone"}})
    assert not empty["ok"] and "selects no face" in empty["error"]


def test_extrude_profile_slot_and_sides(tb):
    slot = {
        "plane": "XY",
        "start": [-10, -5],
        "segments": [
            {"line_to": [10, -5]},
            {"arc_to": [10, 5], "through": [15, 0]},
            {"line_to": [-10, 5]},
            {"arc_to": [-10, -5], "through": [-15, 0]},
        ],
    }
    r = tb.call("extrude_profile", {"part": "slot", "mode": "new", "profile": slot, "distance": 4})
    assert r["ok"] and r["profile"]["area"] == pytest.approx(200 + 25 * math.pi, rel=1e-6)
    assert r["part_summary"]["volume"] == pytest.approx((200 + 25 * math.pi) * 4, rel=1e-6)
    tri = {
        "plane": "XZ",
        "offset": 10,
        "start": [0, 0],
        "segments": [{"line_to": [10, 0]}, {"line_to": [0, 10]}],
    }
    n = tb.call(
        "extrude_profile",
        {"part": "rib", "mode": "new", "profile": tri, "distance": 3, "side": "negative"},
    )
    assert n["part_summary"]["bbox"]["min"][1] == pytest.approx(7)
    assert n["part_summary"]["bbox"]["max"][1] == pytest.approx(10)
    s = tb.call(
        "extrude_profile",
        {"part": "rib2", "mode": "new", "profile": tri, "distance": 4, "side": "symmetric"},
    )
    assert s["part_summary"]["bbox"]["min"][1] == pytest.approx(8)


def test_profile_errors(tb):
    bowtie = {
        "plane": "XY",
        "start": [0, 0],
        "segments": [{"line_to": [10, 10]}, {"line_to": [10, 0]}, {"line_to": [0, 10]}],
    }
    r = tb.call("extrude_profile", {"part": "x", "mode": "new", "profile": bowtie, "distance": 1})
    assert not r["ok"] and ("self-intersecting" in r["error"] or "cross" in r["hint"])
    bad_key = {"plane": "XY", "start": [0, 0], "segments": [{"move_to": [1, 1]}]}
    r2 = tb.call("extrude_profile", {"part": "x", "mode": "new", "profile": bad_key, "distance": 1})
    assert not r2["ok"] and "line_to" in r2["hint"]
    dim = {"plane": "XY", "start": [0, 0], "segments": [{"line_to": [1, 1, 1]}]}
    r3 = tb.call("extrude_profile", {"part": "x", "mode": "new", "profile": dim, "distance": 1})
    assert not r3["ok"] and "2 numbers" in r3["error"]
