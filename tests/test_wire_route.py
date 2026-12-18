"""Wires in the object: kinds, lengths, way around the parts, motions."""

import numpy as np
import pytest
from build123d import Box, Cylinder, Pos
from test_circuit import ok, toolbox, wires
from test_wiring import box

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.wire_path import (
    Group,
    Scene,
    Strand,
    length_of,
    resample,
    settled,
    sharpest,
    surface_points,
)
from ingeniforge.mcp_server.wire_route import Router, packed


def scene(*shapes):
    groups = []
    for k, s in enumerate(shapes):
        p, n = surface_points(s)
        groups.append(Group(p, n, np.zeros(len(p), int), [f"part_{k}"]))
    return Scene(groups)


# ---- geometry ----
def test_points_cover_a_surface():
    p, n = surface_points(Box(20, 10, 4))
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    rng = np.random.default_rng(0)
    where = np.stack([rng.uniform(-10, 10, 300), rng.uniform(-5, 5, 300), np.full(300, 2)], axis=1)
    d = np.linalg.norm(where[:, None] - p[None], axis=2).min(axis=1)
    assert d.max() < 0.75  # the crossing test relies on it
    top = p[:, 2] > 1.99
    assert (n[top][:, 2] > 0.9).any()


def test_crossing_a_thin_wall():
    s = scene(Pos(0, 0, 0) * Box(1, 40, 40))
    hit = s.crossed(np.array([[-10, 3, 2], [10, 5, 1]], float))
    assert [h[0] for h in hit] == ["part_0"] and abs(hit[0][1][0]) < 0.6
    assert not s.crossed(np.array([[-10, 3, 30], [10, 5, 30]], float))
    assert not s.crossed(np.array([[2, 3, 2], [2, 15, 2]], float))  # along it


def test_way_around_a_wall():
    s = scene(Box(4, 60, 60))
    a, b = np.array([-15.0, 0, 0]), np.array([15.0, 0, 0])
    way = s.grid([]).way(a, b)
    assert not s.crossed(way)
    assert 66 < length_of(way) < 80  # 2 x hypot(13, 30) + 4 = 69.4


def test_no_way_out_of_a_closed_box():
    s = scene(Box(40, 40, 40) - Box(34, 34, 34))
    assert s.grid([]).way(np.zeros(3), np.array([40.0, 0, 0])) is None


def test_a_hole_lets_the_wire_through():
    s = scene(Box(4, 200, 200) - Pos(0, 20, 0) * Cylinder(5, 10, rotation=(0, 90, 0)))
    way = s.grid([]).way(np.array([-15.0, 0, 0]), np.array([15.0, 0, 0]))
    assert length_of(way) < 60 and not s.crossed(way)


@pytest.mark.parametrize("length", [70, 120, 200])
def test_a_loose_wire_keeps_its_length_and_stays_out(length):
    s = scene(Pos(0, 0, -2) * Box(120, 60, 4), Pos(0, 0, 8) * Box(10, 30, 16))
    path = np.array([[-25, 0, 0], [-25, 0, 8], [0, 0, 18], [25, 0, 8], [25, 0, 0]], float)
    wire = Strand(path, 0.7, 4.2, (8, 8), length)
    (p,) = settled([wire], [s])
    assert length_of(p) == pytest.approx(length, rel=0.05)
    assert sharpest(p)[0] > 3
    assert not s.crossed(p[2:-2])
    assert np.allclose(p[[0, -1]], path[[0, -1]], atol=0.01)
    again = settled([wire], [s])[0]
    assert np.array_equal(p, again)


# ---- in an object ----
def fan(tb, **pins):
    src = {"source": "datasheet"}
    ok(tb, "set_circuit", set={
        "cell": {**src, "instance": "cell_1", "pins": {
            "+": {"role": "power_out", "volts": 9, "max_current": 500, "at": "can.top"}}},
        "fan": {**src, "instance": "fan_1", "pins": {
            "+": {"role": "load", "volts": [5, 12], "draws": 100, "at": "body.top"}}}})  # fmt: skip


def paths(tb):
    return ok(tb, "check_circuit")["paths"]


@pytest.fixture
def flat(tmp_path):
    """Two boxes 100 mm apart on a plate."""
    tb = toolbox(tmp_path)
    box(tb, "plate", "base", [0, 0, 0], (200, 60, 4))
    box(tb, "cell", "can", [-50, 0, 4], (20, 30, 10))
    box(tb, "fan", "body", [50, 0, 4], (20, 20, 10))
    for n in ("plate", "cell", "fan"):
        ok(tb, "add_instance", part=n, name=f"{n}_1")
    fan(tb)
    ok(tb, "connect_pins", add=wires("cell.+ fan.+"))
    return tb


def test_kinds_and_lengths(flat, tmp_path):
    row = flat._wiring()["rows"][0]
    assert 100 <= row["least"] <= 110 and row["length"] == 140
    # the rest is for its joints: it is not in the object
    assert length_of(np.array(row["shape"])) == pytest.approx(row["least"], rel=0.08)
    ok(flat, "connect_pins", defaults={"type": "jumper", "ends": "female-male"})
    assert flat._wiring()["rows"][0]["length"] == 150
    out = ok(flat, "set_materials", set={"fan": {"status": "buy"}})
    assert out["wires_to_cut"] == [
        {"type": "jumper", "count": 1, "ends": "male-female", "length": 150}
    ]
    FileTools(flat, tmp_path / "out")
    ok(flat, "export_model", name="liste", formats=["csv"])
    assert "Jumper male-female 15 cm,1" in (tmp_path / "out/exports/liste.csv").read_text("utf-8")
    ok(flat, "connect_pins", defaults={"length": 200})
    row = flat._wiring()["rows"][0]
    assert row["length"] == 200 and length_of(np.array(row["shape"])) == pytest.approx(
        200, rel=0.05
    )
    ok(flat, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "length": 90}])
    assert "too short" in paths(flat)["problems"][0]
    assert "trop court" in flat._wiring()["paths"][0]["fr"]
    ok(flat, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "length": None}],
       defaults={"type": None, "ends": None, "length": None})  # fmt: skip
    assert flat._wiring()["rows"][0]["length"] == 140 and not paths(flat)["problems"]


def test_saved_with_the_model(flat, tmp_path):
    FileTools(flat, tmp_path / "out")
    ok(flat, "connect_pins", defaults={"type": "jumper", "length": 300})
    ok(flat, "save_model", name="lampe")
    tb = toolbox(tmp_path)
    FileTools(tb, tmp_path / "out")
    ok(tb, "load_model", name="lampe")
    assert tb._wiring()["rows"][0]["length"] == 300


def test_a_wall_then_a_hole(flat):
    """The wire goes over a wall; through it, once it has a hole given in `via`."""
    box(flat, "wall", "slab", [0, 0, 4], (4, 60, 80))
    ok(flat, "add_instance", part="wall", name="wall_1")
    over = flat._wiring()["rows"][0]
    assert over["least"] > 120 and not over["problems"]
    ok(flat, "extrude_circle", part="wall", name="hole", mode="cut", base_center=[-5, 0, 24],
       direction="+X", radius=2, distance=10)  # fmt: skip
    ok(flat, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "via": ["wall_1:hole.side"]}])
    row = flat._wiring()["rows"][0]
    assert row["least"] < 112 and not row["problems"]
    near = np.linalg.norm(np.array(row["shape"]) - [0, 0, 24], axis=1).min()
    assert near < 1.5


def test_closed_in(flat):
    """No way at all: told with the parts to change."""
    box(flat, "lid", "block", [50, 0, 4], (40, 40, 30))
    ok(flat, "extrude_rectangle", part="lid", name="room", mode="cut", base_center=[50, 0, 4],
       direction="+Z", size={"x": 34, "y": 34}, distance=26)  # fmt: skip
    ok(flat, "add_instance", part="lid", name="lid_1")
    (problem,) = paths(flat)["problems"]
    assert "no way" in problem and "lid_1" in problem and "aucun passage" in problem.fr


def test_the_view_does_not_wait(flat):
    before = flat._wiring()["rows"][0]["shape"]
    box(flat, "wall", "slab", [0, 0, 4], (4, 60, 80))
    ok(flat, "add_instance", part="wall", name="wall_1")
    quick = flat._wiring(quick=True)
    assert quick["old_paths"] and quick["rows"][0]["shape"] == before
    paths(flat)
    quick = flat._wiring(quick=True)
    assert not quick["old_paths"] and quick["rows"][0]["shape"] != before


# ---- motions ----
def make_arm(tmp_path, limits):
    """A fan at the end of an arm that turns about Z, a battery on the base."""
    tb = toolbox(tmp_path)
    box(tb, "base", "plate", [0, 0, 0], (160, 160, 4))
    ok(tb, "extrude_circle", part="base", name="pin", mode="add", base_center=[0, 0, 4],
       direction="+Z", radius=5, distance=10)  # fmt: skip
    box(tb, "cell", "can", [-50, 0, 4], (20, 30, 10))
    box(tb, "fan", "body", [60, 0, 8], (20, 20, 6))
    box(tb, "fan", "bar", [30, 0, 4], (80, 16, 4), mode="add")
    ok(tb, "extrude_circle", part="fan", name="bore", mode="cut", base_center=[0, 0, 4],
       direction="+Z", radius=5, distance=4)  # fmt: skip
    ok(tb, "add_instance", part="base", name="base_1")
    ok(tb, "add_instance", part="cell", name="cell_1")
    fan_joint(tb, limits)
    fan(tb)
    ok(tb, "connect_pins", add=wires("cell.+ fan.+"))
    return tb


@pytest.fixture
def arm(tmp_path):
    return make_arm(tmp_path, [-60, 60])


def fan_joint(tb, limits):
    joint = {"type": "revolute", "axis": ["bore.side", "base_1:pin.side"],
             "against": ["bar.bottom", "base_1:plate.top"]}  # fmt: skip
    ok(tb, "add_instance", part="fan", name="fan_1",
       joint={**joint, **({"limits": {"angle": limits}} if limits else {})})  # fmt: skip


def test_a_wire_to_an_arm_is_long_enough_everywhere(arm):
    row = arm._wiring()["rows"][0]
    assert row["moves"] and row["on"] == ["cell_1", "fan_1"]
    # the fan is farther from the battery at 0 than at 60 degrees
    assert 105 < row["least"] < 150
    out = paths(arm)
    assert out["follow_a_motion"] == ["cell.+ - fan.+"]
    step = next(i for i, c in arm._live_calls().items() if c.args.get("name") == "fan_1")
    joint = {**arm._live_calls()[step].args["joint"], "angle": 60}
    ok(arm, "edit_step", step=step, params={"joint": joint})
    assert arm._wiring()["rows"][0]["least"] == pytest.approx(row["least"], rel=0.06)


def test_a_point_given_in_space_turns_with_the_arm(arm, monkeypatch):
    """A point [x, y, z] just above the arm moves with it: fixed in the room, every wire through
    a motion found no way, and each search took seconds (a lamp: 10 minutes a check)."""
    ok(arm, "connect_pins", add=[{"from": "cell.+", "to": "fan.+", "via": [[30, 0, 12]]}])
    seen = {}
    held = Router._hold_free_points

    def spy(self):
        held(self)
        seen.update(self.via)

    monkeypatch.setattr(Router, "_hold_free_points", spy)
    out = paths(arm)
    assert [on for *_, on in seen[0]] == ["fan_1"]
    assert not [p for p in out["problems"] if "no way" in p]


def test_a_short_piece_with_no_surface_on_it_is_straight():
    """Where the cells of the grid are too big to see a narrow way, a piece that goes through no
    surface, and is not inside a part, is taken straight."""
    s = scene(Box(40, 40, 10))
    assert Router._straight(s, np.array([-10.0, 0, 8]), np.array([10.0, 0, 8]))
    assert not Router._straight(s, np.array([-10.0, 0, 8]), np.array([0.0, 0, 0]))  # in, through
    assert not Router._straight(s, np.array([-5.0, 0, 0]), np.array([5.0, 0, 0]))  # inside


def test_an_arm_that_turns_without_end(tmp_path):
    (problem,) = paths(make_arm(tmp_path, None))["problems"]
    assert "slip ring" in problem and "collecteur" in problem.fr


def test_a_moving_part_that_meets_a_fixed_wire(arm):
    """A wire between two components of the base, in the way of the arm."""
    box(arm, "lamp", "bulb", [40, 50, 4], (8, 8, 4))
    box(arm, "plug", "shell", [40, -50, 4], (8, 8, 4))
    for n in ("lamp", "plug"):
        ok(arm, "add_instance", part=n, name=f"{n}_1")
    src = {"source": "x"}
    ok(arm, "set_circuit", set={
        "lamp": {**src, "instance": "lamp_1", "pins": {"a": {"role": "io", "at": "bulb.top"}}},
        "plug": {**src, "instance": "plug_1",
                 "pins": {"a": {"role": "io", "at": "shell.top"}}}})  # fmt: skip
    ok(arm, "connect_pins", add=wires("lamp.a plug.a"))
    assert any("touches it when fan_1" in p and p.startswith("lamp.a") for p in
               paths(arm)["problems"])  # fmt: skip


# ---- tidy ----
def corners(shape):
    """Directions along a wire, the straight ends apart."""
    d = np.diff(resample(np.array(shape), step=1.0), axis=0)[4:-4]
    return d / np.linalg.norm(d, axis=1)[:, None]


def test_a_tidy_wire_is_square(flat):
    """Alone, only between components of the same board."""
    assert flat._wiring()["rows"][0]["style"] == "free"
    ok(flat, "connect_pins", defaults={"style": "tidy"})
    assert flat._wiring()["rows"][0]["style"] == "free"
    ok(flat, "set_circuit", set={n: {"mounted_on": "plate_1"} for n in ("cell", "fan")})
    assert paths(flat)["tidy"] == ["cell.+ - fan.+"]
    row = flat._wiring()["rows"][0]
    straight = corners(row["shape"])
    assert np.mean(np.abs(straight).max(axis=1) > 0.99) > 0.9
    assert 100 <= row["least"] <= 135 and row["length"] >= row["least"] + 20
    assert not row["problems"]
    ok(flat, "connect_pins", defaults={"length": 300})
    assert any("too long to be tidy" in p for p in paths(flat)["problems"])


def test_tidy_wires_side_by_side(flat):
    """Four wires between two rows of pins: never one in another, nor in a part."""
    row = {str(k): {"role": "io", "at": [-50, -6 + 3 * k, 14]} for k in range(4)}
    away = {str(k): {"role": "io", "at": [50, -6 + 3 * k, 14]} for k in (2, 0, 3, 1)}
    ok(flat, "set_circuit", set={"cell": {"pins": row}, "fan": {"pins": away}})
    pairs = [f"cell.{k} fan.{(k + 1) % 4}" for k in range(4)]
    ok(flat, "connect_pins", add=[{**w, "style": "tidy"} for w in wires(*pairs)],
       remove=[["cell.+", "fan.+"]])  # fmt: skip
    rows = flat._wiring()["rows"]
    assert not paths(flat)["problems"]
    lines = [resample(np.array(r["shape"]), step=0.5) for r in rows]
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            gap = np.linalg.norm(a[:, None] - b[None], axis=2).min()
            assert gap > 1.0


def test_a_wire_that_moves_is_not_tidy(arm):
    ok(arm, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "style": "tidy"}])
    assert "drawn free" in paths(arm)["problems"][0]


@pytest.mark.parametrize("style", ["free", "tidy"])
def test_wires_share_a_hole(flat, style):
    """Three wires through one hole: side by side; told when it is too small."""
    box(flat, "wall", "slab", [0, 0, 4], (4, 200, 200))
    ok(flat, "add_instance", part="wall", name="wall_1")
    ok(flat, "extrude_circle", part="wall", name="hole", mode="cut", base_center=[-5, 0, 24],
       direction="+X", radius=1.2, distance=10)  # fmt: skip
    row = {str(k): {"role": "io", "at": [-50, -6 + 3 * k, 14]} for k in range(3)}
    away = {str(k): {"role": "io", "at": [50, -6 + 3 * k, 14]} for k in range(3)}
    ok(flat, "set_circuit", set={"cell": {"pins": row}, "fan": {"pins": away}})
    add = [
        {**w, "style": style, "via": ["wall_1:hole.side"]}
        for w in wires(*[f"cell.{k} fan.{k}" for k in row])
    ]
    ok(flat, "connect_pins", add=add, remove=[["cell.+", "fan.+"]])
    (problem,) = paths(flat)["problems"]
    assert "2.4 mm wide and 3 wire(s)" in problem and "faut au moins" in problem.fr
    step = next(i for i, c in flat._live_calls().items() if c.feature == "hole")
    ok(flat, "edit_step", step=step, params={"radius": 3})
    assert not paths(flat)["problems"]
    lines = [resample(np.array(r["shape"]), step=0.3) for r in flat._wiring()["rows"]]
    inside = [p[np.abs(p[:, 0]) < 2] for p in lines]
    for k, a in enumerate(inside):
        assert np.hypot(a[:, 1], a[:, 2] - 24).max() < 3
        for b in inside[k + 1 :]:
            assert np.linalg.norm(a[:, None] - b[None], axis=2).min() > 1.0


def test_packed_wires_do_not_overlap():
    for n in range(1, 30):
        p = packed(n, 2.0)
        d = np.linalg.norm(p[:, None] - p[None], axis=2) + 10 * np.eye(n)
        assert len(p) == n and d.min() > 1.999


# ---- pins, zones, contacts ----
def header(tb, part="cell", at=(-50, 0, 14), count=4):
    """A row of pins 2.54 mm apart along Y."""
    for k in range(count):
        ok(tb, "extrude_circle", part=part, name=f"pin_{k}", mode="add",
           base_center=[at[0], at[1] + 2.54 * k, at[2]], direction="+Z", radius=0.32,
           distance=6)  # fmt: skip


def test_a_row_of_pins(flat):
    """Each pin goes on the end of the modelled pin, also on another instance."""
    header(flat)
    pins = {n: {"role": "io"} for n in "abcd"}
    out = ok(flat, "set_circuit", set={"cell": {"pins": pins, "rows": [
        {"pins": ["a", None, "c", "d"], "first": [-50.3, 0.2, 20.3], "along": "+Y"}]}})  # fmt: skip
    assert out["placed"]["cell"] == {"a": "pin_0.top", "c": "pin_2.top", "d": "pin_3.top"}
    out = ok(flat, "set_circuit", set={"fan": {"pins": pins, "rows": [
        {"pins": ["a", "b"], "first": "cell_1:pin_0.top",
         "last": "cell_1:pin_1.top"}]}})  # fmt: skip
    assert out["placed"]["fan"]["b"] == "cell_1:pin_1.top"
    rows = [{"pins": ["z"], "first": "pin_0.top", "along": "+Y"}]
    bad = flat.call("set_circuit", {"set": {"cell": {"rows": rows}}})
    assert not bad["ok"] and "no pin 'z'" in bad["error"]
    lost = {"fan": {"pins": {"+": {"at": "nobody_1:x.top"}}}}
    assert not flat.call("set_circuit", {"set": lost})["ok"]


def test_a_pin_beside_its_part_is_told(flat):
    header(flat)
    ok(flat, "set_circuit", set={"cell": {"pins": {"+": {"at": [-48.9, 2.54, 19.8]}}}})
    (told,) = paths(flat)["pins_to_correct"]
    assert "0.8 mm away" in told and "cell_1:pin_1.top" in told


def test_a_wire_does_not_leave_towards_the_next_pin(flat):
    """Placed on the side of a pin, whose face looks at the next one."""
    header(flat)
    pins = {k: {"role": "io", "at": [-50, 2.54 * i, 19]} for i, k in enumerate("abcd")}
    ok(flat, "set_circuit", set={"cell": {"pins": pins}})
    ok(flat, "connect_pins", add=wires("cell.b fan.+"), remove=[["cell.+", "fan.+"]])

    def start():
        p = resample(np.array(flat._wiring()["rows"][0]["shape"]), step=0.5)[:6]
        return (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])

    assert abs(start()[1]) < 0.3
    ok(flat, "set_circuit", set={"cell": {"pins": {"b": {"out": "-X"}}}})
    assert start()[0] < -0.9


@pytest.mark.parametrize("style", ["free", "tidy"])
def test_a_zone_without_wires(flat, style):
    """Over the zone if it is for this wire, through it if not."""
    ok(flat, "connect_pins", add=[{**wires("cell.+ fan.+")[0], "style": style, "group": "main",
                                   "margin": 0}])  # fmt: skip
    zone = {"box": {"min": [-10, -28, 4], "max": [10, 28, 60]}}

    def inside():
        p = resample(np.array(flat._wiring()["rows"][0]["shape"]), step=0.5)
        return ((np.abs(p[:, 0]) < 10) & (np.abs(p[:, 1]) < 28) & (p[:, 2] < 60)).any()

    assert inside()
    out = ok(flat, "connect_pins", keep_out={"middle": zone})
    assert out["keep_out"] == {"middle": 1} and not inside()
    assert flat._wiring()["zones"][0]["name"] == "middle"
    for words, stopped in ((["signal"], 0), (["main"], 1), (["cell"], 1), (["cell.+ - fan.+"], 1)):
        out = ok(flat, "connect_pins", keep_out={"middle": {**zone, "wires": words}})
        assert out["keep_out"] == {"middle": stopped} and inside() == (not stopped)
    ok(flat, "connect_pins", keep_out={"middle": {**zone, "except": ["main"]}})
    assert inside()

    def end(x):
        ring = {"from": [x, 0, 8], "to": [x, 0, 22], "radius": 16}
        return {"end": {"cylinder": ring, "on": "fan_1"}}

    ok(flat, "connect_pins", keep_out={"middle": None, **end(0)})
    assert not paths(flat)["problems"]
    ok(flat, "connect_pins", keep_out=end(50))
    (problem,) = paths(flat)["problems"]
    assert "fan.+ is inside the zone 'end'" in problem and "zone interdite" in problem.fr


def test_zones_that_are_wrong(flat, tmp_path):
    for z in ({}, {"box": {"min": [0, 0, 0], "max": [0, 5, 5]}},
              {"box": {"min": [0, 0, 0], "max": [5, 5, 5]}, "on": "nobody"}):  # fmt: skip
        assert not flat.call("connect_pins", {"keep_out": {"a": z}})["ok"]
    assert not flat.call("connect_pins", {"keep_out": {"a": None}})["ok"]
    FileTools(flat, tmp_path / "out")
    ok(flat, "connect_pins", keep_out={"a": {"box": {"min": [0, 0, 0], "max": [5, 5, 5]}}})
    ok(flat, "save_model", name="lampe")
    tb = toolbox(tmp_path)
    FileTools(tb, tmp_path / "out")
    ok(tb, "load_model", name="lampe")
    assert "a" in tb._circuit["keep_out"]


def test_free_wires_do_not_touch(flat):
    """Pins in the same order, then the same point given to all: a ribbon."""
    row = {str(k): {"role": "io", "at": [-50, -6 + 3 * k, 14]} for k in range(5)}
    away = {str(k): {"role": "io", "at": [50, -6 + 3 * k, 14]} for k in range(5)}
    ok(flat, "set_circuit", set={"cell": {"pins": row}, "fan": {"pins": away}})
    add = wires(*[f"cell.{k} fan.{k}" for k in row])
    ok(flat, "connect_pins", add=add, remove=[["cell.+", "fan.+"]])
    assert not paths(flat)["problems"]
    ok(flat, "connect_pins", add=[{**w, "via": [[0, 0, 20]]} for w in add])
    assert not paths(flat)["problems"]
    across = []
    for r in flat._wiring()["rows"]:
        p = resample(np.array(r["shape"]), step=0.2)
        across.append(p[np.argmin(np.abs(p[:, 0]))])
    across = np.array(across)
    assert (np.diff(across[:, 1]) > 1.2).all() and np.ptp(across[:, 1]) < 9


def test_wires_that_must_touch_are_told(flat):
    """Two wires forced along the same line."""
    ok(flat, "set_circuit", set={
        n: {"pins": {k: {"role": "io", "at": [x, y, 14]} for k, y in (("a", -4), ("b", 4))}}
        for n, x in (("cell", -50), ("fan", 50))})  # fmt: skip
    add = [{**w, "via": via} for w, via in zip(
        wires("cell.a fan.a", "cell.b fan.b"),
        ([[-20, 0, 20], [20, 0, 20]], [[-20, 0, 20.1], [20, 0, 20.1]]), strict=True)]  # fmt: skip
    ok(flat, "connect_pins", add=add, remove=[["cell.+", "fan.+"]])
    (problem,) = paths(flat)["problems"]
    assert "cell.a - fan.a: it touches cell.b - fan.b at [" in problem and "il touche" in problem.fr


@pytest.mark.parametrize("style", ["free", "tidy"])
def test_a_very_short_wire(flat, style):
    """All of it is near its pins."""
    header(flat)
    pins = {"a": {"role": "io", "at": "pin_0.top"}, "b": {"role": "io", "at": "pin_1.top"}}
    ok(flat, "set_circuit", set={"cell": {"pins": pins}})
    ok(flat, "connect_pins", add=[{**wires("cell.a cell.b")[0], "style": style}],
       remove=[["cell.+", "fan.+"]])  # fmt: skip
    assert not paths(flat)["problems"]


# ---- curves, detours, changes to the parts ----
@pytest.mark.parametrize("firm, bend", [(False, 3.0), (True, 1.8)])
def test_a_wire_is_not_bent_too_tight(firm, bend):
    """Round a corner, and back on itself."""
    s = scene(Pos(0, 0, -20) * Box(5, 5, 5))
    path = np.array([[0, 0, 0], [0, 0, 2], [20, 0, 2], [20, 20, 2], [2, 20, 2], [0, 20, 0]], float)
    (p,) = settled([Strand(path, 0.6, bend, (1, 1), firm=firm)], [s])
    assert sharpest(path)[0] < 1 and sharpest(p)[0] > 0.8 * bend
    assert np.allclose(p[[0, -1]], path[[0, -1]], atol=0.01)


def test_wires_found_in_each_other_are_settled_apart():
    s = scene(Pos(0, 0, -20) * Box(5, 5, 5))
    ways = [
        np.array([[-20, y, 0], [-20, y, 4], [20, -y, 4], [20, -y, 0]], float) for y in (-3, 0.3, 3)
    ]
    lines = settled([Strand(w, 0.6, 3.6, (1, 1)) for w in ways], [s] * 3)
    lines = [resample(p, step=0.3) for p in lines]
    for i, a in enumerate(lines):
        for b in lines[i + 1 :]:
            assert np.linalg.norm(a[:, None] - b[None], axis=2).min() > 1.0


def test_a_hole_is_proposed_instead_of_a_detour(flat):
    """Only in a part that is made here; none once the hole is there."""
    ok(flat, "extrude_rectangle", part="wall", name="slab", mode="new", base_center=[0, 0, 4],
       direction="+Z", size={"x": 4, "y": 60}, distance=90)  # fmt: skip
    for name, y, high in (("left", -58, 154), ("right", 58, 154), ("under", 0, 60)):
        size = {"x": 4, "y": 60}
        ok(flat, "extrude_rectangle", part="wall", name=name, mode="add", base_center=[0, y, -60],
           direction="+Z", size=size, distance=high)  # fmt: skip
    ok(flat, "add_instance", part="wall", name="wall_1")
    out = paths(flat)
    (hole,) = out["changes_to_parts"]
    assert hole.startswith("wall_1: a hole") and "cell.+ - fan.+" in hole and "mm less" in hole
    assert "changes_to_parts" in out["go_far_around"]["cell.+ - fan.+"]
    ok(flat, "set_materials", set={n: {"status": "buy"} for n in ("wall", "plate")})
    bought = paths(flat)
    assert "changes_to_parts" not in bought and bought["go_far_around"]
    ok(flat, "extrude_circle", part="wall", name="hole", mode="cut", base_center=[-2, 0, 20],
       direction="+X", radius=4, distance=4)  # fmt: skip
    assert "go_far_around" not in paths(flat)


def test_not_enough_room_under_a_board(tmp_path):
    tb = toolbox(tmp_path)
    box(tb, "plate", "base", [0, 0, 0], (80, 60, 4))
    box(tb, "cell", "board", [0, 0, 7], (40, 40, 2))
    ok(tb, "add_instance", part="plate", name="plate_1")
    ok(tb, "add_instance", part="cell", name="cell_1")
    pins = {f"{s}{k}": {"role": "io", "at": [x, 5 * k - 8, 7], "out": "-Z"}
            for s, x in (("a", -12), ("b", 12)) for k in range(4)}  # fmt: skip
    ok(tb, "set_circuit", set={"cell": {"source": "x", "instance": "cell_1", "pins": pins}})
    ok(tb, "connect_pins", add=wires(*[f"cell.a{k} cell.b{k}" for k in range(4)]))
    (said,) = paths(tb)["changes_to_parts"]
    assert "plate_1: about 3.0 mm along Z" in said and "raise the board" in said
