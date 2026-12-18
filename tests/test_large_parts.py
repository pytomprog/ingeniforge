"""What an arm with an imported board showed: large parts, replaced instances, thin grooves."""

import numpy as np
import pytest
from build123d import Box, Cylinder, Location, export_step
from test_assembly import no, ok

from ingeniforge.kernel import cached
from ingeniforge.kernel.measure import interference, near_solids, solid_boxes, triangles
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    tb = CadToolbox(workdir=tmp_path / "w", named=True, relations=True, assembly=True)
    tb.files = FileTools(tb, tmp_path)
    return tb


def block(tb, part="block", size=(40, 20, 10), at=(0, 0, 0)):
    return ok(tb, "extrude_rectangle", part=part, mode="new", name=part, base_center=list(at),
              direction="+Z", distance=size[2], size={"x": size[0], "y": size[1]})  # fmt: skip


# ---- speed, without clocks ----
def test_faces_are_listed_once_per_shape(tb, monkeypatch):
    block(tb)
    shape, calls = tb.session.get("block"), []
    real = type(shape).faces
    monkeypatch.setattr(type(shape), "faces", lambda s: (calls.append(s), real(s))[1])
    for flt in ({"extreme": "min_z"}, {"near": [0, 0, 0], "limit": 2}):
        ok(tb, "list_entities", part="block", kind="face", filter=flt)
    assert sum(s is shape for s in calls) <= 1  # it was once per face


def test_kept_belongs_to_one_shape():
    a = Box(1, 2, 3)
    b = a.moved(Location((5, 0, 0)))
    assert cached.faces_of(a) is cached.faces_of(a)
    assert cached.faces_of(b)[0].center().X > 3


def test_triangles_are_those_of_build123d():
    for shape in (
        Box(3, 2, 1) - Cylinder(0.5, 1),
        Cylinder(2, 5).moved(Location((1, 2, 3), (30, 0, 0))),
    ):
        for f in shape.faces():
            pts, tri = triangles(f, 0.01, 0.1)
            v, t = f.tessellate(0.01, 0.1)
            assert np.allclose(pts, [tuple(p) for p in v]) and (tri == np.array(t)).all()


def test_only_the_solids_near_each_other_are_compared():
    row = Box(1, 1, 1)
    for k in range(1, 6):
        row += Box(1, 1, 1).moved(Location((3 * k, 0, 0)))
    other = Box(1, 1, 1).moved(Location((6.5, 0, 0)))
    a, b = near_solids(row, other, 1e-3)
    assert len(a.solids()) == 1 and interference(a, b)["overlap_volume"] == pytest.approx(0.5)
    assert len(solid_boxes(row)) == 6
    assert near_solids(row, other.moved(Location((0, 9, 0))), 1e-3) is None


def test_an_imported_part_moved_keeps_its_own_defects_to_itself(tb, tmp_path):
    hollow = Box(20, 20, 20) - Box(4, 4, 4)
    export_step(hollow, tmp_path / "imports" / "hollow.step")
    assert not ok(tb, "import_model", file="hollow", part="h")["warnings"]
    assert not ok(tb, "move_part", part="h", vector=[30, 0, 0])["warnings"]
    assert not ok(tb, "rotate_part", part="h", axis_point=[0, 0, 0], axis_direction="+Z",
                  angle=90)["warnings"]  # fmt: skip
    r = ok(tb, "hole", part="h", entry_point=[5, 35, 10], direction="-Z", diameter=2, depth=3)
    assert not r["warnings"]
    ok(tb, "undo")
    ok(tb, "undo")
    r = ok(tb, "hole", part="h", entry_point=[35, 5, 10], direction="-Z", diameter=2, depth=3)
    assert not r["warnings"]


def test_a_replayed_import_is_the_same_object(tb, tmp_path):
    export_step(Box(20, 20, 20), tmp_path / "imports" / "cube.step")
    block(tb)
    ok(tb, "import_model", file="cube", part="c")
    ok(tb, "move_part", part="c", vector=[50, 0, 0])
    before = tb.session.get("c")
    ok(tb, "edit_step", step=1, params={"distance": 12})
    assert tb.session.get("c") is before


def test_a_pair_is_compared_again_only_if_it_moves(tb, monkeypatch):
    from ingeniforge.mcp_server import assembly

    block(tb)
    ok(tb, "add_instance", part="block")
    ok(tb, "add_instance", part="block", position=[35, 0, 0])
    seen, real = [], assembly.shared_volume
    monkeypatch.setattr(assembly, "shared_volume", lambda *a: (seen.append(1), real(*a))[1])
    assembly._relations.clear()
    for _ in range(3):
        assert ok(tb, "get_assembly")["overlaps"][0]["volume"] == pytest.approx(1000)
    assert len(seen) == 1
    ok(tb, "edit_step", step=3, params={"position": [30, 0, 0]})
    assert ok(tb, "get_assembly")["overlaps"][0]["volume"] == pytest.approx(2000)
    ok(tb, "edit_step", step=1, params={"distance": 20})
    assert ok(tb, "get_assembly")["overlaps"][0]["volume"] == pytest.approx(4000)


# ---- another part for an instance ----
def horns(tb):
    block(tb, "arm")
    ok(tb, "hole", part="arm", name="axle", on_face="arm.top", diameter=6, through=True)
    for p, r, k in (("horn_a", 10, ""), ("horn_b", 8, "_b")):
        ok(tb, "extrude_circle", part=p, mode="new", name=f"disc{k}", base_center=[0, 50, 0],
           direction="+Z", radius=r, distance=2)  # fmt: skip
        ok(tb, "hole", part=p, name=f"bore{k}", on_face=f"disc{k}.top", diameter=4, through=True)
    ok(tb, "add_instance", part="arm")
    return ok(tb, "add_instance", part="horn_a", name="horn", joint={
        "type": "revolute", "against": ["horn_a:disc.bottom", "arm_1:arm.top"],
        "axis": ["bore.side", "arm_1:axle.side"], "angle": 30})  # fmt: skip


def test_an_instance_becomes_one_of_another_part(tb):
    step = horns(tb)["step"]
    ok(tb, "edit_step", step=step, params={"part": "horn_b", "joint": {
        "against": ["disc_b.bottom", "arm_1:arm.top"],
        "axis": ["bore_b.side", "arm_1:axle.side"]}})  # fmt: skip
    r = ok(tb, "get_assembly")
    assert r["quantities"] == {"arm": 1, "horn_b": 1}
    horn = r["instances"][1]
    assert horn["name"] == "horn" and horn["free"]["angle"]["value"] == 30
    assert horn["bbox"]["size"][0] == pytest.approx(16, abs=1e-3)
    ok(tb, "undo")
    assert ok(tb, "get_assembly")["instances"][1]["part"] == "horn_a"


def test_the_new_part_must_have_the_faces_of_the_joint(tb):
    block(tb, "plain")
    step = horns(tb)["step"]
    assert "disc_b" in tb.call("edit_step", {"step": step, "params": {"part": "horn_b"}})["hint"]
    assert "disc.bottom" in no(tb, "edit_step", step=step, params={"part": "plain"})
    assert "none" in no(tb, "edit_step", step=step, params={"part": "none"})
    assert ok(tb, "get_assembly")["instances"][1]["part"] == "horn_a"
    ok(tb, "edit_step", step=step, params={"part": "plain", "joint": {
        "against": ["plain.bottom", "arm_1:arm.top"], "axis": None, "type": "fixed",
        "angle": None}})  # fmt: skip
    assert "part" in no(tb, "edit_step", step=1, params={"part": "other"})  # a feature: no


# ---- thin on purpose ----
def test_a_groove_drawn_thin_is_no_defect(tb):
    block(tb)
    r = ok(tb, "extrude_rectangle", part="block", mode="cut", name="groove", base_center=[0, 0, 10],
           direction="-Z", distance=2, size={"x": 0.3, "y": 20})  # fmt: skip
    (said,) = r["warnings"]
    assert "DEFECT" not in said and "groove (0.3 mm)" in said and "Nothing to do" in said
    # Cut again elsewhere, its middle moves: it is not said a second time.
    r = ok(tb, "extrude_rectangle", part="block", mode="cut", name="slot",
           base_center=[0, 8, 10], direction="-Z", distance=5, size={"x": 10, "y": 4})  # fmt: skip
    assert not r["warnings"]


def test_a_sliver_between_two_features_is_still_a_defect(tb):
    block(tb)
    ok(tb, "extrude_rectangle", part="block", mode="cut", name="a", base_center=[-3, 0, 10],
       direction="-Z", distance=5, size={"x": 5.7, "y": 10})  # fmt: skip
    r = ok(tb, "extrude_rectangle", part="block", mode="cut", name="b", base_center=[3, 0, 10],
           direction="-Z", distance=5, size={"x": 5.7, "y": 10})  # fmt: skip
    assert any("DEFECT TO FIX" in w and "REMAINS" in w for w in r["warnings"])


def test_measure_a_hole_through_two_walls(tb):
    block(tb)
    ok(tb, "extrude_rectangle", part="block", mode="cut", name="gap", base_center=[0, 0, 10],
       direction="-Z", distance=8, size={"x": 20, "y": 20})  # fmt: skip
    ok(tb, "hole", part="block", name="pin", entry_point=[20, 0, 6], direction="-X", diameter=4,
       through=True)  # fmt: skip
    ok(tb, "hole", part="block", name="other", entry_point=[20, 6, 6], direction="-X", diameter=2,
       through=True)  # fmt: skip
    r = ok(tb, "measure", a="block:pin.side", b="block:other.side")
    assert r["axes"] == {"distance": 6, "angle_deg": 0}


def test_a_name_with_an_accent_is_given_back_without(tb):
    r = tb.call("extrude_rectangle", {"part": "p", "mode": "new", "name": "vé_fixe", "base_center":
                [0, 0, 0], "direction": "+Z", "distance": 1, "size": {"x": 1, "y": 1}})  # fmt: skip
    assert not r["ok"] and "'ve_fixe'" in r["hint"]


def test_many_faces_meshed_together_cover_the_same_area(monkeypatch):
    from ingeniforge.kernel import measure

    shape = Box(30, 20, 10) - Cylinder(5, 10) - Cylinder(2, 10).moved(Location((10, 0, 0)))
    assert not measure.mesh_together(list(shape.faces()), 0.01, 0.1)
    monkeypatch.setattr(measure, "MANY_FACES", 2)
    assert measure.mesh_together(list(shape.faces()), 0.01, 0.1)
    for f in shape.faces():
        pts, tri = triangles(f, 0.01, 0.1, True)
        a, b, c = (pts[tri[:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
        assert area == pytest.approx(f.area, rel=5e-3)


# ---- nothing measured twice ----
def test_a_moved_part_keeps_what_was_known_of_it(tb, monkeypatch):
    from ingeniforge.kernel import measure, report
    from ingeniforge.naming.refs import NameIndex

    block(tb)
    ok(tb, "hole", part="block", name="h", on_face="block.top", diameter=4, through=True)
    ok(tb, "get_state")
    monkeypatch.setattr(type(tb.session.get("block")), "is_valid", property(lambda s: 1 / 0))
    ok(tb, "rotate_part", part="block", axis_point=[3, 0, 0], axis_direction=[1, 2, 3], angle=40)
    ok(tb, "move_part", part="block", vector=[1, 2, 3])
    monkeypatch.undo()
    shape = tb.session.get("block")
    known = measure.summary(shape), report.face_middles(shape), report.edge_middles(shape)
    names = NameIndex(shape, "block")
    cached._store.clear()
    cached._items = 0
    fresh = measure.summary(shape)
    assert known[0]["volume"] == pytest.approx(fresh["volume"])
    assert known[0]["center_of_mass"] == pytest.approx(fresh["center_of_mass"], abs=2e-4)
    assert known[0]["bbox"] == fresh["bbox"] and known[0]["topology"] == fresh["topology"]
    assert np.allclose(known[1], report.face_middles(shape))
    assert np.allclose(known[2], report.edge_middles(shape), equal_nan=True)
    again = NameIndex(shape, "block")
    assert names.face_names == again.face_names and names.edge_names == again.edge_names


def test_carry_ignores_shapes_that_are_not_the_same():
    from ingeniforge.kernel.measure import solid_volume

    a, b = Box(1, 1, 1), Box(2, 2, 2)
    solid_volume(a)
    cached.carry(a, b)
    assert solid_volume(b) == pytest.approx(8)


def test_overlap_is_found_without_the_distance(tb, monkeypatch):
    block(tb)
    ok(tb, "add_instance", part="block")
    ok(tb, "add_instance", part="block", position=[35, 0, 0])
    shape = type(tb.session.get("block"))
    monkeypatch.setattr(shape, "distance_to", lambda *a: 1 / 0)
    assert ok(tb, "get_assembly")["overlaps"][0]["volume"] == pytest.approx(1000)


def test_measure_looks_for_the_distance_once(tb, monkeypatch):
    block(tb)
    block(tb, "other", at=(50, 0, 0))
    shape, seen = type(tb.session.get("block")), []
    real = shape.distance_to_with_closest_points
    monkeypatch.setattr(shape, "distance_to_with_closest_points",
                        lambda *a: (seen.append(1), real(*a))[1])  # fmt: skip
    out = ok(tb, "measure", a="block", b="other")
    assert out["min_distance"] == pytest.approx(10) and len(seen) == 1


def test_a_second_image_reuses_the_triangles(tmp_path, monkeypatch):
    from ingeniforge.kernel import render

    shape = (Box(30, 20, 10) - Cylinder(5, 10)).moved(Location((1, 2, 3), (10, 20, 30)))
    made, real = [], render._tessellate
    monkeypatch.setattr(render, "_tessellate", lambda *a: (made.append(1), real(*a))[1])
    render._meshes.clear()
    render._mesh_points = 0

    def image(s, name):
        view = render.render_views(s, tmp_path / name, views=["iso"], labels="faces")[0]
        return view.file.read_bytes(), view.visible_faces

    first = image(shape, "a")
    assert len(made) == 7
    assert image(shape, "b") == first and len(made) == 7
    elsewhere = shape.moved(Location((100, 0, 0)))
    moved = image(elsewhere, "c")
    assert len(made) == 7 and moved[1] == first[1]  # the same triangles, drawn elsewhere
    render._meshes.clear()
    render._mesh_points = 0
    assert image(elsewhere, "d") == moved
    monkeypatch.setattr(render, "MESH_POINTS", 10)
    image(Box(1, 2, 3), "e")
    assert render._mesh_points <= 10
