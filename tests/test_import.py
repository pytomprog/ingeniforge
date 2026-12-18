"""import_model: a part made elsewhere, named from its geometry, then used like any other."""

import pytest
from build123d import (
    Axis,
    Box,
    Compound,
    Cylinder,
    Edge,
    Face,
    GeomType,
    Location,
    Solid,
    Unit,
    chamfer,
    export_step,
    fillet,
)
from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed
from OCP.TopoDS import TopoDS
from test_assembly import no, ok

from ingeniforge.kernel.report import edge_info
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.naming.recognize import recognize


def motor(side=42.0):
    """A square body with four screw holes, a centering boss and a shaft with a flat."""
    body = Box(side, side, 40).moved(Location((0, 0, -20)))
    body = fillet(body.edges().filter_by(Axis.Z), 4)
    body += Cylinder(11, 2).moved(Location((0, 0, 1)))
    for x in (-15.5, 15.5):
        for y in (-15.5, 15.5):
            body -= Cylinder(1.5, 5).moved(Location((x, y, -2.5)))
    shaft = Cylinder(2.5, 20).moved(Location((0, 0, 12)))
    shaft = chamfer(shaft.edges().filter_by(GeomType.CIRCLE).sort_by(Axis.Z)[-1], 0.3)
    shaft -= Box(5, 5, 15).moved(Location((4.5, 0, 15)))
    return body.solid(), shaft.solid()


@pytest.fixture
def tb(tmp_path):
    return fresh(tmp_path)


def fresh(tmp_path):
    tb = CadToolbox(workdir=tmp_path / "w", named=True, relations=True, assembly=True)
    tb.files = FileTools(tb, tmp_path)
    return tb


def put(tmp_path, shape, name="motor.step", **kw):
    (tmp_path / "imports").mkdir(exist_ok=True)
    export_step(shape, tmp_path / "imports" / name, **kw)


def two(side=42.0):
    body, shaft = motor(side)
    body.label, shaft.label = "Carter avant", "Arbre Ø5"
    return Compound(label="moteur", children=[body, shaft])


def whole():
    body, shaft = motor()
    return (body + shaft).solid()


# ---- names ----
def test_a_motor_is_recognized():
    names, found = recognize(whole())
    assert len(set(names)) == len(names) and all(names)
    (holes,) = found["holes"]
    assert holes["name"] == "holes_1" and holes["count"] == 4 and holes["diameter"] == 3
    assert holes["layout"] == "square, 31 mm apart" and holes["blind"] and holes["depth"] == 5
    assert [(c["name"], c["diameter"]) for c in found["cylinders"]] == [
        ("cylinder_1", 5), ("cylinder_2", 22)]  # fmt: skip
    # The end of the shaft is found behind its chamfer and its flat.
    for n in ("cylinder_1.top", "cylinder_2.top", "holes_1.4.end", "holes_1.1.side", "cone_1"):
        assert n in names
    assert found["main_faces"] == {"top": "Z = 0", "bottom": "Z = -40", "left": "X = -21",
                                   "right": "X = 21", "front": "Y = -21",
                                   "back": "Y = 21"}  # fmt: skip
    assert found["other_faces"] == {"round": 4, "flat": 2, "cone": 1}


def test_counterbore_drill_tip_and_layouts():
    plate = Box(100, 60, 10)
    plate -= Cylinder(3, 10) + Cylinder(6, 4).moved(Location((0, 0, 3)))  # counterbored, through
    for x in (-40, -30, -20):
        plate -= Cylinder(2, 10).moved(Location((x, 20, 0)))
    names, found = recognize(plate.solid())
    line, bored = found["holes"]
    assert line["layout"] == "in line, 10 mm apart" and line["through"]
    assert bored["diameter"] == 6 and bored["widened_to"] == [12] and bored["through"]
    assert {"hole_1.side", "hole_1.bore", "hole_1.seat"} <= set(names)

    ring = Cylinder(40, 5)
    for k in range(6):
        ring -= Cylinder(2, 5).moved(Location((0, 0, 0), (0, 0, 60 * k)) * Location((30, 0, 0)))
    names, found = recognize(ring.solid())
    assert found["holes"][0]["layout"] == "on a circle of diameter 60 mm"
    assert {"cylinder_1.side", "cylinder_1.top", "cylinder_1.bottom"} <= set(names)


def test_slots_and_rounds_are_not_holes():
    b = fillet(Box(60, 30, 10).edges().filter_by(Axis.Z), 5)
    b -= Box(20, 8, 10) + Cylinder(4, 10).moved(Location((10, 0, 0))) + Cylinder(4, 10).moved(
        Location((-10, 0, 0)))  # fmt: skip
    _, found = recognize(b.solid())
    assert not found["holes"] and not found["cylinders"]


def test_the_tip_of_a_cone():
    names, _ = recognize(Solid.make_cone(5, 0, 10))
    assert len(names) == 2 and all(names)


def test_cylinders_in_two_halves(tb, tmp_path):
    """Many programs write a cylinder as two faces."""
    ring = Cylinder(20, 5) - Cylinder(3, 5).moved(Location((10, 0, 0)))
    cut = ShapeUpgrade_ShapeDivideClosed(ring.solid().wrapped)
    cut.Perform()
    put(tmp_path, Solid(TopoDS.Solid(cut.Result())), "ring.step")
    r = ok(tb, "import_model", file="ring", part="ring")
    assert [h["name"] for h in r["found"][0]["holes"]] == ["body_1.hole_1"]
    assert len(tb._names("ring").find_faces("body_1.hole_1.side")) == 2
    ok(tb, "extrude_circle", part="cap", mode="new", name="cap",
       on_face="ring:body_1.cylinder_1.top", radius=20, distance=2)  # fmt: skip
    ok(tb, "hole", part="cap", on_face="cap.top", diameter=6, through=True,
       at={"coaxial_with": "ring:body_1.hole_1.side"})  # fmt: skip


# ---- the tool ----
def test_import_and_model_around(tb, tmp_path):
    put(tmp_path, whole())
    r = ok(tb, "import_model", file="motor", part="nema")
    assert r["step"] == 1 and not r["warnings"] and r["part_summary"]["solids"] == 1
    assert r["found"][0]["holes"][0]["name"] == "body_1.holes_1"
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="plate",
       on_face="nema:body_1.top", size={"x": 60, "y": 60}, distance=5)  # fmt: skip
    ok(tb, "hole", part="plate", name="bore", on_face="plate.top", diameter=3.4, through=True,
       at={"coaxial_with": "nema:body_1.holes_1.4.side"})  # fmt: skip
    p = ok(tb, "measure", a="plate:bore.side", b="nema:body_1.holes_1.4.side")
    assert p["axes"] == {"distance": 0, "angle_deg": 0}
    # Its own shape can be cut and added to; the names stay.
    ok(tb, "hole", part="nema", name="wire", on_face="body_1.left", diameter=6, depth=5)
    names = tb._names("nema").face_names
    assert "wire.side" in names and "body_1.holes_1.4.side" in names and "body_1.left" in names
    ok(tb, "add_instance", part="nema")
    r = ok(tb, "add_instance", part="plate", joint={
        "type": "revolute", "against": ["plate.bottom", "nema_1:body_1.top"],
        "axis": ["bore.side", "nema_1:body_1.holes_1.4.side"]})  # fmt: skip
    assert r["placed"]["displacement"] == pytest.approx([0, 0, 0], abs=1e-6)


def test_rename_what_the_import_named(tb, tmp_path):
    put(tmp_path, whole())
    ok(tb, "import_model", file="motor.step", part="nema")
    ok(tb, "extrude_circle", part="cap", mode="new", name="cap",
       on_face="nema:body_1.cylinder_1.top", radius=4, distance=2)  # fmt: skip
    ok(tb, "rename", feature="body_1.cylinder_1", to="shaft")
    ok(tb, "rename", feature="body_1.holes_1", to="fixing")
    ok(tb, "rename", feature="body_1.fixing.2", to="corner")
    names = tb._names("nema").face_names
    assert {"body_1.shaft.top", "body_1.fixing.1.side", "body_1.fixing.corner.side"} <= set(names)
    assert tb._live_calls()[2].args["on_face"] == "nema:body_1.shaft.top"
    ok(tb, "rename", feature="body_1", to="nema17")
    ok(tb, "rename", part="nema", to="motor")
    assert tb._live_calls()[2].args["on_face"] == "motor:nema17.shaft.top"
    assert "already used" in no(tb, "rename", feature="nema17.fixing", to="shaft")
    assert "Nothing is named" in no(tb, "rename", feature="nema17.holes_1", to="x")
    assert "Invalid name" in no(tb, "rename", feature="nema17.fixing", to="Fixing 1")
    for _ in range(5):
        ok(tb, "undo")
    assert "body_1.holes_1.2.side" in tb._names("nema").face_names


def test_saved_and_loaded_without_the_original(tb, tmp_path):
    put(tmp_path, whole())
    ok(tb, "import_model", file="motor", part="nema")
    ok(tb, "rename", feature="body_1.holes_1", to="fixing")
    ok(tb, "hole", part="nema", on_face="body_1.left", diameter=6, depth=5)
    ok(tb, "save_model", name="m")
    (tmp_path / "imports" / "motor.step").unlink()
    other = fresh(tmp_path)
    r = ok(other, "load_model", name="m")
    assert not r["warnings"]
    assert other._names("nema").face_names == tb._names("nema").face_names
    ok(other, "edit_step", step=2, params={"depth": 8})  # the import is not read again
    for f in (tmp_path / "saves" / "imported").iterdir():
        f.unlink()
    assert "missing" in no(fresh(tmp_path), "load_model", name="m")


def test_a_new_version_of_the_file(tb, tmp_path):
    put(tmp_path, whole())
    ok(tb, "import_model", file="motor", part="nema")
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="plate", on_face="nema:body_1.right",
       size={"y": 20, "z": 20}, distance=5)  # fmt: skip
    body, shaft = motor(50)
    put(tmp_path, (body + shaft).solid())
    r = ok(tb, "edit_step", step=1, params={"file": "motor"})
    assert any("at another place" in w and "body_1.right" not in w.split("[")[0]
               for w in r["warnings"])  # fmt: skip
    assert pytest.approx(25, abs=1e-4) == tb.session.get("plate").bounding_box().min.X
    ok(tb, "undo")
    assert pytest.approx(21, abs=1e-4) == tb.session.get("plate").bounding_box().min.X
    # A file where a used face is gone is refused, and nothing changes.
    put(tmp_path, Cylinder(5, 20).solid())
    assert "body_1.right" in no(tb, "edit_step", step=1, params={"file": "motor"})


def test_several_solids_one_part_by_default(tb, tmp_path):
    put(tmp_path, two())
    r = ok(tb, "import_model", file="motor", part="nema")
    assert r["part_summary"]["solids"] == 2 and not r["warnings"]
    assert [p["label"] for p in r["found"]] == ["carter_avant", "arbre_5"]
    assert "body_1.arbre_5.cylinder_1.top" in tb._names("nema").face_names
    r = ok(tb, "hole", part="nema", on_face="body_1.carter_avant.left", diameter=6, depth=5)
    assert not r["warnings"]  # two solids, as given: not a mistake
    r = ok(tb, "import_model", file="motor", part="axle", piece=2)
    assert r["part_summary"]["solids"] == 1 and r["found"][0]["cylinders"][0]["diameter"] == 5
    assert "no piece 3" in no(tb, "import_model", file="motor", part="x", piece=3)


def test_as_a_group_the_shaft_turns(tb, tmp_path):
    put(tmp_path, two())
    r = ok(tb, "import_model", file="motor", part="drive", as_group=True)
    assert [p["part"] for p in r["parts"]] == ["carter_avant", "arbre_5"] and r["step"] == 3
    ok(tb, "edit_step", step=3, params={"joints": {"arbre_5": {
        "type": "revolute",
        "against": ["body_2.cylinder_1.bottom", "carter_avant:body_1.cylinder_1.top"],
        "axis": ["body_2.cylinder_1.side", "carter_avant:body_1.cylinder_1.side"]}}})  # fmt: skip
    ok(tb, "add_instance", part="drive", values={"arbre_5": {"angle": 90}})
    (shaft,) = ok(tb, "get_assembly")["instances"][0]["inner_joints"]
    assert shaft["free"]["angle"]["value"] == 90
    ok(tb, "undo")
    ok(tb, "undo")
    ok(tb, "undo")  # the whole import at once
    assert not tb.session.names and not tb._live_calls()


def test_units_and_loose_surfaces(tb, tmp_path):
    put(tmp_path, Box(2, 1, 1), "inch.stp", unit=Unit.IN)
    r = ok(tb, "import_model", file="INCH", part="a")
    assert r["part_summary"]["bbox"]["size"] == [50.8, 25.4, 25.4]
    put(tmp_path, Compound(children=[Box(5, 5, 5), Face.make_rect(3, 3)]), "mixed.step")
    r = ok(tb, "import_model", file="mixed", part="b")
    assert "1 faces of the file belong to no solid" in r["warnings"][0]
    put(tmp_path, Compound(children=list(Box(5, 5, 5).faces())), "skin.step")
    r = ok(tb, "import_model", file="skin", part="c")  # closed once sewn
    assert r["part_summary"]["volume"] == pytest.approx(125) and "repaired" in r["warnings"][0]


def test_refused(tb, tmp_path):
    folder = tmp_path / "imports"
    assert folder.is_dir()
    assert "Ask the user" in no(tb, "import_model", file="motor", part="m")
    put(tmp_path, Face.make_rect(3, 3), "flat.step")
    assert "no closed solid" in no(tb, "import_model", file="flat", part="m")
    (folder / "broken.step").write_text("ISO-10303-21;\nnot a file")
    (folder / "empty.step").write_text("")
    (tmp_path / "secret.step").write_text("x")
    for bad in ("broken", "empty"):
        assert "STEP" in no(tb, "import_model", file=bad, part="m")
    assert "No STEP file" in no(tb, "import_model", file="../secret.step", part="m")
    put(tmp_path, Solid.make_box(1, 2, 3), "box.step")
    assert "single solid" in no(tb, "import_model", file="box", part="m", as_group=True)
    put(tmp_path, Solid.make_box(1, 2, 3), "box.stp")
    assert "several files" in no(tb, "import_model", file="box", part="m")
    ok(tb, "import_model", file="box.stp", part="m")
    assert "already exists" in no(tb, "import_model", file="box.stp", part="m")
    assert ok(tb, "list_files")["imports"] == ["box.step", "box.stp", "broken.step", "empty.step",
                                               "flat.step"]  # fmt: skip


def test_labels_that_say_nothing(tb, tmp_path):
    parts = [Solid.make_box(1, 1, 1), Solid.make_box(1, 1, 1).moved(Location((5, 0, 0)))]
    put(tmp_path, Compound(children=parts), "plain.step")
    r = ok(tb, "import_model", file="plain", part="m")
    assert [p["label"] for p in r["found"]] == ["piece", "piece_2"]
    assert not r["warnings"]


def test_an_edge_reduced_to_a_point():
    """Two cuts that meet on the seam of a cylinder leave an edge without length."""
    tiny = Edge.make_line((1, 2, 3), (1 + 2e-7, 2, 3))
    info = edge_info(tiny, 0, ["F0"])
    assert info["type"] == "point" and info["center"] == [1, 2, 3]
