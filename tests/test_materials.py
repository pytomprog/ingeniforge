"""List of materials, explanations, and the table for a spreadsheet."""

import json

import pytest

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True)
    tb.files = FileTools(tb, tmp_path)
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="p", direction="+Z", distance=10,
       base_center=[0, 0, 0], size={"x": 100, "y": 10})  # fmt: skip
    ok(tb, "extrude_circle", part="wheel", mode="new", name="w", direction="+Z", distance=10,
       base_center=[0, 0, 0], radius=5)  # fmt: skip
    ok(tb, "add_instance", part="plate")
    ok(tb, "add_instance", part="wheel", position=[100, 0, 0])
    ok(tb, "add_instance", part="wheel", position=[200, 0, 0])
    return tb


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], (tool, r)
    return r


def no(tb, tool, **args):
    r = tb.call(tool, args)
    assert not r["ok"], (tool, r)
    return f"{r['error']} {r.get('hint')}"


PLATE = {"status": "make", "process": "laser", "material": "plywood", "density": 0.6}
WHEEL = {"status": "buy", "title": "Wheel", "mass": 3, "price": 2.5, "url": "https://shop.fr/w"}


def test_counts_prices_and_balance(tb):
    r = ok(tb, "set_materials", set={"plate": PLATE, "wheel": WHEEL,
                                     "screw": {"status": "buy", "quantity": 8}})  # fmt: skip
    lines = {x["key"]: x for x in r["lines"]}
    assert lines["wheel"]["quantity"] == 2 and lines["screw"]["quantity"] == 8
    assert lines["plate"]["mass"] == 6  # 10 cm3 of 0.6 g/cm3
    assert r["to_buy"] == {"EUR": 5.0} and r["no_price"] == ["screw"]
    assert r["placed_mass"] == 12 and r["center_of_mass"] == pytest.approx([75, 0, 5])
    steps = len(tb.session.history)
    ok(tb, "set_materials", set={"wheel": {"price": None, "status": "have"}, "screw": None})
    r = ok(tb, "set_materials")
    assert [x["key"] for x in r["lines"]] == ["plate", "wheel"] and "to_buy" not in r
    assert len(tb.session.history) == steps


def test_what_remains_to_finish(tb):
    r = ok(tb, "set_materials", set={"wheel": {"status": "buy"}})["to_finish"]
    assert r == {"not_in_the_list": ["plate"], "not_detailed": ["wheel"], "no_mass": ["wheel"],
                 "no_source": ["wheel"]}  # fmt: skip
    r = ok(tb, "set_materials", set={"wheel": {**WHEEL, "detailed": True},
                                     "plate": {**PLATE, "detailed": True}})  # fmt: skip
    assert [x["part"] for x in r["to_finish"]["still_plain"]] == ["plate", "wheel"]  # still blocks
    why = {"simple_because": "a plain disc"}
    r = ok(tb, "set_materials", set={"wheel": why, "plate": why})
    assert r["to_finish"] == {}


def test_refusals_change_nothing(tb):
    ok(tb, "set_materials", set={"wheel": WHEEL})
    was = tb._materials
    for row, word in (({"price": 3}, "status"), ({"status": "lost"}, "not allowed"),
                      ({"status": "buy", "url": "javascript:alert(1)"}, "https"),
                      ({"status": "buy", "mass": -1}, "positive"),
                      ({"status": "buy", "parts": ["gone"]}, "gone"),
                      ({"status": "buy", "parts": ["wheel"]}, "two lines"),
                      ({"status": "buy", "colour": "red"}, "colour")):  # fmt: skip
        assert word in no(tb, "set_materials", set={"x": row})
    assert "No line" in no(tb, "set_materials", set={"x": None})
    assert tb._materials is was


def test_names_saves_and_undo(tb, tmp_path):
    ok(tb, "set_materials", set={"wheel": WHEEL})
    ok(tb, "describe_model", text="Two wheels.",
       notes=[{"on": "wheel", "text": "rolls"}, {"on": "plate_1", "text": "flat"}])  # fmt: skip
    ok(tb, "rename", part="wheel", to="roller")
    assert tb._material_rows()[0]["parts"] == ["roller"] and tb._material_rows()[0]["quantity"] == 2
    assert tb._about["notes"][0]["on"] == "roller"
    assert "gone" in no(tb, "describe_model", notes=[{"on": "gone", "text": "?"}])
    assert "80" in no(tb, "describe_model", notes=[{"on": "roller", "text": "x" * 81}])
    ok(tb, "save_model", name="v1")
    other = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True, parameters=True)
    FileTools(other, tmp_path)
    ok(other, "load_model", name="v1")
    assert other._materials == tb._materials and other._about == tb._about
    (tmp_path / "saves/old.json").write_text(
        json.dumps({k: v for k, v in json.loads((tmp_path / "saves/v1.json").read_text()).items()
                    if k not in ("materials", "about")}))  # fmt: skip
    ok(other, "load_model", name="old", replace=True)
    assert other._materials == {} and other._about == {}


def test_table_and_folders(tb, tmp_path):
    assert "empty" in no(tb, "export_model", name="bom", formats=["csv"])
    ok(tb, "set_materials", set={"wheel": {**WHEEL, "note": "=1+1", "title": "Roue ; 65"}})
    (file,) = ok(
        tb, "export_model", name="bom", formats=["csv"], folder="projets/bot", language="fr"
    )["files"]
    assert file == str(tmp_path / "projets/bot/bom.csv")
    text = (tmp_path / "projets/bot/bom.csv").read_text(encoding="utf-8-sig")
    assert '"Roue ; 65";2;à acheter' in text and ";2,5;" in text and "'=1+1" in text
    ok(tb, "export_model", name="bom", formats=["csv"])
    text = (tmp_path / "exports/bom.csv").read_text(encoding="utf-8-sig")
    assert text.startswith("Item,Quantity,") and "Roue ; 65,2,to buy" in text and ",2.5," in text
    assert "alone" in no(tb, "export_model", name="x", formats=["csv", "stl"])
    ok(tb, "export_model", name="plate", part="plate", formats=["stl"], folder="projets/bot/fab")
    assert (tmp_path / "projets/bot/fab/plate.stl").exists()
    for bad in ("../out", "/", "a/../../b", "a b"):
        assert "folder" in no(tb, "export_model", name="x", folder=bad)
    (tmp_path / "link").symlink_to("/tmp")
    assert "outside" in no(tb, "export_model", name="x", folder="link")


def test_outline_of_a_plate_to_cut(tb, tmp_path):
    import ezdxf

    ok(tb, "extrude_circle", part="plate", mode="cut", name="bore", direction="+Y", distance=10,
       base_center=[20, -5, 5], radius=2)  # fmt: skip
    r = ok(tb, "export_model", name="plate", part="plate", formats=["dxf"])  # cut along Y
    assert r["thickness"] == pytest.approx(10)
    drawn = list(ezdxf.readfile(r["files"][0]).modelspace())
    assert sorted(e.dxftype() for e in drawn) == ["CIRCLE"] + ["LINE"] * 4
    (hole,) = (e for e in drawn if e.dxftype() == "CIRCLE")
    assert hole.dxf.radius == pytest.approx(2)
    ok(tb, "extrude_circle", part="plate", mode="add", name="stud", direction="+Z", distance=5,
       base_center=[0, 0, 10], radius=2)  # fmt: skip
    assert "constant thickness" in no(tb, "export_model", name="x", part="plate", formats=["dxf"])
    assert "alone" in no(tb, "export_model", name="x", formats=["dxf"])
