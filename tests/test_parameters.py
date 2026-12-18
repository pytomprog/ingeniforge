"""Named parameters of the project and of the parts, formulas in the arguments."""

import json

import pytest
from test_assembly import no, ok

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.formulas import evaluate
from ingeniforge.mcp_server.tools import CadToolbox


def toolbox(path):
    tb = CadToolbox(workdir=path / "w", named=True, relations=True, assembly=True, parameters=True)
    tb.files = FileTools(tb, path)
    return tb


@pytest.fixture
def tb(tmp_path):
    return toolbox(tmp_path)


def size(tb, part):
    return ok(tb, "bbox", part=part)["size"]


def parameters(tb):
    return ok(tb, "get_state")["state"]["parameters"]


def bracket(tb):
    """A plate with two holes: length, thickness, spacing, and a screw shared by the project."""
    ok(tb, "set_parameters", set={
        "d_screw": {"value": 4, "about": "screws"},
        "plate.spacing": {"value": 40, "min": 10},
        "plate.length": {"value": "spacing + 5 * d_screw"},
        "plate.thick": 6})  # fmt: skip
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance="thick", size={"x": "length", "y": 20})  # fmt: skip
    for n, s in (("a", "-"), ("b", "")):
        ok(tb, "hole", part="plate", name=f"hole_{n}", on_face="base.top",
           at={"offset": [f"{s}spacing / 2", 0, 0]}, diameter="d_screw + 0.5",
           through=True)  # fmt: skip


# ---- formulas ----
def value(text, part=None, **known):
    known = {k.replace("__", "."): v for k, v in known.items()}
    return evaluate(text, part, known, known.__getitem__, "x")


def test_formulas():
    assert value("2 + 3 * 4") == 14 and value("-2 ** 2") == -4
    assert value("length / 2 + 1", length=10) == 6
    assert value("sin(30) + cos(60)") == 1 and value("floor(7 / 2) + max(1, 2, 3)") == 6
    assert value("round(2.345, 1) + sqrt(16)") == pytest.approx(6.3)
    assert value("length", part="a", a__length=3, b__length=4) == 3
    assert value("b.length + 1", part="a", a__length=3, b__length=4) == 5


@pytest.mark.parametrize("text, why", [
    ("1 / 0", "zero"), ("(-8) ** 0.5", "not a number"), ("9 ** 9 ** 9", "cannot be computed"),
    ("__import__('os')", "unknown function"), ("[1, 2]", "not allowed"), ("10 mm", "nor a formula"),
    ("2,5", "not allowed"), ("a.b.c", "not allowed"), ("2 ^ 3", "written **"),
    ("'a'", "not a number"),
    ("x if 1 else 2", "not allowed"), ("sqrt(-1)", "cannot be computed"), ("True", "not a number"),
    ("", "nor a formula"), ("(" * 200, "nor a formula"), ("1" * 400, "too long"),
    ("min(1)", "cannot be computed"), ("f(2)", "unknown function")])  # fmt: skip
def test_bad_formulas(text, why):
    with pytest.raises(CadError) as e:
        value(text)
    assert why in e.value.cause


def test_unknown_name_gives_the_nearest():
    with pytest.raises(CadError) as e:
        value("lenght / 2", length=1)
    assert "'length'" in e.value.hint
    with pytest.raises(CadError) as e:
        value("length", part="b", a__length=1)
    assert "'a.length'" in e.value.hint


# ---- steps that follow ----
def test_a_parameter_changes_all_that_uses_it(tb):
    bracket(tb)
    assert size(tb, "plate") == pytest.approx([60, 20, 6])
    out = ok(tb, "set_parameters", set={"plate.spacing": 60, "plate.thick": 3})
    assert size(tb, "plate") == pytest.approx([80, 20, 3])
    assert out["changed"]["plate.length"] == {"was": 60, "now": 80}
    assert ok(tb, "measure", a="hole_a.side", b="hole_b.side")["axes"]["distance"] == 60
    ok(tb, "set_parameters", set={"d_screw": 6})
    holes = ok(tb, "list_entities", part="plate", kind="face", filter={"type": "cylinder"})
    assert {f["radius"] for f in holes["entities"]} == {3.25}


def test_only_the_steps_from_the_first_that_uses_it_are_replayed(tb):
    bracket(tb)
    assert ok(tb, "set_parameters", set={"d_screw": {"about": "M4"}})["replayed_steps"] == []
    ok(tb, "set_parameters", set={"plate.length": 70})
    out = ok(tb, "set_parameters", set={"d_screw": 5})
    assert out["replayed_steps"] == [2, 3]


def test_undo_takes_back_the_values_too(tb):
    bracket(tb)
    ok(tb, "set_parameters", set={"plate.spacing": 60})
    ok(tb, "undo")
    assert size(tb, "plate") == pytest.approx([60, 20, 6])
    assert parameters(tb)["plate.spacing"]["value"] == 40
    ok(tb, "set_parameters", set={"plate.spacing": 50})
    assert size(tb, "plate")[0] == pytest.approx(70)


def test_an_impossible_value_changes_nothing(tb):
    bracket(tb)
    r = no(tb, "set_parameters", set={"plate.thick": -1})
    assert "step 1" in r
    r = no(tb, "set_parameters", set={"plate.spacing": 5})
    assert "minimum 10" in r
    assert size(tb, "plate") == pytest.approx([60, 20, 6])
    state = parameters(tb)
    assert state["plate.thick"]["value"] == 6 and state["plate.spacing"]["value"] == 40


def test_fewer_copies_than_a_later_step_needs(tb):
    ok(tb, "set_parameters", set={"bar.n": {"value": 4, "unit": "count"}})
    ok(tb, "extrude_rectangle", part="bar", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance=5, size={"x": 100, "y": 20})  # fmt: skip
    ok(tb, "hole", part="bar", name="h", entry_point=[-40, 0, 5], direction="-Z", diameter=4,
       through=True)  # fmt: skip
    ok(tb, "linear_pattern", part="bar", name="row", feature_step=2, direction="+X", count="n",
       spacing=20)  # fmt: skip
    ok(tb, "chamfer", part="bar", edges=["base.top/row.3.side"], distance=0.5)
    r = no(tb, "set_parameters", set={"bar.n": 2})
    assert "step 4" in r
    assert "whole" in no(tb, "edit_step", step=3, params={"count": "n / 3"})
    ok(tb, "set_parameters", set={"bar.n": 5})
    assert "count" in no(tb, "set_parameters", set={"bar.n": 4.5})


def test_formulas_in_sketch_constraints_and_relations(tb):
    ok(tb, "set_parameters", set={"p.w": 30, "p.h": 12, "gap": 2})
    ok(tb, "extrude_rectangle", part="p", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance="h / 2", size={"x": "2 * w", "y": 40})  # fmt: skip
    ok(tb, "create_sketch", name="s", part="p", on_face="base.top",
       contours=[{"name": "a", "circle": {"center": ["-w / 2", 0], "radius": 3}},
                 {"name": "b", "circle": {"center": [15, 0], "radius": 3}}],
       constraints=[{"distance": ["a.center", "b.center", "w"]}, {"radius": ["a", "gap"]},
                    {"equal": ["a", "b"]}])  # fmt: skip
    ok(tb, "extrude_sketch", part="p", mode="cut", sketch="s", distance="h / 2", side="negative",
       name="c")  # fmt: skip
    ok(tb, "extrude_rectangle", part="p", mode="add", name="rib", on_face="base.top",
       distance="h", size={"x": 4, "y": 10},
       at={"distance_from": {"base.left": "w / 10 + gap"}})  # fmt: skip

    def check(w, h, gap):
        assert size(tb, "p") == pytest.approx([2 * w, 40, 1.5 * h])
        m = ok(tb, "measure", a="c.a.side", b="c.b.side")
        assert m["axes"]["distance"] == pytest.approx(w)
        assert ok(tb, "measure", a="base.left", b="rib.left")["min_distance"] == pytest.approx(
            w / 10 + gap - 2, abs=1e-3
        )

    check(30, 12, 2)
    ok(tb, "set_parameters", set={"p.w": 36, "gap": 3})
    check(36, 12, 3)
    ok(tb, "edit_step", step=2, params={"constraints": {"2": {"radius": ["a", "gap / 2"]}}})
    row = ok(tb, "history")["history"][1]["args"]
    assert row["constraints"][1] == {"radius": ["a", "gap / 2"]}
    assert row["constraints"][0] == {"distance": ["a.center", "b.center", "w"]}


# ---- making and unmaking ----
def test_a_number_becomes_a_formula_and_back(tb):
    ok(tb, "extrude_rectangle", part="box", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance=8, size={"x": 30, "y": 20})  # fmt: skip
    ok(tb, "set_parameters", set={"box.height": 8})
    out = ok(tb, "edit_step", step=1, params={"distance": "height", "size": {"x": "height * 4"}})
    assert out["parts"]["box"]["bbox"]["size"] == [32, 20, 8]
    out = ok(tb, "edit_step", step=1, params={"distance": 9})
    assert out["formulas_replaced_by_numbers"] == ["step 1: distance: 'height'"]
    ok(tb, "set_parameters", set={"box.height": 10})
    assert size(tb, "box") == pytest.approx([40, 20, 9])


def test_removing_a_parameter_keeps_the_sizes(tb):
    bracket(tb)
    out = ok(tb, "set_parameters", set={"d_screw": None})
    assert out["removed"] == ["d_screw"] and out["replayed_steps"] == []
    assert size(tb, "plate") == pytest.approx([60, 20, 6])
    rows = ok(tb, "history")["history"]
    assert rows[1]["args"]["diameter"] == 4.5
    assert parameters(tb)["plate.length"]["formula"] == "spacing + 5 * 4"
    ok(tb, "set_parameters", set={"plate.spacing": 50})
    assert size(tb, "plate")[0] == pytest.approx(70)


def test_names_and_loops_are_checked(tb):
    ok(tb, "set_parameters", set={"a": 1, "b": "a + 1", "p.c": "b * 2"})
    assert "a -> b -> a" in no(tb, "set_parameters", set={"a": "b"})
    assert "both" in no(tb, "set_parameters", set={"p.a": 1})
    assert "no parameter" in no(tb, "set_parameters", set={"a": "p.c"})
    for bad in ("Long", "é", "min", "in", "p.q.r", "2x"):
        assert "Invalid" in no(tb, "set_parameters", set={bad: 1})
    assert "value" in no(tb, "set_parameters", set={"new": {"unit": "mm"}})
    assert "Nothing changes" in no(tb, "set_parameters", set={"a": 1})
    assert "No parameter" in no(tb, "set_parameters", set={"zz": None})
    assert parameters(tb)["b"]["used_by"] == ["p.c"]


def test_renaming_the_part_or_a_feature_of_the_same_name(tb):
    ok(tb, "set_parameters", set={"arm.base": 12, "total": 1})
    ok(tb, "set_parameters", set={"lid.h": "arm.base / 4"})
    ok(tb, "extrude_rectangle", part="arm", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance="base", size={"x": 30, "y": 20})  # fmt: skip
    ok(tb, "extrude_rectangle", part="lid", mode="new", name="cover", on_face="arm:base.top",
       distance="h + arm.base", size={"x": 30, "y": 20})  # fmt: skip
    ok(tb, "rename", part="arm", to="leg")
    ok(tb, "rename", feature="base", to="body")
    params = parameters(tb)
    assert set(params) == {"leg.base", "total", "lid.h"}
    assert params["lid.h"]["formula"] == "leg.base / 4"
    rows = ok(tb, "history")["history"]
    assert rows[0]["args"]["distance"] == "base" and rows[1]["args"]["distance"] == "h + leg.base"
    ok(tb, "set_parameters", set={"leg.base": 20})
    assert size(tb, "leg")[2] == pytest.approx(20) and size(tb, "lid")[2] == pytest.approx(25)
    ok(tb, "undo")
    ok(tb, "undo")
    ok(tb, "undo")
    assert "arm.base" in parameters(tb)


def test_a_feature_moved_to_another_part_keeps_its_parameters(tb):
    ok(tb, "set_parameters", set={"a.h": 10, "b.h": 3})
    ok(tb, "extrude_rectangle", part="a", mode="new", name="base", base_center=[0, 0, 0],
       direction="+Z", distance="h", size={"x": 30, "y": 20})  # fmt: skip
    ok(tb, "extrude_rectangle", part="a", mode="add", name="rib", on_face="base.top",
       distance="h * 2", size={"x": 3, "y": 20})  # fmt: skip
    ok(tb, "move_to_part", steps=[2], to="b")
    assert size(tb, "b")[2] == pytest.approx(20)
    assert ok(tb, "history")["history"][1]["args"]["distance"] == "a.h * 2"


# ---- saves ----
def test_saved_and_loaded(tb, tmp_path):
    bracket(tb)
    ok(tb, "set_insert_point", after=2)
    ok(tb, "save_model", name="m")
    data = json.loads((tmp_path / "saves" / "m.json").read_text())
    assert data["version"] == 2 and data["steps"][0]["args"]["distance"] == "thick"
    other = toolbox(tmp_path)
    ok(other, "load_model", name="m")
    ok(other, "set_insert_point", after="end")
    ok(other, "set_parameters", set={"plate.spacing": 60})
    assert size(other, "plate") == pytest.approx([80, 20, 6])
    assert ok(other, "measure", a="hole_a.side", b="hole_b.side")["axes"]["distance"] == 60


def test_a_change_of_value_alone_is_saved_too(tb, tmp_path):
    bracket(tb)
    tb.files.autosave()
    ok(tb, "set_parameters", set={"d_screw": {"about": "changed"}})
    tb.files.autosave()
    (auto,) = (tmp_path / "saves").glob("auto_*.json")
    assert json.loads(auto.read_text())["parameters"]["d_screw"]["about"] == "changed"


def test_without_the_option_nothing_changes(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    assert "set_parameters" not in tb.tools
    r = tb.call("extrude_circle", {"part": "p", "mode": "new", "base_center": [0, 0, 0],
                "direction": "+Z", "distance": "2 * 3", "radius": 2})  # fmt: skip
    assert not r["ok"] and "number" in r["error"]


def test_schemas_for_the_agent(tb):
    shown = {t["function"]["name"]: t["function"]["parameters"] for t in tb.openai_tools()}
    assert shown["extrude_circle"]["properties"]["radius"]["type"] == ["number", "string"]
    assert shown["mirror"]["properties"]["feature_step"]["type"] == "integer"
    assert shown["render"]["properties"]["focus_size"]["type"] == "number"


# ---- assembly ----
def hinge(tb):
    ok(tb, "set_parameters", set={"opening": {"value": 30, "unit": "deg"}, "stop": 100, "gap": 1,
                                  "arm.length": 50, "arm.axle": 6})  # fmt: skip
    ok(tb, "extrude_rectangle", part="frame", mode="new", name="plate", base_center=[0, 0, 0],
       direction="+Z", distance=5, size={"x": 40, "y": 40})  # fmt: skip
    ok(tb, "extrude_circle", part="frame", mode="add", name="pin", base_center=[0, 0, 5],
       direction="+Z", distance=10, radius="arm.axle / 2")  # fmt: skip
    ok(tb, "extrude_rectangle", part="arm", mode="new", name="bar", base_center=[100, 0, 0],
       direction="+Z", distance=6, size={"x": "length", "y": 12})  # fmt: skip
    ok(tb, "hole", part="arm", name="bore", on_face="bar.top", diameter="axle", through=True)
    ok(tb, "add_instance", part="frame")


JOINT = {"type": "revolute", "against": ["bar.bottom", "frame_1:plate.top"], "offset": "gap",
         "axis": ["bore.side", "frame_1:pin.side"], "angle": "opening",
         "limits": {"angle": [0, "stop"]}}  # fmt: skip


def test_joints_follow_parameters(tb):
    hinge(tb)
    ok(tb, "add_instance", part="arm", joint=JOINT)
    ok(tb, "add_instance", part="arm", name="spare", position=["arm.length * 2", 0, 0])
    free = ok(tb, "get_assembly")["instances"][1]["free"]
    assert free == {"angle": {"value": 30, "formula": "opening", "limits": [0, 100]}}
    out = ok(tb, "set_parameters", set={"opening": 45, "gap": 2})
    assert out["replayed_steps"] == [6, 7]
    assert ok(tb, "get_assembly")["instances"][1]["free"]["angle"]["value"] == 45
    assert ok(tb, "measure", a="arm_1:bar.bottom", b="frame_1:plate.top")["min_distance"] == 2
    assert "limits" in no(tb, "set_parameters", set={"opening": 120})
    ok(tb, "set_parameters", set={"arm.length": 60, "arm.axle": 8})
    rows = ok(tb, "get_assembly")["instances"]
    assert rows[2]["bbox"]["center"][0] == pytest.approx(220)
    assert rows[2]["bbox"]["size"][0] == pytest.approx(60)
    assert "arm.length" in no(tb, "edit_step", step=7, params={"position": ["length", 0, 0]})


def test_a_joint_set_by_a_parameter_is_not_moved_by_hand(tb):
    hinge(tb)
    ok(tb, "add_instance", part="arm", joint=JOINT)
    with pytest.raises(CadError) as e:
        tb.move_instances({"arm_1": {"angle": 10}})
    assert "opening" in e.value.cause
    ok(tb, "edit_step", step=6, params={"joint": {"angle": 10}})
    tb.move_instances({"arm_1": {"angle": 20}})
    assert ok(tb, "history")["history"][5]["args"]["joint"]["offset"] == "gap"


def test_groups_with_formulas(tb):
    hinge(tb)
    inner = {**JOINT, "against": ["bar.bottom", "frame:plate.top"],
             "axis": ["bore.side", "frame:pin.side"]}  # fmt: skip
    ok(tb, "create_group", name="unit", parts=["frame", "arm"], joints={"arm": inner})
    ok(tb, "add_instance", part="unit", name="u", position=[0, "gap * 100", 0])
    ok(tb, "add_instance", part="unit", name="v", position=[0, 300, 0],
       values={"arm": {"angle": "opening * 2"}})  # fmt: skip
    ok(tb, "set_parameters", set={"opening": 40})
    rows = {r["name"]: r for r in ok(tb, "get_assembly")["instances"]}
    assert rows["u"]["inner_joints"][0]["free"]["angle"]["value"] == 40
    assert rows["v"]["inner_joints"][0]["free"]["angle"]["value"] == 80


def test_an_instance_that_would_lose_its_face(tb):
    hinge(tb)
    ok(tb, "add_instance", part="arm", joint=JOINT)
    before = tb._params
    assert not tb.call("set_parameters", {"set": {"arm.axle": 80}})["ok"]
    assert tb._params is before
    assert ok(tb, "get_assembly")["instances"][1]["free"]["angle"]["value"] == 30


# ---- the 3D view ----
def test_values_set_in_the_page(tb):
    import http.client
    import threading

    from ingeniforge.mcp_server.server import take_moves
    from ingeniforge.viewer.client import ViewerClient
    from ingeniforge.viewer.server import ViewerServer

    server = ViewerServer(0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        bracket(tb)
        viewer = ViewerClient(port, autostart=False)
        assert viewer.update(tb) and viewer.follows

        def page(**values):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps({"session": json.loads(server.model)["session"], "set": values})
            conn.request("POST", "/set", body, {"X-Ingeniforge": "1"})
            assert conn.getresponse().status == 200
            conn.close()
            take_moves(tb, viewer, None)
            return json.loads(server.model)

        model = page(**{"plate.spacing": 60, "plate.thick": 3})
        assert model["parameters"]["plate.length"]["value"] == 80 and not model["refused"]
        assert model["parts"][0]["bbox"]["size"] == [80, 20, 3]
        assert viewer.by_hand == {"parameters": {"plate.spacing": 60, "plate.thick": 3}}
        model = page(**{"plate.spacing": 2})
        assert "minimum" in model["refused"]
        assert model["parameters"]["plate.spacing"]["value"] == 60
        ok(tb, "undo")
        assert size(tb, "plate") == pytest.approx([60, 20, 6])
    finally:
        server.shutdown()
        server.server_close()


# ---- variants ----
def rail(tb):
    """A rail with a hole every 50 mm, drawn from a sketch, and a foot."""
    ok(tb, "set_parameters",
       set={"d_screw": 4, "rail.length": {"value": 200, "min": 60, "max": 1000},
            "rail.side": "d_screw * 5"})  # fmt: skip
    ok(tb, "extrude_rectangle", part="foot", mode="new", name="slab", base_center=[0, 0, 0],
       direction="+Z", distance=5, size={"x": 40, "y": 40})  # fmt: skip
    ok(tb, "create_sketch", name="section", plane="XY",
       contours=[{"rectangle": {"center": [0, 0],
                                "size": ["rail.side", "rail.side"]}}])  # fmt: skip
    ok(tb, "extrude_sketch", part="rail", mode="new", name="body", sketch="section",
       distance="length")  # fmt: skip
    ok(tb, "hole", part="rail", name="bore", entry_point=["-side / 2", 0, 25], direction="+X",
       diameter="d_screw", through=True)  # fmt: skip
    ok(tb, "linear_pattern", part="rail", feature_step=4, direction="+Z", spacing=50,
       count="floor(length / 50)")  # fmt: skip
    ok(tb, "add_instance", part="foot")


def on_foot(**more):
    joint = {"type": "fixed", "offset": 0, "against": ["body.bottom", "foot_1:slab.top"]}
    return {"part": "rail", "joint": joint, **more}


def placed(tb):
    return {r["name"]: r for r in ok(tb, "get_assembly")["instances"]}


def high(tb, name):
    return placed(tb)[name]["bbox"]["size"][2]


def test_the_same_part_with_other_values(tb):
    rail(tb)
    ok(tb, "add_instance", **on_foot())
    out = ok(tb, "add_instance", **on_foot(name="long", parameters={"length": 300}))
    assert out["placed"]["variants"] == ["rail[length=300]"]
    ok(tb, "add_instance", part="rail", name="cap", parameters={"length": "d_screw * 25"},
       joint={"type": "fixed", "against": ["body.bottom", "long:body.top"]})  # fmt: skip
    got = ok(tb, "get_assembly")
    assert got["quantities"] == {"foot": 1, "rail": 1, "rail[length=300]": 1, "rail[length=100]": 1}
    assert high(tb, "rail_1") == 200 and high(tb, "long") == 300 and high(tb, "cap") == 100
    assert size(tb, "rail") == pytest.approx([20, 20, 200])  # the workshop did not change
    # one hole of the long one that the part does not have, by its name
    m = ok(tb, "measure", a="long:pattern_1.6.side", b="foot_1:slab.top")
    assert m["min_distance"] == pytest.approx(273, abs=1e-3)
    m = ok(tb, "measure", a="cap", b="foot_1")  # it stands on the end of the long one
    assert m["min_distance"] == pytest.approx(300)
    # the definition changes: all follow
    ok(tb, "set_parameters", set={"d_screw": 6})
    assert placed(tb)["long"]["bbox"]["size"] == pytest.approx([30, 30, 300])
    assert high(tb, "cap") == 150
    ok(tb, "edit_step", step=8, params={"parameters": {"length": 400}})
    assert high(tb, "long") == 400
    ok(tb, "undo")
    assert high(tb, "long") == 300
    ok(tb, "edit_step", step=8, params={"parameters": None})
    assert high(tb, "long") == 200


def test_a_variant_is_made_once(tb):
    rail(tb)
    ok(tb, "add_instance", **on_foot(parameters={"length": 300}))
    made = []
    make = tb._make_variant
    tb._make_variant = lambda *a: made.append(a[1]) or make(*a)
    ok(tb, "add_instance", **on_foot(parameters={"length": 300}))
    ok(tb, "set_parameters", set={"other": 3})
    ok(tb, "extrude_rectangle", part="foot", mode="add", base_center=[0, 0, -5], direction="+Z",
       distance=5, size={"x": 10, "y": 10})  # fmt: skip
    assert made == []
    ok(tb, "set_parameters", set={"d_screw": 5})
    assert made == [{"length": 300}]
    same = ok(tb, "add_instance", **on_foot(parameters={"length": 200}))
    assert "already has" in same["placed"]["variants"]


def test_variants_refused(tb):
    rail(tb)
    assert "maximum" in no(tb, "add_instance", **on_foot(parameters={"length": 2000}))
    said = no(tb, "add_instance", **on_foot(parameters={"width": 2}))
    assert "'length', 'side'" in said
    assert "whole project" in no(tb, "add_instance", **on_foot(parameters={"d_screw": 5}))
    ok(tb, "hole", part="rail", name="top", on_face="body.top", diameter=5, depth="length - 150")
    said = no(tb, "add_instance", **on_foot(parameters={"length": 100}))
    assert "cannot be made with length = 100: step 7 (top)" in said
    ok(tb, "add_instance", **on_foot(parameters={"length": 300}))
    assert "length" in no(tb, "set_parameters", set={"rail.length": None})
    assert size(tb, "rail") == pytest.approx([20, 20, 200])


def test_variants_in_a_group_renamed_saved_exported_drawn(tb, tmp_path):
    from ingeniforge.mcp_server.files import FileTools
    from ingeniforge.viewer.client import ViewerClient

    rail(tb)
    ok(tb, "extrude_rectangle", part="cart", mode="new", name="box", base_center=[10, 0, 0],
       direction="+Z", distance=10, size={"x": 10, "y": 10})  # fmt: skip
    ok(tb, "create_group", name="axis", parts=["rail", "cart"],
       joints={"cart": {"type": "slider", "direction": "+Z", "slide": "rail.length / 4",
                        "against": ["box.left", "rail:body.rectangle_1.u_max"]}})  # fmt: skip
    ok(tb, "add_instance", part="axis", name="short", position=[100, 0, 0])
    ok(tb, "add_instance", part="axis", name="long", position=[200, 0, 0],
       parameters={"rail.length": 400})  # fmt: skip

    def slide(name):
        return placed(tb)[name]["inner_joints"][0]["free"]["slide"]["value"]

    assert (slide("short"), slide("long")) == (50, 100)  # its own length inside the group
    assert high(tb, "long") == 400
    ok(tb, "rename", part="rail", to="beam")
    assert high(tb, "long") == 400
    files = FileTools(tb, tmp_path / "out")
    ok(tb, "save_model", name="m")
    ok(tb, "export_model", name="one", part="beam[length=400]", formats=["step"])
    ok(tb, "export_model", name="all", assembly=True, formats=["step"])
    assert (files.exports / "all.step").stat().st_size > 1000
    ok(tb, "load_model", name="m", replace=True)
    assert high(tb, "long") == 400 and size(tb, "beam")[2] == pytest.approx(200)
    sent = []
    viewer = ViewerClient(1, autostart=False)
    viewer._request = lambda *a: sent.append(a) or {"app": "ingeniforge-viewer", "version": 1}
    viewer._ensure = lambda: None
    viewer.update(tb)
    model = json.loads(sent[-1][2])
    assert {p["name"]: p["of"] for p in model["parts"]}["beam[length=400]"] == "beam"
    assert {i["name"]: i["part"] for i in model["instances"]}["long:beam"] == "beam[length=400]"
