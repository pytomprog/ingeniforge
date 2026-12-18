"""Parts modelled once and placed several times (mcp_server/assembly.py)."""

import numpy as np
import pytest
from build123d import import_step

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox


def ok(tb, tool, /, **args):
    r = tb.call(tool, args)
    assert r["ok"], (tool, args, r)
    return r


def no(tb, tool, /, **args):
    before = (len(tb.session.history), dict(tb.session._parts))
    r = tb.call(tool, args)
    assert not r["ok"], r
    assert (len(tb.session.history), dict(tb.session._parts)) == before
    return r["error"] + " " + (r["hint"] or "")


@pytest.fixture
def tb(tmp_path):
    """A plate with two pins, and a ring made away from them."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    ok(tb, "extrude_rectangle", part="plate", mode="new", name="slab", base_center=[0, 0, 0],
       direction="+Z", size={"x": 80, "y": 40}, distance=6)  # fmt: skip
    for x, name in ((-25, "pin_a"), (25, "pin_b")):
        ok(tb, "extrude_circle", part="plate", mode="add", name=name, on_face="slab.top",
           base_center=[x, 0, 6], radius=4, distance=10)  # fmt: skip
    ok(tb, "extrude_circle", part="ring", mode="new", name="disc", base_center=[0, 100, 0],
       direction="+Z", radius=9, distance=5)  # fmt: skip
    ok(tb, "hole", part="ring", name="bore", on_face="disc.top", diameter=8, through=True)
    return tb


def ring_on(pin, **joint):
    return {"type": "fixed", "against": ["disc.bottom", "plate_1:slab.top"],
            "axis": ["bore.side", f"plate_1:{pin}.side"], **joint}  # fmt: skip


def assembled(tb):
    ok(tb, "add_instance", part="plate")
    ok(tb, "add_instance", part="ring", joint=ring_on("pin_a"))
    ok(tb, "add_instance", part="ring", joint=ring_on("pin_b"), name="right")
    return tb


def boxes(tb):
    return {i["name"]: [*i["bbox"]["min"], *i["bbox"]["max"]]
            for i in ok(tb, "get_assembly")["instances"]}  # fmt: skip


LEFT, RIGHT = [-34, -9, 6, -16, 9, 11], [16, -9, 6, 34, 9, 11]


def test_one_part_at_several_places(tb):
    workshop = {p: tb.session.get(p) for p in tb.session.names}
    assembled(tb)
    r = ok(tb, "get_assembly")
    assert r["quantities"] == {"plate": 1, "ring": 2}
    assert boxes(tb)["ring_1"] == pytest.approx(LEFT, abs=1e-4)
    assert boxes(tb)["right"] == pytest.approx(RIGHT, abs=1e-4)
    assert r["contacts"] == [["plate_1", "ring_1"], ["plate_1", "right"]] and not r["overlaps"]
    assert r["instances"][1]["on"] == "plate_1" and r["instances"][1]["free"] == {}
    assert all(tb.session.get(p) is s for p, s in workshop.items())  # nothing moved there


def test_a_change_of_the_part_reaches_every_instance(tb):
    assembled(tb)
    ok(tb, "edit_step", step=4, params={"radius": 12, "distance": 8})
    b = boxes(tb)
    assert b["ring_1"] == pytest.approx([-37, -12, 6, -13, 12, 14], abs=1e-4)
    assert b["right"] == pytest.approx([13, -12, 6, 37, 12, 14], abs=1e-4)


def test_instances_follow_the_part_that_carries_them(tb):
    assembled(tb)
    ok(tb, "edit_step", edits=[{"step": 1, "params": {"distance": 10}},
                               {"step": 3, "params": {"base_center": [30, 5, 10]}}])  # fmt: skip
    b = boxes(tb)
    assert b["ring_1"] == pytest.approx([-34, -9, 10, -16, 9, 15], abs=1e-4)
    assert b["right"] == pytest.approx([21, -4, 10, 39, 14, 15], abs=1e-4)


def test_offset_angle_and_other_side(tb):
    ok(tb, "add_instance", part="plate")
    ok(tb, "add_instance", part="ring", joint=ring_on("pin_a", offset=2))
    assert boxes(tb)["ring_1"][2::3] == pytest.approx([8, 13], abs=1e-4)
    ok(
        tb,
        "edit_step",
        step=7,
        params={"joint": {"offset": None, "against": ["disc.top", "plate_1:slab.top"]}},
    )
    assert boxes(tb)["ring_1"] == pytest.approx(LEFT, abs=1e-4)  # upside down
    ok(
        tb,
        "add_instance",
        part="plate",
        name="turned",
        joint={"type": "fixed", "against": ["slab.bottom", "plate_1:pin_a.top"], "angle": 90},
    )
    assert boxes(tb)["turned"] == pytest.approx([-45, -40, 16, -5, 40, 32], abs=1e-4)


def test_on_an_instance_that_is_turned(tb):
    ok(tb, "add_instance", part="plate", rotation={"axis": "Y", "angle": 90},
       position=[100, 0, 0])  # fmt: skip
    ok(tb, "add_instance", part="ring", joint=ring_on("pin_a"))
    # The plate now stands up, its pins toward +X; pin_a was at X=-25, it is at Z=25.
    assert boxes(tb)["ring_1"] == pytest.approx([106, -9, 16, 111, 9, 34], abs=1e-4)
    assert ok(tb, "get_assembly")["contacts"] == [["plate_1", "ring_1"]]


def test_centers_without_axis(tb):
    ok(tb, "add_instance", part="plate")
    ok(tb, "add_instance", part="ring",
       joint={"type": "fixed", "against": ["disc.top", "plate_1:slab.bottom"]})  # fmt: skip
    assert boxes(tb)["ring_1"] == pytest.approx([-9, -9, -5, 9, 9, 0], abs=1e-4)


def test_overlap_is_reported(tb):
    ok(tb, "add_instance", part="plate")
    ok(tb, "add_instance", part="plate", position=[0, 0, 3])
    r = ok(tb, "get_assembly")
    assert r["overlaps"][0]["instances"] == ["plate_1", "plate_2"]
    assert r["overlaps"][0]["volume"] > 80 * 40 * 3 - 1


REFUSED = [
    ({"part": "nut"}, "No part named 'nut'"),
    ({"part": "plate_1"}, "'plate_1' is an instance, not a part"),
    ({"part": "ring", "name": "plate"}, "'plate' is the name of a part"),
    ({"part": "ring", "name": "plate_1"}, "already an instance 'plate_1'"),
    ({"part": "ring", "joint": {"type": "fixed", "against": ["disc.bottom", "plate:slab.top"]}},
     "'plate' is a part: name one of its instances"),
    ({"part": "ring", "joint": {"type": "fixed", "against": ["disc.bottom", "slab.top"]}},
     "is not a face of an instance"),
    ({"part": "ring", "joint": {"type": "fixed", "against": ["disc.side", "plate_1:slab.top"]}},
     "is not a flat face"),
    ({"part": "ring", "joint": ring_on("slab", axis=["bore.side", "plate_1:slab.left"])},
     "is not a round face"),
    ({"part": "ring", "joint": ring_on("pin_a", against=["disc.bottom", "plate_1:slab.left"])},
     "is not perpendicular"),
    ({"part": "ring", "joint": ring_on("pin_c")}, "pin_c.side"),
    ({"part": "ring", "joint": ring_on("pin_a"), "position": [1, 0, 0]}, "Give either 'joint'"),
    ({"part": "ring", "joint": ring_on("pin_a", type="weld")}, "weld"),
]  # fmt: skip


@pytest.mark.parametrize("args,said", REFUSED)
def test_refused_with_a_reason(tb, args, said):
    ok(tb, "add_instance", part="plate")
    assert said in no(tb, "add_instance", **args)


def test_a_change_that_leaves_an_instance_without_support_is_refused(tb):
    assembled(tb)
    was = boxes(tb)
    # pin_b is removed from the plate: the instance 'right' is on it.
    said = no(tb, "delete_step", steps=[3])
    assert "'right'" in said and "pin_b" in said
    assert "'ring'" in no(tb, "delete_part", part="ring")
    assert boxes(tb) == was
    ok(tb, "delete_step", steps=[8])
    ok(tb, "delete_step", steps=[3])
    assert list(boxes(tb)) == ["plate_1", "ring_1"]


def test_the_support_cannot_be_removed_before_what_it_carries(tb):
    assembled(tb)
    r = tb.call("delete_step", {"steps": [6]})
    assert not r["ok"] and "confirm" in r["hint"]
    code = r["hint"].split("confirm='")[1].split("'")[0]
    ok(tb, "delete_step", steps=[6], confirm=code)
    assert ok(tb, "get_assembly")["instances"] == []


def test_undo_rename_and_insertion_point(tb):
    assembled(tb)
    was = boxes(tb)
    ok(tb, "undo")
    assert list(boxes(tb)) == ["plate_1", "ring_1"]
    ok(tb, "add_instance", part="ring", joint=ring_on("pin_b"), name="right")
    ok(tb, "rename", feature="pin_b", to="stud")
    ok(tb, "rename", feature="bore", to="eye")
    ok(tb, "rename", part="ring", to="washer")
    assert "already used" in no(tb, "rename", part="washer", to="right")
    assert boxes(tb) == was and ok(tb, "get_assembly")["quantities"] == {"plate": 1, "washer": 2}
    ok(tb, "set_insert_point", after=3)
    ok(tb, "fillet", part="plate", radius=1, edges=["slab.top/slab.left"])
    ok(tb, "set_insert_point", after="end")
    assert boxes(tb) == was


def test_ids_are_kept_as_names(tb):
    ok(tb, "add_instance", part="plate")
    faces = tb._names("ring").face_names
    top = tb._names("plate").face_names.index("slab.top")
    against = [f"F{faces.index('disc.bottom')}", f"plate_1:F{top}"]
    ok(tb, "add_instance", part="ring", joint={"type": "fixed", "against": against})
    step = ok(tb, "history")["history"][-1]
    assert step["args"]["joint"]["against"] == ["disc.bottom", "plate_1:slab.top"]


def test_a_new_part_cannot_take_the_name_of_an_instance(tb):
    ok(tb, "add_instance", part="plate")
    said = no(tb, "extrude_circle", part="plate_1", mode="new", base_center=[0, 0, 50],
              direction="+Z", radius=3, distance=3)  # fmt: skip
    assert "already the name of an instance" in said


def test_save_load_and_export(tb, tmp_path):
    files = FileTools(tb, tmp_path)
    assembled(tb)
    ok(tb, "save_model", name="demo")
    ok(tb, "export_model", name="all", formats=["step"], assembly=True)
    back = import_step(tmp_path / "exports" / "all.step")
    assert sorted(c.label for c in back.children) == ["plate_1", "right", "ring_1"]
    assert len(back.solids()) == 3
    box = next(c for c in back.children if c.label == "right").bounding_box()
    assert [*tuple(box.min), *tuple(box.max)] == pytest.approx(RIGHT, abs=1e-3)

    other = CadToolbox(workdir=tmp_path / "w", named=True, relations=True, assembly=True)
    FileTools(other, tmp_path)
    assert ok(other, "load_model", name="demo")["warnings"] == []
    assert boxes(other) == boxes(tb) and files.folder == tmp_path.resolve()


def test_nothing_to_export_or_report_at_first(tb, tmp_path):
    FileTools(tb, tmp_path)
    assert ok(tb, "get_assembly")["instances"] == []
    assert "assembly is empty" in no(tb, "export_model", name="x", assembly=True)


def test_absent_from_the_evaluated_variants(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True)
    assert not {"add_instance", "create_group"} & set(tb.tools) and len(tb.tools) == 40
    with pytest.raises(ValueError):
        CadToolbox(workdir=tmp_path, assembly=True)


def test_half_turns():
    from ingeniforge.mcp_server.assembly import bring

    for a in np.eye(3):
        for b in (a, -a, np.roll(a, 1)):
            r = bring(a, b)
            assert r @ a == pytest.approx(b) and np.linalg.det(r) == pytest.approx(1)
