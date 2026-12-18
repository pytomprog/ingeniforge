"""What is around the object, and positions kept under a name (mcp_server/surroundings.py)."""

import json

import numpy as np
import pytest
from build123d import import_step
from test_assembly import no, ok

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox


@pytest.fixture
def tb(tmp_path):
    """A frame with a jaw that slides towards a post, a table under it, a bottle to take."""
    tb = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)

    def box(part, name, at, size, height, mode="new"):
        ok(tb, "extrude_rectangle", part=part, mode=mode, name=name, base_center=at,
           direction="+Z", size={"x": size[0], "y": size[1]}, distance=height)  # fmt: skip

    box("frame", "slab", [0, 0, 0], (100, 40), 5)
    box("frame", "post", [-45, 0, 5], (10, 40), 30, "add")
    box("jaw", "block", [40, 0, 5], (10, 40), 30)
    box("table", "top", [0, 0, -20], (400, 300), 20)
    ok(tb, "extrude_circle", part="bottle", mode="new", name="body", base_center=[0, 100, 0],
       direction="+Z", radius=10, distance=60)  # fmt: skip
    ok(tb, "set_surroundings", set={"table": True, "bottle": True})
    ok(tb, "add_instance", part="frame")
    ok(tb, "add_instance", part="jaw", joint={
        "type": "slider", "direction": "+X", "slide": 40, "limits": {"slide": [-40, 45]},
        "against": ["block.bottom", "frame_1:slab.top"]})  # fmt: skip
    ok(tb, "add_instance", part="table")
    ok(tb, "add_instance", part="bottle", joint={"type": "free"})
    return tb


def box_of(tb, name):
    rows = ok(tb, "get_assembly")["instances"]
    b = next(r["bbox"] for r in rows if r["name"] == name)
    return [*b["min"], *b["max"]]


def test_a_free_object_goes_anywhere(tb):
    assert box_of(tb, "bottle_1") == [-10, 90, 0, 10, 110, 60]
    step = len(tb.session.history)
    ok(tb, "edit_step", step=step, params={"joint": {"y": -100, "x": 5, "turn_x": 90}})
    assert box_of(tb, "bottle_1") == pytest.approx([-5, -30, 20, 15, 30, 40], abs=1e-3)
    tb.move_instances({"bottle_1": {"turn_z": 90}})  # upright axis, whatever the other turns
    assert box_of(tb, "bottle_1") == pytest.approx([-25, -10, 20, 35, 10, 40], abs=1e-3)
    # what the 3D view does with `along` and `center` is what the kernel does
    from ingeniforge.mcp_server.mechanism import Screw

    was = tb._nodes(tb._assembly())["bottle_1"]
    for k in was.free:
        screw = Screw(was.along[k], was.center if k.startswith("turn") else None)
        tb.move_instances({"bottle_1": {k: was.free[k]["value"] + 10}})
        now = tb._nodes(tb._assembly())["bottle_1"]
        m = np.array(was.matrix()).reshape(4, 4).T
        assert pytest.approx(screw.by(10) @ m) == np.array(now.matrix()).reshape(4, 4).T
        tb.move_instances({"bottle_1": {k: was.free[k]["value"]}})
    assert ok(tb, "check_motion", instance="bottle_1", motion="x", range=[0, 60])["collisions"]


def test_it_may_go_with_an_instance(tb):
    step = len(tb.session.history)
    ok(tb, "edit_step", step=step, params={"joint": {"on": "jaw_1", "y": -100, "x": 20, "z": 5}})
    was = box_of(tb, "bottle_1")
    tb.move_instances({"jaw_1": {"slide": 30}})
    assert box_of(tb, "bottle_1")[0] == pytest.approx(was[0] - 10)
    assert "'nope', not an instance" in no(
        tb, "add_instance", part="bottle", joint={"type": "free", "on": "nope"}
    )


@pytest.mark.parametrize("joint, said", [
    ({"type": "free", "against": ["body.bottom", "table_1:top.top"]}, "not for a free joint"),
    ({"type": "planar", "against": ["body.bottom", "table_1:top.top"], "x": 3}, "for a free joint"),
    ({"type": "free", "offset": 3}, "not for a free joint"),
])  # fmt: skip
def test_refused_with_a_reason(tb, joint, said):
    assert said in no(tb, "add_instance", part="bottle", joint=joint)


def test_left_out_of_what_is_made(tb, tmp_path):
    files = FileTools(tb, tmp_path / "out")
    r = ok(tb, "get_assembly")
    assert r["quantities"] == {"frame": 1, "jaw": 1}
    assert [i["name"] for i in r["instances"] if i.get("surroundings")] == ["table_1", "bottle_1"]
    assert ["frame_1", "table_1"] in r["contacts"]
    assert ok(tb, "set_materials")["to_finish"]["not_in_the_list"] == ["frame", "jaw"]
    assert "surroundings" in no(tb, "set_materials", set={"table": {"status": "buy"}})
    ok(tb, "set_materials", set={"jaw": {"status": "make"}})
    assert "list of materials" in no(tb, "set_surroundings", set={"jaw": True})
    out = ok(tb, "export_model", name="all", assembly=True, formats=["step"])
    assert out["instances"] == ["frame_1", "jaw_1"] and "table" in out["left_out"]
    assert pytest.approx(100) == import_step(out["files"][0]).bounding_box().size.X
    assert ok(tb, "export_model", name="parts", formats=["step"])["parts"] == ["frame", "jaw"]
    assert ok(tb, "export_model", name="one", part="table", formats=["step"])["parts"] == ["table"]
    r = ok(tb, "render", assembly=True)
    assert r["hidden_surroundings"] == ["table_1", "bottle_1"]
    assert len(ok(tb, "render", assembly=True, surroundings=True)["instances"]) == 4
    assert ok(tb, "set_surroundings", set={"bottle": False})["surroundings"] == ["table"]
    assert files.tb is tb


def test_configurations(tb):
    r = ok(tb, "set_configurations", set={
        "open": {"text": "bottle beside"},
        "held": {"values": {"jaw_1": {"slide": -20}, "bottle_1": {"x": -30, "y": -100, "z": 5}}},
        "too far": {"start_from": "held", "values": {"jaw_1": {"slide": -30}}}})  # fmt: skip
    rows = r["configurations"]
    assert r["present"] == "open" and rows["held"]["values"]["bottle_1"]["turn_x"] == 0
    assert rows["open"]["check"]["gaps"]["bottle_1"] == {"nearest": "frame_1", "gap": 70}
    assert not rows["open"]["check"]["overlaps"]
    held = rows["held"]["check"]
    assert not held["overlaps"] and "gaps" not in held
    assert ["jaw_1", "bottle_1"] in held["contacts"] and ["frame_1", "bottle_1"] in held["contacts"]
    assert rows["too far"]["check"]["overlaps"][0]["instances"] == ["jaw_1", "bottle_1"]
    assert box_of(tb, "jaw_1")[0] == 40  # nothing moved
    assert ok(tb, "set_configurations", apply="too far")["overlaps"] == [["jaw_1", "bottle_1"]]
    assert box_of(tb, "jaw_1")[0] == pytest.approx(-30)
    assert ok(tb, "set_configurations")["present"] == "too far"
    ok(tb, "undo")
    assert ok(tb, "set_configurations")["present"] == "open"
    r = ok(tb, "set_configurations", rename={"open": "start"}, set={"too far": None})
    assert list(r["configurations"]) == ["start", "held"]
    tb.move_instances({"jaw_1": {"slide": 0}})
    assert ok(tb, "set_configurations")["present"] is None
    r = ok(tb, "set_configurations", set={"start": {"start_from": "now"}})
    assert r["configurations"]["start"]["values"]["jaw_1"] == {"slide": 0}
    assert r["configurations"]["start"]["text"] == "bottle beside" and r["present"] == "start"


@pytest.mark.parametrize("args, said", [
    ({"set": {"a": {"values": {"frame_1": {"x": 1}}}}}, "cannot be set"),
    ({"set": {"a": {"values": {"jaw_1": {"slide": 90}}}}}, "outside its limits"),
    ({"set": {"a": {"start_from": "b"}}}, "No configuration 'b'"),
    ({"set": {"b": None}}, "No configuration 'b'"),
    ({"set": {" ": {}}}, "1 to 40"),
    ({"apply": "b"}, "No configuration 'b'"),
])  # fmt: skip
def test_refused_configurations_change_nothing(tb, args, said):
    was = box_of(tb, "jaw_1")
    assert said in no(tb, "set_configurations", **args)
    assert tb._configs == {} and box_of(tb, "jaw_1") == was


def test_after_a_change_of_the_parts(tb):
    ok(tb, "set_configurations", set={"a": {}, "b": {"values": {"jaw_1": {"slide": -40}}}})
    step = len(tb.session.history) - 2
    ok(tb, "edit_step", step=step, params={"joint": {"limits": {"slide": [0, 45]}}})
    r = ok(tb, "set_configurations", check=True)["configurations"]
    assert "outside its limits" in r["b"]["check"]["impossible"]
    assert "impossible" not in r["a"]["check"]
    assert "outside" in no(tb, "set_configurations", apply="b")
    ok(tb, "delete_step", steps=[len(tb.session.history)])
    r = ok(tb, "set_configurations", check=True)["configurations"]["a"]["check"]
    assert "bottle_1 x" in r["no_longer_moves"]


def test_names_and_saves(tb, tmp_path):
    files = FileTools(tb, tmp_path / "out")
    ok(tb, "set_configurations", set={"a": {"text": "é"}})
    ok(tb, "rename", part="bottle", to="glass")
    assert tb._around == ["table", "glass"]
    ok(tb, "save_model", name="m")
    tb2 = CadToolbox(workdir=tmp_path, named=True, relations=True, assembly=True)
    FileTools(tb2, tmp_path / "out")
    ok(tb2, "load_model", name="m")
    assert tb2._around == tb._around and tb2._configs == tb._configs
    path = files.saves / "m.json"
    data = json.loads(path.read_text())
    data["configurations"]["a"]["values"]["jaw_1"] = {"slide": "x"}
    path.write_text(json.dumps(data))
    assert "not a readable" in no(tb2, "load_model", name="m", replace=True)


def test_from_the_page(tb, tmp_path):
    import os
    import threading

    from test_hand_moves import post
    from test_viewer import get

    from ingeniforge.mcp_server.server import take_moves
    from ingeniforge.viewer.client import ViewerClient
    from ingeniforge.viewer.server import ViewerServer

    s = ViewerServer(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port, me = s.server_address[1], os.getpid()
    viewer = ViewerClient(port, autostart=False)
    viewer.update(tb)
    post(
        port, "/move", {"session": me, "moves": {"bottle_1": {"x": 12.345}, "jaw_1": {"slide": 1}}}
    )
    post(port, "/config", {"session": me, "config": {"save": "beside"}})
    post(port, "/config", {"session": me, "config": {"save": " "}})  # refused, and nothing breaks
    take_moves(tb, viewer, None)
    assert viewer.by_hand == {"bottle_1": {"x": 12.345}, "jaw_1": {"slide": 1},
                              "configurations": {"beside": "save"}}  # fmt: skip
    model = json.loads(get(port, "/model")[1])
    assert model["surroundings"] == ["table", "bottle"]
    (kept,) = model["configurations"]
    assert kept["name"] == "beside" and kept["values"]["bottle_1"]["x"] == 12.345
    post(port, "/config", {"session": me, "config": {"remove": "beside"}})
    take_moves(tb, viewer, None)
    assert json.loads(get(port, "/model")[1])["configurations"] == []
    s.shutdown()
    s.server_close()
