"""Boxes that the user ticks, and their own columns (mcp_server/checklists.py)."""

import json
import os
import threading

import pytest
from test_circuit import ok, robot  # noqa: F401 - a fixture
from test_hand_moves import post
from test_viewer import get

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.server import take_moves
from ingeniforge.viewer.client import ViewerClient
from ingeniforge.viewer.server import ViewerServer


@pytest.fixture
def tb(robot):  # noqa: F811
    ok(robot, "set_materials", set={"motor": {"status": "buy"}, "nuts": {"status": "have"},
                                    "base": {"status": "make"}})  # fmt: skip
    return robot


def left(tb, table):
    return ok(tb, "set_checklists")["lists"][table]["left"]


def test_what_is_left(tb):
    assert left(tb, "buy") == {"ordered": ["motor", "nuts"], "received": ["motor", "nuts"]}
    ok(tb, "set_checklists", tick={"buy": {"motor": {"ordered": True}},
                                   "wires": {"1": {"connected": True}}})  # fmt: skip
    assert left(tb, "buy")["ordered"] == ["nuts"]
    assert "battery.+>switch.1" not in left(tb, "wires")["connected"]
    ok(tb, "set_checklists", tick={"wires": {"battery.+>switch.1": {"connected": False}}})
    assert "battery.+>switch.1" in left(tb, "wires")["connected"]


def test_own_columns(tb):
    ok(tb, "set_checklists", columns={"wires": ["cut", "connected"]},
       tick={"wires": {"2": {"cut": True, "connected": True}}})  # fmt: skip
    ok(tb, "set_checklists", columns={"wires": ["connected", "labelled"]})
    key = "switch.2>driver.VM"
    assert tb._done("wires") == {key: ["connected"]}  # the ticks of a removed column go with it
    for bad in ({"columns": {"wires": ["a", "A"]}}, {"columns": {"wires": [" "]}},
                {"tick": {"wires": {"99": {"connected": True}}}},
                {"columns": {"buy": ["x"]}, "tick": {"buy": {"motor": {"ordered": True}}}},
                ):  # fmt: skip
        assert not tb.call("set_checklists", bad)["ok"]
    assert tb._columns("buy") == ["ordered", "received"]  # all or nothing


def test_saved_and_in_the_table(tb, tmp_path):
    files = FileTools(tb, tmp_path)
    ok(tb, "set_checklists", columns={"make": ["made", "sanded"]},
       tick={"make": {"base": {"sanded": True}}})  # fmt: skip
    kept = tb._lists
    ok(tb, "save_model", name="r")
    ok(tb, "set_checklists", tick={"make": {"base": {"sanded": False}}})
    ok(tb, "load_model", name="r", replace=True)
    assert tb._lists == kept
    ok(tb, "export_model", name="list", formats=["csv"])
    head, *rows = (files.exports / "list.csv").read_text("utf-8-sig").splitlines()
    assert head.endswith("Ordered,Received,Made,sanded")
    assert next(r for r in rows if r.startswith("base")).endswith(",,,,x")
    path = tmp_path / "saves" / "r.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for bad in (
        [],
        {"done": {"wires": []}},
        {"columns": {"other": []}},
        {"done": {"buy": {"a": 1}}},
    ):
        path.write_text(json.dumps({**data, "checklists": bad}))
        assert not tb.call("load_model", {"name": "r", "replace": True})["ok"]


def test_printed_sheet(tb):
    ok(tb, "set_checklists", columns={"wires": ["connected", "cut <1>"]},
       tick={"wires": {"2": {"cut <1>": True}}})  # fmt: skip
    page = tb._wiring_html()
    assert page.count("type='checkbox'") == 2 * len(tb._circuit["wires"])
    assert page.count("' checked>") == 1 and "<th>Connected</th><th>cut &lt;1&gt;</th>" in page


def test_ticked_in_the_page(tb):
    s = ViewerServer(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port, me = s.server_address[1], os.getpid()
    viewer = ViewerClient(port, autostart=False)
    assert viewer.update(tb) and viewer.follows

    def state():
        return json.loads(get(port, f"/version?s={me}")[1])

    version = state()["version"]
    assert state()["lists"]["buy"] == {"columns": ["ordered", "received"], "done": {}}
    asked = [{"tick": {"buy": {"motor": {"ordered": True}}}},
             {"tick": {"buy": {"gone": {"ordered": True}}}},
             {"columns": {"buy": ["ordered", "received", "tested"]}}]  # fmt: skip
    post(port, "/tick", {"session": me, "lists": asked})
    take_moves(tb, viewer, None)
    assert viewer.by_hand["checklists"] == [asked[0], asked[2]]
    assert state()["lists"]["buy"] == {"columns": ["ordered", "received", "tested"],
                                       "done": {"motor": ["ordered"]}}  # fmt: skip
    assert state()["version"] == version  # the shapes are not sent again for a box
    ok(tb, "set_checklists", tick={"buy": {"motor": {"received": True}}})  # by Claude
    viewer.update(tb)
    assert state()["lists"]["buy"]["done"] == {"motor": ["ordered", "received"]}
    assert state()["version"] == version
    s.shutdown()
    s.server_close()
