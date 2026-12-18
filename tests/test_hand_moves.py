"""Instances moved by hand in the 3D view: the page asks, the MCP server puts it in the model."""

import json
import os
import sys
import threading

import pytest
from test_assembly import boxes, ok
from test_joints import joint, on_pin, tb  # noqa: F401 - fixture
from test_viewer import get

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.server import take_moves
from ingeniforge.viewer.client import ViewerClient
from ingeniforge.viewer.server import ViewerServer


@pytest.fixture
def port():
    s = ViewerServer(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1]
    s.shutdown()
    s.server_close()


def post(port, path, data, **headers):
    return get(port, path, "POST", json.dumps(data), **{"X-Ingeniforge": "1", **headers})


def test_only_the_joint_changes(tb):  # noqa: F811
    ok(tb, "add_instance", part="arm", joint=on_pin("cylindrical", limits={"offset": [0, 22]}))
    ok(tb, "hole", part="block", entry_point=[0, 200, 6], direction="-Z", diameter=2, through=True)
    history, block = tb.session.history, tb.session.get("block")
    assert tb.move_instances({"arm_1": {"angle": 30, "offset": 4}}) == []
    assert tb.session.history == history and tb.session.get("block") is block  # nothing replayed
    assert tb._live_calls()[9].args["joint"]["angle"] == 30
    free = ok(tb, "get_assembly")["instances"][1]["free"]
    assert free["angle"]["value"] == 30 and free["offset"]["value"] == 4
    nan = float("nan")
    for wrong in ({"arm_1": {"offset": 23}}, {"arm_1": {"slide": 1}}, {"base_1": {"angle": 1}},
                  {"nope": {"angle": 1}}, {"arm_1": {"angle": nan}}, {"arm_1": {}}):  # fmt: skip
        with pytest.raises(CadError):
            tb.move_instances(wrong)
    assert ok(tb, "get_assembly")["instances"][1]["free"] == free


def test_undo_takes_back_the_moves_made_in_a_row(tb):  # noqa: F811
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    was = boxes(tb)
    for a in (10, 20, 30):
        tb.move_instances({"arm_1": {"angle": a}})
    joint(tb, angle=40)
    tb.move_instances({"arm_1": {"angle": 50}})
    ok(tb, "undo")
    assert tb._live_calls()[9].args["joint"]["angle"] == 40
    ok(tb, "undo")
    assert tb._live_calls()[9].args["joint"]["angle"] == 30
    ok(tb, "undo")
    assert boxes(tb) == was
    ok(tb, "undo")
    assert list(boxes(tb)) == ["base_1"]


def test_collisions_after_a_move(tb):  # noqa: F811
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    assert tb.move_instances({"arm_1": {"angle": 90}}) == [["base_1", "arm_1"]]


def test_from_the_page_to_the_model(tb, port, tmp_path):  # noqa: F811
    files = FileTools(tb, tmp_path / "out")
    viewer = ViewerClient(port, autostart=False)
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute", limits={"angle": [-95, 95]}))
    files.autosave()
    assert viewer.update(tb)
    arm = json.loads(get(port, "/model")[1])["nodes"][1]
    assert arm["on"] == "base_1" and arm["free"]["angle"]["limits"] == [-95, 95]
    assert arm["along"]["angle"] == pytest.approx([0, 0, 1])
    assert arm["center"][:2] == pytest.approx([0, 0], abs=1e-6)

    me = os.getpid()
    assert post(port, "/move", {"session": me, "moves": {"arm_1": {"angle": 90}}})[0] == 200
    assert post(port, "/take", {"session": me + 1})[1] == b"{}"  # another conversation
    take_moves(tb, viewer, files)
    assert viewer.by_hand == {"arm_1": {"angle": 90}}
    model = json.loads(get(port, "/model")[1])
    assert model["collisions"] == [["base_1", "arm_1"]]
    (saved,) = (tmp_path / "out/saves").glob("auto_*.json")
    assert json.loads(saved.read_text())["steps"][8]["args"]["joint"]["angle"] == 90

    # Beyond the limits: refused, and the page gets the model again.
    version = json.loads(get(port, "/version")[1])["version"]
    post(port, "/move", {"session": me, "moves": {"arm_1": {"angle": 120}}})
    take_moves(tb, viewer, files)
    assert json.loads(get(port, "/version")[1])["version"] == version + 1
    assert json.loads(get(port, "/model")[1])["nodes"][1]["free"]["angle"]["value"] == 90


def test_a_motion_played_in_the_page_is_checked(tb, port):  # noqa: F811
    viewer = ViewerClient(port, autostart=False)
    ok(tb, "add_instance", part="arm", joint=on_pin("revolute"))
    viewer.update(tb)
    version, me = get(port, "/version")[1], os.getpid()
    ask = {"instance": "arm_1", "motion": "angle", "range": [-180, 180], "key": "k1"}
    assert post(port, "/check", {"session": me, "check": ask})[0] == 200
    take_moves(tb, viewer, None)
    r = json.loads(get(port, "/checked")[1])
    assert r["key"] == "k1" and r["collisions"][0]["instances"] == ["arm_1", "base_1"]
    assert get(port, "/version")[1] == version and not viewer.by_hand  # nothing changed
    post(port, "/check", {"session": me, "check": {**ask, "instance": "gone", "key": "k2"}})
    take_moves(tb, viewer, None)
    assert json.loads(get(port, "/checked")[1]) == {"session": me, "key": "k2", "collisions": None}


def test_moves_only_from_our_page(port):
    move = {"session": 1, "moves": {"a": {"angle": 1}}}
    assert get(port, "/move", "POST", json.dumps(move))[0] == 403  # another site cannot add it
    assert post(port, "/move", move, Host="evil.example")[0] == 403
    assert post(port, "/move", [1])[0] == 400
    assert post(port, "/move", {"session": 1, "moves": "x" * 20_000})[0] == 413
    assert post(port, "/take", {"session": 1})[1] == b"{}"


def test_an_older_viewer_is_replaced(monkeypatch):
    s = ViewerServer(0)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    port = s.server_address[1]
    client = ViewerClient(port)
    monkeypatch.setattr("ingeniforge.viewer.client.API", 99)
    started = []
    monkeypatch.setattr("ingeniforge.viewer.client.subprocess.Popen",
                        lambda *a, **k: started.append(ViewerServer(port)) or threading.Thread(
                            target=started[0].serve_forever, daemon=True).start())  # fmt: skip
    t2 = threading.Thread(target=lambda: (t.join(), s.server_close()), daemon=True)
    t2.start()
    client._ensure()
    assert started and not t.is_alive()
    started[0].shutdown()
    started[0].server_close()


@pytest.mark.anyio
async def test_the_agent_is_told(tmp_path):
    """The real MCP server, alone with the page: the move arrives without any tool call."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    s = ViewerServer(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    port = s.server_address[1]
    env = {**os.environ, "INGENIFORGE_VIEWER": "1", "INGENIFORGE_VIEWER_PORT": str(port)}
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ingeniforge.mcp_server.server", "--names"], env=env
    )
    rod = {"part": "rod", "mode": "new", "name": "r", "base_center": [0, 0, 0], "direction": "+Z",
           "radius": 5, "distance": 30}  # fmt: skip
    on = {"type": "revolute", "against": ["r.bottom", "rod_1:r.top"],
          "axis": ["r.side", "rod_1:r.side"]}  # fmt: skip
    async with stdio_client(params) as (read, write), ClientSession(read, write) as c:
        await c.initialize()
        for tool, args in (("extrude_circle", rod), ("add_instance", {"part": "rod"}),
                           ("add_instance", {"part": "rod", "joint": on})):  # fmt: skip
            assert "moved_by_user" not in (await c.call_tool(tool, args)).content[0].text
        model = json.loads(get(port, "/model")[1])
        post(port, "/move", {"session": model["session"], "moves": {"rod_2": {"angle": 25}}})
        with anyio.fail_after(10):
            while json.loads(get(port, "/model")[1])["tool"] != "moved by hand":
                await anyio.sleep(0.1)
        r = json.loads((await c.call_tool("get_assembly", {})).content[0].text)
        assert r["moved_by_user"] == {"rod_2": {"angle": 25}}
        assert r["instances"][1]["free"]["angle"]["value"] == 25
        r = json.loads((await c.call_tool("get_assembly", {})).content[0].text)
        assert "moved_by_user" not in r
    s.shutdown()
    s.server_close()


@pytest.fixture
def anyio_backend():
    return "asyncio"
