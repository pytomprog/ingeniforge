"""Live view: the page gets the model after each change, and never disturbs the tools."""

import base64
import http.client
import json
import os
import socket
import sys
import threading

import numpy as np
import pytest

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.viewer.client import ViewerClient, enabled_by_env
from ingeniforge.viewer.mesh import part_mesh
from ingeniforge.viewer.server import ViewerServer


def get(port, path, method="GET", body=None, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body, headers)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


@pytest.fixture
def server():
    s = ViewerServer(0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture
def port(server):
    return server.server_address[1]


def box(x=40, **kw):
    return {"part": "p", "mode": "new", "base_center": [0, 0, 0], "direction": "+Z",
            "size": {"x": x, "y": 30}, "distance": 10, **kw}  # fmt: skip


HOLE = {"part": "p", "entry_point": [0, 0, 10], "direction": "-Z", "diameter": 8, "through": True}


def test_every_change_reaches_the_page(server, port, tmp_path):
    tb, viewer = CadToolbox(workdir=tmp_path, named=True), ViewerClient(port, autostart=False)
    seen = []

    def run(tool, **args):
        r = tb.call(tool, args)
        viewer.update(tb, tool)
        seen.append(json.loads(get(port, "/version")[1])["version"])
        return r, json.loads(get(port, "/model")[1])

    _, m = run("extrude_rectangle", **box(name="plate"))
    (p,) = m["parts"]
    assert p["name"] == "p" and "plate.top" in p["faces"] and "plate.left/plate.top" in p["edges"]
    _, m = run("hole", **HOLE, name="bore")
    assert "bore.side" in m["parts"][0]["faces"] and m["step"] == 2 and m["tool"] == "hole"
    _, m = run("edit_step", step=1, params={"size": {"x": 60}})
    assert m["parts"][0]["bbox"]["size"] == [60, 30, 10]
    _, m = run("undo")  # takes back the edit, keeps the hole
    assert m["parts"][0]["bbox"]["size"] == [40, 30, 10]
    assert "bore.side" in m["parts"][0]["faces"]
    run("edit_step", step=1, params={"size": {"x": 50}})
    _, m = run("revert_to", step=1)
    assert "bore.side" not in m["parts"][0]["faces"] and m["step"] == 1
    assert seen == [1, 2, 3, 4, 5, 6]
    run("get_state")
    r, _ = run("hole", **{**HOLE, "diameter": -1})
    assert not r["ok"] and seen[-1] == 6  # nothing changed: nothing sent
    _, m = run("delete_part", part="p")
    assert m["parts"] == [] and seen[-1] == 7


def test_mesh_matches_the_part(tmp_path):
    tb = CadToolbox(workdir=tmp_path)
    assert tb.call("extrude_rectangle", box())["ok"] and tb.call("hole", HOLE)["ok"]
    shape = tb.session.get("p")
    before = tb.call("get_state", {"detail": "full"})
    m = part_mesh(shape, ["f"] * len(shape.faces()), ["e"] * len(shape.edges()))
    assert tb.call("get_state", {"detail": "full"}) == before
    pos = np.frombuffer(base64.b64decode(m["pos"]), "<f4").reshape(-1, 3)
    tri = np.frombuffer(base64.b64decode(m["idx"]), "<u4").reshape(-1, 3)
    nrm = np.frombuffer(base64.b64decode(m["nrm"]), "<f4").reshape(-1, 3)
    a, b, c = (pos[tri[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6  # positive: normals point out
    assert volume == pytest.approx(shape.volume, rel=2e-3)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-5)
    fid = np.frombuffer(base64.b64decode(m["fid"]), "<u4")
    assert set(fid) == set(range(len(shape.faces())))


def test_a_viewer_problem_never_fails_a_tool(tmp_path, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed = s.getsockname()[1]
    tb, viewer = CadToolbox(workdir=tmp_path), ViewerClient(closed, autostart=False)
    assert tb.call("extrude_rectangle", box())["ok"]
    assert viewer.update(tb, "extrude_rectangle") is False
    out = capsys.readouterr()
    assert out.out == "" and "no viewer" in out.err  # stdout belongs to the MCP protocol


def test_late_viewer_gets_the_model_at_the_next_call(server, port, tmp_path):
    tb, viewer = CadToolbox(workdir=tmp_path), ViewerClient(1, autostart=False)
    tb.call("extrude_rectangle", box())
    assert not viewer.update(tb)
    viewer.port = port
    tb.call("get_state", {})
    assert viewer.update(tb) and server.version == 1
    server.sessions.clear()  # as if the viewer had been restarted
    assert viewer.update(tb) and server.version == 1
    assert viewer.update(tb) and server.version == 1


def test_only_local_requests(port):
    assert get(port, "/")[0] == 200
    assert get(port, "/model", Host="evil.example")[0] == 403
    assert get(port, "/model", "POST", b"{}")[0] == 403  # what another web page could send
    assert get(port, "/model", "POST", b"{}", **{"X-Ingeniforge": "1"})[0] == 200
    assert get(port, "/etc/passwd")[0] == 404


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("INGENIFORGE_VIEWER", raising=False)
    assert not enabled_by_env()
    monkeypatch.setenv("INGENIFORGE_VIEWER", "1")
    assert enabled_by_env()


@pytest.mark.anyio
async def test_through_the_real_mcp_server(server, port, tmp_path):
    """As Claude does it: stdio server started with INGENIFORGE_VIEWER=1."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ingeniforge.mcp_server.server", "--names", "--workdir", str(tmp_path)],
        env={**os.environ, "INGENIFORGE_VIEWER": "1", "INGENIFORGE_VIEWER_PORT": str(port)},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
        init = await s.initialize()
        assert f"http://127.0.0.1:{port}" in init.instructions
        await s.call_tool("extrude_rectangle", box(name="plate"))
        await s.call_tool("hole", HOLE)
    model = json.loads(get(port, "/model")[1])
    assert server.version == 2 and "hole_1.side" in model["parts"][0]["faces"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_insertion_point_is_shown(port, tmp_path):
    tb, viewer = CadToolbox(workdir=tmp_path), ViewerClient(port, autostart=False)
    for tool, args in (("extrude_rectangle", box()), ("hole", HOLE),
                       ("set_insert_point", {"after": 1})):  # fmt: skip
        assert tb.call(tool, args)["ok"]
        assert viewer.update(tb, tool)
    model = json.loads(get(port, "/model")[1])
    assert model["waiting"] == 1 and len(model["parts"][0]["faces"]) == 6
    tb.call("set_insert_point", {"after": "end"})
    assert viewer.update(tb)
    model = json.loads(get(port, "/model")[1])
    assert model["waiting"] == 0 and len(model["parts"][0]["faces"]) == 7


def test_instances_are_sent_with_their_place(port, tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, assembly=True)
    viewer = ViewerClient(port, autostart=False)

    def run(tool, **args):
        assert tb.call(tool, args)["ok"]
        assert viewer.update(tb, tool)
        return json.loads(get(port, "/model")[1])

    assert run("extrude_rectangle", **box())["instances"] == []
    run("add_instance", part="p")
    model = run("add_instance", part="p", position=[0, 50, 0], rotation={"axis": "Z", "angle": 90})
    assert len(model["parts"]) == 1  # one mesh for both
    assert [(i["name"], i["part"]) for i in model["instances"]] == [("p_1", "p"), ("p_2", "p")]
    at = np.array(model["instances"][1]["at"]).reshape(4, 4).T
    assert at @ [20, 0, 0, 1] == pytest.approx([0, 70, 0, 1])
    assert run("set_insert_point", after=1)["instances"] == []
    assert len(run("set_insert_point", after="end")["instances"]) == 2


def send(port, session, name, project="", path="/model"):
    body = {"session": session, "project": project, "parts": [{"name": name}]}
    return get(port, path, "POST", json.dumps(body), **{"X-Ingeniforge": "1"})


def sessions(port):
    return {s["id"]: s for s in json.loads(get(port, "/version")[1])["sessions"]}


def test_one_model_per_conversation(server, port):
    send(port, 1, "base", "bras")
    send(port, 2, "boite")
    assert [s["label"] for s in sessions(port).values()] == ["boite", "bras"]  # latest first
    for s, name in ((1, "base"), (2, "boite")):
        assert json.loads(get(port, f"/model?s={s}")[1])["parts"][0]["name"] == name
    assert json.loads(get(port, "/model")[1])["session"] == 2  # the last changed
    assert json.loads(get(port, "/model?s=3")[1]) == {"parts": []}  # not the one of another
    move = {"session": 1, "moves": {"a": {"angle": 5}}}
    get(port, "/move", "POST", json.dumps(move), **{"X-Ingeniforge": "1"})
    send(port, 2, "boite")  # does not lose what is asked to the other
    took = [json.loads(send(port, s, "", path="/take")[1]) for s in (2, 1, 1)]
    assert took == [{}, {"moves": {"a": {"angle": 5}}}, {}]
    assert [s["version"] for s in sessions(port).values()] == [2, 1]


def test_closed_conversations_stay_until_there_are_too_many(server, port, monkeypatch):
    send(port, 1, "base", "bras")
    send(port, 1, "", path="/bye")
    assert not sessions(port)["1"]["open"] and get(port, "/model?s=1")[1] != b'{"parts": []}'
    send(port, 6, "base", "bras")  # taken up again in a new conversation: only one is kept
    send(port, 7, "base", "bras")  # at the same time: both
    assert list(sessions(port)) == ["7", "6"]
    for s in (6, 7):
        send(port, s, "", path="/bye")
    send(port, 1, "lid")
    send(port, 1, "", path="/bye")
    monkeypatch.setattr("ingeniforge.viewer.server.MAX_SESSIONS", 3)
    for s in (2, 3, 4, 5):
        send(port, s, "p")
    assert list(sessions(port)) == ["5", "4", "3", "2"]  # open ones are never dropped
    assert send(port, 1, "base")[0] == 200 and sessions(port)["1"]["open"]
    assert get(port, "/model", "POST", b"[1]", **{"X-Ingeniforge": "1"})[0] == 400


def test_versions_kept_to_compare(server, port, tmp_path):
    tb, viewer = (
        CadToolbox(workdir=tmp_path, named=True, assembly=True),
        ViewerClient(port, autostart=False),
    )
    files = FileTools(tb, tmp_path)
    files.viewer, tb.project = viewer, "bras"
    me = str(os.getpid())
    assert tb.call("extrude_rectangle", box())["ok"]
    assert tb.call("describe_model", {"title": "A : simple", "text": "Un bloc."})["ok"]
    assert tb.call("save_model", {"name": "a", "keep_in_view": True})["kept_in_view"]
    tb.call("edit_step", {"step": 1, "params": {"distance": 25}})
    viewer.update(tb)
    now = sessions(port)
    assert now[f"{me}:a"]["label"] == "A : simple" and now[f"{me}:a"]["pinned"] == "a"
    kept, live = (json.loads(get(port, f"/model?s={s}")[1]) for s in (f"{me}:a", me))
    assert kept["parts"][0]["bbox"]["size"][2] == 10 and live["parts"][0]["bbox"]["size"][2] == 25
    assert json.loads(get(port, "/model")[1])["session"] == os.getpid()  # never a kept one
    tb.call("save_model", {"name": "a", "overwrite": True, "keep_in_view": True})
    assert len(sessions(port)) == 2  # replaced


def test_a_restarted_viewer_gets_every_open_model(server, port, tmp_path, monkeypatch):
    monkeypatch.setattr("ingeniforge.viewer.client.BEAT_S", 0)
    tb, viewer = CadToolbox(workdir=tmp_path), ViewerClient(port, autostart=False)
    viewer.still_here(tb)
    assert not server.sessions  # nothing to show
    tb.call("extrude_rectangle", box())
    viewer.update(tb)
    server.sessions.clear()
    viewer.still_here(tb)
    assert server.version == 1
    tb.project = "bras"
    assert viewer.update(tb) and sessions(port)[str(os.getpid())]["label"] == "bras"
    assert viewer.link == f"http://127.0.0.1:{port}/?s={os.getpid()}"
    viewer.close()
    assert not sessions(port)[str(os.getpid())]["open"]
