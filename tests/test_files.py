"""Export, save and reload: manual tests only, inside one folder, nothing lost or replaced."""

import json
import os
import sys
import zipfile
from xml.etree import ElementTree

import pytest
import trimesh
from build123d import import_step
from solved_parts import V2, V3

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.server import build_server
from ingeniforge.mcp_server.tools import CadToolbox


def make(tmp_path, named=True):
    tb = CadToolbox(workdir=tmp_path / "w", named=named)
    return tb, FileTools(tb, tmp_path / "out")


def ok(tb, tool, **args):
    r = tb.call(tool, args)
    assert r["ok"], r
    return r


def plate(tb, x=40, part="p", **kw):
    ok(tb, "extrude_rectangle", part=part, mode="new", base_center=[0, 0, 0], direction="+Z",
       size={"x": x, "y": 30}, distance=10, **kw)  # fmt: skip


def test_absent_from_the_evaluated_toolbox():
    for named in (False, True):
        tools = CadToolbox(named=named).tools
        assert len(tools) == 40
        assert not {"export_model", "save_model", "load_model", "list_files"} & set(tools)
    tb = CadToolbox()
    build_server(tb)
    assert len(tb.tools) == 40


def test_export(tmp_path):
    tb, _ = make(tmp_path)
    assert "empty" in tb.call("export_model", {"name": "a"})["error"]
    plate(tb)
    plate(tb, 20, "q")
    before = ok(tb, "get_state", detail="full")
    r = ok(tb, "export_model", name="both", formats=["step", "stl", "glb"])
    out = tmp_path / "out" / "exports"
    assert r["files"] == [str(out / f"both.{f}") for f in ("step", "stl", "glb")]
    step = import_step(out / "both.step")
    assert step.volume == pytest.approx(40 * 30 * 10 + 20 * 30 * 10)
    assert {c.label for c in step.children} == {"p", "q"}
    ok(tb, "export_model", name="one", part="p")
    mesh = trimesh.load(out / "one.stl")
    assert mesh.is_watertight and mesh.volume == pytest.approx(12000)
    glb = trimesh.load(out / "both.glb")
    assert glb.extents == pytest.approx([0.04, 0.01, 0.03])  # metres, Y up
    assert ok(tb, "get_state", detail="full") == before
    assert sorted(p.name for p in out.iterdir()) == [
        "both.glb", "both.step", "both.stl", "one.step", "one.stl"]  # fmt: skip


def test_nothing_is_replaced_unless_asked(tmp_path):
    tb, _ = make(tmp_path)
    plate(tb)
    ok(tb, "export_model", name="a", formats=["stl"])
    r = tb.call("export_model", {"name": "a"})
    assert not r["ok"] and "a.stl" in r["error"]
    assert not (tmp_path / "out/exports/a.step").exists()
    ok(tb, "export_model", name="a", overwrite=True)
    ok(tb, "save_model", name="a")
    assert not tb.call("save_model", {"name": "a"})["ok"]
    ok(tb, "save_model", name="a", overwrite=True)


@pytest.mark.parametrize("name", ["../x", "/tmp/x", "a/b", "a.step", "", ".x", "a b", "x\n", "é"])
def test_file_names_stay_in_the_folder(tmp_path, name):
    tb, _ = make(tmp_path)
    plate(tb)
    for tool in ("export_model", "save_model", "load_model"):
        assert not tb.call(tool, {"name": name})["ok"], tool
    assert [p.name for p in tmp_path.rglob("*") if "out" in p.parts] == ["out", "imports"]


CASES = [(tid, True, *V2[tid]) for tid in V2]
CASES += [(tid, variant == "B4", *V3[variant, tid]) for variant, tid in V3]


@pytest.mark.parametrize("tid,named,steps,change", CASES, ids=lambda v: str(v)[:4])
@pytest.mark.slow
def test_reloaded_model_is_the_same_and_still_editable(tmp_path, tid, named, steps, change):
    """Save and reload the benchmark solutions, before and after their edit."""

    def same(a, b):
        for p in a.session.names:
            x, y = a.session.get(p), b.session.get(p)
            assert y.volume == pytest.approx(x.volume, rel=1e-6)
            assert len(y.faces()) == len(x.faces())
            if named:
                assert sorted(a._names(p).face_names) == sorted(b._names(p).face_names)

    one, _ = make(tmp_path, named)
    for tool, args in steps:
        ok(one, tool, **args)
    ok(one, "save_model", name="before")
    two, _ = make(tmp_path, named)
    assert ok(two, "load_model", name="before")["warnings"] == []
    assert two.session.names == one.session.names
    same(one, two)
    for tool, args in [change] if isinstance(change, tuple) else change:
        ok(one, tool, **args)
        ok(two, tool, **args)
    same(one, two)
    ok(two, "save_model", name="after")
    assert ok(one, "load_model", name="after", replace=True)["warnings"] == []
    same(one, two)


def test_load_never_loses_the_current_model(tmp_path):
    tb, files = make(tmp_path)
    plate(tb)
    ok(tb, "save_model", name="good")
    plate(tb, 20, "q")
    r = tb.call("load_model", {"name": "good"})
    assert not r["ok"] and "not empty" in r["error"] and tb.session.names == ["p", "q"]
    path = files.saves / "good.json"
    data = json.loads(path.read_text())
    data["steps"][0]["args"]["distance"] = -5
    path.write_text(json.dumps(data))
    r = tb.call("load_model", {"name": "good", "replace": True})
    assert not r["ok"] and "unchanged" in r["error"] and tb.session.names == ["p", "q"]
    ok(tb, "edit_step", step=1, params={"distance": 12})  # the steps were kept too
    for text in ("{", "[]", '{"kind": "x"}', json.dumps({**data, "steps": [
            {"tool": "load_model", "args": {"name": "good"}}]})):  # fmt: skip
        path.write_text(text)
        assert "not a readable" in tb.call("load_model", {"name": "good", "replace": True})["error"]
    assert "Latest saves" in tb.call("load_model", {"name": "none"})["hint"]


def test_load_says_when_the_part_differs(tmp_path):
    tb, files = make(tmp_path)
    plate(tb)
    ok(tb, "save_model", name="a")
    path = files.saves / "a.json"
    data = json.loads(path.read_text())
    data["parts"]["p"]["volume"] += 100
    path.write_text(json.dumps(data))
    r = ok(tb, "load_model", name="a", replace=True)
    assert "not rebuilt as it was saved" in r["warnings"][0]


def test_autosave_keeps_each_model(tmp_path, capsys):
    tb, files = make(tmp_path)
    files.autosave()
    assert not files.saves.exists()
    plate(tb)
    files.autosave()
    ok(tb, "edit_step", step=1, params={"size": {"x": 50}})
    files.autosave()
    (first,) = files.saves.iterdir()
    ok(tb, "revert_to", step=0)
    files.autosave()
    plate(tb, 20)
    files.autosave()
    saves = {s["name"] for s in ok(tb, "list_files")["saves"]}
    assert len(saves) == 2 and first.stem in saves
    ok(tb, "load_model", name=first.stem, replace=True)
    files.autosave()
    assert pytest.approx(50) == tb.session.get("p").bounding_box().size.X
    assert len(list(files.saves.iterdir())) == 3
    files._content = lambda: 1 / 0  # a failure is only a message
    ok(tb, "undo")
    plate(tb, 20)
    files.autosave()
    out = capsys.readouterr()
    assert out.out == "" and "autosave" in out.err


@pytest.mark.anyio
@pytest.mark.slow
async def test_part_survives_the_session(tmp_path):
    """As in the test folder: a second server finds the part of the first one."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ingeniforge.mcp_server.server", "--names", "--output", str(tmp_path)],
        env={k: v for k, v in os.environ.items() if k != "INGENIFORGE_VIEWER"},
    )

    async def session(*calls):
        async with stdio_client(params) as (read, write), ClientSession(read, write) as s:
            await s.initialize()
            assert (
                len((await s.list_tools()).tools) == 61
            )  # 40 + assembly 14 + parameters 1 + files 6
            return [json.loads((await s.call_tool(t, a)).content[0].text) for t, a in calls]

    args = {"part": "p", "mode": "new", "base_center": [0, 0, 0], "direction": "+Z",
            "size": {"x": 40, "y": 30}, "distance": 10}  # fmt: skip
    await session(("extrude_rectangle", args))  # closed without saving
    (listed,) = await session(("list_files", {}))
    r = await session(
        ("load_model", {"name": listed["saves"][0]["name"]}),
        ("edit_step", {"step": 1, "params": {"distance": 12}}),
        ("export_model", {"name": "plate"}),
    )
    assert all(x["ok"] for x in r), r
    assert (tmp_path / "exports/plate.step").exists()


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_project_name_goes_with_the_saves(tmp_path):
    def names():
        return sorted(p.name.split("_", 3)[-1] for p in (tmp_path / "saves").glob("auto_*"))

    plate = {"part": "p", "mode": "new", "direction": "+Z", "distance": 4,
             "base_center": [0, 0, 0], "size": {"x": 20, "y": 10}}  # fmt: skip
    tb = CadToolbox(workdir=tmp_path, named=True)
    files = FileTools(tb, tmp_path)
    assert tb.call("extrude_rectangle", plate)["ok"]
    files.autosave()
    assert tb.call("name_project", {"name": "  Bras  été "})["project"] == "Bras été"
    files.autosave()
    assert names() == ["Bras_ete.json"]  # renamed, not doubled
    for bad in ("", "x" * 41, "a\x00b"):
        assert not tb.call("name_project", {"name": bad})["ok"]
    assert tb.call("save_model", {"name": "v1"})["ok"] and tb.project == "Bras été"

    other = CadToolbox(workdir=tmp_path, named=True)
    FileTools(other, tmp_path)
    other.project = "test"
    assert other.call("load_model", {"name": "v1"})["ok"] and other.project == "Bras été"


def read_3mf(path):
    """The only mesh of the file, as a slicer reads it."""
    with zipfile.ZipFile(path) as z:
        root = ElementTree.fromstring(z.read("3D/3dmodel.model"))
    assert root.get("unit") == "millimeter"
    (mesh,) = root.findall(".//{*}mesh")
    points = [[float(v.get(k)) for k in "xyz"] for v in mesh.findall(".//{*}vertex")]
    sides = [[int(t.get(k)) for k in ("v1", "v2", "v3")] for t in mesh.findall(".//{*}triangle")]
    return trimesh.Trimesh(points, sides)


def test_ready_to_print(tmp_path):
    """An upside-down T: it lies on its wide side, at Z 0, around the origin."""
    tb = CadToolbox(workdir=tmp_path, named=True)
    files = FileTools(tb, tmp_path / "out")
    ok(tb, "extrude_rectangle", part="t", mode="new", name="stem", base_center=[50, 0, 7],
       direction="+Z", size={"x": 10, "y": 10}, distance=30)  # fmt: skip
    ok(tb, "extrude_rectangle", part="t", mode="add", name="top", base_center=[50, 0, 37],
       direction="+Z", size={"x": 40, "y": 20}, distance=5)  # fmt: skip
    r = ok(tb, "export_model", name="t", part="t", formats=["3mf", "stl"], lay_on="auto")
    assert r["laid_on"] == "top.top" and r["area_on_the_bed"] == 800 and r["size"][2] == 35
    for f in ("3mf", "stl"):
        mesh = (read_3mf if f == "3mf" else trimesh.load)(files.exports / f"t.{f}")
        assert mesh.is_watertight and mesh.volume == pytest.approx(7000)
        assert mesh.bounds[0][2] == pytest.approx(0, abs=1e-6)
        assert mesh.bounds.sum(axis=0)[:2] == pytest.approx([0, 0], abs=1e-6)
        assert sorted(mesh.extents[:2]) == pytest.approx([20, 40]) and mesh.centroid[2] < 10
    r = ok(tb, "export_model", name="t2", part="t", formats=["stl"], lay_on="stem.bottom")
    assert r["area_on_the_bed"] == 100
    ok(tb, "export_model", name="kept", part="t", formats=["3mf"])
    assert read_3mf(files.exports / "kept.3mf").bounds[0][2] == pytest.approx(7)
    for bad in ({"lay_on": "top.bottom"}, {"lay_on": "nothing"}, {"lay_on": "auto", "part": None}):
        args = {"name": "b", "part": "t", "formats": ["stl"], **bad}
        assert not tb.call("export_model", {k: v for k, v in args.items() if v})["ok"]
