"""Typed CAD tools (phase 3): direct calls, no LLM."""

import math

import pytest

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.tools import CadToolbox, validate


@pytest.fixture
def tb(tmp_path):
    return CadToolbox(workdir=tmp_path, image_size=(320, 240))


def plate(tb, **kw):
    args = dict(part="plate", mode="new", base_center=[0, 0, 0], direction="+Z",
                size={"x": 40, "y": 30}, distance=10)  # fmt: skip
    args.update(kw)
    return tb.call("extrude_rectangle", args)


def test_extrude_rectangle_and_state(tb):
    r = plate(tb)
    assert r["ok"] and r["step"] == 1 and r["units"] == "mm"
    s = r["part_summary"]
    assert s["bbox"]["min"] == [-20, -15, 0] and s["bbox"]["max"] == [20, 15, 10]
    assert s["volume"] == pytest.approx(12000)
    assert s["faces"] == 6 and s["valid"] and s["closed"]


@pytest.mark.parametrize(
    ("direction", "size", "lo", "hi"),
    [
        ("-Z", {"x": 40, "y": 30}, [-20, -15, -10], [20, 15, 0]),
        ("+X", {"y": 40, "z": 30}, [0, -20, -15], [10, 20, 15]),
        ("-Y", {"x": 40, "z": 30}, [-20, -10, -15], [20, 0, 15]),
    ],
)
def test_extrude_rectangle_directions(tb, direction, size, lo, hi):
    r = plate(tb, direction=direction, size=size)
    assert r["part_summary"]["bbox"]["min"] == lo
    assert r["part_summary"]["bbox"]["max"] == hi


def test_symmetric_extrusion(tb):
    r = plate(tb, symmetric=True)
    assert r["part_summary"]["bbox"]["min"][2] == -5
    assert r["part_summary"]["bbox"]["max"][2] == 5


def test_through_hole_and_counts(tb):
    plate(tb)
    r = tb.call("hole", {"part": "plate", "entry_point": [0, 0, 10], "direction": "-Z",
                         "diameter": 8, "through": True})  # fmt: skip
    assert r["ok"]
    assert r["delta"]["volume"] == pytest.approx(-math.pi * 16 * 10, rel=1e-3)
    assert r["part_summary"]["faces"] == 7
    assert "renumbered" in r["entity_ids"]


def test_blind_hole_depth(tb):
    plate(tb)
    r = tb.call("hole", {"part": "plate", "entry_point": [10, 0, 10], "direction": "-Z",
                         "diameter": 4, "depth": 6})  # fmt: skip
    assert r["ok"]
    assert r["delta"]["volume"] == pytest.approx(-math.pi * 4 * 6, rel=1e-2)


def test_side_hole_with_vector_direction(tb):
    plate(tb)
    r = tb.call("hole", {"part": "plate", "entry_point": [20, 0, 5], "direction": [-1, 0, 0],
                         "diameter": 4, "through": True})  # fmt: skip
    assert r["ok"]
    assert r["delta"]["volume"] == pytest.approx(-math.pi * 4 * 40, rel=1e-2)


def test_extrude_circle_add_boss(tb):
    plate(tb)
    r = tb.call("extrude_circle", {"part": "plate", "mode": "add", "base_center": [0, 0, 10],
                                   "direction": "+Z", "radius": 5, "distance": 8})  # fmt: skip
    assert r["ok"]
    assert r["part_summary"]["bbox"]["max"][2] == 18
    assert r["delta"]["volume"] == pytest.approx(math.pi * 25 * 8, rel=1e-3)


def test_fillet_by_filter_and_by_ids(tb):
    plate(tb)
    ents = tb.call("list_entities", {"part": "plate", "kind": "edge",
                                     "filter": {"type": "line", "parallel_to": "Z"}})  # fmt: skip
    assert ents["count"] == 4 and ents["ids_step"] == 1
    r = tb.call("fillet", {"part": "plate", "radius": 2,
                           "edges": [e["id"] for e in ents["entities"]],
                           "ids_step": ents["ids_step"]})  # fmt: skip
    assert r["ok"]
    assert r["delta"]["volume"] == pytest.approx(-4 * (4 - math.pi) * 10, rel=1e-3)
    assert r["part_summary"]["faces"] == 10


def test_stale_ids_rejected(tb):
    plate(tb)
    ents = tb.call("list_entities", {"part": "plate", "kind": "edge"})
    tb.call("hole", {"part": "plate", "entry_point": [0, 0, 10], "direction": "-Z",
                     "diameter": 8, "through": True})  # fmt: skip
    r = tb.call("fillet", {"part": "plate", "radius": 1, "edges": ["E0"],
                           "ids_step": ents["ids_step"]})  # fmt: skip
    assert not r["ok"] and "stale" in r["error"]


def test_chamfer_top_circle_of_hole(tb):
    plate(tb)
    tb.call("hole", {"part": "plate", "entry_point": [0, 0, 10], "direction": "-Z",
                     "diameter": 8, "through": True})  # fmt: skip
    r = tb.call("chamfer", {"part": "plate", "distance": 1,
                            "edge_filter": {"type": "circle", "radius": 4,
                                            "extreme": "max_z"}})  # fmt: skip
    assert r["ok"] and r["part_summary"]["faces"] == 8


def test_failed_fillet_is_atomic_and_actionable(tb):
    plate(tb)
    before = tb.call("history")["step"]
    r = tb.call("fillet", {"part": "plate", "radius": 50,
                           "edge_filter": {"type": "line", "extreme": "max_z"}})  # fmt: skip
    assert not r["ok"]
    assert "too large" in r["hint"]
    assert tb.call("history")["step"] == before
    assert tb.call("mass_properties", {"part": "plate"})["volume"] == pytest.approx(12000)


def test_cut_outside_part_is_rejected(tb):
    plate(tb)
    r = tb.call("extrude_rectangle", {"part": "plate", "mode": "cut", "base_center": [0, 0, 50],
                                      "direction": "+Z", "size": {"x": 4, "y": 4},
                                      "distance": 3})  # fmt: skip
    assert not r["ok"] and "nothing to cut" in r["error"]


def test_hole_entry_off_surface(tb):
    plate(tb)
    r = tb.call("hole", {"part": "plate", "entry_point": [100, 0, 10], "direction": "-Z",
                         "diameter": 3, "depth": 5})  # fmt: skip
    assert not r["ok"] and "not on the surface" in r["error"]


def test_disjoint_add_warns(tb):
    plate(tb)
    r = tb.call("extrude_circle", {"part": "plate", "mode": "add", "base_center": [100, 0, 0],
                                   "direction": "+Z", "radius": 5, "distance": 5})  # fmt: skip
    assert r["ok"] and r["warnings"] and "disjoint" in r["warnings"][0]


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        (
            {
                "part": "plate",
                "mode": "new",
                "base_center": [0, 0],
                "direction": "+Z",
                "size": {"x": 1, "y": 1},
                "distance": 1,
            },
            "exactly 3",
        ),  # fmt: skip
        (
            {
                "part": "plate",
                "mode": "merge",
                "base_center": [0, 0, 0],
                "direction": "+Z",
                "size": {"x": 1, "y": 1},
                "distance": 1,
            },
            "not allowed",
        ),  # fmt: skip
        (
            {
                "part": "plate",
                "mode": "new",
                "base_center": [0, 0, 0],
                "direction": "+Z",
                "size": {"x": 1, "y": 1},
                "distance": -1,
            },
            "> 0",
        ),  # fmt: skip
        (
            {
                "part": "plate",
                "mode": "new",
                "base_center": [0, 0, 0],
                "direction": "+Z",
                "size": {"x": 1, "z": 1},
                "distance": 1,
            },
            "needs exactly the keys",
        ),  # fmt: skip
        (
            {
                "part": "Plate",
                "mode": "new",
                "base_center": [0, 0, 0],
                "direction": "+Z",
                "size": {"x": 1, "y": 1},
                "distance": 1,
            },
            "Invalid part name",
        ),  # fmt: skip
        (
            {
                "part": "plate",
                "mode": "new",
                "base_center": [0, 0, 0],
                "direction": "+Z",
                "size": {"x": 1, "y": 1},
                "distance": 1,
                "color": "red",
            },
            "Unknown argument",
        ),  # fmt: skip
    ],
)
def test_validation_errors(tb, args, needle):
    r = tb.call("extrude_rectangle", args)
    assert not r["ok"]
    assert needle in r["error"] + r["hint"]


def test_unknown_tool_lists_valid_tools(tb):
    r = tb.call("make_gear", {})
    assert not r["ok"] and "extrude_rectangle" in r["hint"]


def test_empty_filter_explains_what_exists(tb):
    plate(tb)
    r = tb.call("list_entities", {"part": "plate", "kind": "face", "filter": {"type": "cone"}})
    assert not r["ok"] and "plane" in r["hint"]


def test_face_filters(tb):
    plate(tb)
    tb.call("hole", {"part": "plate", "entry_point": [0, 0, 10], "direction": "-Z",
                     "diameter": 8, "through": True})  # fmt: skip
    top = tb.call("list_entities", {"part": "plate", "kind": "face", "filter": {"normal": "+Z"}})
    assert top["count"] == 1 and top["entities"][0]["center"][2] == 10
    holes = tb.call("list_entities", {"part": "plate", "kind": "face",
                                      "filter": {"type": "cylinder", "convex": False}})  # fmt: skip
    assert holes["count"] == 1 and holes["entities"][0]["radius"] == 4


def test_measure_parallel_faces(tb):
    plate(tb)
    top = tb.call("list_entities", {"part": "plate", "kind": "face", "filter": {"normal": "+Z"}})
    bot = tb.call("list_entities", {"part": "plate", "kind": "face", "filter": {"normal": "-Z"}})
    r = tb.call("measure", {"a": f"plate:{top['entities'][0]['id']}",
                            "b": f"plate:{bot['entities'][0]['id']}"})  # fmt: skip
    assert r["ok"]
    assert r["angle_deg"] == pytest.approx(180)
    assert r["parallel_plane_gap"] == pytest.approx(10)
    p = tb.call("measure", {"a": "plate", "b": [0, 0, 25]})
    assert p["min_distance"] == pytest.approx(15)


def test_undo_revert_delete(tb):
    plate(tb)
    tb.call("hole", {"part": "plate", "entry_point": [0, 0, 10], "direction": "-Z",
                     "diameter": 8, "through": True})  # fmt: skip
    assert tb.call("undo")["step"] == 1
    assert tb.call("mass_properties", {"part": "plate"})["volume"] == pytest.approx(12000)
    assert tb.call("revert_to", {"step": 0})["parts"] == []
    assert not tb.call("undo")["ok"]
    plate(tb)
    assert tb.call("delete_part", {"part": "plate"})["parts"] == []


def test_validity_and_bbox(tb):
    plate(tb)
    v = tb.call("check_validity")
    assert v["parts"]["plate"]["is_valid"]
    b = tb.call("bbox", {"part": "plate"})
    assert b["size"] == [40, 30, 10] and b["center"] == [0, 0, 5]


def test_render_returns_views(tb):
    plate(tb)
    r = tb.call("render", {"views": ["iso", "top"], "labels": "faces"})
    assert r["ok"] and len(r["images"]) == 2
    assert r["views"][1]["view"] == "top" and r["views"][1]["visible_faces"]


def test_openai_schema_shape(tb):
    tools = tb.openai_tools()
    names = {t["function"]["name"] for t in tools}
    assert {"extrude_rectangle", "hole", "fillet", "chamfer", "get_state", "render"} <= names
    for t in tools:
        assert t["function"]["parameters"]["additionalProperties"] is False


def test_validate_any_of():
    schema = {"anyOf": [{"type": "string", "enum": ["+Z"]}, {"type": "array"}],
              "description": "axis or vector"}  # fmt: skip
    validate("+Z", schema, "d")
    with pytest.raises(CadError):
        validate(3, schema, "d")


def test_mcp_server_in_memory(tmp_path):
    import anyio
    from mcp import Client

    from ingeniforge.mcp_server.server import build_server

    server = build_server(CadToolbox(workdir=tmp_path, image_size=(320, 240)))

    async def scenario():
        async with Client(server) as client:
            listed = await client.list_tools()
            assert "fillet" in {t.name for t in listed.tools}
            ok = await client.call_tool(
                "extrude_rectangle",
                {"part": "p", "mode": "new", "base_center": [0, 0, 0], "direction": "+Z",
                 "size": {"x": 10, "y": 10}, "distance": 5},
            )  # fmt: skip
            assert not ok.is_error and '"volume": 500.0' in ok.content[0].text
            bad = await client.call_tool("fillet", {"part": "p", "radius": 0})
            assert bad.is_error and "> 0" in bad.content[0].text
            img = await client.call_tool("render", {"views": ["iso"]})
            assert [c.type for c in img.content] == ["text", "text", "image"]

    anyio.run(scenario)


def test_hole_circle_bolt_pattern(tb):
    tb.call("extrude_circle", {"part": "flange", "mode": "new", "base_center": [0, 0, 0],
                               "direction": "+Z", "radius": 40, "distance": 10})  # fmt: skip
    r = tb.call("hole_circle", {"part": "flange", "center": [0, 0, 10], "axis": "-Z",
                                "pitch_diameter": 60, "count": 4, "diameter": 8,
                                "start_angle": 45, "through": True})  # fmt: skip
    assert r["ok"] and r["step"] == 2
    assert r["hole_centers"][0] == pytest.approx([21.2132, 21.2132, 10], abs=1e-3)
    assert r["hole_centers"][1] == pytest.approx([-21.2132, 21.2132, 10], abs=1e-3)
    assert r["delta"]["volume"] == pytest.approx(-4 * math.pi * 16 * 10, rel=1e-3)
    holes = tb.call("list_entities", {"part": "flange", "kind": "face",
                                      "filter": {"type": "cylinder", "convex": False}})  # fmt: skip
    assert holes["count"] == 4
    assert tb.call("undo")["step"] == 1  # one undoable step for the whole pattern


def test_hole_circle_side_axis_angles(tb):
    plate(tb, size={"x": 40, "y": 40}, distance=40)  # cube 40, z 0..40
    r = tb.call("hole_circle", {"part": "plate", "center": [20, 0, 20], "axis": "-X",
                                "pitch_diameter": 20, "count": 2, "diameter": 4,
                                "depth": 5})  # fmt: skip
    # Axis X: angle 0 = +Y, 180 = -Y.
    assert r["ok"]
    assert r["hole_centers"] == [[20, 10, 20], [20, -10, 20]]
