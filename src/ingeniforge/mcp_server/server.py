"""MCP server exposing the CAD toolbox (stdio transport, one modelling session per process).

Run:  uv run python -m ingeniforge.mcp_server.server [--workdir DIR] [--names [--no-relations]]
          [--viewer]          [--output DIR]

Each tool returns its JSON result as text content; `render` also returns the PNG images
as image content, each preceded by a text line saying which view it is. Errors are
returned as normal results with `isError: true` and the actionable message, so the agent
can read the cause and the hint.

--viewer (or INGENIFORGE_VIEWER=1) shows the model live in a local web page. Off by default, and
never used by the evaluation, which calls the toolbox directly. --output DIR (or
INGENIFORGE_OUTPUT) adds the tools of files.py: export, save, load, and a save after each change.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp.server import Server

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.viewer.client import ViewerClient, enabled_by_env

INSTRUCTIONS = (
    "CAD modelling tools on a real B-rep kernel (OpenCascade). Units: mm and degrees."
    " Global right-handed frame, Z up. Build parts with typed operations (extrude_rectangle,"
    " extrude_circle, extrude_polygon, extrude_profile, revolve_profile, sweep, loft, shell,"
    " hole, hole_circle, fillet, chamfer), repeat features or parts (mirror, linear_pattern,"
    " circular_pattern), combine, move or rotate parts, inspect them with get_state, list_entities,"
    " measure and render, and undo/revert_to when needed. edit_step changes an earlier step and"
    " replays the rest. Face/edge ids (F#/E#) are only"
    " valid for the current version of a part: list entities again after each change."
)


VIEWER_NOTE = (
    " The user sees the model live in 3D at {url}, updated after each change. This link opens the"
    " model of this conversation; the page also lists those of the others. Give it to them when"
    " you make the first part; if you have a browser pane, open it there. In the assembly they"
    " can drag what a joint leaves free, and set the parameters in a panel: `moved_by_user` in a"
    " result says so. They can click a face or an edge to read its name and may use these names"
    " when they ask for a change."
)


FILES_NOTE = (
    " Call name_project first, with a short name for what the user makes, in their words: it is"
    " shown in the 3D view and in the names of the saves."
    " The model is saved by itself after each change: if the user wants a part of an earlier"
    " session back, use list_files then load_model. export_model writes STEP, STL or GLB files."
    " import_model reads a STEP file the user put in the imports folder: a bought part to model"
    " around."
)


RELATIONS_NOTE = (
    " Prefer relations to computed coordinates: `at` places a feature from named faces"
    " (centered_on, distance_from, flush_with, coaxial_with, symmetric_to, opens_into), and"
    " `constraints` in create_sketch adjust approximate contours. They are kept: when an earlier"
    " step changes, the feature follows."
)


ASSEMBLY_NOTE = (
    " A part is modelled once in the workshop, next to the parts it must fit (start from their"
    " faces). add_instance places it in the assembly, as many times as needed; get_assembly"
    " reports the instances and the quantities. create_group keeps parts together, with"
    " `joints` for those that move inside (then `values` for each instance). Joints: fixed,"
    " revolute, slider, cylindrical, planar, ball, screw; edit_step moves one"
    " ({'joint': {'angle': 30}}), check_motion finds the collisions on its way. A mechanism that"
    " closes on itself (crank and slider, four bars): hang each part by one joint, then add_joint"
    " for the last one. Gears, rack, cam: link_motions. set_materials keeps the list of materials"
    " (parts to make, to buy, screws) and says what remains to finish; describe_model writes"
    " explanations in the 3D view; set_appearance gives parts and faces their real colours."
    " set_surroundings: a table, a track, the thing a gripper takes, shown around the object, not"
    " part of it. set_configurations keeps positions under a name ('gripper open', 'bottle held')."
    " set_checklists: what the user has bought, made and connected; they tick it in the 3D view."
)


PARAMETERS_NOTE = (
    " Make the main sizes adjustable: set_parameters, then formulas instead of numbers"
    " ('length - 2 * margin'). Choose 3 to 8 per part yourself and tell the user which."
)


ELECTRONICS_NOTE = (
    " Electronics: set_circuit declares components and pins, connect_pins the wires, check_circuit"
    " verifies; do it before the user buys. The user sees the diagram in the 3D view, with the"
    " modelled boards if the pins have `at`. Never call a wiring safe: tell what was checked, what"
    " could not be, and the risks (lithium batteries, polarity, blocked motors). No mains voltage,"
    " no medical or safety equipment."
)


def take_moves(tb: CadToolbox, viewer: ViewerClient, files: FileTools | None) -> None:
    """Moves made by the user in the 3D view, put in the model and told at the next call; and
    motions they play there, checked for collisions."""
    asked = viewer.asked()
    moves = asked.get("moves")
    if moves and viewer.apply_moves(tb, moves):
        for name, values in moves.items():
            viewer.by_hand[name] = {**viewer.by_hand.get(name, {}), **values}
        if files is not None:
            files.autosave()
    values = asked.get("set")
    if values and viewer.apply_values(tb, values):
        viewer.by_hand["parameters"] = {**viewer.by_hand.get("parameters", {}), **values}
        if files is not None:
            files.autosave()
    for one in asked.get("config") or []:
        if isinstance(one, dict) and {*one} & {"save", "remove"} and viewer.apply_config(tb, one):
            viewer.by_hand["configurations"] = {**viewer.by_hand.get("configurations", {}),
                                                **{v: k for k, v in one.items()}}  # fmt: skip
            if files is not None:
                files.autosave()
    if told := viewer.apply_lists(tb, asked.get("lists") or []):
        viewer.by_hand["checklists"] = [*viewer.by_hand.get("checklists", []), *told]
        if files is not None:
            files.autosave()
    if check := asked.get("check"):
        viewer.answer_check(tb, check)


def build_server(
    toolbox: CadToolbox | None = None,
    viewer: ViewerClient | None = None,
    output: Path | None = None,
) -> Server:
    tb = toolbox or CadToolbox()
    files = FileTools(tb, output) if output is not None else None
    if files:
        files.viewer = viewer
    notes = VIEWER_NOTE.format(url=viewer.link) if viewer else ""
    notes += FILES_NOTE if files else ""
    notes += RELATIONS_NOTE if tb.relations else ""
    notes += ASSEMBLY_NOTE if tb.assembly else ""
    notes += PARAMETERS_NOTE if tb.parameters else ""
    notes += ELECTRONICS_NOTE if tb.electronics else ""

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(name=t.name, description=t.description, input_schema=t.shown or t.schema)
                for t in tb.tools.values()
            ]
        )

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        if viewer is not None and (tb.assembly or tb.parameters):
            take_moves(tb, viewer, files)  # the latest, before the tool reads the model
        result = tb.call(params.name, dict(params.arguments or {}))
        if viewer is not None and viewer.by_hand:
            result["moved_by_user"] = viewer.by_hand  # in the 3D view, since the last call
            viewer.by_hand = {}
        if files is not None:
            files.autosave()
        if viewer is not None:
            viewer.update(tb, params.name)
        content: list[Any] = [types.TextContent(type="text", text=json.dumps(result))]
        for view in result.get("views", []) if result.get("ok") else []:
            content.append(types.TextContent(type="text", text=f"Image: {view['description']}"))
            data = base64.b64encode(Path(view["file"]).read_bytes()).decode()
            content.append(types.ImageContent(type="image", data=data, mime_type="image/png"))
        return types.CallToolResult(content=content, is_error=not result.get("ok", False))

    @asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        async def follow_the_page() -> None:
            while True:  # in the same loop as the tools: never at the same time as one
                await anyio.sleep(0.3)
                viewer.still_here(tb)
                if viewer.follows:
                    take_moves(tb, viewer, files)

        if viewer is None:
            yield
            return
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(follow_the_page)
            try:
                yield
            finally:
                viewer.close()
                tasks.cancel_scope.cancel()

    return Server(
        "ingeniforge",
        lifespan=lifespan,
        version="0.1.0",
        instructions=INSTRUCTIONS + notes,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=Path, default=None, help="where renders are written")
    ap.add_argument("--names", action="store_true", help="stable names and relations (variant B5)")
    ap.add_argument(
        "--no-relations",
        action="store_true",
        help="with --names: without `at` and sketch `constraints` (B4 instead of B5)",
    )
    ap.add_argument("--electronics", action="store_true", help="with --names: wiring tools")
    ap.add_argument("--viewer", action="store_true", help="live 3D view in a local web page")
    ap.add_argument(
        "--output",
        type=Path,
        default=os.environ.get("INGENIFORGE_OUTPUT") or None,
        help="folder for exports and saves; adds the tools that write them",
    )
    args = ap.parse_args(argv)
    viewer = ViewerClient() if args.viewer or enabled_by_env() else None
    if viewer is not None:
        viewer.start()
    server = build_server(
        CadToolbox(
            workdir=args.workdir,
            named=args.names,
            assembly=args.names,
            relations=args.names and not args.no_relations,
            parameters=args.names,
            electronics=args.names and args.electronics,
        ),
        viewer,
        args.output,
    )

    async def run() -> None:
        from mcp.server.stdio import stdio_server

        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(run)


if __name__ == "__main__":
    main()
