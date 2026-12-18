"""The `ingeniforge` command.

ingeniforge setup FOLDER   make a folder to open in Claude (Code tab) or Codex, with the tools ready
ingeniforge check FOLDER   start the tools as these applications do, and try them
ingeniforge view           open the 3D view
ingeniforge serve          the MCP server itself, started by the applications

`setup` writes in this folder only: never in the settings of Claude or Codex. It can be run again,
after an update or if the folder moved; what the user wrote is kept.
"""

from __future__ import annotations

import argparse
import json
import locale
import os
import re
import shutil
import sys
import tomllib
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

NAME = "ingeniforge"
GUIDES = ("design-object", "concevoir")
OLD_NAME = "cadagent"  # before 2026-12-17: `setup` replaces it in the folders made then
TABLE = re.compile(rf"^\[mcp_servers\.(?:{NAME}|{OLD_NAME})\]\n(?:(?!\[).*(?:\n|\Z))*", re.M)


def command(folder: Path) -> tuple[str, list[str]]:
    """How the applications start the server. The Python of this installation by its full path: an
    application opened from the desktop does not know the PATH of the terminal."""
    return sys.executable, ["-m", "ingeniforge.cli", "serve", "--output", str(folder)]


def user_language() -> str:
    name = os.environ.get("LC_ALL") or os.environ.get("LANG") or locale.getlocale()[0] or ""
    return "fr" if name.lower().startswith("fr") else "en"


def for_claude(path: Path, folder: Path) -> str:
    """.mcp.json with our server, the others kept."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict) or not isinstance(data.setdefault("mcpServers", {}), dict):
        raise ValueError("not a list of MCP servers")
    data["mcpServers"].pop(OLD_NAME, None)
    program, args = command(folder)
    data["mcpServers"][NAME] = {"command": program, "args": args}
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def for_codex(path: Path, folder: Path) -> str:
    """.codex/config.toml with our server, the rest kept."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    tomllib.loads(text)
    program, args = command(folder)
    quoted = [json.dumps(a, ensure_ascii=False) for a in (program, *args)]  # a TOML string too
    ours = (
        f"[mcp_servers.{NAME}]\ncommand = {quoted[0]}\nargs = [{', '.join(quoted[1:])}]\n"
        "startup_timeout_sec = 120\ntool_timeout_sec = 600\n"  # 10 and 60 are short for a kernel
    )
    if TABLE.search(text):
        text = TABLE.sub(lambda _: ours + "\n", text, count=1).rstrip() + "\n"
    else:
        text = f"{text.rstrip()}\n\n{ours}".lstrip()
    tomllib.loads(text)
    return text


def setup(folder: Path, language: str) -> list[str]:
    """Fill the folder. Returns what was done, one line for each file."""
    folder = folder.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    said = []

    def put(path: Path, text: str, replace: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        place = path.relative_to(folder).as_posix()
        if not path.exists():
            said.append(f"written: {place}")
        elif path.read_text(encoding="utf-8") == text:
            return
        elif not replace:
            said.append(f"kept as it is: {place}")
            return
        else:
            old = next(p for n in range(1, 1000)
                       if not (p := path.with_name(f"{path.name}.old{n}")).exists())  # fmt: skip
            old.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            said.append(f"updated: {place} (before: {old.name})")
        path.write_text(text, encoding="utf-8")

    plans = []
    for place, make in ((".mcp.json", for_claude), (".codex/config.toml", for_codex)):
        try:
            plans.append((folder / place, make(folder / place, folder)))
        except ValueError as e:  # both formats: nothing is written if one cannot be read
            raise SystemExit(f"{folder / place} cannot be read ({e}). Correct it, then try again.")\
                from e  # fmt: skip
    for path, text in plans:
        put(path, text)
    texts = files("ingeniforge.guides")
    for guide in GUIDES:
        text = (texts / guide / "SKILL.md").read_text(encoding="utf-8")
        for place in (".claude/skills", ".agents/skills"):
            put(folder / place / guide / "SKILL.md", text)
    text = (texts / f"folder_{language}.md").read_text(encoding="utf-8")
    for name in ("CLAUDE.md", "AGENTS.md"):
        path = folder / name
        mine = path.read_text(encoding="utf-8") if path.exists() else ""
        if f"`{OLD_NAME}`" in mine:  # the rest of it is the user's
            put(path, mine.replace(f"`{OLD_NAME}`", f"`{NAME}`"))
        else:
            put(path, text, replace=False)
    if not (folder / "saves").exists():  # a new folder: something to open at once
        for example in sorted(files("ingeniforge.examples").iterdir(), key=lambda f: f.name):
            if example.name.endswith(".json"):
                put(folder / "saves" / example.name, example.read_text(encoding="utf-8"))
    for name in ("imports", "exports"):
        (folder / name).mkdir(exist_ok=True)
    return said


def check(folder: Path) -> list[str]:
    """Start the server as written in the folder, and use it: a part, a picture, a file."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    folder = folder.expanduser().resolve()
    try:
        ours = json.loads((folder / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"][NAME]
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"{folder} is not ready. Run first: {NAME} setup {folder}") from e
    said = []
    apart = folder / ".installation_check"  # nothing of it stays with the models of the user
    started = [str(apart) if a == str(folder) else a for a in ours["args"]]

    async def run() -> None:
        # nothing shown in the 3D view of the user
        server = StdioServerParameters(
            command=ours["command"],
            args=[*started, "--no-viewer"],
            cwd=folder,
            env={**os.environ},
        )
        async with stdio_client(server) as pipes, ClientSession(*pipes) as client:
            await client.initialize()
            tools = (await client.list_tools()).tools
            said.append(f"the server starts: {len(tools)} tools")
            for what, tool, args in (
                ("a part is built", "extrude_rectangle", {"part": "check", "mode": "new",
                 "name": "box", "base_center": [0, 0, 0], "direction": "+Z", "distance": 5,
                 "size": {"x": 20, "y": 10}}),
                ("a file is written", "export_model", {"name": "check", "formats": ["step", "3mf"],
                                                       "overwrite": True}),
                ("a picture is drawn", "render", {}),
            ):  # fmt: skip
                r = await client.call_tool(tool, args)
                text = " ".join(getattr(c, "text", "") for c in r.content)
                failed = r.is_error or '"ok":false' in text.replace(" ", "")
                said.append(f"FAILED: {what}: {text[:600]}" if failed else what)

    try:
        anyio.run(run)
    finally:
        shutil.rmtree(apart, ignore_errors=True)
    return said


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(
        prog=NAME, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", action="version", version=f"{NAME} {version(NAME)}")
    sub = ap.add_subparsers(dest="do", required=True, metavar="setup | check | view | serve")
    p = sub.add_parser("setup")
    p.add_argument("folder", type=Path)
    p.add_argument("--language", choices=("en", "fr"), default=user_language(),
                   help="of the instructions (default: the one of the computer)")  # fmt: skip
    p = sub.add_parser("check")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("view")
    p = sub.add_parser("serve")
    p.add_argument("--output", type=Path, required=True, help="folder of the user")
    p.add_argument("--no-viewer", action="store_true", help="without the 3D view")
    args = ap.parse_args(argv)
    if args.do == "serve":
        from ingeniforge.mcp_server.server import main as serve

        viewer = [] if args.no_viewer else ["--viewer"]
        serve(["--names", "--electronics", "--output", str(args.output), *viewer])
    elif args.do == "view":
        from ingeniforge.viewer.server import main as view

        view(["--open"])
    elif args.do == "setup":
        for line in setup(args.folder, args.language):
            print(line)
        where = args.folder.expanduser().resolve()
        print(f"\nReady. Open this folder in Claude (Code tab) or in Codex: {where}")
        print(
            f"To check the installation: {NAME} check {json.dumps(str(where), ensure_ascii=False)}"
        )
    else:
        lines = check(args.folder)
        for line in lines:
            print(line)
        if any(x.startswith("FAILED") for x in lines):
            raise SystemExit(1)
        print("Everything works.")


if __name__ == "__main__":
    main()
