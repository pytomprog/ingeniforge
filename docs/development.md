# Working on IngeniForge

To use it, see the [README](../README.md). This page is for people who change the code.

## Start

```bash
uv sync
uv run pytest -q -n auto --dist worksteal -m "not slow"   # while you work
uv run pytest -q -n auto --dist worksteal                 # everything, before a pull request
uv run ruff check . && uv run ruff format .
uv run ingeniforge setup my-designs                       # a folder that uses this copy of the code
```

## How it is made

A language model is poor at geometry and good at intentions. So it never writes CAD code and never computes a position that the kernel can
compute: it calls typed tools, and reads the state of the model as text.

| Folder | What it holds |
|---|---|
| `src/ingeniforge/kernel/` | session, measures, report of the state, pictures, slivers and near misses |
| `src/ingeniforge/naming/` | names of faces and edges that survive changes (`base.top`, `base.top/bore.side`) |
| `src/ingeniforge/mcp_server/` | the tools, relations, history, assembly, parameters, electronics, MCP server |
| `src/ingeniforge/viewer/` | the live 3D view: one page without any library, and its small local server |
| `src/ingeniforge/guides/` | the guided mode, in English and in French |
| `src/ingeniforge/examples/` | models put in every new folder |

## Rules

- **Generic tools.** A box, a hole, a joint; never a `make_bracket`.
- Millimetres, degrees, one global frame, Z up.
- **Every call is atomic.** An error restores the state, and says the cause and what to do.
- **A tool never answers "ok" when it did nothing.**
- The whole model is a list of steps that can be edited. Relations are kept and computed again after each change.
- No GPL dependency.
- What the user reads exists in English and French: `mcp_server/words.py`, `WORDS` in `viewer/page.html`, and the two guides, changed together.
- The 3D view listens on this computer only (`127.0.0.1`).
- A test that takes more than about 5 seconds carries `@pytest.mark.slow`.

## Try the server by hand

```bash
uv run ingeniforge serve --output my-designs
```

It speaks MCP on its standard input and output. Claude and Codex start it themselves from the files that `setup` writes.
