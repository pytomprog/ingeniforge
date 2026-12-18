<h1 align="center"><img src="docs/images/banner.png" alt="IngeniForge: from idea to reality" width="100%"></h1>

*[Version française](README.fr.md)*

**Describe an object to an AI, and get a real one: 3D parts to print or cut, a list of what to buy, the wiring, and how to assemble it.**

IngeniForge gives Claude or Codex the tools of a real CAD program. The AI does not guess the geometry: it asks for a box, a hole, a hinge, and the
CAD kernel ([build123d](https://github.com/gumyr/build123d) / OpenCascade) computes them, checks them and answers. You watch the model grow in a
3D view, change it with the mouse, and talk.

![A small robot in the 3D view: parts, notes, materials](docs/images/robot.png)

- **Parts** that stay editable: "make the base 120 mm long", and the holes follow.
- **Assemblies that move**: hinges, sliders, gears, with collisions detected.
- **Real projects**: bought components, list of materials, colours, checklists.
- **Electronics**: wiring diagram, checks of voltages and currents, wires at their real length in the 3D model.
- **Files for making it**: STL and 3MF (parts laid flat), STEP, DXF, wiring sheet to print.

| The wiring diagram of this robot | A mechanism that moves |
|---|---|
| ![Wiring diagram](docs/images/wiring.png) | ![Crank and slider](docs/images/crank.png) |

> This is a first version: it makes mistakes. It does not compute strength, and it never proves that a circuit is safe. Check before you make,
> buy or power anything.

> Tried in real conversations with Claude on Linux. Codex should work: its connection to the server is tested, but no real conversation has been
> tried yet. The same goes for Claude on Windows and macOS. Tell us how it goes.

## Install

You need Linux, Windows or macOS, about 2 GB of disk, and [Claude](https://claude.com/download) (Code tab, or Claude Code) or
[Codex](https://developers.openai.com/codex).

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python programs. Then open a new terminal.
2. Install IngeniForge:

   ```bash
   uv tool install --python 3.12 git+https://github.com/pytomprog/ingeniforge
   uv tool update-shell
   ```
3. In a new terminal, make a folder for your designs, and check that everything works:

   ```bash
   ingeniforge setup my-designs
   ingeniforge check my-designs
   ```

`setup` writes only in this folder. It changes none of the settings of Claude or Codex.

## Use

1. Open the folder `my-designs` in Claude (Code tab) or Codex. Accept it as a trusted folder, and accept the `ingeniforge` server: both ask the first
   time.
2. Say what you want:
   - one part: *"A 80 × 50 × 8 mm plate with a 12 mm hole in the middle and rounded corners."*
   - a whole object: *"I would like to design a small robot that follows a line."* You will be asked a few questions, then shown two or three
     mock-ups to choose from. To start this guide yourself: `/design-object` in Claude, `$design-object` in Codex.
   - an example to begin with: *"Open example_robot."* There are three: `example_bracket` (one part with sliders), `example_crank` (a mechanism)
     and `example_robot` (64 pieces, with its wiring).
3. The 3D view opens at `http://127.0.0.1:8765`, on your computer only. Click a face to copy its name and use it in your request.

Your files are in the folder: models in `saves/`, files to print in `exports/`, complete objects in `projects/`. Put the STEP files of bought
parts in `imports/`.

## Update, remove

```bash
uv tool upgrade ingeniforge
ingeniforge setup my-designs
uv tool uninstall ingeniforge
```

Run `setup` again after an update, or if you move the folder. What you wrote is kept.

## If something goes wrong

- `ingeniforge check my-designs` tells which step fails.
- *"This computer cannot draw images"*: the graphics driver has no OpenGL. Everything else works, but the AI cannot look at pictures of the part.
- The 3D view does not open: run `ingeniforge view`.

## More

Working on the code: [docs/development.md](docs/development.md). Licence: [Apache 2.0](LICENSE).
