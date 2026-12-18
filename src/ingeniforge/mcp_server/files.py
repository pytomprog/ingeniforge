"""Files for manual tests: export parts, save and reload a model that can still be edited.

Not part of the toolbox used by the evaluation: the MCP server adds these tools only when it
is given an output folder (--output DIR or INGENIFORGE_OUTPUT). Everything is written in
DIR/exports and DIR/saves, under a checked file name, and nothing is replaced unless asked.

A save is the list of tool calls (JSON). Loading replays them, so every step stays editable,
then compares the rebuilt parts with the measures noted in the file. The model is also saved
after each change, in one `auto_<date>_<time>` file per model.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
from build123d import (
    Color,
    Compound,
    ExportDXF,
    GeomType,
    Mesher,
    Plane,
    Pos,
    Shape,
    Unit,
    export_gltf,
    export_step,
    export_stl,
)
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

from ingeniforge.kernel.cached import faces_of
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import bbox, summary
from ingeniforge.mcp_server.appearance import good_look, rgb
from ingeniforge.mcp_server.checklists import good_lists
from ingeniforge.mcp_server.circuit import EMPTY, checked_circuit
from ingeniforge.mcp_server.editing import Call
from ingeniforge.mcp_server.formulas import as_text
from ingeniforge.mcp_server.history import HISTORY_TOOLS
from ingeniforge.mcp_server.imports import ImportTools
from ingeniforge.mcp_server.surroundings import good_configurations
from ingeniforge.mcp_server.tools import PART, CadToolbox
from ingeniforge.mcp_server.words import LANGUAGE

FORMATS = ("step", "stl", "3mf", "glb")
CUT = "dxf"  # the outline of a flat part, to cut it
TABLE = "csv"  # the list of materials
WIRING = {"svg": "svg", "html": "html", "wires": "csv"}  # formats of the wiring: extension
FILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,59}")
KIND = "ingeniforge-save"
KINDS = (KIND, "cadagent-save")  # the name before 2026-12-17: its saves are still read
MAX_SAVE = 20 * 1024 * 1024
NAME = {"type": "string", "description": "File name without folder or extension, e.g. 'bracket'."}
FOLDER = {"type": "string", "description": "Where, under the working folder, e.g."
          " 'projets/robot/fabrication' (default: exports)."}  # fmt: skip
OVERWRITE = {"type": "boolean", "description": "Replace an existing file (default false)."}


def checked_name(name: str) -> str:
    if not FILE_RE.fullmatch(name):
        raise CadError(
            f"Invalid file name {name!r}.",
            "Use letters, digits, '_' and '-' only, without folder or extension, e.g."
            " 'bracket_v2' (max 60 characters).",
        )
    return name


def checked_folder(root: Path, folder: str) -> Path:
    """A folder under `root`, never outside."""
    steps = [s for s in folder.strip().strip("/").split("/") if s]
    if not steps or len(steps) > 5 or not all(FILE_RE.fullmatch(s) for s in steps):
        raise CadError(f"Invalid folder {folder!r}.", "Under the working folder, with letters,"
                       " digits, '_' and '-' only: 'projets/robot/fabrication'.")  # fmt: skip
    path = root.joinpath(*steps)
    if not path.resolve().is_relative_to(root):  # through a link
        raise CadError(f"{folder!r} leads outside the working folder.")
    return path


def _copy(shape: Shape, label: str) -> Shape:
    """Writing a mesh or a label must not touch the model."""
    out = Shape.cast(BRepBuilderAPI_Copy(shape.wrapped, True, False).Shape())
    out.label = label
    return out


def _beyond(shape: Shape, ends: np.ndarray, at: Any, out: Any) -> float:
    """How far the shape goes past this plane. ends: its vertices, looked at first."""
    far = float(((ends - np.array(tuple(at))) @ np.array(tuple(out))).max())
    if far > 0.01:
        return far
    return Plane(at, z_dir=out).to_local_coords(shape).bounding_box().max.Z


def _write_3mf(shapes: list[Shape], path: Path, fine: float) -> None:
    mesher = Mesher()
    for s in shapes:
        mesher.add_shape(s, linear_deflection=fine, angular_deflection=0.1, part_number=s.label)
    mesher.write(path.with_suffix(".3mf") if path.suffix != ".3mf" else path)


def _write(path: Path, write: Any) -> None:
    """Through a temporary file: a failed write leaves no broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}_{path.name}")
    try:
        if write(tmp) is False or not tmp.exists():
            raise CadError(f"Could not write {path.name}.", "Try another format.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class FileTools:
    """Adds export_model, save_model, load_model, list_files and name_project to one toolbox."""

    def __init__(self, tb: CadToolbox, folder: Path):
        self.tb = tb
        self.folder = Path(folder).expanduser().resolve()
        self.exports, self.saves = self.folder / "exports", self.folder / "saves"
        self._auto: Path | None = None
        self._auto_state: Any = None
        self._auto_name = ""  # project in the name of this file
        self._kept: list[Any] = []  # records of the last save: their ids are not reused
        self.viewer: Any = None  # set by the server
        self._register()
        self.imports = ImportTools(tb, self.folder / "imports", self.saves / "imported")
        with suppress(OSError):  # so that the user sees where to put the files
            self.imports.imports.mkdir(parents=True, exist_ok=True)

    def _register(self) -> None:
        a = self.tb._add
        formats = [
            *FORMATS,
            CUT,
            *([TABLE] if self.tb.assembly else []),
            *(WIRING if self.tb.electronics else []),
        ]
        a("export_model",
          f"Write the model to files for other software, in {self.exports}. STEP: exact geometry"
          " (CAD), in mm; 3MF and STL: mesh (3D printing), in mm, and 3MF keeps the unit; GLB:"
          " mesh for 3D viewers, in metres and"
          " Y up as the format requires. All parts go in one file unless `part` is given. Not"
          " editable afterwards: use save_model to continue later. DXF: the outline of one flat"
          " `part`, for a laser cutter or a router."
          + (" CSV: the list of materials (set_materials), for a spreadsheet."
             if self.tb.assembly else "")
          + (" The wiring, refused while check_circuit finds errors: 'html', a page to print with"
             " the diagram, the wires to tick and what was not checked; 'svg', the diagram alone;"
             " 'wires', the list for a spreadsheet." if self.tb.electronics else "")
          + (" assembly=true writes the instances at their place instead of the parts of the"
             " workshop." if self.tb.assembly else ""),
          {"name": NAME, "folder": FOLDER,
           **({"assembly": {"type": "boolean"}} if self.tb.assembly else {}),
           "part": {**PART, "description": "Only this part (default: all). A variant is"
                    " written as in get_assembly: 'rail[length=300]'."},
           "formats": {"type": "array", "minItems": 1,
                       "items": {"type": "string", "enum": formats},
                       "description": "Default ['step', 'stl']."},
           "lay_on": {"type": "string", "description": "To print one `part`: turned so that this"
                      " face lies on the bed, at Z 0, around the origin. A face of the part, or"
                      " 'auto': the widest flat side it can stand on. Think of the overhangs and of"
                      " the layers: the best side is not always the widest."},
           **({"language": LANGUAGE} if self.tb.assembly else {}),
           "overwrite": OVERWRITE},
          ["name"], self.t_export)  # fmt: skip
        a("save_model",
          f"Save the whole model with its steps, in {self.saves}, to continue in another"
          " session with load_model. (The model is also saved by itself after each change.)",
          {"name": NAME, "overwrite": OVERWRITE, "keep_in_view": {"type": "boolean", "description":
              "Also keep this version in the list of the 3D view, with its explanations, so that"
              " the user compares proposals."}}, ["name"], self.t_save)  # fmt: skip
        a("load_model",
          "Rebuild a saved model by replaying its steps; they stay editable with edit_step."
          " Names of the saves: list_files.",
          {"name": NAME, "replace": {"type": "boolean", "description":
                                     "Discard the current model first (default false)."}},
          ["name"], self.t_load, True)  # fmt: skip
        a("name_project",
          "Name what this conversation makes, e.g. 'robot arm'. The name is shown in the 3D view,"
          " where the user picks the model to look at, and put in the names of the automatic"
          " saves. Call it again to rename.",
          {"name": {"type": "string", "description": "A few words, max 40 characters."}},
          ["name"], self.t_name_project)  # fmt: skip
        a("list_files",
          "List the saved models, newest first, the exported files, and the files that can be"
          " imported.", {}, [], self.t_list)  # fmt: skip

    # ---- export ----
    def t_export(self, name: str, part: str | None = None, formats: list[str] | None = None,
                 overwrite: bool = False, assembly: bool = False,
                 folder: str | None = None, lay_on: str | None = None,
                 language: str = "en") -> dict:  # fmt: skip
        checked_name(name)
        if lay_on and (not part or assembly or {*(formats or ())} - {*FORMATS}):
            raise CadError("`lay_on` turns one part, for a 3D printer.",
                           "Give `part`, and formats among '3mf', 'stl', 'step'.")  # fmt: skip
        where = checked_folder(self.folder, folder) if folder else self.exports
        if formats and CUT in formats:
            return self._export_outline(name, where, part, formats, overwrite)
        if formats and TABLE in formats:
            return self._export_table(name, where, formats, overwrite, language)
        if formats and {*formats} & {*WIRING}:
            return self._export_wiring(name, where, formats, overwrite, language)
        session = self.tb.session
        if part and part not in session.names and self.tb.assembly:
            self.tb._assembly()  # makes the variants, as 'rail[length=300]'
        parts = [part] if part else [p for p in session.names if not self.tb._is_around(p)]
        placed: dict[str, Shape] = {}
        paint = self._painter()
        if assembly:
            if part:
                raise CadError("Give either 'part' or 'assembly', not both.")
            leaves = {p.name: list(self.tb._leaves(p).values()) for p in self.tb._assembly()}
            made = [p for p in self.tb._assembly() if not self.tb._only_around(p)]
            for n, bodies in self.tb._instance_bodies(made).items():
                copies = [_copy(s, p) for p, s in bodies.items()]
                for c, q in zip(copies, leaves[n], strict=True):
                    c.color = paint(q.part, q.name)
                placed[n] = copies[0] if len(copies) == 1 else Compound(children=copies)
                placed[n].label = n
            if not placed:
                raise CadError("The assembly is empty.", "Place the parts with add_instance.")
            parts = list(placed)
        if not parts:
            raise CadError("Nothing to export: the model is empty.", "Create a part first.")
        paths = {f: where / f"{name}.{f}" for f in dict.fromkeys(formats or FORMATS[:2])}
        self._free(list(paths.values()), overwrite)
        shapes = [placed[p] if placed else _copy(self.tb._shape(p), p) for p in parts]
        if not placed:
            for s, p in zip(shapes, parts, strict=True):
                s.color = paint(p.partition("[")[0], None)
        shape = shapes[0] if len(shapes) == 1 else Compound(label=name, children=shapes)
        laid = {}
        if lay_on:
            color, (shape, laid) = shape.color, self._laid(shape, part, lay_on)
            shape.color, shape.label = color, part
        size = shape.bounding_box().diagonal
        fine = min(max(size * 1e-4, 1e-3), 0.05)
        for f, path in paths.items():
            if f == "step":
                _write(path, lambda p: export_step(shape, p))
            elif f == "stl":
                _write(path, lambda p: export_stl(shape, p, tolerance=fine, angular_tolerance=0.1))
            elif f == "3mf":
                _write(path, lambda p: _write_3mf(shapes if len(shapes) > 1 else [shape], p, fine))
            else:
                _write(path, lambda p: export_gltf(
                    shape, p, binary=True, linear_deflection=fine, angular_deflection=0.1
                ))  # fmt: skip
        return {
            "instances" if placed else "parts": parts,
            "files": [str(p) for p in paths.values()],
            **laid,
            **({"left_out": f"surroundings: {self.tb._around}"}
               if self.tb._around and not part else {}),
        }  # fmt: skip

    def _laid(self, shape: Shape, part: str, face: str) -> tuple[Shape, dict[str, Any]]:
        """The part as it lies on the bed of the printer, on this face."""
        faces = faces_of(shape)
        names = self.tb._names(part).face_names if self.tb.named else [
            f"F{i}" for i in range(len(faces))]  # fmt: skip
        ends = np.array([tuple(v) for v in shape.vertices()] or [(0.0, 0.0, 0.0)])
        sides = []  # (area lying, name, plane): flat sides with the whole part above
        for name, f in zip(names, faces, strict=True):
            if f.geom_type != GeomType.PLANE:
                continue
            at, out = f.center(), f.normal_at()
            if _beyond(shape, ends, at, out) < 0.01:
                sides.append((f.area, name, at, out))
        total = [sum(a for a, _, at, out in sides if out.dot(o) > 0.9999 and abs((at - c).dot(o))
                     < 0.01) for _, _, c, o in sides]  # fmt: skip
        order = sorted(range(len(sides)), key=lambda k: (-round(total[k], 2), -sides[k][0]))
        if not sides:
            raise CadError(f"{part!r} has no flat side to lie on.", "Export it without `lay_on`.")
        good = [sides[k][1] for k in order]
        short = face.removeprefix(f"{part}:")
        if face != "auto" and short not in good:
            what = "is not a face of it" if short not in names else (
                "is not flat, or something stands out beyond it")  # fmt: skip
            raise CadError(f"{part!r} cannot lie on {face!r}: it {what}.", f"Sides: {good[:12]}.")
        k = order[0] if face == "auto" else order[good.index(short)]
        _, name, at, out = sides[k]
        turned = Plane(at, z_dir=-out).to_local_coords(shape)
        box = turned.bounding_box()
        turned = Pos(-box.center().X, -box.center().Y, -box.min.Z) * turned
        return turned, {"laid_on": name, "area_on_the_bed": round(total[k], 1),
                        "size": [round(x, 2) for x in box.size]}  # fmt: skip

    def _painter(self) -> Any:
        """Colour of a part or instance in the file; none at all if nobody chose colours."""
        tb = self.tb
        now = tb._appearance() if tb.assembly and (tb._looks or tb._materials) else None

        def paint(part: str, instance: str | None) -> Color | None:
            if now is None:
                return None
            look = now["instances"].get(instance) or now["parts"][part]
            return Color(*rgb(look), look.get("opacity", 1))

        return paint

    def _export_outline(self, name: str, where: Path, part: str | None, formats: list[str],
                        overwrite: bool) -> dict:  # fmt: skip
        if set(formats) != {CUT} or not part:
            raise CadError("A DXF holds the outline of one part, alone.",
                           "Give `part` and formats ['dxf'].")  # fmt: skip
        shape = self.tb._shape(part)
        flat = [f for f in shape.faces() if f.geom_type == GeomType.PLANE]
        for face in sorted(flat, key=lambda f: -f.area)[:12]:  # the same outline all the way
            thick = shape.volume / face.area
            height = Plane(face).to_local_coords(shape).bounding_box().size.Z
            if abs(height - thick) < 1e-3 * thick + 1e-4:
                break
        else:
            raise CadError(
                f"{part!r} is not a plate of constant thickness: it cannot be cut flat.",
                "Make what stands out of the plate, the pockets and the rounded edges separate"
                " parts or leave them out, then export again.",
            )
        path = where / f"{name}.dxf"
        self._free([path], overwrite)
        drawing = ExportDXF(unit=Unit.MM)
        drawing.add_shape(Plane(face).to_local_coords(face))
        _write(path, lambda p: drawing.write(str(p)))
        return {"part": part, "thickness": round(thick, 3), "files": [str(path)]}

    def _export_table(self, name: str, where: Path, formats: list[str], overwrite: bool,
                      language: str) -> dict:  # fmt: skip
        if set(formats) != {TABLE}:
            raise CadError("The table is written alone.", "Make one call for 'csv', and another for"
                           " the shapes.")  # fmt: skip
        if not self.tb._materials:
            raise CadError("The list of materials is empty.", "Fill it with set_materials.")
        path, text = where / f"{name}.csv", self.tb._materials_csv(language)
        self._free([path], overwrite)
        _write(path, lambda p: p.write_text(text, encoding="utf-8"))
        return {"lines": len(self.tb._materials), "files": [str(path)]}

    def _export_wiring(self, name: str, where: Path, formats: list[str], overwrite: bool,
                       language: str) -> dict:  # fmt: skip
        if not {*formats} <= {*WIRING}:
            raise CadError("The wiring is written alone.", f"One call for {list(WIRING)}, and"
                           " another for the other formats.")  # fmt: skip
        tb = self.tb
        write = {"svg": lambda: tb._wiring_to_export(language)["svg"],
                 "html": lambda: tb._wiring_html(language),
                 "wires": lambda: tb._wires_csv(language)}  # fmt: skip
        texts = {where / f"{name}.{WIRING[f]}": write[f]() for f in dict.fromkeys(formats)}
        self._free(list(texts), overwrite)
        for path, text in texts.items():
            _write(path, lambda p, text=text: p.write_text(text, encoding="utf-8"))
        unsure = tb._wiring_to_export()["to_check"]
        return {"files": [str(p) for p in texts], **({"not_verified": unsure} if unsure else {})}

    @staticmethod
    def _free(paths: list[Path], overwrite: bool) -> None:
        taken = [p.name for p in paths if p.exists()]
        if taken and not overwrite:
            raise CadError(
                f"Already there: {taken}. Nothing was written.",
                "Choose another name, or pass overwrite=true if the user wants to replace it.",
            )

    # ---- save and load ----
    def _content(self) -> str:
        session, calls = self.tb.session, self.tb._live_calls()
        missing = [r.step for r in session.history if r.step not in calls]
        if missing:
            raise CadError(f"Steps {missing} cannot be saved: they did not come from a tool.")

        def row(c: Call) -> dict[str, Any]:
            return {
                "tool": c.tool,
                "args": as_text(c.args),
                "feature": c.feature,
                "filled": c.filled,
            }

        steps = [row(c) for _, c in sorted(calls.items())]
        waiting = [row(c) for _, c in self.tb._waiting_calls()]
        parts = {
            p: {"volume": summary(session.get(p))["volume"], "bbox": bbox(session.get(p))}
            for p in session.names
        }
        params = self.tb._params
        head = {"kind": KIND, "version": 2 if params else 1, "units": "mm", "named": self.tb.named}
        head |= {"parameters": params} if params else {}
        head |= {"materials": self.tb._materials} if self.tb._materials else {}
        head |= {"about": self.tb._about} if self.tb._about else {}
        head |= {"looks": self.tb._looks} if self.tb._looks else {}
        head |= {"accepted": self.tb._accepted} if self.tb._accepted else {}
        head |= {"surroundings": self.tb._around} if self.tb._around else {}
        head |= {"configurations": self.tb._configs} if self.tb._configs else {}
        head |= {"checklists": self.tb._lists} if self.tb._lists else {}
        head |= {"circuit": self.tb._circuit} if self.tb._circuit["components"] else {}
        head |= {"project": self.tb.project} if self.tb.project else {}
        if self.tb._pose:  # on which side the loops are
            head["pose"] = [[*k, *v] for k, v in self.tb._pose.items()]
        return json.dumps({**head, "steps": steps, "waiting": waiting, "parts": parts}, indent=1)

    def t_save(self, name: str, overwrite: bool = False, keep_in_view: bool = False) -> dict:
        path = self.saves / f"{checked_name(name)}.json"
        wired = self.tb._circuit["components"]
        if not self.tb.session.history and not self.tb._waiting and not wired:
            raise CadError("Nothing to save: the model is empty.", "Create a part first.")
        self._free([path], overwrite)
        self.tb.project = self.tb.project or name
        text = self._content()
        _write(path, lambda p: p.write_text(text, encoding="utf-8"))
        seen = {}
        if keep_in_view:
            done = self.viewer is not None and self.viewer.pin(self.tb, name)
            seen = {"kept_in_view": bool(done)}
        return {"file": str(path), "name": name, **seen, "steps": len(self.tb.session.history),
                "waiting_steps": len(self.tb._waiting)}  # fmt: skip

    def t_name_project(self, name: str) -> dict:
        name = " ".join(name.split())
        if not name or len(name) > 40 or not name.isprintable():
            raise CadError("A project name has 1 to 40 characters.", "For example 'robot arm'.")
        self.tb.project = name
        return {"project": name}

    def autosave(self) -> None:
        """Called after each tool; a problem here must never disturb the tool."""
        try:
            history = [*self.tb.session.history, *(c for _, c in self.tb._waiting)]
            calls = list(self.tb._live_calls().values())  # a move by hand changes only these
            params = self.tb._params
            state = [id(r) for r in (*history, *calls, params)] + [
                len(self.tb._waiting),
                self.tb.project,
            ]
            words = [self.tb._materials, self.tb._about, self.tb._looks, self.tb._accepted]
            words += [self.tb._circuit, self.tb._around, self.tb._configs, self.tb._lists]
            history = history or ([self.tb._circuit] if self.tb._circuit["components"] else [])
            state = [*state, *(id(x) for x in words)]
            if not history:
                self._auto = None  # started again: keep the file of the previous model
            if not history or state == self._auto_state:
                return
            text, renamed = self._content(), None
            if self._auto is not None and self._auto_name != self.tb.project:
                renamed, self._auto = self._auto, None
            if self._auto is None:
                self._auto, self._auto_name = self._new_auto(), self.tb.project
            _write(self._auto, lambda p: p.write_text(text, encoding="utf-8"))
            if renamed is not None:  # the same model, now in the new file
                renamed.unlink(missing_ok=True)
            self._kept, self._auto_state = [*history, *calls, params, *words], state
        except Exception as e:
            print(f"ingeniforge autosave: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    def _new_auto(self) -> Path:
        plain = unicodedata.normalize("NFKD", self.tb.project).encode("ascii", "ignore").decode()
        plain = re.sub(r"[^A-Za-z0-9]+", "_", plain)[:30].strip("_")
        stem, k = time.strftime("auto_%Y%m%d_%H%M%S") + (f"_{plain}" if plain else ""), 1
        while (path := self.saves / f"{stem}{f'_{k}' if k > 1 else ''}.json").exists():
            k += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)  # two servers never share a file
        return path

    def _read(self, name: str) -> dict[str, Any]:
        path = self.saves / f"{checked_name(name)}.json"
        if not path.is_file():
            known = [s["name"] for s in self.t_list()["saves"]][:10]
            raise CadError(f"No save named {name!r}.", f"Latest saves: {known}.")
        bad = CadError(f"{path.name} is not a readable ingeniforge save.", "Load another one.")
        if path.stat().st_size > MAX_SAVE:
            raise bad
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ok = (
                data["kind"] in KINDS
                and data["version"] in (1, 2)
                and isinstance(data["steps"], list)
            )
            every = [*data["steps"], *data.setdefault("waiting", [])]
            circuit = data.setdefault("circuit", EMPTY)
            ok = ok and (bool(every) or bool(circuit["components"]))
            ok = ok and all(isinstance(s["args"], dict) for s in every)
            tools = {s["tool"] for s in every}
            ok = ok and isinstance(data["parts"], dict)
            ok = ok and isinstance(data.setdefault("parameters", {}), dict)
            for k in ("materials", "about", "looks", "accepted"):
                ok = ok and isinstance(data.setdefault(k, {}), dict)
            ok = ok and all(
                isinstance(m, dict) and "status" in m for m in data["materials"].values()
            )
            ok = ok and all(isinstance(x, list) for x in data["accepted"].values())
            ok = ok and all(good_look(x) for x in data["looks"].values())
            around = data.setdefault("surroundings", [])
            ok = ok and isinstance(around, list) and all(isinstance(p, str) for p in around)
            ok = ok and good_configurations(data.setdefault("configurations", {}))
            ok = ok and good_lists(data.setdefault("checklists", {}))
            checked_circuit(circuit)
        except (ValueError, KeyError, TypeError, AttributeError, CadError):
            raise bad from None
        allowed = {n for n, t in self.tb.tools.items() if t.mutates} - set(HISTORY_TOOLS)
        if not ok or tools - allowed:
            raise bad
        if data.get("named") != self.tb.named:
            raise CadError(f"{path.name} was saved {'with' if data.get('named') else 'without'}"
                           " stable names: this server works the other way.")  # fmt: skip
        return data

    def t_load(self, name: str, replace: bool = False) -> dict:
        tb = self.tb
        data = self._read(name)
        if (
            tb.session.history or tb._waiting or tb._params or tb._circuit["components"]
        ) and not replace:
            raise CadError(
                "The current model is not empty. Nothing was loaded.",
                "Pass replace=true if the user agrees to discard it (save_model keeps it).",
            )
        state = tb._freeze()
        k = 0
        try:
            tb.session.revert_to(0)
            tb._waiting, tb._floor, tb._params, tb._pose = [], 0, {}, {}
            if data["parameters"]:
                tb._params = tb._changed_params(data["parameters"])
                tb._value_of()
            tb._replaying = True  # the final state is described, not every step
            for k, s in enumerate(data["steps"], 1):  # noqa: B007 - k is used below
                tb._told = [tuple(x) for x in s.get("filled") or []]
                tb._run(s["tool"], s["args"], s.get("feature"))
        except Exception as e:
            tb._restore(state)
            cause = e.cause if isinstance(e, CadError) else f"{type(e).__name__}: {e}"
            raise CadError(
                f"{name} not loaded, the current model is unchanged: step {k} fails: {cause}",
                "The tools may have changed since this save. Load another one or rebuild.",
            ) from None
        finally:
            tb._replaying, tb._told = False, []
        tb._materials, tb._about = data["materials"], data["about"]
        tb._looks, tb._accepted = data["looks"], data["accepted"]
        tb._circuit = data["circuit"]
        tb._around, tb._configs = data["surroundings"], data["configurations"]
        tb._lists = data["checklists"]
        project = data.get("project") or ("" if name.startswith("auto_") else name)
        tb.project = (str(project) or tb.project)[:40]
        self._auto = None  # the file of the model just replaced stays as it is
        n = tb._floor = len(tb.session.history)
        if tb.parameters:
            for s in data["waiting"]:
                s["args"] = tb._with_numbers(s["tool"], s["args"])
        tb._waiting = [
            (n + k, Call(None, s["tool"], s["args"], s.get("feature"),
                         [tuple(x) for x in s.get("filled") or []]))
            for k, s in enumerate(data["waiting"], 1)
        ]  # fmt: skip
        with suppress(TypeError, ValueError):
            tb._pose = {(n, k): (float(a), float(b)) for n, k, a, b in data.get("pose", [])}
        return {
            "loaded": name,
            "step": len(tb.session.history),
            "parts": {p: tb._compact(tb.session.get(p)) for p in tb.session.names},
            "warnings": self._differences(data["parts"]),
        }

    def _differences(self, saved: dict[str, Any]) -> list[str]:
        session, out = self.tb.session, []
        if set(saved) != set(session.names):
            out.append(f"Parts differ from the save: {sorted(saved)} were saved.")
        for p in session.names:
            if p not in saved:
                continue
            shape, was = session.get(p), saved[p]
            volume, box = summary(shape)["volume"], bbox(shape)
            moved = max(abs(a - b) for k in ("min", "max")
                        for a, b in zip(box[k], was["bbox"][k], strict=True))  # fmt: skip
            if moved > 2e-3 or abs(volume - was["volume"]) > 1e-5 * abs(was["volume"]) + 1e-2:
                out.append(f"{p} is not rebuilt as it was saved (volume {was['volume']}, now"
                           f" {volume}): check it before going on.")  # fmt: skip
        return out

    def t_list(self) -> dict:
        def rows(folder: Path, pattern: str) -> list[tuple[float, Path]]:
            found = []
            for p in folder.glob(pattern) if folder.is_dir() else []:
                with suppress(OSError):
                    if not p.name.startswith("."):
                        found.append((p.stat().st_mtime, p))
            return sorted(found, reverse=True)[:30]

        def when(t: float) -> str:
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))

        return {
            "folder": str(self.folder),
            "saves": [{"name": p.stem, "saved": when(t)} for t, p in rows(self.saves, "*.json")],
            "exports": [{"file": p.name, "saved": when(t)} for t, p in rows(self.exports, "*")],
            "imports": [p.name for p in self.imports.files()],
        }
