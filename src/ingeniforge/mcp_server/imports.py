"""import_model: a part made elsewhere (STEP) becomes a part like any other.

The user drops the file in DIR/imports. Importing is a step of the history: it makes a part
whose faces are named from the geometry (naming/recognize.py); later steps may cut it, add to
it, place it in the assembly. Its own shape has no dimension to edit.

A copy of the file is kept in DIR/saves/imported under its fingerprint, which is stored in the
step: replacing or removing the original never breaks a saved model.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import unicodedata
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from build123d import Location

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.step_file import MAX_FILE, read_solids, together
from ingeniforge.mcp_server.tools import CadToolbox
from ingeniforge.naming.recognize import recognize
from ingeniforge.naming.topo import get_names, set_names

SUFFIXES = (".step", ".stp")
MAX_PIECES = 30  # parts made by one import as a group
MAX_ROWS = 12  # holes or cylinders listed per piece
KEPT = 6  # imported shapes
MAX_SHOWN = 6  # pieces described in the answer


# Names written by the exporting software when the user gave none.
NO_NAME = re.compile(r"^(open ?cascade|=>|solid|compound|shape|body|unnamed|part ?\d*$|\W*$)", re.I)


def clean(label: str, default: str, used: set[str]) -> str:
    """A part name from a name of the file: 'Arbre Ø5' -> 'arbre_5'."""
    label = "" if NO_NAME.match(label) else label
    text = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:24].strip("_")
    text = text if re.match(r"[a-z]", text) else f"{default}_{text}".strip("_")
    if re.fullmatch(r"[fe]\d+", text):  # reads as an id
        text = f"{default}_{text}"
    name, k = text, 2
    while name in used:
        name, k = f"{text}_{k}", k + 1
    used.add(name)
    return name


def renamed(role: str, names: list[list[str]]) -> str:
    """The name of a face after the changes made by `rename`, in order."""
    for old, new in names:
        if role == old or role.startswith(f"{old}."):
            role = new + role[len(old) :]
    return role


class ImportTools:
    """Adds import_model to a toolbox."""

    def __init__(self, tb: CadToolbox, imports: Path, kept: Path):
        self.tb, self.imports, self.kept = tb, imports, kept
        self._files: dict[str, tuple[list[Any], dict[str, Any]]] = {}
        self._made: dict[tuple, tuple[Any, list]] = {}
        names = " Holes, cylinders and main faces get names" if tb.named else ""
        tb._add("import_model",
          f"Import a STEP file (a bought motor, a sensor...) that the user put in {imports}, as a"
          " part at the place it has in the file. Then it is a part like any other: model around"
          " it, drill it, add to it, place it in the assembly; only its own shape has no dimension"
          " to edit."
          + (names + " ('body_1.holes_1.3.side', 'body_1.cylinder_2.top'): the report says where"
             " they are and how holes are arranged. Give those you use a better name with rename"
             " (feature='body_1.holes_1', to='fixing')." if names else "")
          + " All the solids of the file make one part, unless `piece` picks one"
          + (" or as_group=true makes a part of each and a group of them (to let a shaft turn,"
             " say)." if tb.assembly else "."),
          {"file": {"type": "string", "description": "Name of the file, with or without"
                    " extension."},
           "part": {"type": "string", "description": "Name of the new part"
                    + (" (of the group with as_group)." if tb.assembly else ".")},
           **({"name": {"type": "string", "description": "Name of this feature, first word of its"
                        " faces (default body_1)."}} if tb.named else {}),
           "piece": {"type": "integer", "minimum": 1, "description": "Only this solid of the"
                     " file, numbered as in the report."},
           **({"as_group": {"type": "boolean"}} if tb.assembly else {}),
           "copy": {"type": "string", "description": "Set by the tool: the version of the file."},
           "names": {"type": "array", "items": {"type": "array", "items": {"type": "string"},
                                                "minItems": 2, "maxItems": 2},
                     "description": "Set by rename."}},
          ["file", "part"], self.t_import, True)  # fmt: skip
        tb.tools["import_model"].prepare = self.prepare
        if tb.named:
            tb.tools["rename"].description += (
                " Inside an imported part, also what the import named: feature='body_1.holes_1',"
                " to='fixing' gives 'body_1.fixing.1.side'."
            )

    # ---- files ----
    def files(self) -> list[Path]:
        found = self.imports.iterdir() if self.imports.is_dir() else []
        return sorted(p for p in found if p.suffix.lower() in SUFFIXES and p.is_file())

    def prepare(self, args: dict[str, Any]) -> dict[str, Any]:
        """Keep a copy of the file, and its fingerprint in the arguments of the step."""
        if "copy" in args:
            return args
        wanted, files = args["file"].strip().lower(), self.files()
        hits = [p for p in files if p.name.lower() == wanted]
        hits = hits or [p for p in files if p.stem.lower() == wanted]
        if len(hits) != 1:
            names = [p.name for p in hits or files]
            raise CadError(
                f"{args['file']!r} is the name of several files: {names}."
                if hits else f"No STEP file {args['file']!r} in {self.imports}.",
                "Give the full name." if hits else f"Files there: {names}." if names else
                "Ask the user to put the .step or .stp file in this folder. STL files and those of"
                " a given CAD software cannot be imported: export them as STEP.",
            )  # fmt: skip
        (path,) = hits
        if path.stat().st_size > MAX_FILE:
            raise CadError(f"{path.name} is too large ({path.stat().st_size // 2**20} MB).",
                           f"The limit is {MAX_FILE // 2**20} MB.")  # fmt: skip
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()[:16]
        copy = self.kept / f"{digest}.step"
        if not copy.exists():
            self.kept.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_suffix(".tmp")
            shutil.copyfile(path, tmp)
            tmp.replace(copy)
        return {**args, "file": path.name, "copy": digest}

    def _solids(self, file: str, copy: str) -> tuple[list[Any], dict[str, Any]]:
        path = self.kept / f"{copy}.step"
        if not re.fullmatch(r"[0-9a-f]{16}", copy) or not path.is_file():
            raise CadError(f"The copy kept of {file!r} is missing: {path.name}.",
                           f"Put the file back in {self.imports}, then import it again, or"
                           " edit_step with {'file': ...}.")  # fmt: skip
        solids, notes = read_solids(path)
        if not solids and not notes["loose_faces"]:
            raise CadError(f"{file!r} holds no shape that can be read.",
                           "It may be damaged, or not a STEP file.")  # fmt: skip
        if not solids:
            raise CadError(f"{file!r} holds no closed solid, only surfaces"
                           f" ({notes['loose_faces']} faces).",
                           "Export it again as a solid, or redraw the part.")  # fmt: skip
        return solids, notes

    # ---- tool ----
    def t_import(self, file: str, part: str, copy: str, piece: int | None = None,
                 as_group: bool = False, names: list[list[str]] | None = None) -> dict:  # fmt: skip
        if copy not in self._files:
            self._files = {copy: self._solids(file, copy)}  # the last one read
        solids, notes = self._files[copy]
        used: set[str] = set()
        labels = [clean(x, "piece", used) for x in notes["labels"]]
        if piece is not None and (as_group or piece > len(solids)):
            raise CadError(f"{file!r} has no piece {piece}." if not as_group else
                           "Give either 'piece' or 'as_group', not both.",
                           f"Its pieces: {dict(enumerate(labels, 1))}.")  # fmt: skip
        if as_group:
            return self._as_group(file, part, copy, labels)
        tb = self.tb
        key = (copy, piece, tb._feature, str(names))
        if key not in self._made:  # a replay gives the same object: all that is known of it stays
            self._made[key] = self._make(solids, labels, piece, names)
            while len(self._made) > KEPT:
                self._made.pop(next(iter(self._made)))
        shape, rows = self._made[key]
        rows = deepcopy(rows)
        warnings = self._moved(part, shape, copy) if tb.named else []
        tb._given[part] = (copy, shape)
        params = {"file": file, **({"piece": piece} if piece else {})}
        out = tb._commit(part, shape, "import_model", params, new=True)
        out.pop("new_faces", None)  # too many: the report has the useful ones
        rows = [r for _, r in sorted(rows, key=lambda x: -x[0])]
        out["found"] = rows[:MAX_SHOWN]
        if len(rows) > MAX_SHOWN:
            out["other_pieces"] = {r["piece"]: r["label"] for r in rows[MAX_SHOWN:]}
        if notes["loose_faces"]:
            warnings.append(f"{notes['loose_faces']} faces of the file belong to no solid: left"
                            " out.")  # fmt: skip
        if notes["repaired"]:
            warnings.append(f"{notes['repaired']} solid(s) of the file had to be repaired: compare"
                            " the render with the original.")  # fmt: skip
        out["warnings"] = warnings + out["warnings"]
        return out

    def _make(self, solids: list[Any], labels: list[str], piece: int | None,
              names: list[list[str]] | None) -> tuple[Any, list]:  # fmt: skip
        """The shape with its names, and what was found on each solid."""
        chosen = list(range(len(solids))) if piece is None else [piece - 1]
        shape = together([solids[i] for i in chosen]).moved(Location())  # not shared: it gets names
        roles, rows = [], []
        for i in chosen:
            found, report = recognize(solids[i])
            before = f"{labels[i]}." if len(chosen) > 1 else ""
            roles += [renamed(before + r, names or []) for r in found]
            for kind in ("holes", "cylinders"):
                for row in report[kind]:
                    row["name"] = self._said(before + row["name"], names)
                if len(report[kind]) > MAX_ROWS:
                    report[f"more_{kind}"] = len(report[kind]) - MAX_ROWS
                    report[kind] = report[kind][:MAX_ROWS]
            row = {"piece": i + 1, "label": labels[i], "faces": len(found)}
            rows.append((solids[i].volume, {**row, **report}))
        if self.tb.named:
            set_names(shape, [(f"{self.tb._feature}.{r}",) for r in roles])
        return shape, rows

    def _said(self, role: str, names: list[list[str]] | None) -> str:
        role = renamed(role, names or [])
        return f"{self.tb._feature}.{role}" if self.tb.named else role

    def _moved(self, part: str, shape: Any, copy: str) -> list[str]:
        """Another version of the file: names that are gone, or now elsewhere."""
        was = self.tb._given.get(part)
        if was is None or was[0] == copy or not self.tb._replaying:
            return []

        def places(s: Any) -> dict[str, np.ndarray]:
            return {
                n[0].partition(".")[2]: np.array(tuple(f.center()))
                for f, n in zip(s.faces(), get_names(s), strict=True)
            }

        old, new = places(was[1]), places(shape)
        gone = sorted(set(old) - set(new))
        moved = sorted(n for n in set(old) & set(new) if np.linalg.norm(old[n] - new[n]) > 0.01)
        out = []
        for what, which in (("no longer exist", gone), ("are at another place", moved)):
            if which:
                more = f" and {len(which) - 10} others" if len(which) > 10 else ""
                out.append(f"New version of the file: {which[:10]}{more} {what}. Check what uses"
                           " them.")  # fmt: skip
        return out

    def _as_group(self, file: str, group: str, copy: str, labels: list[str]) -> dict:
        tb = self.tb
        tb._not_while_waiting("Importing a group")
        if len(labels) < 2:
            raise CadError(f"{file!r} holds a single solid.", "Import it without as_group.")
        if len(labels) > MAX_PIECES:
            raise CadError(f"{file!r} holds {len(labels)} solids: too many for a group"
                           f" (limit {MAX_PIECES}).",
                           "Import it as one part, or one `piece` at a time.")  # fmt: skip
        state = tb._freeze()
        used = {*tb.session.names, *tb._groups(), group}
        used |= {c.args["name"] for c in tb._instance_calls()}
        parts = [clean(x, "piece", used) for x in labels]
        rows = []
        try:
            for k, p in enumerate(parts, 1):
                out = tb._run("import_model", {"file": file, "part": p, "copy": copy, "piece": k})
                rows.append({"part": p, "step": out["step"], **out["found"][0]})
            tb._run("create_group", {"name": group, "parts": parts})
        except Exception:
            tb._restore(state)
            raise
        tb._remember("import_model", state)
        shown = rows if len(rows) <= MAX_SHOWN else [
            {k: r[k] for k in ("part", "step", "faces")} for r in rows]  # fmt: skip
        return {"group": group, "parts": shown, "step": len(tb.session.history), "warnings": [],
                "note": "A STEP file says where the pieces are, not what moves: add joints with"
                f" edit_step(step={len(tb.session.history)}, params={{'joints': ...}}). Place the"
                " group with add_instance."}  # fmt: skip
