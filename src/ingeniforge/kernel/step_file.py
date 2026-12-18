"""Read a STEP file made by other software: its solids, in mm, with their names.

Run as a module it converts one file, so that a damaged file ends that process and not the
modelling session:  python -m ingeniforge.kernel.step_file IN.step OUT.brep OUT.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from build123d import Compound, Shape, Solid, import_step
from OCP.BinTools import BinTools
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.ShapeFix import ShapeFix_Shape
from OCP.TopAbs import TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Iterator, TopoDS_Shape

from ingeniforge.kernel.errors import CadError

TIMEOUT_S = 180
MAX_FILE = 200 * 1024 * 1024


def _labels(node: Shape, above: str = "") -> list[str]:
    """One name per solid, in the order of the file."""
    name = node.label or above
    if node.children:
        return [n for c in node.children for n in _labels(c, name)]
    return [name] * len(node.solids())


def _closed(faces: list[Any]) -> list[Solid]:
    """Solids made by sewing loose faces that close a volume."""
    sewing = BRepBuilderAPI_Sewing(1e-3)
    for f in faces:
        sewing.Add(f.wrapped)
    sewing.Perform()
    out, found = [], TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    while found.More():
        shell = TopoDS.Shell(found.Current())
        if shell.Closed():
            out.append(Solid(BRepBuilderAPI_MakeSolid(shell).Solid()))
        found.Next()
    return out


def _sound(solid: Solid) -> tuple[Solid, bool]:
    """The solid, repaired if it needs it, and whether it was."""
    changed = False
    if not solid.is_valid:
        fix = ShapeFix_Shape(solid.wrapped)
        fix.Perform()
        fixed = Shape.cast(fix.Shape()).solids()
        if len(fixed) == 1:
            solid, changed = fixed[0], True
    if solid.volume < 0:  # inside out
        solid, changed = Solid(TopoDS.Solid(solid.wrapped.Reversed())), True
    return solid, changed


def convert(source: Path, brep: Path, meta: Path) -> None:
    shape = import_step(source)
    solids, labels = list(shape.solids()), _labels(shape)
    if len(labels) != len(solids):
        labels = [""] * len(solids)
    loose = len(shape.faces()) - sum(len(s.faces()) for s in solids)
    repaired = 0
    if not solids:
        solids = _closed(list(shape.faces()))
        labels, loose = [shape.label or ""] * len(solids), 0 if solids else loose
        repaired = len(solids)
    sound = []
    for s, label in zip(solids, labels, strict=True):
        s, changed = _sound(s)
        repaired += changed
        if s.volume > 1e-9:  # a flat or folded "solid" is none
            sound.append((s, label))
    solids, labels = [s for s, _ in sound], [x for _, x in sound]
    whole, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(whole)
    for s in solids:
        builder.Add(whole, s.wrapped)
    if not BinTools.Write_s(whole, str(brep)):
        raise OSError("could not write the converted file")
    meta.write_text(
        json.dumps({"labels": labels, "loose_faces": loose, "repaired": repaired}), encoding="utf-8"
    )


def read_solids(step: Path) -> tuple[list[Solid], dict[str, Any]]:
    """Solids of a STEP file and {"labels", "loose_faces", "repaired"}. The conversion is kept
    beside the file, for the next time. Raises CadError."""
    brep, meta = step.with_suffix(".brep"), step.with_suffix(".json")
    for again in (False, True):
        if again or not (brep.exists() and meta.exists()):
            _convert_apart(step, brep, meta)
        whole = TopoDS_Shape()
        try:
            notes = json.loads(meta.read_text())
            ok = BinTools.Read_s(whole, str(brep)) and len(notes["labels"]) >= 0
        except (OSError, ValueError, KeyError, TypeError):
            ok = False
        if ok and not whole.IsNull():
            break
    else:
        raise CadError("The converted file cannot be read back.", "Try another STEP file.")
    solids, each = [], TopoDS_Iterator(whole)
    while each.More():
        solids.append(Solid(TopoDS.Solid(each.Value())))
        each.Next()
    return solids, notes


def _convert_apart(step: Path, brep: Path, meta: Path) -> None:
    tmp = [p.with_name(f".{p.name}.part") for p in (brep, meta)]
    command = [sys.executable, "-m", "ingeniforge.kernel.step_file", str(step), *map(str, tmp)]
    try:
        done = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT_S, text=True
        )
        if done.returncode or not all(p.exists() for p in tmp):
            said = (done.stderr.strip().splitlines() or ["the reader stopped"])[-1][:200]
            raise CadError(f"This STEP file cannot be read: {said}",
                           "Export it again from its software, or get it from another"
                           " source.")  # fmt: skip
        for p, final in zip(tmp, (brep, meta), strict=True):
            p.replace(final)
    except subprocess.TimeoutExpired:
        raise CadError(f"Reading this STEP file takes more than {TIMEOUT_S} s: it was stopped.",
                       "Use a simplified version of the part.") from None  # fmt: skip
    finally:
        for p in tmp:
            p.unlink(missing_ok=True)


def together(solids: list[Solid]) -> Shape:
    """One shape for one or several solids, in order, none merged."""
    return solids[0] if len(solids) == 1 else Compound(solids)


if __name__ == "__main__":
    convert(*(Path(p) for p in sys.argv[1:4]))
