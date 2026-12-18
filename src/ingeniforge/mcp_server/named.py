"""Baseline B4: the same tools, with names that survive modifications.

What it adds to CadToolbox when `named=True`:
- every feature has a name (given by the agent with `name`, else box_1, hole_2...) and its
  faces are called <feature>.<role>;
- edges and faces can be designated by name wherever ids are accepted, and ids given by the
  agent are stored as names, so that edit_step replays on the right entities;
- `on_face`: start an extrusion or a hole on a named face instead of giving its coordinate;
- names in the reports, the warnings and the renders.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any

import numpy as np
from build123d import Shape

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import vec
from ingeniforge.mcp_server.advanced import PLANES
from ingeniforge.naming.refs import NameIndex
from ingeniforge.naming.topo import copy_names, get_names, name_body, track

PREFIX = {
    "extrude_rectangle": "box", "extrude_circle": "cylinder", "extrude_polygon": "prism",
    "extrude_profile": "profile", "extrude_sketch": "extrusion",
    "revolve_profile": "revolve", "sweep": "sweep", "loft": "loft",
    "hole": "hole", "hole_circle": "holes", "shell": "shell",
    "fillet": "fillet", "chamfer": "chamfer", "mirror": "mirror",
    "linear_pattern": "pattern", "circular_pattern": "pattern", "cut_by_plane": "cut",
    "import_model": "body",
}  # fmt: skip
# Tools that can start on a face: (argument holding the point, argument holding the direction).
ON_FACE = {
    "extrude_rectangle": ("base_center", "direction"),
    "extrude_circle": ("base_center", "direction"),
    "extrude_polygon": ("base_center", "direction"),
    "hole": ("entry_point", "direction"),
    "hole_circle": ("center", "axis"),
    "extrude_profile": ("profile", "side"),
}
FEATURE_RE = re.compile(r"^[a-z][a-z0-9_]{0,29}$")
FACE_REF = "face name ('base.top') or id"
EDGE_REFS = (
    "Edges: names, i.e. the two faces that meet there ('base.top/hole_1.side', any order), with"
    " patterns ('base.top/holes_1.*.side' = the top rims of all holes; 'base/base' = edges"
    " between faces of base only; 'base.left/base.front' = a vertical"
    " corner of a box; 'base.top/*' = all edges of that face), or ids ('E3')."
)
MAX_NAMES = 60


class NamingOps:
    """Mixin for CadToolbox (uses self.tools, self.session, self._live_calls)."""

    def _register_naming(self) -> None:
        for tool, prefix in PREFIX.items():
            if tool not in self.tools:  # import_model: added with the file tools
                continue
            t = self.tools[tool]
            t.schema["properties"]["name"] = {
                "type": "string",
                "description": f"Name of this feature, to refer to it later (default {prefix}_1)",
            }  # fmt: skip
        for tool, (point, direction) in ON_FACE.items():
            t = self.tools[tool]
            t.schema["properties"]["on_face"] = {
                "type": "string",
                "description": "Start on this planar face (name or id): "
                + (
                    "the profile plane and offset come from it."
                    if point == "profile"
                    else f"`{point}` is projected on it (default: its center)."
                )
                + f" `{direction}` defaults to out of the material (mode cut, holes: into it)."
                " Stays on the face if an earlier step is edited."
                + (
                    " A face of another part, 'motor:body.top': starts there, away from it."
                    if tool == "extrude_rectangle"
                    else " Or 'other:base.top'."
                ),
            }
            t.schema["required"] = [r for r in t.schema["required"] if r not in (point, direction)]
            if point == "profile":
                t.schema["required"].append("profile")
                profile = copy.deepcopy(t.schema["properties"]["profile"])
                profile["required"] = [r for r in profile["required"] if r != "plane"]
                t.schema["properties"]["profile"] = profile
        for tool in ("fillet", "chamfer"):
            self.tools[tool].schema["properties"]["edges"] = {
                "type": "array", "items": {"type": "string"}, "minItems": 1,
                "description": EDGE_REFS,
            }  # fmt: skip
            self.tools[tool].description = (
                self.tools[tool]
                .description.replace("by ids (['E3', 'E7'], from list_entities)", "by name")
                .replace("by ids or", "by name or")
            )
        shell = self.tools["shell"]
        shell.description = shell.description.replace("by ids (['F3'])", "by name (['base.top'])")
        draft = self.tools["draft"]
        draft.description = draft.description.replace("by ids (['F3'])", "by name (['base.left'])")
        entities = self.tools["list_entities"]
        entities.description = (
            "List faces or edges of a part with their names, optionally filtered. Names are"
            " stable; ids (F#/E#) are only valid for the part's current version."
        )
        flt = entities.schema["properties"]["filter"]
        flt["description"] += (
            " Also: name (face or edge name, patterns allowed), feature ('hole_1': what this"
            " feature made), between (edges: [face, face], the edges two faces share)."
        )
        self.tools[
            "measure"
        ].description += " Names work too: 'part:base.top', 'part:base.top/hole_1.side'."
        render = self.tools["render"]
        render.description += (
            " Faces are labelled with their names, edges with E# (names in the result)."
        )

    # ---- features -----------------------------------------------------------------------
    def _new_feature(self, tool: str, name: str | None) -> str | None:
        if tool not in PREFIX:
            return None
        used = {c.feature for c in self._live_calls().values()} | {
            c.feature for _, c in self._waiting
        }
        if name is not None:
            if not FEATURE_RE.match(name) or re.fullmatch(r"[fe]\d+", name):
                plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
                plain = re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_")
                like = plain if FEATURE_RE.match(plain) else "base"
                raise CadError(
                    f"Invalid feature name {name!r}.",
                    f"Use lowercase letters without accents, digits and '_', e.g. {like!r}.",
                )
            if name in used:
                taken = sorted(used - {None})
                raise CadError(f"Feature name {name!r} is already used.", f"Used names: {taken}.")
            return name
        k = 1
        while f"{PREFIX[tool]}_{k}" in used:
            k += 1
        return f"{PREFIX[tool]}_{k}"

    def _names(self, part: str) -> NameIndex:
        shape = self._shape(part)
        held = self._name_cache.get(part)
        if held is None or held[0] is not shape:
            held = self._name_cache[part] = (shape, NameIndex(shape, part))
        return held[1]

    def _name_tool(self, body: Shape, axis, sides, caps) -> None:
        if get_names(body) is None:
            name_body(body, self._feature or "body", axis, sides, caps)

    def _name_copies(self, bodies: list[Shape], source: Shape, first: int, old: str | None):
        """Names of repeated bodies: <feature>.<k>.<role>, the original being number 1."""
        for k, b in enumerate(bodies, first):
            copy_names(source, b, lambda n, k=k: f"{self._feature}.{k}." + (
                n.removeprefix(f"{old}.") if old else n))  # fmt: skip

    def _fused(self, bodies: list[Shape]) -> Shape:
        if len(bodies) == 1:
            return bodies[0]
        out = bodies[0].fuse(*bodies[1:])
        return track(out, bodies) if self.named and not isinstance(out, list) else out

    # ---- arguments ----------------------------------------------------------------------
    def _stable_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Arguments as stored for a replay: ids replaced by names."""
        out = copy.deepcopy(args)
        part = args.get("part")
        if isinstance(ref := out.get("on_face"), str) and ":" in ref:
            other, _, face = ref.partition(":")
            if other == part:
                out["on_face"] = face
            elif other in self.session.names:
                out["on_face"] = f"{other}:{self._names(other).stable('face', [face])[0]}"
        if isinstance(out.get("joint"), dict) and part:
            out["joint"] = self._stable_joint(part, out["joint"])
        if isinstance(out.get("joints"), dict):  # inside a group
            of = {p: p for p in out.get("parts", [])}
            out["joints"] = {p: self._stable_joint(p, j, of) if isinstance(j, dict) else j
                             for p, j in out["joints"].items()}  # fmt: skip
        if part not in self.session.names:
            return out
        idx = self._names(part)
        for key, kind in (("edges", "edge"), ("faces", "face")):
            if key in out:
                out[key] = idx.stable(kind, out[key])
                out.pop("ids_step", None)
        if "on_face" in out and ":" not in out["on_face"]:
            out["on_face"] = idx.stable("face", [out["on_face"]])[0]
        for key in ("edge_filter", "face_filter"):
            f = out.get(key)
            if isinstance(f, dict) and isinstance(f.get("on_face"), str):
                f["on_face"] = idx.stable("face", [f["on_face"]])[0]
        return out

    def _place_on_face(self, tool: str, args: dict[str, Any]) -> tuple[dict, dict]:
        """Arguments with `on_face` turned into coordinates, and what was decided."""
        from ingeniforge.mcp_server.tools import AXIS_NAMES, unit

        args = dict(args)
        ref, part = args.pop("on_face"), args["part"]
        point, direction = ON_FACE[tool]
        hit, n, o = self._flat_face(part, ref)
        # Away from the face, except to cut the part that has it.
        cut = tool.startswith("hole") or args.get("mode") in ("cut", "intersect")
        cut = cut and (":" not in ref or ref.startswith(f"{part}:"))
        if point == "profile":
            k = int(np.argmax(np.abs(n)))
            if abs(n[k]) < 1 - 1e-6:
                raise CadError(
                    f"{ref!r} is inclined: a profile lies on a global plane.",
                    "Draw it with create_sketch (on_face) as a 'path' contour, then"
                    " extrude_sketch.",
                )
            plane = next(p for p, axes in PLANES.items() if axes[2] == k)
            given = args["profile"].get("plane", plane)
            if given != plane:
                raise CadError(f"{ref!r} lies on plane {plane}, the profile on {given}.")
            args["profile"] = {**args["profile"], "plane": plane, "offset": round(float(o[k]), 9)}
            args.setdefault("side", "positive" if (n[k] > 0) != cut else "negative")
            return args, {"plane": plane, "offset": args["profile"]["offset"], "side": args["side"]}
        if args.get(point) is None:
            box = hit[0].bounding_box()
            args[point] = [float(c) for c in tuple(box.center())]
        p = np.array(args[point], float)
        args[point] = [round(float(c), 9) for c in p + ((o - p) @ n) * n]
        if direction not in args:
            d = -n if cut else n
            args[direction] = next(
                (a for a in AXIS_NAMES if unit(a) @ d > 1 - 1e-9), [float(c) for c in d]
            )
        return args, {point: vec(args[point]), direction: args[direction]}

    def _select_by_name(self, part: str, kind: str, flt: dict, ents: list[dict]) -> list[dict]:
        idx = self._names(part)
        find = idx.find_faces if kind == "face" else idx.find_edges
        keep = None
        if "name" in flt:
            keep = set(find(str(flt["name"])))
        if "feature" in flt:
            f = str(flt["feature"])
            made = set(idx.find_faces(f) if kind == "face" else idx.find_edges(f"{f}/*"))
            keep = made if keep is None else keep & made
        if "between" in flt:
            pair = flt["between"]
            if kind != "edge" or not isinstance(pair, list) or len(pair) != 2:
                raise CadError("'between' takes two face names and applies to edges.",
                               "Example: {'between': ['base.top', 'hole_1.side']}.")  # fmt: skip
            shared = set(idx.find_edges(f"{pair[0]}/{pair[1]}"))
            keep = shared if keep is None else keep & shared
        return ents if keep is None else [e for e in ents if e["index"] in keep]

    # ---- reports ------------------------------------------------------------------------
    def _with_names(self, part: str, text: str) -> str:
        """Ids written by the kernel checks ('between F2 and F7') replaced by names."""
        shown = self._names(part).face_names
        return re.sub(
            r"\bF(\d+)\b", lambda m: shown[int(m[1])] if int(m[1]) < len(shown) else m[0], text
        )

    def _changes(self, part: str, before: Shape | None) -> dict[str, Any]:
        """Names that appeared and disappeared with the last operation."""
        now = {n for ns in self._names(part).faces for n in ns}
        shown = list(dict.fromkeys(ns[0] for ns in self._names(part).faces))
        old = {n for ns in (get_names(before) or [] if before is not None else []) for n in ns}
        new = [n for n in shown if n not in old]
        out: dict[str, Any] = {"feature": self._feature} if self._feature else {}
        out["new_faces"] = new if len(new) <= MAX_NAMES else [*new[:MAX_NAMES], "..."]
        if gone := sorted(old - now):
            out["removed_faces"] = gone[:MAX_NAMES]
        return out
