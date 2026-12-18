"""Typed CAD tools for agents (phase 3, baseline B3).

One `CadToolbox` = one modelling session. Every tool:
- validates its arguments against a closed JSON schema (unknown arguments, wrong types,
  out-of-range values and unknown enum values are rejected with the list of valid ones);
- is atomic: a failing call leaves the session unchanged;
- returns a JSON-able dict: {"ok": true, ...} or {"ok": false, "error": cause, "hint": fix}.

Conventions: mm and degrees, global right-handed frame, Z up. Faces/edges are designated
by F<i>/E<i>, indices into the part's current faces()/edges() (same ids as the state
report and the labelled renders). They are only valid for the part's current version:
`list_entities` returns `ids_step`, which `fillet`/`chamfer` accept to detect stale ids.

The registry is transport-agnostic: `server.py` exposes it over MCP, and the eval runner
can expose `openai_tools()` to a tool-calling LLM.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import numpy as np
from build123d import Axis, Compound, Edge, Face, Plane, Shape, ShapeList, Solid, Vertex

from ingeniforge.kernel.cached import edges_of, faces_of, kept
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import (
    closed_cavities,
    edge_point,
    interference,
    mass_properties,
    rnd,
    solid_volume,
    summary,
    validity,
    vec,
)
from ingeniforge.kernel.near_miss import NearMiss, find_near_misses
from ingeniforge.kernel.refill import solids_of
from ingeniforge.kernel.report import edge_face_map, edge_info, face_info
from ingeniforge.mcp_server.accepted import SAME, AcceptedOps
from ingeniforge.mcp_server.advanced import AdvancedOps
from ingeniforge.mcp_server.appearance import AppearanceOps
from ingeniforge.mcp_server.assembly import AssemblyOps
from ingeniforge.mcp_server.checklists import ChecklistOps
from ingeniforge.mcp_server.circuit import EMPTY, CircuitOps
from ingeniforge.mcp_server.editing import Call, EditOps
from ingeniforge.mcp_server.formulas import as_text, computed
from ingeniforge.mcp_server.history import HISTORY_TOOLS, HistoryOps
from ingeniforge.mcp_server.loops import LINKS, LoopOps
from ingeniforge.mcp_server.materials import MaterialOps
from ingeniforge.mcp_server.named import MAX_NAMES, ON_FACE, PREFIX, NamingOps
from ingeniforge.mcp_server.parameters import ParameterOps
from ingeniforge.mcp_server.patterns import REPEATS, PatternOps
from ingeniforge.mcp_server.refills import RefillOps
from ingeniforge.mcp_server.relations import EXTENT, RelationOps
from ingeniforge.mcp_server.shaping import ShapingOps
from ingeniforge.mcp_server.sketch import Sketch, SketchOps, build_contour, plane_axes
from ingeniforge.mcp_server.surroundings import SurroundingOps
from ingeniforge.mcp_server.variants import VariantOps
from ingeniforge.mcp_server.wire_route import RouteOps
from ingeniforge.mcp_server.wiring import WiringOps
from ingeniforge.naming.topo import copy_names, get_names, name_body, track, track_edges

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
        "+Z": (0, 0, 1), "-Z": (0, 0, -1)}  # fmt: skip
AXIS_NAMES = list(AXES)
MODES = ["new", "add", "cut", "intersect"]
# hole_circle: angle 0 and +90 degrees directions for a circle perpendicular to X, Y or Z.
CIRCLE_REF = {0: (0, 1, 0), 1: (0, 0, 1), 2: (1, 0, 0)}
CIRCLE_90 = {0: (0, 0, 1), 1: (1, 0, 0), 2: (0, 1, 0)}
EXTREMES = ["max_x", "min_x", "max_y", "min_y", "max_z", "min_z"]
FACE_TYPES = ["plane", "cylinder", "cone", "sphere", "torus", "bspline", "other"]
EDGE_TYPES = ["line", "circle", "ellipse", "bspline", "other"]
TOL = 1e-6
MAX_NEAR = 3  # near misses spelled out after an operation
ANG_TOL = 1e-4

# ---- JSON-schema fragments -----------------------------------------------------------
NUM = {"type": "number"}
POS = {"type": "number", "exclusiveMinimum": 0}
POINT = {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}
DIRECTION = {
    "description": f"Axis name ({', '.join(AXIS_NAMES)}) or a vector [dx, dy, dz].",
    "anyOf": [{"type": "string", "enum": AXIS_NAMES}, POINT],
}
PART = {"type": "string", "description": "Part name, e.g. 'base'."}
MODE = {
    "type": "string",
    "enum": MODES,
    "description": "new: create the part; add: union with it; cut: subtract from it; "
    "intersect: keep the common volume.",
}
EDGE_FILTER = {
    "type": "object",
    "description": "Geometric selector, alternative to ids (see list_entities.filter).",
}
IDS = {"type": "array", "items": {"type": "string"}, "minItems": 1}


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    fn: Callable[..., dict[str, Any]]
    mutates: bool = False
    prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None  # completes the arguments
    shown: dict[str, Any] | None = None  # schema for the agent, when it also takes formulas

    def openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.shown or self.schema,
            },
        }


def obj_schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required or [],
        "additionalProperties": False,
    }


# ---- validation ------------------------------------------------------------------------
def _type_ok(value: Any, typ: str) -> bool:
    if typ == "number":
        return (
            isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        )
    if typ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "string":
        return isinstance(value, str)
    if typ == "boolean":
        return isinstance(value, bool)
    if typ == "array":
        return isinstance(value, list)
    if typ == "object":
        return isinstance(value, dict)
    return True


def validate(value: Any, schema: dict[str, Any], path: str) -> None:
    """Minimal JSON-schema check with agent-oriented messages (raises CadError)."""
    if "anyOf" in schema:
        errors = []
        for sub in schema["anyOf"]:
            try:
                validate(value, sub, path)
                return
            except CadError as e:
                errors.append(e.cause)
        raise CadError(
            f"Argument '{path}' has an invalid value {value!r}.",
            schema.get("description", "; ".join(errors)),
        )
    typ = schema.get("type")
    if typ and not _type_ok(value, typ):
        raise CadError(
            f"Argument '{path}' must be of type {typ}, got {value!r}.",
            schema.get("description", f"Pass a {typ}."),
        )
    if isinstance(typ, list):  # "or null"
        if value is None:
            return
        typ = next(t for t in typ if t != "null")
    if "enum" in schema and value not in schema["enum"]:
        raise CadError(
            f"Argument '{path}' = {value!r} is not allowed.", f"Valid: {schema['enum']}."
        )
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        raise CadError(f"Argument '{path}' must be > {schema['exclusiveMinimum']}, got {value}.")
    if "minimum" in schema and value < schema["minimum"]:
        raise CadError(f"Argument '{path}' must be >= {schema['minimum']}, got {value}.")
    if "maximum" in schema and value > schema["maximum"]:
        raise CadError(f"Argument '{path}' must be <= {schema['maximum']}, got {value}.")
    if typ == "array":
        n = len(value)
        if n < schema.get("minItems", 0) or n > schema.get("maxItems", 10**9):
            lo, hi = schema.get("minItems"), schema.get("maxItems")
            size = f"exactly {lo}" if lo == hi else f"between {lo} and {hi}"
            raise CadError(f"Argument '{path}' needs {size} items, got {n}.")
        for i, item in enumerate(value):
            validate(item, schema.get("items", {}), f"{path}[{i}]")
    if typ == "object" and "properties" in schema:
        props = schema["properties"]
        unknown = [k for k in value if k not in props]
        if unknown and schema.get("additionalProperties") is False:
            raise CadError(
                f"Unknown argument(s) {unknown} for '{path}'.", f"Valid arguments: {list(props)}."
            )
        missing = [k for k in schema.get("required", []) if k not in value]
        if missing:
            raise CadError(f"Missing required argument(s) {missing} for '{path}'.")
        for k, v in value.items():
            validate(v, props[k], f"{path}.{k}" if path else k)


# ---- geometry helpers --------------------------------------------------------------------
def unit(direction: str | list[float], what: str = "direction") -> np.ndarray:
    if isinstance(direction, str):
        name = direction.strip().upper()
        name = "+" + name if name in ("X", "Y", "Z") else name  # bare axis = positive axis
        if name not in AXES:
            raise CadError(
                f"Unknown {what} {direction!r}.", f"Use one of {AXIS_NAMES} or a vector [dx,dy,dz]."
            )
        v = np.array(AXES[name], float)
    else:
        if len(direction) != 3:
            raise CadError(f"The {what} vector needs 3 components, got {direction!r}.")
        v = np.array(direction, float)
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise CadError(f"The {what} vector is zero.", "Give e.g. '+Z' or [0, 0, 1].")
    return v / n


def axis_index(d: np.ndarray) -> int | None:
    """Index of the global axis d is parallel to, or None."""
    for i in range(3):
        if abs(abs(d[i]) - 1) < 1e-9:
            return i
    return None


def circle_axes(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directions of angles 0 and +90 degrees in the plane perpendicular to d."""
    k = axis_index(d)
    if k is None:
        return plane_axes(d)
    return np.array(CIRCLE_REF[k], float), np.array(CIRCLE_90[k], float)


def as_shape(result: Any) -> Shape:
    if isinstance(result, ShapeList):
        result = Compound(list(result))
    return result


def spans(body: Shape) -> str:
    """Where an extruded or cutting body really is, in global coordinates."""
    bb = body.bounding_box()
    lo, hi = vec(bb.min, 3), vec(bb.max, 3)
    axes = [f"{ax}={a:g} to {ax}={b:g}" for ax, a, b in zip("XYZ", lo, hi, strict=True)]
    return f"this body goes from {', '.join(axes)}"


def _cylinder(p: np.ndarray, d: np.ndarray, radius: float, lo: float, hi: float) -> Solid:
    """Cylinder around the line p + t d, for t from lo to hi."""
    return Solid.make_cylinder(radius, hi - lo, Plane(origin=tuple(p + d * lo), z_dir=tuple(d)))


def _through_range(
    shape: Shape, p: np.ndarray, d: np.ndarray, radius: float
) -> tuple[float, float, list[tuple[float, float]]]:
    """Where a through hole starts and ends along d, and the walls it crosses, from p.

    The wall that holds p is cut from its own surface (p may be inside it, or on a curved
    face); walls that are entirely behind p are left alone."""
    bb = shape.bounding_box()
    reach = float(np.linalg.norm(np.array(tuple(bb.size)))) + 1.0
    reach += float(np.linalg.norm(p - np.array(tuple(bb.center()))))
    frame = Plane(origin=tuple(p), z_dir=tuple(d))
    common = shape & _cylinder(p, d, radius, -reach, reach)
    walls: list[tuple[float, float]] = []
    for lo, hi in sorted(
        (b.min.Z, b.max.Z)
        for b in (frame.to_local_coords(s).bounding_box() for s in solids_of(common))
    ):
        if walls and lo <= walls[-1][1] + 1e-3:
            walls[-1] = (walls[-1][0], max(hi, walls[-1][1]))
        else:
            walls.append((lo, hi))
    ahead = [w for w in walls if w[1] > 1e-3]
    if walls and not ahead:
        raise CadError(
            f"There is no material ahead of {vec(p, 3)} in direction {vec(d, 3)}: it is all behind"
            " the entry point.",
            f"To drill that wall, use direction {vec(-d, 3)}.",
        )
    if not ahead:
        return -1e-3, reach, []
    gap = ahead[0][0] - max((w[1] for w in walls if w not in ahead), default=-math.inf)
    return ahead[0][0] - min(1.0, gap / 2), reach, ahead


def _meets(shape: Shape, body: Shape) -> bool:
    """True if the body shares some volume with the part, not only a face."""
    common = shape.intersect(body)
    if common is None:
        return False
    return sum(c.volume for c in (common if isinstance(common, list) else [common])) > 1e-3


def _is_opening(shape: Shape, p: np.ndarray, d: np.ndarray) -> bool:
    """Is p the center of a round opening facing d (counterbore on a hole already drilled)?"""
    for e in shape.edges():
        if e.geom_type.name != "CIRCLE" or abs(abs(np.array(tuple(e.normal())) @ d) - 1) > 1e-6:
            continue
        if np.linalg.norm(np.array(tuple(e.arc_center)) - p) < 1e-3:
            return True
    # On a curved wall the rim is not a circle: p is on the axis of a hole, as far from its rim
    # as a point of the opening can be.
    for f in shape.faces():
        if f.geom_type.name != "CYLINDER":
            continue
        o, a = (
            np.array(tuple(v)) for v in (f.axis_of_rotation.position, f.axis_of_rotation.direction)
        )
        if np.linalg.norm(np.cross(a, d)) > 1e-6 or np.linalg.norm(np.cross(p - o, a)) > 1e-3:
            continue
        along = [(np.array(tuple(edge_point(e, t))) - p) @ d
                 for e in f.edges() for t in np.linspace(0, 1, 9)]  # fmt: skip
        q = f.position_at(0.5, 0.5)
        hollow = np.array(tuple(f.normal_at(q))) @ (p - np.array(tuple(q))) > 0
        if hollow and 0 <= min(along) <= f.radius:
            return True
    return False


def _boxes_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(a["min"][k] < b["max"][k] and b["min"][k] < a["max"][k] for k in range(3))


def _cavity_message(part: str, c: dict[str, Any]) -> str:
    return (
        f"CLOSED CAVITY: {part!r} now has an empty space sealed inside the material, with no"
        f" opening, from {c['min']} to {c['max']} ({c['volume']} mm^3). It is invisible from"
        " outside. For a groove around a shaft, cut a ring (revolve_profile, or a sketch with a"
        " hollow contour), not a full disc; for a pocket or hole, start at the surface. Keep it"
        " only if the request asks for an internal void."
    )


def _axis_line(item: Shape, direction: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """A point and the direction of the axis of a round face or edge, or of a straight edge."""
    if isinstance(item, Compound) and not item.solids():  # pieces of one cylinder
        item = item.faces()[0]
    if isinstance(item, Face) and item.geom_type.name == "CYLINDER":
        a = item.axis_of_rotation
        return np.array(tuple(a.position)), np.array(tuple(a.direction))
    if isinstance(item, Edge) and item.geom_type.name == "CIRCLE":
        return np.array(tuple(item.arc_center)), np.array(tuple(item.normal()))
    if isinstance(item, Edge) and direction is not None:
        return np.array(tuple(item.position_at(0))), direction
    return None


def _round_and_overlap(a: Shape, b: Shape, da: Any, db: Any, apart: float) -> dict[str, Any]:
    """What measure adds for an assembly: between axes, and how much two bodies share."""
    out: dict[str, Any] = {}
    la, lb = _axis_line(a, da), _axis_line(b, db)
    if la and lb:
        (p, u), (q, v) = la, lb
        n, w = np.cross(u, v), q - p
        s = float(np.linalg.norm(n))
        away = abs(w @ n) / s if s > ANG_TOL else np.linalg.norm(np.cross(w, u))
        out["axes"] = {"distance": rnd(float(away)),
                       "angle_deg": rnd(math.degrees(math.atan2(s, abs(u @ v))), 3)}  # fmt: skip
    if a.solids() and b.solids():
        shared = interference(a, b, distance=apart)["overlap_volume"]
        if shared > 0.01:
            out["overlap_volume"] = shared
    return out


@dataclass
class _Ref:
    part: str
    kind: str | None = None  # "face" | "edge" | None (whole part)
    index: int | None = None


# ---- the toolbox ---------------------------------------------------------------------------
@dataclass
class CadToolbox(AdvancedOps, PatternOps, RefillOps, EditOps, HistoryOps, ShapingOps, SketchOps,
                 NamingOps, RelationOps, AssemblyOps, VariantOps, LoopOps,
                 ParameterOps, MaterialOps, AcceptedOps, AppearanceOps, SurroundingOps,
                 ChecklistOps,
                 CircuitOps, RouteOps, WiringOps):  # fmt: skip
    workdir: Path | None = None
    image_size: tuple[int, int] = (640, 480)
    session: Any = None
    named: bool = False  # B4: stable names for faces and edges
    relations: bool = False  # B5: `at` and `constraints` (needs named)
    assembly: bool = False  # instances of the parts (needs named); not in the evaluated variants
    electronics: bool = False  # components and wires (needs assembly)
    parameters: bool = False  # named parameters and formulas (needs named); not evaluated either
    tools: dict[str, Tool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from ingeniforge.kernel.session import Session

        if self.relations and not self.named:
            raise ValueError("relations need stable names: use named=True")
        if self.assembly and not self.named:
            raise ValueError("the assembly needs stable names: use named=True")
        if self.parameters and not self.named:
            raise ValueError("parameters need stable names: use named=True")
        self.session = self.session or Session()
        self.workdir = Path(self.workdir or mkdtemp(prefix="ingeniforge_"))
        self._renders = 0
        self._near: dict[int, tuple[Any, list[NearMiss] | None]] = {}  # by step
        self._void_cache: dict[int, tuple[Any, list[Shape]]] = {}  # by step
        # Tool bodies by step, for the patterns: {step: (history record, body, op, mode)}.
        self._features: dict[int, tuple[Any, Shape, str, str]] = {}
        self._calls: dict[int, Call] = {}  # tool call of each step, for edit_step
        self._sketches: dict[int, tuple[Any, Sketch]] = {}  # by step
        self._params: dict[str, dict[str, Any]] = {}  # replaced, never modified
        self._replaying = False  # inside edit_step
        # Parts as they were imported: {part: (version of the file, shape)}.
        self._given: dict[str, tuple[str, Shape]] = {}
        self._given_moved: dict[str, tuple[tuple, Shape]] = {}
        self._given_near: dict[int, tuple[Shape, list[NearMiss]]] = {}
        self._filled: list[tuple[str, int]] = []  # cuts blocked by the call in progress
        self._told: list[tuple[str, int]] = []  # those already reported before an edit
        self._edits: list[tuple] = []  # changes of the history, for undo
        self._waiting: list[tuple[int, Call]] = []  # steps after the insertion point
        self._floor = 0  # length of the history when it was moved there
        self._to_confirm: tuple | None = None  # (code, steps, history) of a refused delete_step
        self._selected: Any = []  # edges of the last fillet/chamfer
        self._feature: str | None = None  # name of the feature being made (B4)
        self._name_cache: dict[str, tuple[Shape, Any]] = {}
        self._init_variants()
        self.project = ""  # what the user makes, in their words (see files.py)
        self._materials: dict[str, dict[str, Any]] = {}  # real life of the parts (materials.py)
        self._about: dict[str, Any] = {}  # explanations shown in the 3D view
        self._accepted: dict[str, list[str]] = {}  # thin details that are meant (accepted.py)
        self._looks: dict[str, dict[str, Any]] = {}  # colours given (appearance.py)
        self._around: list[str] = []  # parts that are not of the object (surroundings.py)
        self._configs: dict[str, dict[str, Any]] = {}  # positions kept under a name
        self._lists: dict[str, Any] = {}  # what the user has done (checklists.py)
        self._routes_old = False
        self._routed: Any = None  # shapes of the wires (wire_route.py)
        self._wire_changes: list[str] = []  # to the parts, for simpler wires
        self._pictures: dict[str, Any] = {}  # of the modules, for the diagram (wiring.py)
        self._circuit: dict[str, Any] = EMPTY  # components and wires (circuit.py)
        self._pose: dict = {}  # values of the loops, the last time (loops.py)
        self._links_now: list[dict] = []
        self._register()

    # ---- public API ----------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run one tool. Never raises for agent errors: returns {"ok": false, ...}."""
        step = len(self.session.history)
        tool = self.tools.get(name)
        if tool is None:
            return self._error(
                CadError(f"Unknown tool {name!r}.", f"Valid tools: {sorted(self.tools)}."), step
            )
        args = dict(arguments or {})
        placed, before = None, (self._freeze(), list(self._edits)) if self.assembly else None
        try:
            out = self._run(name, args)
            if self.assembly and tool.mutates and not self._waiting:
                try:  # a change of a part may leave an instance without the face it is on
                    placed = self._assembly()
                    self._keep_pose()
                except CadError:
                    self._restore(before[0])
                    self._edits = before[1]
                    raise
        except CadError as e:
            self._rollback(step)
            return self._error(e, step)
        except Exception as e:  # kernel failure not anticipated by a specific check
            self._rollback(step)
            return self._error(
                CadError(
                    f"{name} failed in the CAD kernel: {type(e).__name__}: {e}".strip(),
                    "Check dimensions and positions (get_state / list_entities), then retry"
                    " with smaller values or another approach.",
                ),
                step,
            )
        if self._waiting:
            out = {**out, "insertion_point": self._insertion_note()}
        if placed and self._links_now:  # what the loops decided
            nodes = self._nodes(placed)
            out["found"] = {n: {k: v["value"] for k, v in q.free.items() if v.get("found")}
                            for n, q in nodes.items()
                            if any(v.get("found") for v in q.free.values())}  # fmt: skip
            if name in LINKS:
                out["links"] = [x for x in self._links_now if x["name"] == out["link"]]
        if placed and name == "add_instance":
            out = {**out, "placed": self._instance_note(placed, out["instance"])}
        return {"ok": True, "units": "mm", **out}

    def _run(self, name: str, args: dict[str, Any], feature: str | None = None) -> dict:
        """Validate and execute one call, and keep it for edit_step. Raises CadError."""
        tool = self.tools[name]
        if self.named and name in REPEATS and args.get("feature") is not None:
            args = self._feature_by_name(name, args)
        if self.parameters and tool.shown:
            args = self._with_numbers(name, args)
        validate(args, tool.schema, f"{name}()")
        if tool.prepare is not None:
            args = tool.prepare(args)
        if name == "add_instance":
            args = {**args, "name": self._instance_name(args)}
        elif name in LINKS:
            args = self._link_args(name, args)
        given, placed = args, None
        if self.named:
            args = dict(args)
            wanted = args.pop("name", None) if name in PREFIX else None
            self._feature = feature or self._new_feature(name, wanted)
            given = self._stable_args({k: v for k, v in given.items()
                                       if k != "name" or name not in PREFIX})  # fmt: skip
            if self.relations:
                given = self._stable_relations(given)
            if "at" in args:
                args, placed = self._place(name, args, args.pop("at"))
            elif "on_face" in args and name in ON_FACE:
                args, placed = self._place_on_face(name, args)
            for key in ON_FACE.get(name, ()):  # optional in the schema when on_face is given
                profile = args.get("profile", {})
                if key == "profile" and "plane" not in profile:
                    raise CadError("The profile needs a 'plane' (XY, XZ or YZ).",
                                   "Give it, or start on a face with 'on_face'.")  # fmt: skip
                if key not in args and key != "side":
                    raise CadError(f"Missing argument '{key}' for '{name}()'.",
                                   "Give it, or start on a face with 'on_face'.")  # fmt: skip
            if self.relations and EXTENT.get(name) == "distance" and "distance" not in args:
                raise CadError(f"Missing argument 'distance' for '{name}()'.",
                               "Give it, or at: {'flush_with': '<end face>'}.")  # fmt: skip
        steps = len(self.session.history)
        if name not in HISTORY_TOOLS:
            self._filled = list(self._told)  # once said, not repeated by later edits
        out = tool.fn(**args)
        if len(self.session.history) == steps + 1 and name not in HISTORY_TOOLS:
            rec = self.session.history[-1]
            self._calls[rec.step] = Call(
                rec,
                name,
                given,
                self._feature if self.named else None,
                self._filled,
                args.get(ON_FACE[name][0]) if name in ON_FACE and "profile" not in args else None,
            )
        if placed:
            out["placed"] = placed
        if not self._replaying and (found := dict(computed(given))):
            out["formulas"] = {k: f"{v.text} = {v + 0:.6g}" for k, v in found.items()}
        return out

    def openai_tools(self) -> list[dict[str, Any]]:
        return [t.openai() for t in self.tools.values()]

    # ---- infrastructure ------------------------------------------------------------
    def _rollback(self, step: int) -> None:
        if len(self.session.history) > step:
            self.session.revert_to(step)

    @staticmethod
    def _error(e: CadError, step: int) -> dict[str, Any]:
        return {"ok": False, "error": e.cause, "hint": e.hint, "step": step}

    def _add(self, name: str, description: str, props: dict, required: list[str], fn,
             mutates: bool = False) -> None:  # fmt: skip
        self.tools[name] = Tool(name, description, obj_schema(props, required), fn, mutates)

    def _part_step(self, part: str) -> int:
        return max((r.step for r in self.session.history if r.part == part), default=0)

    def _compact(self, shape: Shape) -> dict[str, Any]:
        s = summary(shape)
        return {
            "bbox": {k: list(s["bbox"][k]) for k in ("min", "max", "size")},
            "volume": s["volume"],
            "faces": s["topology"]["faces"],
            "edges": s["topology"]["edges"],
            "solids": s["topology"]["solids"],
            "valid": s["validity"]["is_valid"],
            "closed": s["validity"]["is_closed"],
        }

    def _commit(self, part: str, shape: Shape, op: str, params: dict, new: bool,
                rigid: bool = False) -> dict:  # fmt: skip
        # rigid: the part was only moved or turned, nothing in it can be a new defect.
        shape = as_shape(shape)
        warnings = []
        if not shape.solids() or solid_volume(shape) <= TOL:
            raise CadError(
                f"{op} on {part!r} left no solid material.",
                "Check positions and sizes: the operation removed everything or produced a"
                " flat shape.",
            )
        before = None if new else self.session.get(part)
        known = [] if new or rigid or self._replaying else (self._near_misses(part) or [])
        if new:
            self.session.add_part(part, shape, op, **params)
        else:
            self.session.replace_part(part, shape, op, **params)
        if not validity(shape)["is_valid"]:
            raise CadError(
                f"{op} produced an invalid solid for {part!r}.",
                "Try other values (e.g. a smaller radius) or another order of operations.",
            )
        if not self._replaying and not rigid:  # edit_step describes the final state only
            warnings = self._state_warnings(part, before, known)
        out: dict[str, Any] = {
            "step": len(self.session.history),
            "op": op,
            "part": part,
            "part_summary": self._compact(shape),
        }
        if before is not None:
            vb = solid_volume(before)
            out["delta"] = {
                "volume": rnd(solid_volume(shape) - vb, 3),
                "faces": len(faces_of(shape)) - len(faces_of(before)),
            }
            if not self.named:
                out["entity_ids"] = "renumbered: call list_entities again before using F#/E# ids"
        if self.named:
            out |= self._changes(part, before)
        out["warnings"] = warnings
        return out

    def _state_warnings(self, part: str, before: Shape | None, known: list[NearMiss],
                        old: tuple[Shape, list[NearMiss]] | None = None) -> list[str]:  # fmt: skip
        """What looks wrong in the current version of a part and was not there `before`.
        old: the part before an edit, and its near misses: those still there are said shortly."""
        shape, warnings, known_before = self.session.get(part), [], known
        given = self._as_given(part)  # what an imported file already had is not a defect made here
        n = len(shape.solids())
        if n > (len(given.solids()) if given else 1):
            warnings.append(
                f"{part!r} now has {n} disjoint solids: the new material does not touch the"
                " rest. Check positions if this is unintended."
            )
        if given is not None:
            if id(given) not in self._given_near:
                same = shape is given
                found = self._near_misses(part) if same else find_near_misses(given)
                self._given_near[id(given)] = (given, found or [])
            known = [*known, *self._given_near[id(given)][1]]
        # Only what this operation created: ids change, so compare kinds and positions.
        new_ones = [
            m for m in self._near_misses(part) or []
            if not any(k.kind == m.kind and math.dist(k.center, m.center) < 0.5 for k in known)
        ]  # fmt: skip
        if before is not None and self.named:
            # The middle of a long groove moves when something else cuts it: compare names too.
            was = {(m.kind, _pair_of(before, m)): m.min_mm for m in known_before}
            same = [was.get((m.kind, _pair_of(shape, m))) for m in new_ones]
            new_ones = [m for m, w in zip(new_ones, same, strict=True)
                        if w is None or m.min_mm < w - 0.05]  # fmt: skip
        if self.assembly:
            new_ones, roots = self._unwanted(part, new_ones), self._roots()
            seen: dict[tuple, float] = {}  # the same detail repeated: only the first time
            if before is not None:
                for m in known_before:
                    key = (m.kind, self._sides(before, m, roots))
                    seen[key] = min(m.min_mm, seen.get(key, m.min_mm))
            fresh = []
            for m in new_ones:
                key = (m.kind, self._sides(shape, m, roots))
                if m.kind == "edge_contact" or m.min_mm < seen.get(key, math.inf) - SAME:
                    fresh.append(m)
                    seen[key] = m.min_mm
            new_ones = fresh
            if old is not None:
                was = {(m.kind, self._sides(old[0], m, roots), round(m.min_mm, 1)) for m in old[1]}
                still = [
                    m for m in new_ones
                    if (m.kind, self._sides(shape, m, roots), round(m.min_mm, 1)) in was
                ]  # fmt: skip
                new_ones = [m for m in new_ones if m not in still]
                if still:
                    told = "; ".join(" / ".join(m.faces) for m in still[:MAX_NEAR])
                    warnings.append(self._with_names(part, (
                        f"Not changed by this edit: {len(still)} thin or narrow place(s) already"
                        f" reported on {part!r} ({told}). See check_validity; accept_warnings if"
                        " they are meant.")))  # fmt: skip
        # A contact line at the tip of a sliver is the same defect: say it once.
        walls = [set(m.faces) for m in new_ones if m.kind != "edge_contact"]
        new_ones = [
            m for m in new_ones
            if m.kind != "edge_contact" or not any(w <= set(m.faces) for w in walls)
        ]  # fmt: skip
        drawn: dict[str, list[NearMiss]] = {}  # both sides come from one body: its own width
        for m in new_ones:
            if body := self._drawn(shape, m):
                drawn.setdefault(body, []).append(m)
        new_ones = [m for m in new_ones if not any(m in ms for ms in drawn.values())]
        if drawn and not self._replaying and before is not None:
            most = [f"{b} ({rnd(min(m.min_mm for m in ms), 2):g} mm)" for b, ms in drawn.items()]
            warnings.append(f"Thin on purpose? {', '.join(most[:MAX_NEAR])}: this is the width it"
                            " was drawn with. Nothing to do if that is what you want.")  # fmt: skip
        near = [
            f"{'DEFECT TO FIX' if m.is_defect else 'Possible near miss'}: {m.message()}"
            for m in new_ones[:MAX_NEAR]
        ]
        warnings += [self._with_names(part, m) for m in near] if self.named else near
        if len(new_ones) > MAX_NEAR:
            warnings.append(f"... and {len(new_ones) - MAX_NEAR} more: see check_validity.")
        had = [] if before is None else list(closed_cavities(before))
        had += closed_cavities(given) if given is not None else []
        for c in closed_cavities(shape):
            if not any(_boxes_overlap(c, h) for h in had):  # not one that only changed size
                warnings.append(_cavity_message(part, c))
        return warnings

    def _drawn(self, shape: Shape, m: NearMiss) -> str | None:
        """The feature whose own width is this thin wall or gap: both faces come from one body."""
        names = get_names(shape) if self.named else None
        if names is None or m.kind == "edge_contact" or m.tapers:
            return None
        a, b = ({n.rpartition(".")[0] for n in names[int(f[1:])]} for f in m.faces)
        return min(a & b, default=None)

    def _as_given(self, part: str) -> Shape | None:
        """The shape an imported part came with, moved as the part was; None for a part modelled
        here."""
        calls = self._live_calls().values()
        if part not in self._given or not (
            self.session.history[-1].op == "import_model"
            or any(c.tool == "import_model" and c.args["part"] == part for c in calls)
        ):
            return None
        given = self._given[part][1]
        moves = [r for r in self.session.history
                 if r.part == part and r.op in ("move_part", "rotate_part")]  # fmt: skip
        if not moves:
            return given
        key = (id(given), str([r.params for r in moves]))
        if self._given_moved.get(part, (None,))[0] != key:
            now = given
            for p in (r.params for r in moves):
                if "vector" in p:
                    now = now.translate(tuple(p["vector"]))
                else:
                    axis = Axis(tuple(p["axis_point"]), tuple(unit(p["axis_direction"])))
                    now = now.rotate(axis, p["angle"])
            self._given_moved[part] = (key, copy_names(given, now))
        return self._given_moved[part][1]

    def _near_misses(self, part: str) -> list[NearMiss] | None:
        """Near misses of the current version of a part (cached by step)."""
        shape = self.session.get(part)
        step = self._part_step(part)
        if step not in self._near or self._near[step][0] is not shape:
            self._near[step] = (shape, find_near_misses(shape))
        return self._near[step][1]

    def _apply(self, part: str, tool: Shape, mode: str, op: str, params: dict,
               axis: np.ndarray | None = None, sides: Any = (),
               caps: tuple[str, str] | None = None) -> dict:  # fmt: skip
        """Apply a tool body to a part. axis, sides, caps: how to name its faces (B4)."""
        if self.named:
            self._name_tool(tool, axis, sides, caps)
        if mode == "new":
            if part in self.session.names:
                raise CadError(
                    f"Part {part!r} already exists.",
                    "Use mode 'add', 'cut' or 'intersect' to modify it, or another name.",
                )
            return self._record(tool, op, mode, self._commit(part, tool, op, params, new=True))
        if part not in self.session.names:
            raise CadError(
                f"No part named {part!r} to {mode} with.",
                f"Use mode 'new' to create it. Existing parts: {self.session.names}.",
            )
        base = self.session.get(part)
        if mode == "add":
            result = base + tool
        elif mode == "cut":
            if base.distance_to(tool) > TOL:
                raise CadError(
                    f"The {op} tool body does not touch part {part!r}: nothing to cut.",
                    "Check the position/direction against the part bbox (get_state).",
                )
            result = base - tool
        else:
            result = base & tool
        if self.named:
            result = track(as_shape(result), [base, tool])
        out = self._commit(part, result, f"{op}:{mode}", params, new=False)
        if mode == "cut" and out["delta"]["volume"] > -TOL:
            raise CadError(
                f"The {op} cut removed no material from {part!r}.",
                "The tool body only touches the part. Move it into the material.",
            )
        if mode == "add":
            out["warnings"] += self._refill_warnings(part, tool, base)
            if op == "combine":  # the holes of the other part can be filled by this one
                out["warnings"] += self._refill_warnings(params["tool_part"], base, tool)
        return self._record(tool, op, mode, out)

    def _record(self, body: Shape, op: str, mode: str, out: dict) -> dict:
        rec = self.session.history[-1]
        if op.startswith("extrude_"):
            out["spans"] = spans(body)
        self._features[rec.step] = (rec, body, op, mode)
        return out

    # ---- entity access ----------------------------------------------------------------
    def _parse_ref(self, ref: str) -> _Ref:
        part, _, ent = ref.partition(":")
        if self.named and part not in self.session.names and len(self.session.names) == 1:
            part, ent = self.session.names[0], ref
        self.session.get(part)
        if self.named and ent:
            index = self._names(part)
            kind = "edge" if "/" in ent or re.fullmatch(r"E\d+", ent) else "face"
            hit = index.find_edges(ent) if kind == "edge" else index.find_faces(ent)
            if len(hit) > 1:
                shown = index.edge_names if kind == "edge" else index.face_names
                raise CadError(f"{ref!r} covers {len(hit)} {kind}s.",
                               f"Pick one: {[shown[i] for i in hit[:12]]}.")  # fmt: skip
            return _Ref(part, kind, hit[0])
        if not ent:
            return _Ref(part)
        kind = {"F": "face", "E": "edge"}.get(ent[:1])
        if kind is None or not ent[1:].isdigit():
            raise CadError(
                f"Bad entity reference {ref!r}.", "Use 'part', 'part:F<i>' or 'part:E<i>'."
            )
        return _Ref(part, kind, self._check_index(part, kind, int(ent[1:])))

    def _check_index(self, part: str, kind: str, i: int) -> int:
        shape = self.session.get(part)
        n = len(faces_of(shape) if kind == "face" else edges_of(shape))
        if not 0 <= i < n:
            p = "F" if kind == "face" else "E"
            raise CadError(
                f"{part!r} has no {kind} {p}{i} (valid: {p}0..{p}{n - 1}).",
                "Ids change after every modification: call list_entities to get current ids.",
            )
        return i

    def _edges_from(self, part: str, edges, edge_filter, ids_step) -> list[Edge]:
        if (edges is None) == (edge_filter is None):
            raise CadError(
                "Give exactly one of 'edges' (e.g. "
                + ("['base.top/base.left']" if self.named else "['E3', 'E7']")
                + ") or 'edge_filter'.",
                "Get ids from list_entities(kind='edge'), or select geometrically with a filter.",
            )
        current = self._part_step(part)
        if ids_step is not None and edges is not None and ids_step != current:
            raise CadError(
                f"Edge ids were read at step {ids_step}, but {part!r} was modified at step"
                f" {current}: ids are stale.",
                "Call list_entities again and use the new ids.",
            )
        shape = self.session.get(part)
        all_edges = edges_of(shape)
        if edge_filter is not None:
            idx = [e["index"] for e in self._select(part, "edge", edge_filter)]
        elif self.named:
            idx = [i for ref in edges for i in self._names(part).find_edges(ref)]
        else:
            idx = []
            for ref in edges:
                if not (ref[:1] == "E" and ref[1:].isdigit()):
                    raise CadError(f"Bad edge id {ref!r}.", "Edge ids look like 'E3'.")
                idx.append(self._check_index(part, "edge", int(ref[1:])))
        _, seams = edge_face_map(shape)
        bad = [f"E{i}" for i in idx if seams[i]]
        if bad:
            raise CadError(
                f"{bad} are seam edges (the parametric seam of a cylinder/cone), not real creases.",
                "Pick the circular edges at the ends instead.",
            )
        return [all_edges[i] for i in sorted(set(idx))]

    # ---- entity listing / selection ---------------------------------------------------
    def _entities(self, part: str, kind: str) -> list[dict[str, Any]]:
        shape = self.session.get(part)
        if kind == "face":
            faces = faces_of(shape)
            out = kept(shape, "face_info", lambda: [
                face_info(f, i, with_bbox=False) for i, f in enumerate(faces)])  # fmt: skip
        else:
            owners, seams = edge_face_map(shape)
            edges = edges_of(shape)
            out = kept(shape, "edge_info", lambda: [
                edge_info(e, i, owners[i], seams[i]) for i, e in enumerate(edges)])  # fmt: skip
        out = [dict(e) for e in out]  # the callers add and remove keys
        shown = None
        if self.named:
            index = self._names(part)
            shown = index.face_names if kind == "face" else index.edge_names
        for i, info in enumerate(out):
            info["index"] = i
            if shown:
                out[i] = {"id": info.pop("id"), "name": shown[i], **info}
        return out

    def _select(self, part: str, kind: str, flt: dict[str, Any] | None) -> list[dict]:
        ents = self._entities(part, kind)
        flt = dict(flt or {})
        allowed = {"type", "normal", "parallel_to", "perpendicular_to", "radius", "convex",
                   "on_face", "extreme", "near", "limit"}  # fmt: skip
        if self.named:
            allowed |= {"name", "feature", "between"}
        unknown = set(flt) - allowed
        if unknown:
            raise CadError(
                f"Unknown filter key(s) {sorted(unknown)}.", f"Valid: {sorted(allowed)}."
            )
        types = FACE_TYPES if kind == "face" else EDGE_TYPES
        if "type" in flt and flt["type"] not in types:
            raise CadError(f"Unknown {kind} type {flt['type']!r}.", f"Valid: {types}.")

        def direction_of(e: dict) -> np.ndarray | None:
            for k in ("normal", "axis_dir", "dir"):
                if k in e:
                    return np.array(e[k], float)
            return None

        sel = ents
        if self.named:
            sel = self._select_by_name(part, kind, flt, sel)
        if "type" in flt:
            sel = [e for e in sel if e["type"] == flt["type"]]
        if "normal" in flt:
            n = unit(flt["normal"], "normal")
            sel = [e for e in sel if "normal" in e and np.dot(e["normal"], n) > 1 - ANG_TOL]
        for key, want_parallel in (("parallel_to", True), ("perpendicular_to", False)):
            if key in flt:
                d = unit(flt[key], key)
                keep = []
                for e in sel:
                    v = direction_of(e)
                    if v is None:
                        continue
                    c = abs(float(np.dot(v, d)))
                    if (want_parallel and c > 1 - ANG_TOL) or (not want_parallel and c < ANG_TOL):
                        keep.append(e)
                sel = keep
        if "radius" in flt:
            sel = [e for e in sel if abs(e.get("radius", -1e9) - flt["radius"]) < 1e-3]
        if "convex" in flt:
            sel = [e for e in sel if e.get("convex") == flt["convex"]]
        if "on_face" in flt:
            fid = flt["on_face"]
            if kind != "edge":
                raise CadError("'on_face' only applies to edges.")
            if self.named:
                on = {f"F{i}" for i in self._names(part).find_faces(str(fid))}
            else:
                i = int(str(fid)[1:]) if str(fid)[1:].isdigit() else -1
                on = {f"F{self._check_index(part, 'face', i)}"}
            sel = [e for e in sel if on & set(e["faces"])]
        if "extreme" in flt:
            if flt["extreme"] not in EXTREMES:
                raise CadError(f"Unknown extreme {flt['extreme']!r}.", f"Valid: {EXTREMES}.")
            side, ax = flt["extreme"].split("_")
            k = "xyz".index(ax)
            pts = [self._anchor(part, kind, e["index"])[k] for e in sel]
            if pts:
                target = max(pts) if side == "max" else min(pts)
                sel = [e for e, p in zip(sel, pts, strict=True) if abs(p - target) < 1e-4]
        if "near" in flt:
            p = np.array(flt["near"], float)
            sel = sorted(
                sel, key=lambda e: np.linalg.norm(self._anchor(part, kind, e["index"]) - p)
            )
        if "limit" in flt:
            sel = sel[: int(flt["limit"])]
        if not sel:
            present = sorted({e["type"] for e in ents})
            raise CadError(
                f"Filter {flt} selects no {kind} of {part!r}.",
                f"{part!r} has {len(ents)} {kind}s of types {present}. Relax the filter, or call"
                f" list_entities(part='{part}', kind='{kind}') without filter.",
            )
        return sel

    def _anchor(self, part: str, kind: str, i: int) -> np.ndarray:
        shape = self.session.get(part)
        if kind == "face":
            return np.array(tuple(faces_of(shape)[i].center()))
        return np.array(tuple(edge_point(edges_of(shape)[i])))

    # ---- registration ------------------------------------------------------------------
    def _register(self) -> None:  # noqa: C901 - flat list of tool definitions
        a = self._add
        # Query tools
        a("get_state",
          "Report of the model: per part bbox, volume, area, topology, validity; with"
          " detail='full' also every face (F#) and edge (E#) with geometry. Read-only.",
          {"detail": {"type": "string", "enum": ["summary", "full"]},
           "part": {**PART, "description": "Report only this part (default: all)."},
           "parts": {"type": "array", "items": {"type": "string"}}},
          [], self.t_get_state)  # fmt: skip
        a("list_entities",
          "List faces or edges of a part, optionally filtered geometrically. Returns ids"
          " (F#/E#) valid for the part's current version (ids_step).",
          {"part": PART, "kind": {"type": "string", "enum": ["face", "edge"]},
           "filter": {"type": "object", "description":
                      "Optional keys: type (face: plane|cylinder|cone|sphere|torus; edge:"
                      " line|circle|...), normal (planar faces, axis or vector), parallel_to,"
                      " perpendicular_to (edge direction / face normal or axis), radius,"
                      " convex (cylinders: true=boss, false=hole), on_face (edges: 'F3'),"
                      " extreme (max_x|min_x|max_y|min_y|max_z|min_z), near ([x,y,z], sorts"
                      " by distance), limit (int)."}},
          ["part", "kind"], self.t_list_entities)  # fmt: skip
        a("measure",
          "Minimum distance between two items, plus the angle between them when both are"
          " planar faces or straight edges. Items: 'part', 'part:F3', 'part:E5' or a point"
          " [x, y, z].",
          {"a": {"anyOf": [{"type": "string"}, POINT]},
           "b": {"anyOf": [{"type": "string"}, POINT]}},
          ["a", "b"], self.t_measure)  # fmt: skip
        a("bbox", "Axis-aligned bounding box of a part (mm).", {"part": PART}, ["part"],
          self.t_bbox)  # fmt: skip
        a("mass_properties", "Volume (mm3), area (mm2) and center of mass of a part.",
          {"part": PART}, ["part"], self.t_mass)  # fmt: skip
        a("check_validity",
          "Validity of parts (valid B-rep, closed, single solid), cavities sealed inside the"
          " material, interferences between parts,"
          " and near misses: slivers, narrow gaps and edge-only contacts that are valid but"
          " rarely intended, each with the render arguments (`look_at`) that show it.",
          {"part": PART}, [], self.t_validity)  # fmt: skip
        a("history", "Modelling steps so far: step, tool, part and arguments (see edit_step).",
          {}, [], self.t_history)  # fmt: skip
        a("render",
          "Render PNG views of a part with labelled faces/edges. Views: top, bottom, front,"
          " rear, left, right, iso, iso_<front|back>_<left|right>_<top|bottom>. Returns the"
          " image files and, per view, the camera directions and the visible ids. labels:"
          " 'faces' (default), 'none' for a clean look at the shape, 'edges', 'all' (crowded),"
          " or a list of ids (['F2', 'E7']) to find specific entities.",
          {"part": PART, "views": {"type": "array", "items": {"type": "string"},
                                   "minItems": 1, "maxItems": 6},
           "labels": {"anyOf": [
               {"type": "string", "enum": ["faces", "edges", "all", "none"]},
               {"type": "array", "items": {"type": "string"}, "minItems": 1}],
               "description": "'faces', 'edges', 'all', 'none', or a list of ids."},
           "focus": {**POINT, "description": "Zoom on this global point [x, y, z]."},
           "focus_size": {**POS, "description": "With focus: height of the image in mm."},
           **({"assembly": {"type": "boolean", "description": "Render the whole assembly,"
                            " without labels, instead of a part."},
               "colors": {"type": "string", "enum": ["distinct", "realistic"],
                          "description": "'realistic': those of set_appearance; default: a"
                          " different colour for each face."},
               "surroundings": {"type": "boolean", "description": "With assembly: also show the"
                                " surroundings (default false)."}} if self.assembly else {})},
          [], self.t_render)  # fmt: skip
        # History tools
        a(
            "undo",
            "Undo the last modelling operation. Right after edit_step, delete_step, move_step,"
            " set_insert_point or rename: take back that whole change.",
            {},
            [],
            self.t_undo,
            True,
        )
        a("revert_to", "Go back to the state right after `step` (0 = empty model).",
          {"step": {"type": "integer", "minimum": 0}}, ["step"], self.t_revert, True)  # fmt: skip
        a("delete_part", "Remove a part.", {"part": PART}, ["part"], self.t_delete, True)
        # Construction tools
        common = {"part": PART, "mode": MODE,
                  "base_center": {**POINT, "description": "Center [x, y, z] of the START face:"
                                  " the extrusion begins there and goes `distance` along"
                                  " `direction`. NOT the middle of the body: [0, 0, 0] with '+Z'"
                                  " and distance 30 gives Z=0 to Z=30. The result says what it"
                                  " `spans`."},
                  "direction": DIRECTION,
                  "distance": {**POS, "description": "Extrusion length (mm)."},
                  "symmetric": {"type": "boolean", "description": "If true, extrude distance/2"
                                " on each side of base_center (total = distance)."}}  # fmt: skip
        a("extrude_rectangle",
          "Rectangular prism: a rectangle centered on base_center, perpendicular to"
          " direction, extruded by distance. `size` gives the rectangle side along each of"
          " the two other global axes, e.g. direction '+Z' with size {'x': 40, 'y': 30}. For an"
          " inclined direction (vector): {'u': 40, 'v': 30}, u horizontal, v up the slope.",
          {**common,
           "size": {"type": "object", "description": "Side lengths along the two global axes"
                    " perpendicular to direction, e.g. {'x': 40, 'y': 30}.",
                    "additionalProperties": POS}},
          ["part", "mode", "base_center", "direction", "size", "distance"],
          self.t_extrude_rectangle, True)  # fmt: skip
        a("extrude_circle",
          "Cylinder: a circle of `radius` centered on base_center, perpendicular to"
          " `direction`, extruded by distance along it.",
          {**common, "radius": POS},
          ["part", "mode", "base_center", "direction", "radius", "distance"],
          self.t_extrude_circle, True)  # fmt: skip
        a("hole",
          "Drill a cylindrical hole into a part. `entry_point` is the center of the hole"
          " on the entry surface, or of a coaxial hole already there (counterbore, in either"
          " order); `direction` points into the material. Give `depth`, or"
          " `through: true` to go from the entry point to the far side of the part: it"
          " crosses every wall ahead in `direction` (a warning lists them if there are"
          " several) and nothing behind the entry point. To drill one wall only, give a depth.",
          {"part": PART, "entry_point": POINT, "direction": DIRECTION, "diameter": POS,
           "depth": POS, "through": {"type": "boolean"}},
          ["part", "entry_point", "direction", "diameter"], self.t_hole, True)  # fmt: skip
        a("hole_circle",
          "Macro: `count` identical holes equally spaced on a circle (bolt pattern)."
          " `center` is the circle center on the entry face, `axis` the drilling direction"
          " (into the material), `pitch_diameter` the circle diameter. Angles: for a Z axis"
          " 0 deg = +X and 90 deg = +Y; for X: 0 = +Y, 90 = +Z; for Y: 0 = +Z, 90 = +X;"
          " inclined: 0 = horizontal, 90 = up the slope. `depth` or `through` as in `hole`."
          " One undoable step; returns the hole centers.",
          {"part": PART, "center": POINT, "axis": DIRECTION,
           "pitch_diameter": POS, "count": {"type": "integer", "minimum": 2},
           "diameter": POS, "start_angle": NUM, "depth": POS, "through": {"type": "boolean"}},
          ["part", "center", "axis", "pitch_diameter", "count", "diameter"],
          self.t_hole_circle, True)  # fmt: skip
        a("fillet",
          "Round edges of a part with `radius`. Select edges by ids (['E3', 'E7'], from"
          " list_entities) or by `edge_filter`. Returns the `edges` it rounded, with their"
          " position, direction and neighbour faces: check that they are the ones you meant.",
          {"part": PART, "radius": POS, "edges": IDS, "edge_filter": EDGE_FILTER,
           "ids_step": {"type": "integer", "minimum": 0,
                        "description": "ids_step returned by list_entities (stale-id check)."}},
          ["part", "radius"], self.t_fillet, True)  # fmt: skip
        a("chamfer",
          "Bevel edges of a part by `distance` (and `distance2` for an asymmetric"
          " chamfer). Select edges by ids or by `edge_filter`. Returns the `edges` it"
          " cut, like fillet.",
          {"part": PART, "distance": POS, "distance2": POS, "edges": IDS,
           "edge_filter": EDGE_FILTER, "ids_step": {"type": "integer", "minimum": 0}},
          ["part", "distance"], self.t_chamfer, True)  # fmt: skip
        self._register_advanced()
        self._register_patterns()
        self._register_sketches()
        self._register_editing()
        self._register_history()
        self._register_shaping()
        if self.named:
            self._register_naming()
        if self.relations:
            self._register_relations()
        if self.assembly:
            self._register_assembly()
            self._register_materials()
            self._register_accepted()
            self._register_appearance()
            self._register_surroundings()
            self._register_checklists()
            if self.electronics:
                self._register_circuit()
        if self.parameters:
            self._register_parameters()

    # ---- query implementations ---------------------------------------------------------
    def t_get_state(self, detail: str = "summary", parts: list[str] | None = None,
                    part: str | None = None) -> dict:  # fmt: skip
        if part is not None:
            parts = list(dict.fromkeys([part, *(parts or [])]))
        if parts:
            for p in parts:
                self.session.get(p)
        state = self.session.state_report(detail, parts)
        if self.named:
            for p, report in state["parts"].items():
                index = self._names(p)
                if detail == "summary":
                    names = list(dict.fromkeys(ns[0] for ns in index.faces))
                    report["face_names"] = names[:MAX_NAMES]
                    continue
                for f, n in zip(report["faces"], index.face_names, strict=True):
                    f["name"] = n
                for e, n in zip(report["edges"], index.edge_names, strict=True):
                    e["name"] = n
                    e.pop("faces", None)
        if live := self._live_sketches():
            state["sketches"] = {k: {"origin": vec(s.origin), "normal": vec(s.normal),
                                     "contours": [c.name for c in s.contours]}
                                 for k, s in live.items()}  # fmt: skip
        if self._params:
            state["parameters"] = self._parameter_rows()
        return {"state": state}

    def t_list_entities(self, part: str, kind: str, filter: dict | None = None) -> dict:  # noqa: A002
        ents = self._select(part, kind, filter) if filter else self._entities(part, kind)
        for e in ents:
            e.pop("index", None)
            if self.named:  # the name of an edge already says which faces meet there
                e.pop("faces", None)
        return {"part": part, "kind": kind, "ids_step": self._part_step(part),
                "count": len(ents), "entities": ents}  # fmt: skip

    def _item(self, item: str | list[float]) -> tuple[Shape, str, np.ndarray | None]:
        """Shape for a measure item, its label, and its direction if planar/straight."""
        if isinstance(item, list):
            return Vertex(*item), f"point {item}", None
        if self.assembly and (placed := self._placed_item(item)) is not None:
            return placed[0], item, placed[1]
        if self.named and (whole := self._one_surface(item)) is not None:
            return whole
        ref = self._parse_ref(item)
        shape = self.session.get(ref.part)
        if ref.kind is None:
            return shape, item, None
        if ref.kind == "face":
            f: Face = faces_of(shape)[ref.index]
            d = np.array(tuple(f.normal_at(f.center()))) if f.geom_type.name == "PLANE" else None
            return f, item, d
        e: Edge = edges_of(shape)[ref.index]
        d = None
        if e.geom_type.name == "LINE" and e.length > 1e-6:
            d = np.array(tuple(e.position_at(1) - e.position_at(0)))
            d /= np.linalg.norm(d)
        return e, item, d

    def _one_surface(self, item: str) -> tuple[Shape, str, np.ndarray | None] | None:
        """A hole through two walls is two faces of one cylinder: the first stands for its axis."""
        part, _, ent = item.partition(":")
        if part not in self.session.names and len(self.session.names) == 1:
            part, ent = self.session.names[0], item
        if part not in self.session.names or not ent or "/" in ent:
            return None
        hit = self._names(part).find_faces(ent)
        faces = [faces_of(self.session.get(part))[i] for i in hit]
        if len(faces) < 2 or any(f.geom_type.name != "CYLINDER" for f in faces):
            return None
        one = faces[0].axis_of_rotation
        if any(not f.axis_of_rotation.is_coaxial(one, 1e-4, 1e-3)
               or abs(f.radius - faces[0].radius) > 1e-4 for f in faces):  # fmt: skip
            return None
        return Compound(children=[copy.copy(f) for f in faces]), item, None

    def t_measure(self, a: str | list[float], b: str | list[float]) -> dict:
        if self.assembly:
            self._measured_apart(a, b)
        sa, la, da = self._item(a)
        sb, lb, db = self._item(b)
        out: dict[str, Any] = {"a": la, "b": lb, "min_distance": 0.0}
        distance, pa, pb = sa.distance_to_with_closest_points(sb)  # slow: once for all
        out |= {"min_distance": rnd(distance), "closest_points": [vec(pa), vec(pb)]}
        if da is not None and db is not None:
            c = float(np.clip(np.dot(da, db), -1, 1))
            out["angle_deg"] = rnd(math.degrees(math.acos(c)), 3)
            if abs(abs(c) - 1) < ANG_TOL and isinstance(sa, Face) and isinstance(sb, Face):
                gap = float(np.dot(np.array(tuple(sb.center())) - np.array(tuple(sa.center())), da))
                out["parallel_plane_gap"] = rnd(abs(gap))
        if self.assembly:
            out |= _round_and_overlap(sa, sb, da, db, distance)
        return out

    def t_bbox(self, part: str) -> dict:
        shape = self.session.get(part)
        bb = shape.bounding_box()
        return {
            "part": part,
            "min": vec(bb.min),
            "max": vec(bb.max),
            "size": vec(bb.size),
            "center": vec(bb.center()),
            "single_solid": len(shape.solids()) == 1,
        }

    def t_mass(self, part: str) -> dict:
        return {"part": part, **mass_properties(self.session.get(part))}

    def t_validity(self, part: str | None = None) -> dict:
        names = [part] if part else self.session.names
        out = {"parts": {n: validity(self.session.get(n)) for n in names}}
        for n in names:
            if cavities := closed_cavities(self.session.get(n)):
                out["parts"][n]["closed_cavities"] = cavities
            found = self._near_misses(n)
            if found is None:
                out["parts"][n]["near_misses"] = "not checked: the part is too complex"
            else:
                if self.assembly and (wanted := len(found) - len(self._unwanted(n, found))):
                    out["parts"][n]["accepted_near_misses"] = wanted
                    found = self._unwanted(n, found)
                out["parts"][n]["near_misses"] = [m.to_dict() for m in found]
                if self.named:
                    shown = self._names(n).face_names
                    for d in out["parts"][n]["near_misses"]:
                        d["message"] = self._with_names(n, d["message"])
                        d["faces"] = [shown[int(f[1:])] for f in d["faces"]]
        if part is None and len(names) > 1:
            out["interferences"] = self.session.interferences()
        return out

    def t_history(self) -> dict:
        calls, rows = self._live_calls(), []
        for r in self.session.history:
            row = r.to_dict()
            if c := calls.get(r.step):  # the arguments as given: what edit_step can change
                given = as_text({k: v for k, v in c.args.items() if k != "part"})
                row = {"step": r.step, "tool": c.tool, **({"part": r.part} if r.part else {}),
                       "args": given}  # fmt: skip
                if c.feature:
                    row["feature"] = c.feature
                if "at" in c.args and c.point:  # computed: the point in args is only a start
                    row["placed_at"] = vec(c.point)
            rows.append(row)
        out = {"step": len(self.session.history), "history": rows}
        if self._waiting:
            out["waiting"] = [
                {"step": s, "tool": c.tool, "args": as_text(c.args),
                 **({"feature": c.feature} if c.feature else {})}
                for s, c in self._waiting_calls()
            ]  # fmt: skip
        return out

    def t_render(self, part: str | None = None, views: list[str] | None = None,
                 labels: str | list[str] = "faces", focus: list[float] | None = None,
                 focus_size: float | None = None, assembly: bool = False,
                 colors: str = "distinct", surroundings: bool = False) -> dict:  # fmt: skip
        from ingeniforge.kernel.render import render_views

        if assembly:
            if part is not None:
                raise CadError("Give either 'part' or 'assembly', not both.")
            return self._render_assembly(views or ["iso"], focus, focus_size, colors, surroundings)
        names = self.session.names
        if not names:
            raise CadError("Nothing to render: the model is empty.", "Create a part first.")
        if part is None:
            if len(names) > 1:
                raise CadError("Several parts exist: say which one to render.", f"Parts: {names}.")
            part = names[0]
        if focus_size is not None and focus is None:
            raise CadError("focus_size needs a 'focus' point [x, y, z].")
        names = None  # shown on the image instead of F#
        if self.named:
            index = self._names(part)
            names = {f"F{i}": n for i, n in enumerate(index.face_names)}
            if isinstance(labels, list):
                labels = [
                    f"E{i}" if edge else f"F{i}" for ref in labels
                    for edge in ["/" in ref or bool(re.fullmatch(r"E\d+", ref))]
                    for i in (index.find_edges(ref) if edge else index.find_faces(ref))
                ]  # fmt: skip
        self._renders += 1
        out_dir = self.workdir / f"render_{self._renders:03d}"
        rendered = render_views(
            self.session.get(part), out_dir, views=views or ["iso"], size=self.image_size,
            labels=labels, focus=focus, focus_size=focus_size, shown=names,
            looks=self._drawn_looks([(part, None)]) if colors == "realistic" else None,
        )  # fmt: skip
        out = {"part": part, "views": [r.to_dict() for r in rendered],
               "images": [str(r.file) for r in rendered]}  # fmt: skip
        if self.named:
            for v in out["views"]:
                v["visible_faces"] = [names[f] for f in v["visible_faces"]]
                v["visible_edges"] = {e: index.edge_names[int(e[1:])] for e in v["visible_edges"]}
                if "unlabeled" in v:
                    v["unlabeled"] = [names.get(x, x) for x in v["unlabeled"]]
        return out

    # ---- history implementations --------------------------------------------------------
    def t_undo(self) -> dict:
        if (out := self._undo_edit()) is not None:
            return out
        self._stay_after_insertion(len(self.session.history) - 1)
        rec = self.session.undo()
        return {"undone": rec.to_dict(), "step": len(self.session.history),
                "parts": self.session.names}  # fmt: skip

    def t_revert(self, step: int) -> dict:
        self._stay_after_insertion(step)
        undone = self.session.revert_to(step)
        return {"undone_steps": [r.step for r in undone], "step": len(self.session.history),
                "parts": self.session.names}  # fmt: skip

    def t_delete(self, part: str) -> dict:
        self.session.remove_part(part)
        return {"deleted": part, "step": len(self.session.history), "parts": self.session.names}

    # ---- construction implementations ---------------------------------------------------
    def t_extrude_rectangle(self, part: str, mode: str, base_center: list[float],
                            direction: str, size: dict, distance: float,
                            symmetric: bool = False) -> dict:  # fmt: skip
        d = unit(direction)
        k = axis_index(d)
        params = {"base_center": base_center, "direction": direction, "size": size,
                  "distance": distance, "symmetric": symmetric}  # fmt: skip
        if k is None:
            return self._inclined_box(part, mode, d, params)
        others = [ax for i, ax in enumerate("xyz") if i != k]
        keys = {key.lower() for key in size}
        if keys != set(others):
            raise CadError(
                f"For direction {direction}, `size` needs exactly the keys {others},"
                f" got {sorted(size)}.",
                f"Example: size={{'{others[0]}': 40, '{others[1]}': 30}}.",
            )
        dims = [0.0, 0.0, 0.0]
        for key, v in size.items():
            if not _type_ok(v, "number") or v <= 0:
                raise CadError(f"size.{key} must be a number > 0, got {v!r}.")
            dims["xyz".index(key.lower())] = float(v)
        dims[k] = float(distance)
        c = np.array(base_center, float) + (0 if symmetric else 1) * d * distance / 2
        box = Solid.make_box(*dims).translate(tuple(c - np.array(dims) / 2))
        return self._apply(
            part,
            box,
            mode,
            "extrude_rectangle",
            params,
        )

    def _inclined_box(self, part: str, mode: str, d: np.ndarray, params: dict) -> dict:
        size, distance = params["size"], params["distance"]
        if set(size) != {"u", "v"}:
            raise CadError(
                f"The direction is inclined: `size` needs the keys ['u', 'v'], got {sorted(size)}.",
                "u is the horizontal side, v the side going up the slope. Example:"
                " size={'u': 40, 'v': 30}.",
            )
        u, v = plane_axes(d)
        start = np.array(params["base_center"], float)
        if params["symmetric"]:
            start = start - d * distance / 2
        sk = Sketch("box", start, d, u, v, [], False)
        spec = {"rectangle": {"size": [size["u"], size["v"]]}}
        c = build_contour(spec, "box", 0, sk)
        sides = [(role, p + d * distance / 2) for role, p in c.sides]
        box = Solid.extrude(c.face, tuple(d * distance))
        out = self._apply(part, box, mode, "extrude_rectangle", params,
                          axis=d, sides=sides)  # fmt: skip
        out["size_axes"] = {"u": vec(u), "v": vec(v)}
        return out

    def t_extrude_circle(self, part: str, mode: str, base_center: list[float],
                         direction: str | list[float], radius: float, distance: float,
                         symmetric: bool = False) -> dict:  # fmt: skip
        d = unit(direction)
        start = np.array(base_center, float) - (d * distance / 2 if symmetric else 0)
        cyl = Solid.make_cylinder(radius, distance, Plane(origin=tuple(start), z_dir=tuple(d)))
        return self._apply(
            part,
            cyl,
            mode,
            "extrude_circle",
            {
                "base_center": base_center,
                "direction": direction,
                "radius": radius,
                "distance": distance,
                "symmetric": symmetric,
            },
            axis=d,
        )

    def t_hole(
        self,
        part: str,
        entry_point: list[float],
        direction: str | list[float],
        diameter: float,
        depth: float | None = None,
        through: bool = False,
    ) -> dict:
        tool, walls = self._hole_body(part, entry_point, direction, diameter, depth, through)
        out = self._apply(part, tool, "cut", "hole",
                          {"entry_point": entry_point, "direction": direction,
                           "diameter": diameter, "depth": depth, "through": through},
                          axis=unit(direction), caps=("start", "end"))  # fmt: skip
        out["warnings"] += self._walls_warning([(entry_point, walls)])
        return out

    def _hole_body(self, part, entry_point, direction, diameter, depth, through):
        """The body to cut and, for a through hole, the walls it crosses: (start, end) depths."""
        if (depth is None) == (not through):
            raise CadError(
                "Give either `depth` (blind hole) or `through: true`, not both or neither."
            )
        shape = self.session.get(part)
        d = unit(direction)
        p = np.array(entry_point, float)
        if through:
            lo, hi, walls = _through_range(shape, p, d, diameter / 2)
            return _cylinder(p, d, diameter / 2, lo, hi), walls
        tool = _cylinder(p, d, diameter / 2, -1e-3, depth)  # start a hair outside the surface
        at = Vertex(*entry_point)  # the distance to the solid is also 0 inside the material
        on_surface = min(f.distance_to(at) for f in shape.faces()) <= 1e-3
        if not on_surface and not _is_opening(shape, p, d):
            raise CadError(
                f"entry_point {entry_point} is not on the surface of {part!r}.",
                "Put the entry point on the face you drill from (see bbox / list_entities),"
                " with direction pointing into the material.",
            )
        if not _meets(shape, _cylinder(p, d, diameter / 2, 1e-3, depth)):
            back = _meets(shape, _cylinder(p, -d, diameter / 2, 1e-3, depth))
            raise CadError(
                f"This hole goes away from {part!r}: from {vec(p, 3)} along {vec(d, 3)} there is no"
                " material to remove.",
                f"The material is on the other side: use direction {vec(-d, 3)}." if back
                else "Check the entry point, the direction and the diameter: a hole already there"
                " may have removed this material.",
            )  # fmt: skip
        return tool, []

    def _walls_warning(self, holes: list[tuple[list[float], list[tuple[float, float]]]]) -> list:
        """Tell when through holes cross several separate walls (once, not at each edit)."""
        several = [(p, w) for p, w in holes if len(w) > 1]
        key = ("(walls)", sum(len(w) for _, w in several))  # not a part: see Call.filled
        if not several:
            return []
        self._filled.append(key)
        if key in self._told:
            return []
        p, walls = max(several, key=lambda h: len(h[1]))
        depths = ", ".join(f"{rnd(a, 2):g} to {rnd(b, 2):g} mm" for a, b in walls)
        who = "This hole cuts" if len(holes) == 1 else f"{len(several)} of {len(holes)} holes cut"
        return [
            f"{who} {len(walls)} separate walls: from {vec(p, 3)}, material is crossed at"
            f" depths {depths}. Nothing to do if you meant all of them; if only the"
            f" first wall was meant, undo and use depth {rnd(walls[0][1], 3):g} instead of through."
        ]

    def t_hole_circle(
        self,
        part: str,
        center: list[float],
        axis: str | list[float],
        pitch_diameter: float,
        count: int,
        diameter: float,
        start_angle: float = 0.0,
        depth: float | None = None,
        through: bool = False,
    ) -> dict:
        d = unit(axis)
        ref, other = circle_axes(d)  # angles counter-clockwise seen from the + axis
        body = None
        points, walls = [], []
        for i in range(count):
            a = math.radians(start_angle + 360.0 * i / count)
            p = np.array(center, float) + pitch_diameter / 2 * (
                math.cos(a) * ref + math.sin(a) * other
            )
            points.append([rnd(c) for c in p])
            h, crossed = self._hole_body(part, points[-1], axis, diameter, depth, through)
            walls.append((points[-1], crossed))
            if self.named:
                name_body(h, f"{self._feature}.{i + 1}", d, (), ("start", "end"))
            body = h if body is None else self._fused([body, h])
        out = self._apply(part, body, "cut", "hole_circle",
                          {"center": center, "axis": axis, "pitch_diameter": pitch_diameter,
                           "count": count, "diameter": diameter, "start_angle": start_angle,
                           "depth": depth, "through": through})  # fmt: skip
        out["hole_centers"] = points
        out["warnings"] += self._walls_warning(walls)
        return out

    def _edge_op(self, op: str, part: str, edges, edge_filter, ids_step, apply) -> dict:
        sel = self._edges_from(part, edges, edge_filter, ids_step)
        shape = self.session.get(part)
        order = shape.edges()
        self._note_selection(part, [order.index(e) for e in sel])
        try:
            result = apply(shape, sel)
        except Exception as e:
            shortest = min(ed.length for ed in sel)
            raise CadError(
                f"{op} failed on {len(sel)} edge(s) of {part!r} ({type(e).__name__}).",
                f"The size is probably too large for the adjacent faces (shortest selected"
                f" edge: {shortest:.3g} mm). Try a smaller value, fewer edges, or apply"
                f" {op} before cutting holes/pockets nearby.",
            ) from None
        ids = [f"E{shape.edges().index(e)}" for e in sel] if len(sel) < 50 else f"{len(sel)} edges"
        if self.named:
            result = track_edges(as_shape(result), shape, sel, self._feature)
        out = self._commit(part, result, op, {"edges": ids}, new=False)
        return {**out, "edges": self._selected}

    def t_fillet(self, part: str, radius: float, edges: list[str] | None = None,
                 edge_filter: dict | None = None, ids_step: int | None = None) -> dict:  # fmt: skip
        return self._edge_op("fillet", part, edges, edge_filter, ids_step,
                             lambda s, sel: s.fillet(radius, sel))  # fmt: skip

    def t_chamfer(self, part: str, distance: float, distance2: float | None = None,
                  edges: list[str] | None = None, edge_filter: dict | None = None,
                  ids_step: int | None = None) -> dict:  # fmt: skip
        return self._edge_op("chamfer", part, edges, edge_filter, ids_step,
                             lambda s, sel: s.chamfer(distance, distance2, sel))  # fmt: skip


def _pair_of(shape: Shape, m: NearMiss) -> frozenset:
    """Names of the faces of a near miss, the same from one step to the next."""
    names = get_names(shape) or []
    return frozenset(names[int(f[1:])][:1] if int(f[1:]) < len(names) else f for f in m.faces)
