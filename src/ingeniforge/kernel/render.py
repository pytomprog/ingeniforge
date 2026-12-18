"""Headless, on-demand multi-view rendering with per-face colors and entity labels.

Backend: VTK offscreen. EGL is forced by default (works without any display server,
validated on NVIDIA). Override with the VTK_DEFAULT_OPENGL_WINDOW environment
variable (e.g. vtkXOpenGLRenderWindow, vtkOSOpenGLRenderWindow) before import.

View convention (global frame, right-handed, Z up). `look` is the direction the
camera looks TOWARD (camera -> model):

    view    look   up    screen-right        camera placed on
    top     -Z     +Y    +X                  +Z side (above)
    bottom  +Z     -Y    +X                  -Z side (below)
    front   +Y     +Z    +X                  -Y side
    rear    -Y     +Z    -X                  +Y side
    right   -X     +Z    +Y                  +X side
    left    +X     +Z    -Y                  -X side

Isometric corners are named iso_<front|back>_<left|right>_<top|bottom> after the
side the camera sits on, e.g. iso_front_right_top: camera at (+X, -Y, +Z) looking
toward (-1, +1, -1), up +Z. "iso" is an alias of iso_front_right_top. Any other view
is a ViewSpec(name, look, up). All views use orthographic (parallel) projection.

Every image carries a banner with the view name and its axes, plus an X/Y/Z triad
(X red, Y green, Z blue) in the lower-left corner; the same information is returned
as text metadata (RenderedView), with the ids of the labeled (visible) entities.
"""

from __future__ import annotations

import colorsys
import contextlib
import functools
import itertools
import math
import os
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

WINDOW = "VTK_DEFAULT_OPENGL_WINDOW"
# Must be set before the VTK OpenGL module creates its first render window. Windows and Mac draw
# off screen with their own.
if sys.platform.startswith("linux"):
    os.environ.setdefault(WINDOW, "vtkEGLRenderWindow")

import numpy as np  # noqa: E402
import vtkmodules.vtkRenderingFreeType  # noqa: E402,F401  (text rendering)
import vtkmodules.vtkRenderingOpenGL2  # noqa: E402,F401  (registers OpenGL factories)
from build123d import Face, Shape  # noqa: E402
from OCP.BRep import BRep_Tool  # noqa: E402
from OCP.TopAbs import TopAbs_REVERSED  # noqa: E402
from OCP.TopLoc import TopLoc_Location  # noqa: E402
from vtkmodules.util.numpy_support import (  # noqa: E402
    numpy_to_vtk,
    numpy_to_vtkIdTypeArray,
    vtk_to_numpy,
)
from vtkmodules.vtkCommonCore import vtkFloatArray, vtkPoints  # noqa: E402
from vtkmodules.vtkCommonDataModel import (  # noqa: E402
    vtkCellArray,
    vtkImageData,
    vtkPolyData,
)
from vtkmodules.vtkCommonMath import vtkMatrix4x4  # noqa: E402
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals  # noqa: E402
from vtkmodules.vtkIOImage import vtkPNGReader, vtkPNGWriter  # noqa: E402
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor  # noqa: E402
from vtkmodules.vtkRenderingCore import (  # noqa: E402
    vtkActor,
    vtkActor2D,
    vtkPolyDataMapper,
    vtkPolyDataMapper2D,
    vtkProperty,
    vtkRenderer,
    vtkRenderWindow,
    vtkTextActor,
    vtkWindowToImageFilter,
)

from ingeniforge.kernel.cached import edges_of, faces_of, place_of  # noqa: E402
from ingeniforge.kernel.errors import CadError  # noqa: E402
from ingeniforge.kernel.labels import (  # noqa: E402
    LabelItem,
    PlacedLabel,
    edge_spots,
    face_spots,
    place_labels,
)
from ingeniforge.kernel.measure import edge_point, mesh_together, triangles  # noqa: E402
from ingeniforge.kernel.report import edge_face_map  # noqa: E402

Vec3 = tuple[float, float, float]

DEFAULT_VIEWS: tuple[str, ...] = ("iso",)
LABEL_MODES = ("faces", "edges", "all", "none")
LABEL_FONT_SIZE = 16  # px, kept readable at 640x480
EDGE_SAMPLES = 41  # odd: the middle sample is the middle of the edge
TRIAD_PX = 140  # square kept free for the axis triad, lower-left corner


@dataclass(frozen=True)
class ViewSpec:
    """A camera definition. `look`: direction camera -> model; `up`: screen up.

    `zoom` > 1 magnifies. `hide` removes faces (by id, e.g. "F3"); `isolate` keeps
    only the listed faces opaque and ghosts the others. Both are about the view only.
    """

    name: str
    look: Vec3
    up: Vec3
    zoom: float = 1.0
    hide: tuple[str, ...] = ()
    isolate: tuple[str, ...] = ()

    def validated(self) -> ViewSpec:
        look, up = np.asarray(self.look, float), np.asarray(self.up, float)
        if look.shape != (3,) or up.shape != (3,):
            raise CadError(
                f"View {self.name!r}: look and up need 3 components.",
                "Example: look=(0, 1, 0), up=(0, 0, 1).",
            )
        if np.linalg.norm(look) < 1e-9 or np.linalg.norm(up) < 1e-9:
            raise CadError(
                f"View {self.name!r}: look and up must be non-zero vectors.",
                "Example: look=(0, 1, 0), up=(0, 0, 1).",
            )
        cos = abs(np.dot(look, up)) / (np.linalg.norm(look) * np.linalg.norm(up))
        if cos > 0.999:
            raise CadError(
                f"View {self.name!r}: up is parallel to look.",
                "Choose an up vector perpendicular to look, e.g. +Z for side views.",
            )
        if self.zoom <= 0:
            raise CadError(f"View {self.name!r}: zoom must be > 0.", "Use 1.0 for a full fit.")
        return self

    @property
    def look_unit(self) -> np.ndarray:
        v = np.asarray(self.look, float)
        return v / np.linalg.norm(v)

    @property
    def up_unit(self) -> np.ndarray:
        """Up vector orthogonalised against look."""
        d = self.look_unit
        u = np.asarray(self.up, float)
        u = u - np.dot(u, d) * d
        return u / np.linalg.norm(u)

    @property
    def right_unit(self) -> np.ndarray:
        return np.cross(self.look_unit, self.up_unit)


def _iso_views() -> dict[str, ViewSpec]:
    views = {}
    for fb, lr, tb in itertools.product(("front", "back"), ("left", "right"), ("top", "bottom")):
        cam = np.array(
            [
                1.0 if lr == "right" else -1.0,
                -1.0 if fb == "front" else 1.0,
                1.0 if tb == "top" else -1.0,
            ]
        )
        name = f"iso_{fb}_{lr}_{tb}"
        views[name] = ViewSpec(name, tuple(-cam), (0.0, 0.0, 1.0))
    return views


PRESET_VIEWS: dict[str, ViewSpec] = {
    "top": ViewSpec("top", (0, 0, -1), (0, 1, 0)),
    "bottom": ViewSpec("bottom", (0, 0, 1), (0, -1, 0)),
    "front": ViewSpec("front", (0, 1, 0), (0, 0, 1)),
    "rear": ViewSpec("rear", (0, -1, 0), (0, 0, 1)),
    "right": ViewSpec("right", (-1, 0, 0), (0, 0, 1)),
    "left": ViewSpec("left", (1, 0, 0), (0, 0, 1)),
    **_iso_views(),
}
PRESET_VIEWS["iso"] = ViewSpec("iso", PRESET_VIEWS["iso_front_right_top"].look, (0, 0, 1))


def resolve_view(view: str | ViewSpec) -> ViewSpec:
    if isinstance(view, ViewSpec):
        return view.validated()
    if view in PRESET_VIEWS:
        return PRESET_VIEWS[view]
    raise CadError(
        f"Unknown view {view!r}.",
        f"Valid views: {sorted(PRESET_VIEWS)}, or a custom ViewSpec(name, look, up).",
    )


def axis_label(v: np.ndarray, digits: int = 3) -> str:
    """Direction as a compact axis combination: '+Y', '-X+Y-Z', '-X+Y+2Z'.

    Falls back to '(x, y, z)' (unit vector, 3 decimals) when the components are not
    small integer multiples of each other.
    """
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    nz = np.abs(v[np.abs(v) > 1e-6])
    ratios = v / nz.min()
    if np.allclose(ratios, np.round(ratios), atol=1e-3) and np.abs(ratios).max() <= 4:
        parts = []
        for r, axis in zip(np.round(ratios).astype(int), "XYZ", strict=True):
            if r:
                mag = "" if abs(r) == 1 else str(abs(r))
                parts.append(("+" if r > 0 else "-") + mag + axis)
        return "".join(parts)
    return "(" + ", ".join(f"{c:.{digits}f}" for c in v) + ")"


@dataclass
class RenderedView:
    """Text metadata returned with each image, so the agent knows what it shows."""

    view: str
    file: Path
    look: str
    up: str
    screen_right: str
    zoom: str = ""
    visible_faces: list[str] = field(default_factory=list)
    visible_edges: list[str] = field(default_factory=list)
    unlabeled: list[str] = field(default_factory=list)  # visible, but no free spot
    label_boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    label_anchors: dict[str, tuple[float, float]] = field(default_factory=dict)  # px

    @property
    def description(self) -> str:
        return (
            f"{self.view}: camera looks toward {self.look}; screen up = {self.up}, "
            f"screen right = {self.screen_right}" + (f"; {self.zoom}" if self.zoom else "")
        )

    def to_dict(self) -> dict[str, Any]:
        out = {
            "view": self.view,
            "file": str(self.file),
            "look": self.look,
            "up": self.up,
            "screen_right": self.screen_right,
            "description": self.description,
            "visible_faces": self.visible_faces,
            "visible_edges": self.visible_edges,
        }
        if self.unlabeled:
            out["unlabeled"] = self.unlabeled
            out["unlabeled_note"] = (
                "visible but not labelled (overlap): render these ids alone with labels=[...]"
            )
        return out


SHINE = {"matte": (0.0, 1), "satin": (0.12, 12), "glossy": (0.45, 50), "metal": (0.6, 18)}


def face_palette(n: int) -> list[Vec3]:
    """n visually distinct RGB colors (golden-ratio hue spacing)."""
    colors = []
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        s = 0.55 + 0.25 * (i % 2)
        v = 0.95 - 0.15 * ((i // 2) % 2)
        colors.append(colorsys.hsv_to_rgb(h, s, v))
    return colors


# ---- geometry -> VTK ---------------------------------------------------------------


def _tessellate(face, tolerance: float, angular_tolerance: float, meshed: bool = False):
    return triangles(face, tolerance, angular_tolerance, meshed)


def _polydata(pts: np.ndarray, tri: np.ndarray) -> vtkPolyData:
    cells = np.hstack([np.full((len(tri), 1), 3, dtype=np.int64), tri]).ravel()
    points = vtkPoints()
    points.SetData(numpy_to_vtk(pts, deep=True))
    polys = vtkCellArray()
    polys.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
    pd = vtkPolyData()
    pd.SetPoints(points)
    pd.SetPolys(polys)
    return pd


def _sample_edge(edge, samples: int = 48, step: float | None = None) -> np.ndarray:
    """Points along an edge: 2 for lines (drawing) or one every `step` mm if given."""
    if step:
        n = max(2, int(np.ceil(edge.length / step)) + 1)
    else:
        n = 2 if edge.geom_type.name == "LINE" else samples
    if edge.length <= 1e-6 or step:
        return np.array([tuple(edge_point(edge, float(t))) for t in np.linspace(0, 1, n)])
    curve = edge.geom_adaptor()  # at equal steps of its parameter: much faster than of its length
    ts = np.linspace(curve.FirstParameter(), curve.LastParameter(), n)
    return np.array([(p.X(), p.Y(), p.Z()) for p in map(curve.Value, map(float, ts))])


def _lines_polydata(polylines: list[np.ndarray]) -> vtkPolyData:
    sizes = [len(pl) for pl in polylines]
    points = vtkPoints()
    lines = vtkCellArray()
    if polylines:
        points.SetData(numpy_to_vtk(np.concatenate(polylines), deep=True))
        starts = np.cumsum([0, *sizes[:-1]])
        cells = [np.r_[n, np.arange(s, s + n)] for s, n in zip(starts, sizes, strict=True)]
        cells = np.concatenate(cells).astype(np.int64)
        lines.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
    pd = vtkPolyData()
    pd.SetPoints(points)
    pd.SetLines(lines)
    return pd


def _vtk_matrix(m: np.ndarray) -> vtkMatrix4x4:
    out = vtkMatrix4x4()
    out.DeepCopy(m.ravel().tolist())
    return out


_meshes: OrderedDict[tuple, tuple[Any, vtkPolyData, int]] = OrderedDict()
MESH_POINTS = 1_000_000  # kept between images, about 100 MB
_mesh_points = 0


def _face_meshes(faces: list, tolerance: float, angles: list[float]) -> list[vtkPolyData]:
    """The triangles of each face where its body was made, not where it is put: the same for
    every copy of a part and wherever it moves. Kept from one image to the next."""
    global _mesh_points
    homes = [f.wrapped.Located(TopLoc_Location()) for f in faces]
    keys = [(hash(h), h.Orientation() == TopAbs_REVERSED, tolerance, a)
            for h, a in zip(homes, angles, strict=True)]  # fmt: skip
    found: dict[tuple, vtkPolyData] = {}
    missing: dict[tuple, tuple[Any, Any]] = {}
    for key, home, face in zip(keys, homes, faces, strict=True):
        held = _meshes.get(key)
        if held is not None and held[0].IsSame(home):
            _meshes.move_to_end(key)
            found[key] = held[1]
        else:
            missing.setdefault(key, (home, face))
    done = {}
    for angle in {k[-1] for k in missing}:
        alike = [Face(h) for k, (h, _) in missing.items() if k[-1] == angle]
        done[angle] = mesh_together(alike, tolerance, angle)
    for key, (home, face) in missing.items():
        pts, tri = _tessellate(Face(home), tolerance, key[-1], done[key[-1]])
        poly = _polydata(pts, tri)
        if face.geom_type.name != "PLANE":
            smooth = vtkPolyDataNormals()  # Gouraud shading on curved faces
            smooth.SetInputData(poly)
            smooth.SplittingOff()
            smooth.ConsistencyOn()
            smooth.Update()
            poly = smooth.GetOutput()
        found[key] = poly
        if key in _meshes:
            _mesh_points -= _meshes.pop(key)[2]
        _meshes[key] = (home, poly, len(pts))
        _mesh_points += len(pts)
    while _mesh_points > MESH_POINTS:
        _mesh_points -= _meshes.popitem(last=False)[1][2]
    return [found[k] for k in keys]


# ---- rendering -----------------------------------------------------------------------


PROBE = """
import vtkmodules.vtkRenderingOpenGL2
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkRenderWindow
w = vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(32, 32); w.AddRenderer(vtkRenderer())
w.Render(); print("ingeniforge-drawn" if w.SupportsOpenGL() else "no")
"""


@functools.cache
def can_draw() -> bool:
    """Without a working OpenGL, VTK stops the whole program: tried once in another one. On Linux,
    the other ways to draw are tried too (VTK reads the variable for each new window)."""
    asked = os.environ.get(WINDOW)
    ways = [asked] if asked != "vtkEGLRenderWindow" else [
        asked, *(["vtkXOpenGLRenderWindow"] if os.environ.get("DISPLAY") else []),
        "vtkOSOpenGLRenderWindow"]  # fmt: skip
    for way in ways:
        env = {**os.environ, **({WINDOW: way} if way else {})}
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            done = subprocess.run([sys.executable, "-c", PROBE], stdin=subprocess.DEVNULL, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                  )  # fmt: skip
            if done.returncode == 0 and b"ingeniforge-drawn" in done.stdout:
                if way:
                    os.environ[WINDOW] = way
                return True
    return False


def _window() -> vtkRenderWindow:
    if not can_draw():
        raise CadError("This computer cannot draw images: OpenGL does not work here.",
                       "Everything else works: read the model with get_state and measure, and let"
                       " the user look at the 3D view. Updating the graphics driver may"
                       " help.")  # fmt: skip
    window = vtkRenderWindow()
    window.SetOffScreenRendering(1)
    return window


def render_views(
    shape: Shape,
    out_dir: str | Path,
    views: Sequence[str | ViewSpec] = DEFAULT_VIEWS,
    size: tuple[int, int] = (800, 600),
    labels: str | Sequence[str] = "faces",
    prefix: str = "",
    tolerance: float = 0.05,
    angular_tolerance: float = 0.2,
    focus: Sequence[float] | None = None,
    focus_size: float | None = None,
    shown: dict[str, str] | None = None,
    looks: list[tuple[Vec3, str, float]] | None = None,
) -> list[RenderedView]:
    """Render the requested views of `shape` to PNG files, one file per view.

    Faces get distinct colors. `labels` = "faces" (F<i>), "edges" (E<i>, blue
    italic), "all", "none", or a list of ids such as ["F2", "E7"]; ids are indices
    into shape.faces() / shape.edges(), the same as in the state report. Only entities
    whose anchor is visible (z-buffer test) are labeled; visible ids are in the metadata.

    Labels never overlap: a label that does not fit on its entity is moved to a free spot
    with a leader line, and dropped (listed in `unlabeled`) when there is none. Faces are
    placed before edges, large entities before small ones.

    `focus` zooms every view on a global point: the image is then `focus_size` mm high
    (default: a tenth of the part diagonal) and curves are meshed finely enough for it.

    `shown` = {"F3": "base.top"}: text drawn instead of an id.

    `looks`: (color, finish, opacity) of each face, instead of distinct colors.
    """
    if isinstance(labels, str) and labels not in LABEL_MODES:
        raise CadError(
            f"Unknown labels mode {labels!r}.",
            f"Valid modes: {list(LABEL_MODES)}, or a list of ids like ['F2', 'E7'].",
        )
    specs = [resolve_view(v) for v in views]
    if not specs:
        raise CadError("No view requested.", f"Ask for at least one view, e.g. {DEFAULT_VIEWS}.")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise CadError(f"Duplicate view names in {names}.", "Give each custom view a unique name.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = 96
    if focus is not None:
        focus_size = focus_size or shape.bounding_box().diagonal / 10
        tolerance, angular_tolerance, samples = min(tolerance, focus_size / 1000), 0.1, 720
    faces, edges = faces_of(shape), edges_of(shape)
    if looks is not None and len(looks) != len(faces):
        raise ValueError(f"{len(looks)} looks for {len(faces)} faces")
    colors = [x[0] for x in looks] if looks else face_palette(len(faces))
    face_ids = [f"F{i}" for i in range(len(faces))]
    seam = edge_face_map(shape)[1]
    edge_ids = [f"E{i}" for i in range(len(edges)) if not seam[i]]
    wanted = _wanted_labels(labels, face_ids, edge_ids)
    sizes = {f: face.area for f, face in zip(face_ids, faces, strict=True)}
    sizes |= {f"E{i}": e.length for i, e in enumerate(edges)}

    renderer = vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    face_actors: dict[str, vtkActor] = {}
    opacity: dict[str, float] = {}
    # Finer than the default for a zoom, but not on faces that stay small on screen.
    limit = focus_size / 12 if focus is not None else 0
    angles = {f: 0.15 if math.sqrt(sizes[f]) < limit else angular_tolerance for f in face_ids}
    meshes = _face_meshes(faces, tolerance, [angles[f] for f in face_ids])
    for fid, face, color, poly in zip(face_ids, faces, colors, meshes, strict=True):
        finish = None
        if looks:
            _, finish, opacity[fid] = looks[int(fid[1:])]
        face_actors[fid] = _face_actor(face, poly, color, finish)
        renderer.AddActor(face_actors[fid])

    # A short edge needs few points: one every 1/400 of what is on screen is enough.
    seen = focus_size if focus is not None else shape.bounding_box().diagonal
    edge_lines = [
        _sample_edge(e, int(np.clip(sizes[f"E{i}"] / seen * 400, 16, samples)))
        for i, e in enumerate(edges)
    ]
    edge_mapper = vtkPolyDataMapper()
    edge_mapper.SetInputData(
        _lines_polydata([pl for pl, s in zip(edge_lines, seam, strict=True) if not s])
    )
    edge_mapper.SetResolveCoincidentTopologyToPolygonOffset()
    edge_actor = vtkActor()
    edge_actor.SetMapper(edge_mapper)
    edge_actor.GetProperty().SetColor(0.1, 0.1, 0.1)
    edge_actor.GetProperty().SetLineWidth(2.0)
    renderer.AddActor(edge_actor)
    edge_samples: dict[str, np.ndarray] = {}
    for i, e in enumerate(edges):
        if f"E{i}" in wanted:
            # A closed edge starts and ends at the same point: do not sample it twice.
            t = np.linspace(0, 1, EDGE_SAMPLES, endpoint=not e.is_closed)
            edge_samples[f"E{i}"] = np.array([tuple(edge_point(e, float(x))) for x in t])

    banner = vtkTextActor()
    tp = banner.GetTextProperty()
    tp.SetFontSize(18)
    tp.SetBold(True)
    tp.SetColor(1, 1, 1)
    tp.SetBackgroundColor(0.15, 0.15, 0.15)
    tp.SetBackgroundOpacity(1.0)
    tp.SetVerticalJustificationToTop()
    banner.SetDisplayPosition(8, size[1] - 8)
    renderer.AddViewProp(banner)

    triad_renderer, triad_camera_sync = _make_triad(size)

    window = _window()
    window.SetSize(*size)
    window.SetNumberOfLayers(2)
    renderer.SetLayer(0)
    triad_renderer.SetLayer(1)
    window.AddRenderer(renderer)
    window.AddRenderer(triad_renderer)

    bb = shape.bounding_box()
    center = np.array(tuple(bb.center()))
    diag = float(np.linalg.norm(np.array(tuple(bb.size)))) or 1.0

    results: list[RenderedView] = []
    for spec in specs:
        look, up, right = spec.look_unit, spec.up_unit, spec.right_unit
        _apply_visibility(face_actors, spec, opacity)

        camera = renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center - look * 3.0 * diag))
        camera.SetViewUp(*up)
        renderer.ResetCamera()
        camera.SetParallelScale(camera.GetParallelScale() * 1.0 / spec.zoom)
        if focus is not None:
            camera.SetFocalPoint(*focus)
            camera.SetPosition(*(np.array(focus, float) - look * 3.0 * diag))
            camera.SetParallelScale(focus_size / 2)
        renderer.ResetCameraClippingRange()
        triad_camera_sync(look, up)

        meta = RenderedView(
            spec.name,
            out_dir / f"{prefix}{spec.name}.png",
            axis_label(look),
            axis_label(up),
            axis_label(right),
        )
        head = f" VIEW: {spec.name.upper()} "
        if focus is not None:
            at = ", ".join(f"{c:g}" for c in focus)
            head = f" VIEW: {spec.name.upper()}, ZOOM on ({at}), image height {focus_size:g} mm "
            meta.zoom = head.split(", ", 1)[1].strip()
        axes = (
            f" looking toward {axis_label(look, 2)}  |  up {axis_label(up, 2)}  |  "
            f"right {axis_label(right, 2)} "
        )
        one_line = f"{head} | {axes}"
        # ~10.5 px per character at font size 18: wrap when it would not fit.
        two_lines = len(one_line) * 10.5 > size[0] - 16
        banner.SetInput(f"{head}\n{axes}" if two_lines else one_line)
        top_margin = 66 if two_lines else 44

        # Pass 1 without labels: z-buffer for the visibility test.
        window.Render()
        zbuf = _zbuffer(window, size)
        offset = -look * 0.01 * diag
        hidden = set(spec.hide) | (
            {f for f in face_ids if f not in spec.isolate} if spec.isolate else set()
        )
        items: list[LabelItem] = []
        actors: dict[str, vtkTextActor] = {}
        ids = None
        if wanted:
            ids = _face_id_buffer(window, size, face_actors, hidden, [edge_actor, banner])
            usable = ids.copy()
            usable[size[1] - top_margin :] = usable[:TRIAD_PX, :TRIAD_PX] = 0
            usable[:10] = usable[-10:] = usable[:, :12] = usable[:, -12:] = 0
        for i, fid in enumerate(face_ids):
            if fid not in wanted or fid in hidden:
                continue
            actor = _label((shown or {}).get(fid, fid), (0, 0), edge=False)
            dim = _label_size(actor, renderer)
            anchors, fits = face_spots(usable == i + 1, dim)
            if anchors:
                actors[fid] = actor
                items.append(LabelItem(fid, anchors, dim, fits))
                meta.visible_faces.append(fid)
        for eid, pts in edge_samples.items():
            xys = [_visible(renderer, p + offset, zbuf, size, top_margin) for p in pts]
            if anchors := edge_spots(xys, closed=edges[int(eid[1:])].is_closed):
                actors[eid] = _label((shown or {}).get(eid, eid), (0, 0), edge=True)
                dim = _label_size(actors[eid], renderer)
                items.append(LabelItem(eid, anchors, dim, line=_densify(xys)))
                meta.visible_edges.append(eid)
        items.sort(key=lambda it: (it.id[0] == "E", -sizes[it.id]))
        placed, meta.unlabeled = place_labels(items, size, top_margin, ids)
        meta.label_boxes = {k: q.box for k, q in placed.items()}
        meta.label_anchors = {k: q.anchor for k, q in placed.items()}
        label_actors = [_leader(q, edge=k[0] == "E") for k, q in placed.items() if q.leader]
        for k, q in placed.items():
            actors[k].SetDisplayPosition(round(q.center[0]), round(q.center[1]))
            label_actors.append(actors[k])
        for a in label_actors:
            renderer.AddActor(a)

        window.Render()
        _write_png(window, meta.file)
        for a in label_actors:
            renderer.RemoveActor(a)
        results.append(meta)

    window.Finalize()
    return results


def _face_actor(face: Face, poly: vtkPolyData, color: Vec3, finish: str | None) -> vtkActor:
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(poly)
    actor = vtkActor()
    actor.SetMapper(mapper)
    if not face.wrapped.Location().IsIdentity():
        actor.SetUserMatrix(_vtk_matrix(place_of(face.wrapped)))
    prop = actor.GetProperty()
    prop.SetColor(*color)
    prop.SetAmbient(0.25)
    prop.SetDiffuse(0.75)
    if finish:
        shine, power = SHINE[finish]
        prop.SetSpecular(shine)
        prop.SetSpecularPower(power)
    return actor


def snapshot(
    shape: Shape,
    look: np.ndarray,
    up: np.ndarray,
    looks: list[tuple[Vec3, str, float]],
    points: dict[str, np.ndarray],
    pixels: int = 600,
) -> tuple[bytes, tuple[float, float], dict[str, tuple[float, float]]]:
    """A small picture of a shape alone, cut close: (PNG, its size in mm, where each point is in
    it, from 0 to 1 and from the upper left corner)."""
    right = np.cross(look, up)
    faces, edges = faces_of(shape), edges_of(shape)
    renderer = vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    for face, poly, (color, finish, opacity) in zip(
        faces, _face_meshes(faces, 0.05, [0.2] * len(faces)), looks, strict=True
    ):
        actor = _face_actor(face, poly, color, finish)
        actor.GetProperty().SetOpacity(opacity)
        renderer.AddActor(actor)
    seam = edge_face_map(shape)[1]
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(
        _lines_polydata([_sample_edge(e, 16) for e, s in zip(edges, seam, strict=True) if not s])
    )
    mapper.SetResolveCoincidentTopologyToPolygonOffset()
    lines = vtkActor()
    lines.SetMapper(mapper)
    lines.GetProperty().SetColor(0.15, 0.15, 0.15)
    renderer.AddActor(lines)

    bb = shape.bounding_box()
    centre, half = np.array(tuple(bb.center())), np.array(tuple(bb.size)) / 2
    margin = 1 + 1e-2
    wide = max(2 * float(np.abs(right) @ half), 0.1) * margin
    tall = max(2 * float(np.abs(up) @ half), 0.1) * margin
    k = pixels / max(wide, tall)
    size = (max(round(wide * k), 8), max(round(tall * k), 8))
    window = _window()
    window.SetMultiSamples(8)
    window.SetSize(*size)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    camera.SetFocalPoint(*centre)
    camera.SetPosition(*(centre - look * 3 * float(np.linalg.norm(half) or 1)))
    camera.SetViewUp(*up)
    camera.SetParallelScale(tall / 2)
    renderer.ResetCameraClippingRange()
    window.Render()
    grab = vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    writer = vtkPNGWriter()
    writer.WriteToMemoryOn()
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()
    png = vtk_to_numpy(writer.GetResult()).tobytes()
    window.Finalize()
    spots = {
        n: (float((p - centre) @ right / wide + 0.5), float(0.5 - (p - centre) @ up / tall))
        for n, p in points.items()
    }
    return png, (wide, tall), {n: (min(max(x, 0), 1), min(max(y, 0), 1))
                               for n, (x, y) in spots.items()}  # fmt: skip


def _seam_flags(shape, faces, edges) -> list[bool]:
    index = {e: i for i, e in enumerate(edges)}
    flags = [False] * len(edges)
    for face in faces:
        for e in face.edges():
            i = index.get(e)
            if i is not None and BRep_Tool.IsClosed_s(e.wrapped, face.wrapped):
                flags[i] = True
    return flags


def _apply_visibility(
    face_actors: dict[str, vtkActor], spec: ViewSpec, opacity: dict[str, float]
) -> None:
    unknown = [f for f in (*spec.hide, *spec.isolate) if f not in face_actors]
    if unknown:
        raise CadError(
            f"View {spec.name!r} references unknown faces {unknown}.",
            f"Valid face ids: F0..F{len(face_actors) - 1}.",
        )
    for fid, actor in face_actors.items():
        actor.SetVisibility(fid not in spec.hide)
        ghost = bool(spec.isolate) and fid not in spec.isolate
        actor.GetProperty().SetOpacity(0.15 if ghost else opacity.get(fid, 1.0))


def _make_triad(size: tuple[int, int]):
    """Small X/Y/Z axes in the lower-left corner, oriented like the main camera."""
    side = 130
    ren = vtkRenderer()
    ren.SetViewport(0, 0, side / size[0], side / size[1])
    ren.InteractiveOff()
    axes = vtkAxesActor()
    axes.SetTotalLength(1.0, 1.0, 1.0)
    axes.SetShaftTypeToCylinder()
    axes.SetCylinderRadius(0.04)
    for cap in (
        axes.GetXAxisCaptionActor2D(),
        axes.GetYAxisCaptionActor2D(),
        axes.GetZAxisCaptionActor2D(),
    ):
        t = cap.GetCaptionTextProperty()
        t.SetFontSize(14)
        t.SetBold(True)
        t.ShadowOff()
        t.SetColor(0, 0, 0)
    ren.AddActor(axes)

    def sync(look: np.ndarray, up: np.ndarray) -> None:
        cam = ren.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(0.4, 0.4, 0.4)
        cam.SetPosition(*(np.array([0.4, 0.4, 0.4]) - look * 5))
        cam.SetViewUp(*up)
        cam.SetParallelScale(1.05)
        ren.ResetCameraClippingRange()

    return ren, sync


def _zbuffer(window: vtkRenderWindow, size: tuple[int, int]) -> np.ndarray:
    arr = vtkFloatArray()
    window.GetZbufferData(0, 0, size[0] - 1, size[1] - 1, arr)
    return vtk_to_numpy(arr).reshape(size[1], size[0])  # row 0 = bottom of the image


def _face_id_buffer(
    window: vtkRenderWindow,
    size: tuple[int, int],
    face_actors: dict[str, vtkActor],
    hidden: set[str],
    others: list[Any],
) -> np.ndarray:
    """Per pixel: 1 + index of the visible face, 0 elsewhere (row 0 = bottom).

    Faces are drawn once in flat colors that encode their index. Back sides are drawn
    black: they still occlude what is behind them, but are not the face itself.
    """
    black = vtkProperty()
    black.LightingOff()
    black.SetColor(0.0, 0.0, 0.0)
    saved = []
    for i, (fid, actor) in enumerate(face_actors.items(), start=1):
        saved.append((actor, actor.GetProperty(), actor.GetVisibility()))
        flat = vtkProperty()
        flat.LightingOff()
        flat.SetColor((i & 255) / 255, (i >> 8 & 255) / 255, (i >> 16) / 255)
        actor.SetProperty(flat)
        actor.SetBackfaceProperty(black)
        actor.SetVisibility(fid not in hidden)
    shown = [(o, o.GetVisibility()) for o in others]
    for o in others:
        o.SetVisibility(False)
    window.Render()
    grab = vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    rgb = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
    rgb = rgb.reshape(size[1], size[0], -1)[..., :3].astype(np.int64)
    for actor, prop, visible in saved:
        actor.SetProperty(prop)
        actor.SetBackfaceProperty(None)
        actor.SetVisibility(visible)
    for o, visible in shown:
        o.SetVisibility(visible)
    ids = rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
    ids[ids > len(face_actors)] = 0  # white background, blended border pixels
    return ids


def _visible(
    renderer: vtkRenderer,
    p: np.ndarray,
    zbuf: np.ndarray,
    size: tuple[int, int],
    top_margin: int = 44,
) -> tuple[float, float] | None:
    """Display position of an edge point if it is in frame and not occluded, else None."""
    renderer.SetWorldPoint(*p, 1.0)
    renderer.WorldToDisplay()
    x, y, z = renderer.GetDisplayPoint()
    xi, yi = int(round(x)), int(round(y))
    if not (12 <= xi < size[0] - 12 and 10 <= yi < size[1] - 10):
        return None
    if xi < TRIAD_PX and yi < TRIAD_PX:
        return None
    if yi > size[1] - top_margin:  # under the banner
        return None
    if z > zbuf[yi, xi] + 1e-4:
        return None
    return (x, y)


def _wanted_labels(labels, face_ids: list[str], edge_ids: list[str]) -> set[str]:
    if isinstance(labels, str):
        return {
            "faces": set(face_ids),
            "edges": set(edge_ids),
            "all": {*face_ids, *edge_ids},
            "none": set(),
        }[labels]
    valid = {*face_ids, *edge_ids}
    if unknown := [x for x in labels if x not in valid]:
        raise CadError(
            f"Cannot label {unknown}: unknown ids (or seam edges).",
            f"Faces are F0..F{len(face_ids) - 1}; call list_entities for the edge ids.",
        )
    return set(labels)


def _densify(xys: list[tuple[float, float] | None], step: float = 1.0) -> np.ndarray:
    """Visible samples of an edge plus points in between, at most `step` px apart."""
    out = [xy for xy in xys if xy is not None]
    for a, b in itertools.pairwise(xys):
        if a is not None and b is not None:
            n = int(np.hypot(b[0] - a[0], b[1] - a[1]) // step)
            out += [tuple(p) for p in np.linspace(a, b, n + 2)[1:-1]]
    return np.array(out)


def _label_size(actor: vtkTextActor, renderer: vtkRenderer) -> tuple[float, float]:
    out = [0.0, 0.0]
    actor.GetSize(renderer, out)
    return (out[0], out[1])


def _leader(q: PlacedLabel, edge: bool) -> vtkActor2D:
    """Thin line from the entity (marked by a dot) to its label, in pixel coordinates."""
    data = _lines_polydata([np.array([(*q.anchor, 0.0), (*q.center, 0.0)])])
    dot = vtkCellArray()
    dot.InsertNextCell(1, [0])
    data.SetVerts(dot)
    mapper = vtkPolyDataMapper2D()
    mapper.SetInputData(data)
    actor = vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*((0.85, 0.0, 0.0) if edge else (0.0, 0.0, 0.0)))
    actor.GetProperty().SetLineWidth(1.5)
    actor.GetProperty().SetPointSize(5)
    return actor


def _label(text: str, xy: tuple[float, float], edge: bool) -> vtkTextActor:
    """2D label drawn on top of the image at a pre-checked visible position."""
    actor = vtkTextActor()
    actor.SetInput(text)
    actor.SetDisplayPosition(int(xy[0]), int(xy[1]))
    prop = actor.GetTextProperty()
    prop.SetFontSize(LABEL_FONT_SIZE)
    prop.SetBold(True)
    prop.SetItalic(edge)
    prop.SetColor(*((0.0, 0.1, 0.7) if edge else (0.0, 0.0, 0.0)))
    prop.SetBackgroundColor(1.0, 1.0, 1.0)
    prop.SetBackgroundOpacity(0.9)
    prop.SetJustificationToCentered()
    prop.SetVerticalJustificationToCentered()
    return actor


def _write_png(window: vtkRenderWindow, path: Path) -> None:
    grab = vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    writer = vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputConnection(grab.GetOutputPort())
    writer.Write()


# ---- composite sheet -------------------------------------------------------------------


def read_png(path: str | Path) -> np.ndarray:
    """PNG -> (H, W, C) uint8 array, row 0 = top of the image."""
    reader = vtkPNGReader()
    reader.SetFileName(str(path))
    reader.Update()
    img = reader.GetOutput()
    w, h, _ = img.GetDimensions()
    arr = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)
    return arr[::-1]


def compose_sheet(rendered: Sequence[RenderedView], path: str | Path, cols: int = 2) -> Path:
    """Tile rendered views (each keeps its banner) into a single PNG."""
    if not rendered:
        raise CadError("Nothing to compose.", "Render at least one view first.")
    tiles = [read_png(r.file)[..., :3] for r in rendered]
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    sheet = np.full((rows * h, cols * w, 3), 255, dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = t[:h, :w]
        sheet[r * h : (r + 1) * h, c * w] = 160  # thin separators
        sheet[r * h, c * w : (c + 1) * w] = 160
    img = vtkImageData()
    img.SetDimensions(sheet.shape[1], sheet.shape[0], 1)
    img.GetPointData().SetScalars(numpy_to_vtk(sheet[::-1].reshape(-1, 3), deep=True))
    path = Path(path)
    writer = vtkPNGWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(img)
    writer.Write()
    return path


def opengl_backend() -> str:
    """Class name of the render window VTK picks in this environment."""
    window = _window()
    name = window.GetClassName()
    window.Finalize()
    return name
