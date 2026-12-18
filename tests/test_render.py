"""Offscreen on-demand rendering: view conventions, banners, labels, metadata."""

import numpy as np
import pytest

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.render import (
    DEFAULT_VIEWS,
    PRESET_VIEWS,
    ViewSpec,
    axis_label,
    compose_sheet,
    opengl_backend,
    read_png,
    render_views,
    resolve_view,
)
from ingeniforge.kernel.samples import make_plate, make_stepped_shaft

SIZE = (400, 300)


@pytest.fixture(scope="module")
def plate():
    return make_plate()


@pytest.fixture(scope="module")
def plate_views(plate, tmp_path_factory):
    out = tmp_path_factory.mktemp("views")
    names = ["iso", "top", "bottom", "front", "rear", "left", "right"]
    return {r.view: r for r in render_views(plate, out, views=names, size=SIZE)}


def test_backend_is_offscreen_capable():
    assert opengl_backend() in {
        "vtkEGLRenderWindow",
        "vtkOSOpenGLRenderWindow",
        "vtkXOpenGLRenderWindow",
        "vtkWin32OpenGLRenderWindow",
        "vtkCocoaRenderWindow",
    }


def test_presets():
    assert DEFAULT_VIEWS == ("iso",)
    assert {"top", "bottom", "front", "rear", "left", "right", "iso"} <= set(PRESET_VIEWS)
    assert sum(1 for v in PRESET_VIEWS if v.startswith("iso_")) == 8
    assert PRESET_VIEWS["iso"].look == PRESET_VIEWS["iso_front_right_top"].look


@pytest.mark.parametrize(
    ("view", "look", "up", "right"),
    [
        ("top", "-Z", "+Y", "+X"),
        ("bottom", "+Z", "-Y", "+X"),
        ("front", "+Y", "+Z", "+X"),
        ("rear", "-Y", "+Z", "-X"),
        ("right", "-X", "+Z", "+Y"),
        ("left", "+X", "+Z", "-Y"),
        ("iso", "-X+Y-Z", "-X+Y+2Z", "+X+Y"),
    ],
)
def test_view_convention(view, look, up, right):
    s = resolve_view(view)
    assert (axis_label(s.look_unit), axis_label(s.up_unit), axis_label(s.right_unit)) == (
        look,
        up,
        right,
    )


def test_iso_corner_camera_side():
    s = resolve_view("iso_back_left_bottom")
    assert axis_label(-s.look_unit) == "-X+Y-Z"  # camera sits back (+Y), left, bottom


def test_axis_label_fallback():
    assert axis_label(np.array([0.3, 0.1, 0.9])).startswith("(")


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (ViewSpec("v", (0, 0, 1), (0, 0, 2)), "parallel"),
        (ViewSpec("v", (0, 0, 0), (0, 0, 1)), "non-zero"),
        (ViewSpec("v", (0, 1), (0, 0, 1)), "3 components"),
        (ViewSpec("v", (0, 1, 0), (0, 0, 1), zoom=0), "zoom"),
    ],
)
def test_invalid_custom_views(spec, match):
    with pytest.raises(CadError, match=match):
        resolve_view(spec)


def test_unknown_view_lists_valid_ones(plate, tmp_path):
    with pytest.raises(CadError) as exc:
        render_views(plate, tmp_path, views=["bottom_left"])
    assert "iso_front_right_top" in exc.value.hint


def test_bad_requests(plate, tmp_path):
    with pytest.raises(CadError, match="labels"):
        render_views(plate, tmp_path, labels="vertices")
    with pytest.raises(CadError, match="No view"):
        render_views(plate, tmp_path, views=[])
    with pytest.raises(CadError, match="Duplicate"):
        render_views(plate, tmp_path, views=["top", "top"])
    with pytest.raises(CadError, match="unknown faces"):
        render_views(plate, tmp_path, views=[ViewSpec("v", (0, 1, 0), (0, 0, 1), hide=("F99",))])


def test_images_nonempty_with_banner_and_triad(plate_views):
    for name, r in plate_views.items():
        img = read_png(r.file)[..., :3].astype(int)
        assert img.shape[:2] == (SIZE[1], SIZE[0]), name
        assert np.any(img < 245, axis=-1).mean() > 0.05, f"{name} looks empty"
        banner = img[10:24, 10:150]
        assert (banner.sum(axis=-1) < 150).mean() > 0.4, f"{name}: no dark banner"
        # Triad: at least 2 of the X (red), Y (green), Z (blue) axes are visible (the
        # third may point at the camera).
        c = img[-130:, :130]
        r, g, b = c[..., 0], c[..., 1], c[..., 2]
        shown = [
            ((r > 150) & (g < 80) & (b < 80)).sum() > 10,
            ((g > 120) & (r < 80) & (b < 80)).sum() > 10,
            ((b > 150) & (r < 80) & (g < 80)).sum() > 10,
        ]
        assert sum(shown) >= 2, f"{name}: triad missing"


def test_visible_faces_metadata(plate_views):
    # Plate faces: F1 top (+Z), F4 bottom (-Z), F5 front (-Y), F6 rear, F0 left, F9 right.
    assert plate_views["top"].visible_faces == ["F1"]
    assert plate_views["bottom"].visible_faces == ["F4"]
    assert "F5" in plate_views["front"].visible_faces
    assert "F6" in plate_views["rear"].visible_faces
    assert "F0" in plate_views["left"].visible_faces
    assert "F9" in plate_views["right"].visible_faces
    assert {"F1", "F5", "F9"} <= set(plate_views["iso"].visible_faces)
    assert "F4" not in plate_views["iso"].visible_faces
    d = plate_views["front"].to_dict()
    assert d["look"] == "+Y" and d["screen_right"] == "+X"
    assert "front" in d["description"] and d["file"].endswith("front.png")


def test_edge_labels(tmp_path):
    (r,) = render_views(make_stepped_shaft(), tmp_path, views=["front"], labels="edges")
    assert r.visible_faces == []
    assert r.visible_edges and all(e.startswith("E") for e in r.visible_edges)
    assert "E0" not in r.visible_edges  # seam edge, never labeled


def test_hide_and_isolate(plate, tmp_path):
    views = [
        ViewSpec("no_top", (0, 0, -1), (0, 1, 0), hide=("F1",)),
        ViewSpec("only_hole", (1, -1, -1), (0, 0, 1), isolate=("F10",)),
    ]
    hidden, isolated = render_views(plate, tmp_path, views=views)
    assert hidden.visible_faces == []  # top hidden; the bottom face is back-facing
    assert set(isolated.visible_faces) <= {"F10"}


def test_compose_sheet(plate_views, tmp_path):
    rendered = [plate_views[v] for v in ("iso", "top", "front")]
    sheet = read_png(compose_sheet(rendered, tmp_path / "sheet.png", cols=2))
    assert sheet.shape[:2] == (2 * SIZE[1], 2 * SIZE[0])
    with pytest.raises(CadError):
        compose_sheet([], tmp_path / "empty.png")


def test_pointed_cone_renders(tmp_path):
    # Regression: a label anchor on the apex has no normal (gp_Vec zero norm).
    from build123d import Cone

    from ingeniforge.kernel.report import shape_report

    cone = Cone(bottom_radius=15, top_radius=0, height=45)
    (r,) = render_views(cone, tmp_path, views=["iso"])
    assert r.visible_faces
    assert {f["type"] for f in shape_report(cone)["faces"]} == {"cone", "plane"}


# ---- label placement -------------------------------------------------------------------


def make_rounded_tray():
    """Open tray: thin walls and rounded corners, many close edges."""
    from ingeniforge.mcp_server.tools import CadToolbox

    tb = CadToolbox()
    calls = [
        ("extrude_rectangle", {"part": "t", "mode": "new", "base_center": [0, 0, 0],
                               "direction": "+Z", "size": {"x": 60, "y": 40}, "distance": 30}),
        ("fillet", {"part": "t", "radius": 5, "edge_filter": {"type": "line",
                                                              "parallel_to": "Z"}}),
        ("shell", {"part": "t", "thickness": 2,
                   "face_filter": {"normal": "+Z", "extreme": "max_z"}}),
    ]  # fmt: skip
    for name, args in calls:
        assert tb.call(name, args)["ok"]
    return tb.session.get("t")


def make_chamfered_block():
    """Thin chamfer faces and a small hole: faces smaller than their label."""
    from build123d import Axis, Box, Cylinder, chamfer

    block = Box(60, 40, 20)
    return chamfer(block.edges().group_by(Axis.Z)[-1], 1.5) - Cylinder(3, 20)


def overlaps(boxes):
    from itertools import combinations

    from ingeniforge.kernel.labels import boxes_overlap

    return [(a, b) for a, b in combinations(boxes, 2) if boxes_overlap(boxes[a], boxes[b])]


def placed_labels(r):
    from ingeniforge.kernel.labels import PlacedLabel

    out = {}
    for k, b in r.label_boxes.items():
        a, c = r.label_anchors[k], ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        out[k] = PlacedLabel(a, c, b, np.hypot(a[0] - c[0], a[1] - c[1]) > 1)
    return out


def leader_conflicts(placed):
    """Pairs (leader, other) where the leader crosses the other leader or label."""
    from ingeniforge.kernel.labels import _segments_cross, _segments_hit_boxes

    bad = []
    for a, p in placed.items():
        for b, q in placed.items():
            if a == b or not p.leader:
                continue
            seg = np.array([p.anchor]), np.array([p.center])
            hit = _segments_hit_boxes(*seg, np.array([q.box])).any()
            if q.leader:
                hit |= _segments_cross(*seg, np.array([q.anchor]), np.array([q.center])).any()
            if hit:
                bad.append((a, b))
    return bad


@pytest.mark.parametrize("size", [(640, 480), (800, 600)])
@pytest.mark.parametrize("part", ["plate", "shaft", "tray", "chamfered"])
def test_labels_never_overlap(part, size, plate, tmp_path):
    shape = {
        "plate": lambda: plate,
        "shaft": make_stepped_shaft,
        "tray": make_rounded_tray,
        "chamfered": make_chamfered_block,
    }[part]()
    views = ["iso", "top", "front", "bottom"]
    for r in render_views(shape, tmp_path, views=views, labels="all", size=size):
        assert overlaps(r.label_boxes) == [], r.view
        assert leader_conflicts(placed_labels(r)) == [], r.view
        visible = {*r.visible_faces, *r.visible_edges}
        assert set(r.label_boxes) | set(r.unlabeled) == visible  # nothing lost silently
        assert not set(r.label_boxes) & set(r.unlabeled)
        assert not any(u.startswith("F") for u in r.unlabeled), r.unlabeled
        for x0, y0, x1, y1 in r.label_boxes.values():
            assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]
            assert y1 - y0 >= 12  # readable text height


def test_naive_placement_overlapped(tmp_path, monkeypatch):
    """The check above is meaningful: labels put on their first anchor do collide."""
    from ingeniforge.kernel import render as R

    def naive(items, size, top_margin=44, face_ids=None):
        out = {}
        for it in items:
            (x, y), (w, h) = it.anchors[0], it.dim
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            out[it.id] = R.PlacedLabel((x, y), (x, y), box, False)
        return out, []

    monkeypatch.setattr(R, "place_labels", naive)
    (r,) = render_views(make_rounded_tray(), tmp_path, labels="all", size=(640, 480))
    assert len(overlaps(r.label_boxes)) >= 5


def test_place_labels_priority_and_drop():
    from ingeniforge.kernel.labels import LabelItem, place_labels

    # 200 anchors packed in 60 x 30 px: far more labels than free space around them.
    items = [
        LabelItem(f"E{i}", [(320.0 + 3 * (i % 20), 240.0 + 3 * (i // 20))], (40.0, 18.0))
        for i in range(200)
    ]
    items.append(LabelItem("F0", [(350.0, 250.0)], (30.0, 18.0)))  # faces win over edges
    placed, dropped = place_labels(items, (640, 480))
    assert "F0" in placed and any(q.leader for q in placed.values())
    assert dropped and len(placed) + len(dropped) == 201
    assert overlaps({k: q.box for k, q in placed.items()}) == []
    assert leader_conflicts(placed) == []


def test_label_selected_ids(plate, tmp_path):
    (r,) = render_views(plate, tmp_path, labels=["F1", "E2"])
    assert set(r.label_boxes) | set(r.unlabeled) <= {"F1", "E2"} and "F1" in r.label_boxes
    with pytest.raises(CadError, match="unknown ids"):
        render_views(plate, tmp_path, labels=["F999"])


# ---- label anchors ---------------------------------------------------------------------


def project(p, shape, view, size, img_scale):
    """Orthographic projection in px, origin at the image centre (camera aims at the bbox)."""
    from ingeniforge.kernel.render import resolve_view

    spec, c = resolve_view(view), np.array(tuple(shape.bounding_box().center()))
    d = np.array(tuple(p)) - c
    return (size[0] / 2 + img_scale * d @ spec.right_unit,
            size[1] / 2 + img_scale * d @ spec.up_unit)  # fmt: skip


def test_face_label_is_on_the_face_not_in_its_hole(tmp_path):
    from build123d import Box, Cylinder

    from ingeniforge.kernel.render import face_palette, read_png

    ring = Box(60, 60, 10) - Cylinder(24, 10)  # face centre is in the hole
    size = (640, 480)
    top = next(i for i, f in enumerate(ring.faces()) if f.normal_at().Z > 0.99)
    for view in ("top", "iso"):
        (r,) = render_views(ring, tmp_path, views=[view], size=size)
        x, y = r.label_anchors[f"F{top}"]
        (clean,) = render_views(ring, tmp_path, views=[view], size=size, labels="none")
        img = read_png(clean.file)[::-1][..., :3].astype(float)
        px = img[round(y), round(x)]
        assert px.min() < 240  # not the white seen through the hole
        hue = np.array(face_palette(len(ring.faces()))[top])  # same hue as the face color
        assert px @ hue / np.linalg.norm(px) / np.linalg.norm(hue) > 0.99, view
        if view == "top":  # on the material, in a corner of the plate
            assert np.hypot(x - 320, y - 240) > 24 * 480 / 100


def test_partly_hidden_floor_is_labelled(tmp_path):
    tray = make_rounded_tray()
    floor = next(
        i for i, f in enumerate(tray.faces())
        if f.geom_type.name == "PLANE" and f.normal_at().Z > 0.99 and abs(f.center().Z - 2) < 1e-6
    )  # fmt: skip
    (r,) = render_views(tray, tmp_path, views=["iso"], size=(640, 480))
    assert f"F{floor}" in r.visible_faces and f"F{floor}" in r.label_anchors


def test_edge_anchor_is_the_middle_of_a_visible_edge(tmp_path):
    from build123d import Box

    box, size = Box(60, 40, 20), (800, 600)
    (r,) = render_views(box, tmp_path, views=["iso"], size=size, labels="edges")
    assert len(r.label_anchors) == 9  # the 9 visible edges of a box in an iso view
    mids = {k: box.edges()[int(k[1:])].position_at(0.5) for k in r.label_anchors}
    # Unknown zoom: least-squares fit of the single scale factor.
    u = {k: np.array(project(m, box, "iso", size, 1.0)) - (400, 300) for k, m in mids.items()}
    a = {k: np.array(v) - (400, 300) for k, v in r.label_anchors.items()}
    scale = sum(a[k] @ u[k] for k in u) / sum(u[k] @ u[k] for k in u)
    for k in u:
        assert np.linalg.norm(a[k] - scale * u[k]) < 3, k


def test_edge_spots():
    from ingeniforge.kernel.labels import edge_spots

    line = [(float(i), 0.0) for i in range(41)]
    assert edge_spots(line, closed=False)[0] == (20.0, 0.0)
    # Samples 0-19 hidden: middle of the visible part.
    assert edge_spots([None] * 20 + line[20:], closed=False)[0] == (30.0, 0.0)
    # Closed edge whose visible run wraps around the start point.
    ring = [(float(i), 0.0) if i <= 5 or i >= 35 else None for i in range(41)]
    assert edge_spots(ring, closed=True)[0] == (0.0, 0.0)
    assert edge_spots([None] * 41, closed=True) == []
    # A hidden edge whose end touches a visible corner is not visible.
    assert edge_spots([*line[:2], *[None] * 39], closed=False) == []


def test_face_label_is_centred_when_it_fits():
    from ingeniforge.kernel.labels import face_spots

    mask = np.zeros((200, 300), bool)
    mask[20:120, 40:240] = True  # rectangle: its exact centre
    (best, *_), fits = face_spots(mask, (30, 18))
    assert fits and np.hypot(best[0] - 139.5, best[1] - 69.5) < 1.5
    yy, xx = np.indices(mask.shape)
    mask[(yy - 70) ** 2 + (xx - 140) ** 2 < 25**2] = False  # hole in the middle
    (best, *_), fits = face_spots(mask, (30, 18))
    x, y = map(round, best)
    assert fits and mask[y - 9 : y + 10, x - 15 : x + 16].all()  # label entirely on the face
    assert abs(y - 70) < 35 and abs(x - 140) < 75  # yet still near the centre


def test_small_face_is_not_covered_by_its_label():
    from ingeniforge.kernel.labels import LabelItem, boxes_overlap, face_spots, place_labels

    ids = np.zeros((480, 640), np.int64)
    ids[200:300, 200:400] = 1
    ids[240:252, 290:302] = 2  # 12 x 12 px face, smaller than a label
    items = []
    for i in (1, 2):
        anchors, fits = face_spots(ids == i, (28, 16))
        items.append(LabelItem(f"F{i}", anchors, (28, 16), fits))
    assert items[0].fits and not items[1].fits
    placed, dropped = place_labels(items, (640, 480), face_ids=ids)
    assert not dropped and placed["F2"].leader and not placed["F1"].leader
    small = (290, 240, 302, 252)
    assert not any(boxes_overlap(q.box, small) for q in placed.values())
