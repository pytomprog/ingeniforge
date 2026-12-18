"""Textual state report: entity descriptions an agent relies on."""

import json

import pytest

from ingeniforge.kernel.report import shape_report, to_text
from ingeniforge.kernel.samples import make_l_bracket, make_plate, make_stepped_shaft


@pytest.fixture(scope="module")
def plate_report():
    return shape_report(make_plate())


def _by(report, **match):
    return [f for f in report["faces"] if all(f.get(k) == v for k, v in match.items())]


def test_plate_planar_normals(plate_report):
    normals = sorted(tuple(f["normal"]) for f in _by(plate_report, type="plane"))
    assert normals == sorted([(0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)])


def test_plate_hole_vs_fillets(plate_report):
    (hole,) = _by(plate_report, type="cylinder", convex=False)
    assert hole["radius"] == 4.0
    assert hole["axis_point"] == [0.0, 0.0, 0.0]
    assert hole["axis_dir"] == [0.0, 0.0, 1.0]
    fillets = _by(plate_report, type="cylinder", convex=True)
    assert len(fillets) == 4
    assert {f["radius"] for f in fillets} == {2.0}
    assert sorted(f["axis_point"][:2] for f in fillets) == [
        [-18.0, -13.0],
        [-18.0, 13.0],
        [18.0, -13.0],
        [18.0, 13.0],
    ]


def test_edges_bounded_by_two_faces_unless_seam(plate_report):
    for e in plate_report["edges"]:
        assert len(e["faces"]) == (1 if e.get("seam") else 2), e
    assert sum(1 for e in plate_report["edges"] if e.get("seam")) == 1  # hole seam


def test_hole_rims_are_full_circles(plate_report):
    rims = [e for e in plate_report["edges"] if e["type"] == "circle" and e["radius"] == 4.0]
    assert sorted(e["center"][2] for e in rims) == [-5.0, 5.0]
    assert all(e["full_circle"] for e in rims)


def test_l_bracket_chamfer_face():
    r = shape_report(make_l_bracket())
    sloped = [
        f for f in r["faces"] if f["type"] == "plane" and 0 not in (f["normal"][0], f["normal"][2])
    ]
    assert len(sloped) == 1
    assert sloped[0]["normal"] == pytest.approx([-0.7071, 0.0, 0.7071])
    assert sloped[0]["area"] == pytest.approx(2 * 2**0.5 * 40, rel=1e-4)


def test_stepped_shaft_cone():
    r = shape_report(make_stepped_shaft())
    (cone,) = [f for f in r["faces"] if f["type"] == "cone"]
    assert cone["radii"] == [9.0, 10.0]
    assert cone["half_angle_deg"] == 45.0
    assert cone["axis_dir"] == [0.0, 0.0, 1.0]


def test_summary_has_no_entities():
    r = shape_report(make_plate(), detail="summary")
    assert "faces" not in r and r["topology"]["faces"] == 11


@pytest.mark.parametrize("style", ["compact", "json"])
def test_text_is_valid_json(plate_report, style):
    assert json.loads(to_text(plate_report, style)) == plate_report


def test_compact_is_one_entity_per_line(plate_report):
    text = to_text(plate_report)
    assert sum(1 for line in text.splitlines() if '"id":"F' in line) == 11


def test_bad_arguments():
    with pytest.raises(ValueError, match="valid"):
        to_text({}, "yaml")
    with pytest.raises(ValueError, match="valid"):
        shape_report(make_plate(), detail="everything")
