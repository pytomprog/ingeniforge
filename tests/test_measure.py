"""Measurements: bbox, mass properties, topology, validity, interference."""

import pytest
from build123d import Box, Location, Pos

from ingeniforge.kernel.measure import (
    bbox,
    interference,
    mass_properties,
    rnd,
    topology_counts,
    validity,
)
from ingeniforge.kernel.samples import SAMPLES


@pytest.mark.parametrize("name", list(SAMPLES))
def test_samples_match_analytic(name):
    make, spec_cls = SAMPLES[name]
    shape, spec = make(), spec_cls()
    assert mass_properties(shape)["volume"] == pytest.approx(spec.expected_volume(), rel=1e-6)
    assert topology_counts(shape)["faces"] == spec.expected_face_count()
    assert validity(shape) == {"is_valid": True, "is_closed": True, "is_single_solid": True}


def test_bbox_fields():
    b = bbox(Box(10, 20, 30).locate(Location((1, 2, 3))))
    assert b == {
        "min": [-4.0, -8.0, -12.0],
        "max": [6.0, 12.0, 18.0],
        "size": [10.0, 20.0, 30.0],
        "center": [1.0, 2.0, 3.0],
    }


def test_center_of_mass_box():
    m = mass_properties(Pos(5, 0, 0) * Box(2, 2, 2))
    assert m["center_of_mass"] == [5.0, 0.0, 0.0]
    assert m["area"] == pytest.approx(24.0)


def test_open_shape_not_closed():
    face = Box(10, 10, 10).faces()[0]
    v = validity(face)
    assert v["is_closed"] is False
    assert v["is_single_solid"] is False


@pytest.mark.parametrize(
    ("dx", "status", "overlap", "distance"),
    [(5, "overlap", 500.0, 0.0), (10, "touching", 0.0, 0.0), (15, "clear", 0.0, 5.0)],
)
def test_interference(dx, status, overlap, distance):
    r = interference(Box(10, 10, 10), Pos(dx, 0, 0) * Box(10, 10, 10))
    assert r["status"] == status
    assert r["overlap_volume"] == pytest.approx(overlap)
    assert r["min_distance"] == pytest.approx(distance, abs=1e-6)


def test_rnd_normalises_negative_zero():
    assert str(rnd(-1e-9)) == "0.0"
