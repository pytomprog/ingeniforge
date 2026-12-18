"""Phase 0 smoke tests: build123d/OCP builds a valid simple part."""

import pytest
from build123d import GeomType

from ingeniforge.kernel.samples import PlateSpec, make_plate

SPEC = PlateSpec()


@pytest.fixture(scope="module")
def plate():
    return make_plate(SPEC)


def test_plate_is_valid_single_solid(plate):
    assert plate.is_valid
    assert len(plate.solids()) == 1


def test_plate_bbox(plate):
    bb = plate.bounding_box()
    assert tuple(bb.min) == pytest.approx((-20, -15, -5), abs=1e-6)
    assert tuple(bb.max) == pytest.approx((20, 15, 5), abs=1e-6)


def test_plate_volume_matches_analytic(plate):
    assert plate.volume == pytest.approx(SPEC.expected_volume(), rel=1e-6)


def test_plate_faces(plate):
    faces = plate.faces()
    assert len(faces) == SPEC.expected_face_count()
    kinds = [f.geom_type for f in faces]
    assert kinds.count(GeomType.PLANE) == 6
    assert kinds.count(GeomType.CYLINDER) == 5
