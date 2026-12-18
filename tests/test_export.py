"""Phase 0: STEP and STL round-trips keep volume and bounding box."""

import pytest
import trimesh
from build123d import export_step, export_stl, import_step

from ingeniforge.kernel.samples import PlateSpec, make_plate

SPEC = PlateSpec()


@pytest.fixture(scope="module")
def plate():
    return make_plate(SPEC)


def test_step_roundtrip(plate, tmp_path):
    path = tmp_path / "plate.step"
    assert export_step(plate, path)
    back = import_step(path)
    assert back.is_valid
    assert back.volume == pytest.approx(plate.volume, rel=1e-6)
    bb0, bb1 = plate.bounding_box(), back.bounding_box()
    assert tuple(bb1.min) == pytest.approx(tuple(bb0.min), abs=1e-4)
    assert tuple(bb1.max) == pytest.approx(tuple(bb0.max), abs=1e-4)


def test_stl_roundtrip(plate, tmp_path):
    path = tmp_path / "plate.stl"
    assert export_stl(plate, path, tolerance=0.01, angular_tolerance=0.1)
    mesh = trimesh.load_mesh(path)
    assert mesh.is_watertight
    # Tessellation of the curved faces loses a little volume.
    assert mesh.volume == pytest.approx(SPEC.expected_volume(), rel=5e-3)
    assert mesh.bounds[0] == pytest.approx([-20, -15, -5], abs=1e-3)
    assert mesh.bounds[1] == pytest.approx([20, 15, 5], abs=1e-3)
