"""Session: named parts, history, undo/revert, actionable errors."""

import pytest
from build123d import Box, Cylinder, Pos

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.samples import make_plate
from ingeniforge.kernel.session import Session


@pytest.fixture
def session():
    s = Session()
    s.add_part("base", Box(40, 30, 10), op="box", size=[40, 30, 10])
    return s


def test_add_and_history(session):
    assert session.names == ["base"]
    (rec,) = session.history
    expected = {"step": 1, "op": "box", "part": "base", "params": {"size": [40, 30, 10]}}
    assert rec.to_dict() == expected


@pytest.mark.parametrize("bad", ["Base", "1part", "my part", "", "x" * 41])
def test_invalid_names(bad):
    with pytest.raises(CadError, match="Invalid part name") as exc:
        Session().add_part(bad, Box(1, 1, 1))
    assert "lowercase" in exc.value.hint


def test_duplicate_name(session):
    with pytest.raises(CadError, match="already exists"):
        session.add_part("base", Box(1, 1, 1))


def test_missing_part_lists_existing(session):
    with pytest.raises(CadError) as exc:
        session.get("plate")
    assert "base" in exc.value.hint
    assert exc.value.to_dict()["error"].startswith("No part named")


def test_replace_then_undo(session):
    original = session.get("base")
    session.replace_part("base", session.get("base") - Cylinder(4, 10), op="hole", d=8)
    assert session.get("base").volume < original.volume
    undone = session.undo()
    assert undone.op == "hole"
    assert session.get("base") is original
    assert len(session.history) == 1


def test_revert_to(session):
    session.add_part("pin", Pos(50, 0, 0) * Cylinder(2, 10))
    session.remove_part("base")
    assert session.names == ["pin"]
    undone = session.revert_to(1)
    assert [r.op for r in undone] == ["remove", "add"]
    assert session.names == ["base"]
    session.revert_to(0)
    assert session.names == []
    with pytest.raises(CadError, match="Nothing to undo"):
        session.undo()
    with pytest.raises(CadError, match="Valid steps"):
        session.revert_to(3)


def test_empty_result_rejected(session):
    with pytest.raises(CadError, match="empty shape"):
        session.replace_part(
            "base", session.get("base") & (Pos(100, 0, 0) * Box(1, 1, 1)), op="intersect"
        )
    assert len(session.history) == 1


def test_state_report(session):
    session.add_part("plate", Pos(0, 0, 10) * make_plate())
    rep = session.state_report()
    assert rep["units"] == "mm" and rep["step"] == 2
    assert set(rep["parts"]) == {"base", "plate"}
    assert "faces" not in rep["parts"]["base"]
    (pair,) = rep["interferences"]
    assert pair["parts"] == ["base", "plate"] and pair["status"] == "touching"
    full = session.state_report(detail="full", parts=["plate"])
    assert len(full["parts"]["plate"]["faces"]) == 11
