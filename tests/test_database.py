"""Testy SQLite bez modeli i bez modyfikowania właściwej bazy."""
import sqlite3
import pytest
from src.database import DraftDatabase


@pytest.fixture
def db(tmp_path):
    return DraftDatabase(tmp_path / "draft.db")


def test_empty(db):
    assert db.list_sessions() == []


def test_sessions(db):
    a = db.create_session("blue", True)
    b = db.create_session("red", False)
    assert a != b
    assert len(db.list_sessions()) == 2


def test_persistence(db):
    session = db.create_session("blue", True)
    inputs = {"plan": {"mid": "Ahri"}, "bans": ["Orianna"]}
    output = {"blue": .52, "red": .48}
    db.save_prediction(session, 1, "win", inputs, output)
    reopened = DraftDatabase(db.path)
    row = reopened.get_predictions(session)[0]
    assert row["inputs"] == inputs
    assert row["result"] == output
    assert row["created_at"]
    assert row["step"] == 1
    assert reopened.list_sessions()[0]["prediction_count"] == 1


def test_isolation(db):
    a = db.create_session("blue", True)
    b = db.create_session("red", False)
    db.save_prediction(a, 0, "win", {}, {})
    assert db.get_predictions(b) == []


def test_foreign_key(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.save_prediction("missing", 0, "win", {}, {})


def test_invalid_side(db):
    with pytest.raises(ValueError):
        db.create_session("green", True)


@pytest.mark.parametrize("step", [-1, 21])
def test_invalid_step(db, step):
    session = db.create_session("blue", True)
    with pytest.raises(ValueError):
        db.save_prediction(session, step, "win", {}, {})


def test_multiple_predictions(db):
    session = db.create_session("blue", True)
    first = db.save_prediction(session, 0, "win", {}, {})
    second = db.save_prediction(session, 1, "win", {}, {})
    assert [r["id"] for r in db.get_predictions(session)] == [second, first]
