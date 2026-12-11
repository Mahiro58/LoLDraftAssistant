"""Trwała historia analiz draftu w SQLite."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def _json_default(value):
    # Obsługa zbiorów i typów liczbowych NumPy zwracanych przez modele.
    if isinstance(value, set):
        return sorted(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Nieobsługiwany typ: {type(value)}")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      default=_json_default, allow_nan=False)


class DraftDatabase:
    """Każda operacja używa osobnego połączenia, bez współdzielenia wątków."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else (
            Path(__file__).resolve().parents[1] / "data" / "draft_history.db"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS draft_sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    own_side TEXT NOT NULL CHECK(own_side IN ('blue','red')),
                    blue_first_pick INTEGER NOT NULL CHECK(blue_first_pick IN (0,1))
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES draft_sessions(id),
                    created_at TEXT NOT NULL,
                    step INTEGER NOT NULL CHECK(step BETWEEN 0 AND 20),
                    kind TEXT NOT NULL,
                    input_json TEXT NOT NULL,
                    output_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_session
                    ON predictions(session_id, id);
            """)

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def create_session(self, own_side, blue_first_pick):
        """Nowy draft otrzymuje osobny identyfikator."""
        if own_side not in ("blue", "red"):
            raise ValueError("Niepoprawna drużyna")
        session_id = str(uuid4())
        with self._connection() as conn:
            conn.execute("INSERT INTO draft_sessions VALUES (?, ?, ?, ?)",
                         (session_id, self._now(), own_side, int(bool(blue_first_pick))))
        return session_id

    def save_prediction(self, session_id, step, kind, inputs, result):
        """Zapis pełnej migawki wejścia i wyniku w jednej transakcji."""
        if not isinstance(step, int) or not 0 <= step <= 20 or not kind:
            raise ValueError("Niepoprawny krok lub rodzaj analizy")
        with self._connection() as conn:
            cursor = conn.execute("""
                INSERT INTO predictions
                    (session_id, created_at, step, kind, input_json, output_json)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (session_id, self._now(), step, kind, _encode(inputs), _encode(result)))
            return cursor.lastrowid

    def list_sessions(self):
        """Lista draftów z liczbą zapisanych analiz."""
        with self._connection() as conn:
            return [dict(row) for row in conn.execute("""
                SELECT s.*, COUNT(p.id) AS prediction_count
                FROM draft_sessions s LEFT JOIN predictions p ON p.session_id = s.id
                GROUP BY s.id ORDER BY s.created_at DESC, s.id
            """)]

    def get_predictions(self, session_id):
        """Odczyt historii po restarcie programu; JSON wraca do słowników."""
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT * FROM predictions WHERE session_id = ? ORDER BY id DESC
            """, (session_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["inputs"] = json.loads(item.pop("input_json"))
            item["result"] = json.loads(item.pop("output_json"))
            result.append(item)
        return result
