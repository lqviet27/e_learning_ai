
from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

@dataclass
class VocabEntry:
    
    id: int
    kanji: Optional[str]
    reading: str
    romaji: str
    meaning_en: Optional[str]
    meaning_vi: Optional[str]
    jlpt_level: Optional[str]
    pos: Optional[str]
    examples: Optional[str]
    score: float = 0.0  

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kanji": self.kanji,
            "reading": self.reading,
            "romaji": self.romaji,
            "meaning_en": self.meaning_en,
            "meaning_vi": self.meaning_vi,
            "jlpt_level": self.jlpt_level,
            "pos": self.pos,
            "examples": self.examples,
            "score": round(self.score, 4),
        }

    @property
    def display_word(self) -> str:
        
        return self.kanji or self.reading

class VocabDB:
    
    _instance: Optional["VocabDB"] = None
    _lock = threading.Lock()

    def __init__(self, db_path: str = config.VOCAB_DB_PATH):
        self._db_path = db_path
        self._local = threading.local()

        if not Path(db_path).exists():
            raise FileNotFoundError(
                f"Vocab database not found: {db_path}\n"
                "Run: python build_vocab_db.py"
            )

    @classmethod
    def get_instance(cls, db_path: str = config.VOCAB_DB_PATH) -> "VocabDB":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(db_path)
        return cls._instance

    @property
    def _conn(self) -> sqlite3.Connection:
        
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self._db_path)
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.execute("PRAGMA query_only = ON")
        return self._local.conn

    def _rows_to_entries(self, rows: List[sqlite3.Row], score: float = 1.0) -> List[VocabEntry]:
        
        entries = []
        for row in rows:
            entries.append(VocabEntry(
                id=row["id"],
                kanji=row["kanji"],
                reading=row["reading"],
                romaji=row["romaji"],
                meaning_en=row["meaning_en"],
                meaning_vi=row["meaning_vi"],
                jlpt_level=row["jlpt_level"],
                pos=row["pos"],
                examples=row["examples"],
                score=score,
            ))
        return entries

    def search_exact(self, query: str, limit: int = 10) -> List[VocabEntry]:
        
        rows = self._conn.execute(
            """SELECT * FROM vocab
               WHERE kanji = ? OR reading = ? OR romaji = ?
               LIMIT ?""",
            (query, query, query.lower(), limit),
        ).fetchall()
        return self._rows_to_entries(rows, score=1.0)

    def search_fts(self, query: str, limit: int = 10) -> List[VocabEntry]:
        
        fts_query = query.strip()
        if not fts_query:
            return []

        fts_prefix = fts_query + "*"
        try:
            rows = self._conn.execute(
                """SELECT v.*, rank
                   FROM vocab_fts fts
                   JOIN vocab v ON v.id = fts.rowid
                   WHERE vocab_fts MATCH ?
                   ORDER BY rank
                   LIMIT ?""",
                (fts_prefix, limit),
            ).fetchall()

            if rows:
                return self._rows_to_entries(rows, score=0.8)
        except sqlite3.OperationalError:
            pass

        try:
            rows = self._conn.execute(
                """SELECT v.*, rank
                   FROM vocab_fts fts
                   JOIN vocab v ON v.id = fts.rowid
                   WHERE vocab_fts MATCH ?
                   ORDER BY rank
                   LIMIT ?""",
                (f'"{fts_query}"', limit),
            ).fetchall()
            return self._rows_to_entries(rows, score=0.7)
        except sqlite3.OperationalError:
            return []

    def search_like(self, query: str, limit: int = 10) -> List[VocabEntry]:
        
        pattern = f"%{query}%"
        rows = self._conn.execute(
            """SELECT * FROM vocab
               WHERE kanji LIKE ? OR reading LIKE ?
                  OR romaji LIKE ? OR meaning_en LIKE ?
               LIMIT ?""",
            (pattern, pattern, pattern.lower(), pattern, limit),
        ).fetchall()
        return self._rows_to_entries(rows, score=0.5)

    def search_by_meaning(self, query: str, limit: int = 10) -> List[VocabEntry]:
        
        pattern = f"%{query}%"
        rows = self._conn.execute(
            """SELECT * FROM vocab
               WHERE meaning_en LIKE ?
               LIMIT ?""",
            (pattern, limit),
        ).fetchall()
        return self._rows_to_entries(rows, score=0.6)

    def get_by_id(self, vocab_id: int) -> Optional[VocabEntry]:
        
        row = self._conn.execute(
            "SELECT * FROM vocab WHERE id = ?", (vocab_id,)
        ).fetchone()
        if row is None:
            return None
        return self._rows_to_entries([row], score=1.0)[0]

    def get_by_ids(self, vocab_ids: List[int]) -> List[VocabEntry]:
        
        if not vocab_ids:
            return []
        placeholders = ",".join("?" for _ in vocab_ids)
        rows = self._conn.execute(
            f"SELECT * FROM vocab WHERE id IN ({placeholders})",
            vocab_ids,
        ).fetchall()

        id_to_row = {row["id"]: row for row in rows}
        result = []
        for vid in vocab_ids:
            if vid in id_to_row:
                result.extend(self._rows_to_entries([id_to_row[vid]]))
        return result

    def get_by_jlpt(
        self, level: str, limit: int = 50, offset: int = 0
    ) -> List[VocabEntry]:
        
        rows = self._conn.execute(
            """SELECT * FROM vocab
               WHERE jlpt_level = ?
               ORDER BY reading
               LIMIT ? OFFSET ?""",
            (level.upper(), limit, offset),
        ).fetchall()
        return self._rows_to_entries(rows)

    def get_all_readings(self) -> List[str]:
        
        rows = self._conn.execute(
            "SELECT DISTINCT reading FROM vocab ORDER BY reading"
        ).fetchall()
        return [row["reading"] for row in rows]

    def get_all_romaji(self) -> List[str]:
        
        rows = self._conn.execute(
            "SELECT DISTINCT romaji FROM vocab ORDER BY romaji"
        ).fetchall()
        return [row["romaji"] for row in rows]

    def get_stats(self) -> Dict[str, Any]:
        
        total = self._conn.execute("SELECT COUNT(*) FROM vocab").fetchone()[0]
        by_level = {}
        for row in self._conn.execute(
            "SELECT jlpt_level, COUNT(*) as cnt FROM vocab GROUP BY jlpt_level"
        ).fetchall():
            by_level[row["jlpt_level"] or "untagged"] = row["cnt"]
        return {"total_entries": total, "by_jlpt_level": by_level}
