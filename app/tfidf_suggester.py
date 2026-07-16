
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

_JLPT_LEVELS = ["N5", "N4", "N3", "N2", "N1"]

_POS_KEYWORDS = {
    "godan": "verb",
    "ichidan": "verb",
    "suru": "verb",
    "kuru": "verb",
    "transitive": "transitive",
    "intransitive": "intransitive",
    "noun": "noun",
    "adverb": "adverb",
    "adjective": "adjective",
    "i-adjective": "adjective",
    "na-adjective": "adjective",
    "counter": "counter",
    "prefix": "prefix",
    "suffix": "suffix",
    "conjunction": "conjunction",
    "particle": "particle",
    "expression": "expression",
}

def _simplify_pos(pos: Optional[str]) -> str:
    
    if not pos:
        return ""
    pos_lower = pos.lower()
    parts = []
    for keyword, simple in _POS_KEYWORDS.items():
        if keyword in pos_lower and simple not in parts:
            parts.append(simple)
    return " ".join(parts)

def _build_suggestion_text(meaning_en: Optional[str], pos: Optional[str]) -> str:
    
    parts = []
    if meaning_en:
        clean = re.sub(r"\([^)]*\)", "", meaning_en)
        clean = re.sub(r"\s+", " ", clean).strip()
        parts.append(clean)
    simplified_pos = _simplify_pos(pos)
    if simplified_pos:
        parts.append(simplified_pos)
    return " ".join(parts)

class TFIDFSuggester:
    
    def __init__(self):
        self._matrix = None  
        self._id_map: Optional[np.ndarray] = None
        self._id_to_idx: Optional[Dict[int, int]] = None
        self._jlpt_levels: Optional[np.ndarray] = None
        self._loaded = False

    def _load(self) -> bool:
        
        if self._loaded:
            return self._matrix is not None

        self._loaded = True

        matrix_path = Path(config.TFIDF_MATRIX_PATH)
        id_map_path = Path(config.TFIDF_ID_MAP_PATH)

        if matrix_path.exists() and id_map_path.exists():
            try:
                from scipy.sparse import load_npz
                self._matrix = load_npz(str(matrix_path))
                self._id_map = np.load(str(id_map_path))
                self._id_to_idx = {
                    int(vid): idx for idx, vid in enumerate(self._id_map)
                }
                self._load_jlpt_levels()
                logger.info(
                    "Loaded TF-IDF matrix: %s, id_map: %s",
                    self._matrix.shape,
                    self._id_map.shape,
                )
                return True
            except Exception as exc:
                logger.error("Failed to load TF-IDF matrix: %s", exc)
                return False

        logger.info("TF-IDF files not found, building on-the-fly...")
        return self._build_and_cache()

    def _load_jlpt_levels(self) -> None:
        
        try:
            con = sqlite3.connect(config.VOCAB_DB_PATH)
            rows = con.execute(
                "SELECT id, jlpt_level FROM vocab ORDER BY id"
            ).fetchall()
            con.close()

            level_map: Dict[int, str] = {r[0]: (r[1] or "") for r in rows}
            if self._id_map is not None:
                self._jlpt_levels = np.array(
                    [level_map.get(int(vid), "") for vid in self._id_map],
                    dtype=object,
                )
        except Exception as exc:
            logger.warning("Could not load JLPT levels: %s", exc)
            self._jlpt_levels = None

    def _build_and_cache(self) -> bool:
        
        try:
            from scipy.sparse import save_npz
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            logger.warning(
                "scikit-learn/scipy not installed. TF-IDF suggestions disabled."
            )
            return False

        try:
            con = sqlite3.connect(config.VOCAB_DB_PATH)
            rows = con.execute(
                "SELECT id, meaning_en, pos FROM vocab ORDER BY id"
            ).fetchall()
            con.close()
        except Exception as exc:
            logger.error("Failed to read vocab DB: %s", exc)
            return False

        if not rows:
            logger.warning("No vocab entries found for TF-IDF.")
            return False

        ids = []
        corpus = []
        for row in rows:
            text = _build_suggestion_text(row[1], row[2])
            if text.strip():
                ids.append(row[0])
                corpus.append(text)

        if len(corpus) < 10:
            logger.warning("Too few entries for TF-IDF: %d", len(corpus))
            return False

        logger.info("Building TF-IDF matrix for %d entries...", len(corpus))

        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=config.TFIDF_NGRAM_RANGE,
            min_df=config.TFIDF_MIN_DF,
            max_df=config.TFIDF_MAX_DF,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self._matrix = vectorizer.fit_transform(corpus)
        self._id_map = np.array(ids, dtype=np.int64)
        self._id_to_idx = {int(vid): idx for idx, vid in enumerate(self._id_map)}

        try:
            save_npz(config.TFIDF_MATRIX_PATH, self._matrix)
            np.save(config.TFIDF_ID_MAP_PATH, self._id_map)
            logger.info("Cached TF-IDF matrix to disk.")
        except Exception as exc:
            logger.warning("Could not cache TF-IDF to disk: %s", exc)

        self._load_jlpt_levels()
        return True

    def suggest(
        self,
        vocab_id: int,
        top_k: int = 5,
        jlpt_level: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        if not self._load():
            return []

        if self._id_to_idx is None or vocab_id not in self._id_to_idx:
            return []

        idx = self._id_to_idx[vocab_id]

        row_vec = self._matrix[idx]
        similarities = self._matrix.dot(row_vec.T).toarray().flatten()

        similarities[idx] = -1.0

        if jlpt_level and self._jlpt_levels is not None:
            jlpt_upper = jlpt_level.upper()
            if jlpt_upper in _JLPT_LEVELS:
                level_idx = _JLPT_LEVELS.index(jlpt_upper)
                same_mask = self._jlpt_levels == jlpt_upper
                similarities[same_mask] *= 1.2
                for offset in (-1, 1):
                    adj_idx = level_idx + offset
                    if 0 <= adj_idx < len(_JLPT_LEVELS):
                        adj_mask = self._jlpt_levels == _JLPT_LEVELS[adj_idx]
                        similarities[adj_mask] *= 1.1

        if len(similarities) > top_k:
            candidate_indices = np.argpartition(similarities, -top_k)[-top_k:]
            candidate_indices = candidate_indices[
                np.argsort(similarities[candidate_indices])[::-1]
            ]
        else:
            candidate_indices = np.argsort(similarities)[::-1]

        results = []
        for i in candidate_indices:
            score = float(similarities[i])
            if score > 0.05:
                results.append((int(self._id_map[i]), score))

        return results
