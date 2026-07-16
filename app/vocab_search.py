
from __future__ import annotations

import logging
import re
import time
from difflib import get_close_matches
from typing import Dict, List, Optional

import config
from app.vocab_db import VocabDB, VocabEntry

logger = logging.getLogger(__name__)

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")
_HIRAGANA_RE = re.compile(r"[\u3040-\u309F]")
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF]")
_ROMAJI_RE = re.compile(r"^[a-zA-Z\s\-]+$")

def detect_input_type(query: str) -> str:
    q = query.strip()
    if not q:
        return "empty"

    has_kanji = bool(_KANJI_RE.search(q))
    has_hira = bool(_HIRAGANA_RE.search(q))
    has_kata = bool(_KATAKANA_RE.search(q))
    is_romaji = bool(_ROMAJI_RE.match(q))

    if has_kanji:
        return "kanji"
    if has_kata and not has_hira:
        return "katakana"
    if has_hira and not has_kanji:
        return "hiragana"
    if is_romaji:
        if len(q.split()) <= 2 and len(q) <= 20:
            return "romaji"
        return "meaning"

    return "meaning"

class VocabSearchEngine:
    
    def __init__(self, db: Optional[VocabDB] = None):
        self.db = db or VocabDB.get_instance()
        self._readings_cache: Optional[List[str]] = None
        self._romaji_cache: Optional[List[str]] = None

    def _get_readings(self) -> List[str]:
        if self._readings_cache is None:
            self._readings_cache = self.db.get_all_readings()
        return self._readings_cache

    def _get_romaji(self) -> List[str]:
        if self._romaji_cache is None:
            self._romaji_cache = self.db.get_all_romaji()
        return self._romaji_cache

    def search(
        self,
        query: str,
        max_results: int = config.CHAT_MAX_RESULTS,
        jlpt_filter: Optional[str] = None,
    ) -> SearchResult:
        query = query.strip()
        if not query:
            return SearchResult(entries=[], query=query, input_type="empty")

        input_type = detect_input_type(query)
        t0 = time.perf_counter()

        all_entries: Dict[int, VocabEntry] = {}

        tier1_entries = self._tier1_search(query, input_type, max_results)
        for e in tier1_entries:
            if e.id not in all_entries or e.score > all_entries[e.id].score:
                all_entries[e.id] = e

        if input_type in ("hiragana", "katakana", "romaji") and len(all_entries) < max_results:
            tier2_entries = self._tier2_fuzzy(query, input_type, max_results)
            for e in tier2_entries:
                if e.id not in all_entries:
                    all_entries[e.id] = e

        entries = list(all_entries.values())
        if jlpt_filter:
            jlpt_upper = jlpt_filter.upper()
            entries = [e for e in entries if e.jlpt_level == jlpt_upper]

        seen_words: Dict[str, VocabEntry] = {}
        for e in entries:
            key = f"{e.kanji or ''}|{e.reading}"
            if key not in seen_words or e.score > seen_words[key].score:
                seen_words[key] = e
        entries = list(seen_words.values())

        entries.sort(key=lambda e: e.score, reverse=True)
        entries = entries[:max_results]

        elapsed_ms = (time.perf_counter() - t0) * 1000

        return SearchResult(
            entries=entries,
            query=query,
            input_type=input_type,
            elapsed_ms=round(elapsed_ms, 1),
        )

    def _tier1_search(
        self, query: str, input_type: str, limit: int
    ) -> List[VocabEntry]:
        
        seen_ids: set = set()
        results: List[VocabEntry] = []

        def _add(entries: List[VocabEntry]) -> None:
            for e in entries:
                if e.id not in seen_ids:
                    seen_ids.add(e.id)
                    results.append(e)

        exact = self.db.search_exact(query, limit=limit)
        for e in exact:
            e.score = 1.0
        _add(exact)

        if len(results) < limit:
            _add(self.db.search_fts(query, limit=limit))

        if len(results) < 3:
            _add(self.db.search_like(query, limit=limit))

        if input_type == "meaning":
            _add(self.db.search_by_meaning(query, limit=limit))

        return results

    def _tier2_fuzzy(
        self, query: str, input_type: str, limit: int
    ) -> List[VocabEntry]:
        
        if input_type == "romaji":
            all_words = self._get_romaji()
        else:
            all_words = self._get_readings()

        matches = get_close_matches(
            query.lower() if input_type == "romaji" else query,
            all_words,
            n=config.FUZZY_MAX_MATCHES,
            cutoff=config.FUZZY_MATCH_CUTOFF,
        )

        if not matches:
            return []

        results: List[VocabEntry] = []
        for match in matches:
            entries = self.db.search_exact(match, limit=2)

            for e in entries:
                e.score = 0.6  
            results.extend(entries)

        return results[:limit]

class SearchResult:
    
    def __init__(
        self,
        entries: List[VocabEntry],
        query: str,
        input_type: str = "",
        elapsed_ms: float = 0.0,
    ):
        self.entries = entries
        self.query = query
        self.input_type = input_type
        self.elapsed_ms = elapsed_ms

    @property
    def found(self) -> bool:
        return len(self.entries) > 0

    @property
    def top(self) -> Optional[VocabEntry]:
        return self.entries[0] if self.entries else None

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "input_type": self.input_type,
            "count": len(self.entries),
            "elapsed_ms": self.elapsed_ms,
            "entries": [e.to_dict() for e in self.entries],
        }
