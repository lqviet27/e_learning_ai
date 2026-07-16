
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)

QUESTION_START_PATTERNS: List[re.Pattern] = [
    re.compile(r"^\s*第\s*(\d+)\s*問[\.\):：、\s]*", re.IGNORECASE),
    re.compile(r"^\s*問題?\s*(\d+)[\.\):：、\s]*", re.IGNORECASE),
    re.compile(r"^\s*(\d{1,2})\s*番\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:Question|Câu|Cau|Q)\s*(\d+)[\.\):：、\s]*", re.IGNORECASE),
    re.compile(r"^\s*[(\uff08](\d{1,2})[)\uff09][\s\.\:：、]*"),
    re.compile(r"^\s*(\d{1,2})[\.\)、](?!\d)\s*"),
]

CHOICE_MARKERS: List[re.Pattern] = [
    re.compile(r"(?:^|\s)([①②③④⑤⑥⑦⑧⑨⑩])"),
    re.compile(r"(?:^|\s)([A-D])[\.\):]"),
    re.compile(r"(?:^|\s)([1-4１-４])(?:[\.\)．。]|(?=[^\s\d０-９番]))"),
]

NUMERIC_CHOICE_MARKER = re.compile(
    r"(?:^|\s)([1-4１-４])(?:[\.\)．。]\s*|(?=[^\s\d０-９番]))"
)

@dataclass
class QuestionChunk:
    index: int
    label: Optional[str]
    text: str

    def to_dict(self) -> dict:
        return {"index": self.index, "label": self.label, "text": self.text}

def detect_question_start(line: str) -> Optional[str]:
    if count_numeric_choice_markers(line) >= 2:
        return None

    for pattern in QUESTION_START_PATTERNS:
        match = pattern.match(line)
        if match:
            return match.group(0).strip()
    return None

def count_numeric_choice_markers(line: str) -> int:
    return len(NUMERIC_CHOICE_MARKER.findall(line))

def segment_questions(plain_text: str) -> List[QuestionChunk]:
    lines = [line for line in plain_text.splitlines() if line.strip()]
    logger.info("Segmenter received %d non-empty lines.", len(lines))
    if not lines:
        return []

    chunks: List[QuestionChunk] = []
    current_lines: List[str] = []
    current_label: Optional[str] = None

    def flush():
        if not current_lines:
            return
        text = "\n".join(current_lines).strip()
        if not text:
            return
        chunks.append(
            QuestionChunk(
                index=len(chunks),
                label=current_label,
                text=text,
            )
        )

    for line in lines:
        label = detect_question_start(line)
        if label is not None:
            logger.info("  → Question start detected: label='%s' | line='%s'", label, line[:60])
            flush()
            current_lines = [line]
            current_label = label
        else:
            current_lines.append(line)

    flush()

    if not chunks:
        chunks = [QuestionChunk(index=0, label=None, text=plain_text.strip())]
    elif len(chunks) == 1 and chunks[0].label is None:
        chunks[0] = QuestionChunk(index=0, label=None, text=plain_text.strip())

    chunks = [c for c in chunks if len(c.text) >= 4]

    return chunks

def chunks_have_choices(chunks: Iterable[QuestionChunk]) -> bool:
    
    chunk_list = list(chunks)
    if not chunk_list:
        return False
    with_choices = sum(1 for c in chunk_list if _has_choice_marker(c.text))
    return with_choices >= max(1, len(chunk_list) // 2)

def _has_choice_marker(text: str) -> bool:
    return any(pattern.search(text) for pattern in CHOICE_MARKERS)
