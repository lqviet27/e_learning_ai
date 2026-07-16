from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

import config
from app.rule_based_parser import RuleBasedParser, ParsedQuestion, clean_parsed_question
from app.segmenter import QuestionChunk, segment_questions

logger = logging.getLogger(__name__)

QUESTION_TYPES = ["multiple_choice", "short_answer", "essay", "true_false", "unknown"]

QUESTION_LABEL_PATTERN = re.compile(
    r"^\s*(?:第\s*\d+\s*問|問題?\s*\d+|\d{1,2}\s*番|(?:Question|Câu|Cau|Q)\s*\d+|\d{1,2})"
    r"[\.\)、:：]?\s*",
    re.IGNORECASE,
)
LISTENING_ITEM_LABEL_PATTERN = re.compile(r"^\s*(\d{1,2})\s*番\s*$")
NUMERIC_CHOICE_PATTERN = re.compile(
    r"(?:^|\s)([1-4１-４])(?:[\.\)．。]\s*|(?=[^\s\d０-９番]))"
)

class QuestionDraft(BaseModel):
    type: str = Field(default="unknown")
    stem: str = ""
    choices: List[str] = Field(default_factory=list)
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    difficulty: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    needs_review: bool = True
    warnings: List[str] = Field(default_factory=list)

class QuestionImportDraft(BaseModel):
    questions: List[QuestionDraft] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

class QuestionParserError(RuntimeError):
    pass

class QuestionParser:
    def __init__(
        self,
        segment_questions_flag: bool = config.SEGMENT_QUESTIONS,
    ):
        self.segment_questions_flag = segment_questions_flag
        self.rule_parser = RuleBasedParser()
        self.last_timing_ms: Dict[str, float] = {
            "rule_parse_ms": 0.0,
        }

    def parse_ocr_result(self, ocr_result: Dict[str, Any]) -> QuestionImportDraft:
        plain_text = str(ocr_result.get("plain_text", "")).strip()
        if not plain_text:
            return QuestionImportDraft(questions=[], warnings=["Empty OCR result."])

        ocr_lines_text = format_ocr_lines(ocr_result.get("lines", []))

        t_rule_start = time.perf_counter()
        rule_draft = self._parse_with_rules(plain_text, ocr_lines_text)
        t_rule_end = time.perf_counter()
        self.last_timing_ms["rule_parse_ms"] = round((t_rule_end - t_rule_start) * 1000, 1)

        return rule_draft

    def _parse_with_rules(self, plain_text: str, ocr_lines_text: str) -> QuestionImportDraft:
        logger.info(
            "Segmentation flag=%s | OCR text length=%d chars | preview: %s",
            self.segment_questions_flag, len(plain_text), plain_text[:200].replace('\n', '\\n'),
        )
        if self.segment_questions_flag:
            chunks = segment_questions(plain_text)
        else:
            chunks = [QuestionChunk(index=0, label=None, text=plain_text)]

        logger.info("Rule-based parsing %d OCR chunk(s).", len(chunks))
        for i, c in enumerate(chunks):
            logger.debug("  chunk[%d] label=%s text=%s", i, c.label, c.text[:80].replace('\n', '\\n'))
        questions: List[QuestionDraft] = []
        warnings: List[str] = []

        for chunk in chunks:
            if is_likely_preamble_chunk(chunk):
                logger.debug("Skipped preamble chunk %d: %s", chunk.index, chunk.label)
                continue

            rule_result = self.rule_parser.parse(chunk)
            if rule_result is not None and rule_result.parse_method != "rule_based_skip":
                questions.append(self._question_from_rule_result(rule_result))
                continue

            questions.append(
                QuestionDraft(
                    type="unknown",
                    stem=chunk.text,
                    choices=[],
                    correct_answer=None,
                    explanation=None,
                    difficulty=None,
                    tags=[],
                    needs_review=True,
                    warnings=["Rule-based parser could not parse this OCR chunk."],
                )
            )

        if ocr_lines_text:
            low_conf_count = ocr_lines_text.count("LOW_CONFIDENCE")
            if low_conf_count:
                warnings.append(
                    f"OCR flagged {low_conf_count} low-confidence line(s); "
                    "review the questions carefully."
                )

        if not questions:
            questions.append(
                QuestionDraft(
                    type="unknown",
                    stem=plain_text,
                    choices=[],
                    correct_answer=None,
                    explanation=None,
                    difficulty=None,
                    tags=[],
                    needs_review=True,
                    warnings=["No question chunk could be parsed by rules."],
                )
            )

        return QuestionImportDraft(questions=questions, warnings=warnings)

    def _question_from_rule_result(self, rule_result: ParsedQuestion) -> QuestionDraft:
        cleaned = clean_parsed_question(rule_result)
        return QuestionDraft(
            type=cleaned.type,
            stem=cleaned.stem,
            choices=cleaned.choices,
            correct_answer=cleaned.correct_answer,
            explanation=cleaned.explanation,
            difficulty=cleaned.difficulty,
            tags=cleaned.tags,
            needs_review=cleaned.needs_review,
            warnings=cleaned.warnings,
        )

def is_likely_preamble_chunk(chunk: QuestionChunk) -> bool:
    text = chunk.text.strip()
    if not text:
        return True

    if len(NUMERIC_CHOICE_PATTERN.findall(text)) >= 2:
        return False

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1 and re.search(r"(試験|テスト|問題\s*\d+|問題[１-９])", lines[0]):
        return True

    return bool(
        re.search(r"(聴解試験|まず質問を聞いて|話を聞いて|最もよいもの|選んでください)", text)
    )

def try_parse_listening_multiple_choice(chunk: QuestionChunk) -> Optional[QuestionDraft]:
    lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    label_match = LISTENING_ITEM_LABEL_PATTERN.match(lines[0])
    if not label_match:
        return None

    choice_text = " ".join(lines[1:]).strip()
    choices = split_numeric_choices(choice_text)
    if len(choices) < 2:
        return None

    warnings: List[str] = []
    if len(choices) != 4:
        warnings.append(f"Expected 4 choices, found {len(choices)}.")
    warnings.append("Listening audio stem is not present in OCR; using item number as stem.")

    return QuestionDraft(
        type="multiple_choice",
        stem=lines[0],
        choices=choices,
        correct_answer=None,
        explanation=None,
        difficulty=None,
        tags=[],
        needs_review=True,
        warnings=warnings,
    )

def try_parse_structured_multiple_choice(chunk: QuestionChunk) -> Optional[QuestionDraft]:
    lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
    if len(lines) < 2:
        return None

    choice_start_index = None
    for index, line in enumerate(lines):
        if len(NUMERIC_CHOICE_PATTERN.findall(line)) >= 2:
            choice_start_index = index
            break

    if choice_start_index is None or choice_start_index == 0:
        return None

    stem = " ".join(lines[:choice_start_index]).strip()
    stem = QUESTION_LABEL_PATTERN.sub("", stem, count=1).strip()
    choice_text = " ".join(lines[choice_start_index:]).strip()
    choices = split_numeric_choices(choice_text)

    if not stem or len(choices) < 2:
        return None

    warnings: List[str] = []
    if len(choices) != 4:
        warnings.append(f"Expected 4 choices, found {len(choices)}.")

    return QuestionDraft(
        type="multiple_choice",
        stem=stem,
        choices=choices,
        correct_answer=None,
        explanation=None,
        difficulty=None,
        tags=[],
        needs_review=True,
        warnings=warnings,
    )

def split_numeric_choices(choice_text: str) -> List[str]:
    matches = list(NUMERIC_CHOICE_PATTERN.finditer(choice_text))
    if len(matches) < 2:
        return []

    choices: List[str] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(choice_text)
        choice = choice_text[start:end].strip()
        if choice:
            choices.append(choice)

    return choices

def format_ocr_lines(lines: Any) -> str:
    if not isinstance(lines, list):
        return ""

    formatted: List[str] = []
    for index, line in enumerate(lines):
        if hasattr(line, "to_dict"):
            line = line.to_dict()

        if not isinstance(line, dict):
            continue

        text = str(line.get("text", "")).strip()
        if not text:
            continue

        confidence = line.get("avg_confidence", None)
        low = bool(line.get("has_low_confidence", False))
        confidence_text = (
            f"{float(confidence):.2f}"
            if isinstance(confidence, (int, float))
            else "?"
        )
        marker = " LOW_CONFIDENCE" if low else ""
        formatted.append(f"L{index:02d} conf={confidence_text}{marker}: {text}")

    return "\n".join(formatted)

def merge_warnings(*warning_lists: List[str]) -> List[str]:
    merged: List[str] = []
    seen = set()
    for warning_list in warning_lists:
        for warning in warning_list or []:
            text = str(warning).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            merged.append(text)
    return merged
