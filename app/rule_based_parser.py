
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.segmenter import QuestionChunk

@dataclass
class ParsedQuestion:
    
    type: str = "unknown"
    stem: str = ""
    choices: List[str] = field(default_factory=list)
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None
    difficulty: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    needs_review: bool = True
    warnings: List[str] = field(default_factory=list)
    parse_method: str = "rule_based"

QUESTION_LABEL_RE = re.compile(
    r"^\s*(?:"
    r"第\s*\d+\s*問|"
    r"問題?\s*\d+|"
    r"\d{1,2}\s*番|"
    r"(?:Question|Câu|Q)\s*\d+|"
    r"\d{1,2}"
    r")[\.\)、:：．]\s*",
    re.IGNORECASE,
)

CHOICE_SPLIT_RE = re.compile(
    r"(?:^|\s)([1-4１-４])(?:[\.\)．）。]\s*|(?=\S))"
)

FULLWIDTH_CHOICE_LINE_RE = re.compile(
    r"^\s*([１２３４])[\.．\)）、\s]\s*(.+)$"
)
HALFWIDTH_CHOICE_LINE_RE = re.compile(
    r"^\s*([1-4])[\.．\)）、\s]\s*(.+)$"
)

CIRCLED_CHOICE_RE = re.compile(r"([①②③④])\s*([^①②③④]+)")

BLANK_MARKERS = re.compile(r"[（(]\s*[）)]|＿＿+|___+|（\s+）|\(\s+\)")

LISTENING_LABEL_RE = re.compile(r"^\s*(\d{1,2})\s*番\s*$")

TRUE_FALSE_RE = re.compile(r"[○×〇✕ＯＸ]")

SECTION_HEADER_RE = re.compile(
    r"(問題\s*\d+|もんだい\s*\d+|"
    r"次の文の|つぎのぶんの|"
    r"最もよいものを|もっともよいものを|"
    r"一つ選びなさい|ひとつえらびなさい|"
    r"から一つ選んで|"
    r"聴解|ちょうかい|読解|どっかい|"
    r"文字.*語彙|文法)",
    re.IGNORECASE,
)

INLINE_CHOICES_RE = re.compile(
    r"(?:^|\s)([1-4１-４])[\.\)．）]\s*(\S+)"
)

class RuleBasedParser:

    def parse(self, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        text = chunk.text.strip()
        if not text or len(text) < 4:
            return None

        if self._is_preamble(text):
            return ParsedQuestion(
                type="unknown",
                stem=text,
                tags=["preamble"],
                warnings=["Detected as section header/preamble, not a question."],
                parse_method="rule_based_skip",
            )

        result = (
            self._try_listening_item(text, chunk)
            or self._try_true_false(text, chunk)
            or self._try_choices_on_separate_lines(text, chunk)
            or self._try_circled_choices(text, chunk)
            or self._try_inline_choices(text, chunk)
            or self._try_fill_in_blank_no_choices(text, chunk)
        )

        return result

    def _is_preamble(self, text: str) -> bool:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            return True

        first_line = lines[0]
        if SECTION_HEADER_RE.search(first_line) and len(lines) <= 3:
            has_choices = any(
                CHOICE_SPLIT_RE.search(l) or CIRCLED_CHOICE_RE.search(l)
                for l in lines
            )
            if not has_choices:
                return True

        return False

    def _try_listening_item(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 2:
            return None

        match = LISTENING_LABEL_RE.match(lines[0])
        if not match:
            return None

        choice_text = " ".join(lines[1:])
        choices = self._extract_numbered_choices(choice_text)
        if len(choices) < 2:
            choices = self._extract_choices_from_lines(lines[1:])

        if len(choices) < 2:
            return None

        warnings = []
        if len(choices) != 4:
            warnings.append(f"Expected 4 choices, found {len(choices)}.")
        warnings.append("Listening: audio stem not in OCR.")

        return ParsedQuestion(
            type="multiple_choice",
            stem=lines[0],
            choices=choices,
            needs_review=True,
            warnings=warnings,
            tags=["listening"],
            parse_method="rule_listening",
        )

    def _try_true_false(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]

        tf_count = len(TRUE_FALSE_RE.findall(text))
        if tf_count < 2:
            return None

        stem_lines = []
        choices = []
        for line in lines:
            if TRUE_FALSE_RE.search(line) and len(line) < 5:
                choices.append(line)
            else:
                stem_lines.append(line)

        if not stem_lines:
            return None

        stem = " ".join(stem_lines)
        stem = QUESTION_LABEL_RE.sub("", stem, count=1).strip()

        if not choices:
            choices = ["○", "×"]

        return ParsedQuestion(
            type="true_false",
            stem=stem,
            choices=choices,
            needs_review=True,
            parse_method="rule_true_false",
        )

    def _try_choices_on_separate_lines(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 3:
            return None

        stem_lines: List[str] = []
        choices: List[str] = []
        choice_started = False

        for line in lines:
            fw_match = FULLWIDTH_CHOICE_LINE_RE.match(line)
            hw_match = HALFWIDTH_CHOICE_LINE_RE.match(line)

            if fw_match or hw_match:
                choice_started = True
                match = fw_match or hw_match
                num = match.group(1)
                content = match.group(2).strip()
                choices.append(f"{num} {content}")
            elif choice_started:
                if choices:
                    choices[-1] += " " + line
            else:
                stem_lines.append(line)

        if len(choices) < 2 or not stem_lines:
            return None

        stem = " ".join(stem_lines)
        stem = QUESTION_LABEL_RE.sub("", stem, count=1).strip()

        warnings = []
        if len(choices) != 4:
            warnings.append(f"Expected 4 choices, found {len(choices)}.")

        q_type = "multiple_choice"
        tags = []
        if BLANK_MARKERS.search(stem):
            tags.append("fill_in_blank")

        return ParsedQuestion(
            type=q_type,
            stem=stem,
            choices=choices,
            needs_review=True,
            warnings=warnings,
            tags=tags,
            parse_method="rule_separate_lines",
        )

    def _try_circled_choices(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        matches = list(CIRCLED_CHOICE_RE.finditer(text))
        if len(matches) < 2:
            return None

        first_choice_pos = matches[0].start()
        stem = text[:first_choice_pos].strip()
        stem = QUESTION_LABEL_RE.sub("", stem, count=1).strip()

        if not stem:
            return None

        choices = []
        for m in matches:
            num = m.group(1)
            content = m.group(2).strip()
            choices.append(f"{num} {content}")

        warnings = []
        if len(choices) != 4:
            warnings.append(f"Expected 4 choices, found {len(choices)}.")

        tags = []
        if BLANK_MARKERS.search(stem):
            tags.append("fill_in_blank")

        return ParsedQuestion(
            type="multiple_choice",
            stem=stem,
            choices=choices,
            needs_review=True,
            warnings=warnings,
            tags=tags,
            parse_method="rule_circled",
        )

    def _try_inline_choices(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 2:
            return None

        choice_line_idx = None
        for idx, line in enumerate(lines):
            matches = CHOICE_SPLIT_RE.findall(line)
            if len(matches) >= 2:
                choice_line_idx = idx
                break

        if choice_line_idx is None or choice_line_idx == 0:
            return None

        stem = " ".join(lines[:choice_line_idx]).strip()
        stem = QUESTION_LABEL_RE.sub("", stem, count=1).strip()

        choice_text = " ".join(lines[choice_line_idx:])
        choices = self._extract_numbered_choices(choice_text)

        if len(choices) < 2 or not stem:
            return None

        warnings = []
        if len(choices) != 4:
            warnings.append(f"Expected 4 choices, found {len(choices)}.")

        tags = []
        if BLANK_MARKERS.search(stem):
            tags.append("fill_in_blank")

        return ParsedQuestion(
            type="multiple_choice",
            stem=stem,
            choices=choices,
            needs_review=True,
            warnings=warnings,
            tags=tags,
            parse_method="rule_inline",
        )

    def _try_fill_in_blank_no_choices(self, text: str, chunk: QuestionChunk) -> Optional[ParsedQuestion]:
        if not BLANK_MARKERS.search(text):
            return None

        lines = [l.strip() for l in text.splitlines() if l.strip()]
        stem = " ".join(lines)
        stem = QUESTION_LABEL_RE.sub("", stem, count=1).strip()

        if not stem or len(stem) < 6:
            return None

        return ParsedQuestion(
            type="short_answer",
            stem=stem,
            choices=[],
            needs_review=True,
            warnings=["No choices detected; may be short answer or choices on separate page."],
            tags=["fill_in_blank"],
            parse_method="rule_blank_no_choices",
        )

    def _extract_numbered_choices(self, text: str) -> List[str]:
        
        matches = list(CHOICE_SPLIT_RE.finditer(text))
        if len(matches) < 2:
            return []

        choices: List[str] = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            choice = text[start:end].strip()
            if choice:
                choices.append(choice)

        return choices

    def _extract_choices_from_lines(self, lines: List[str]) -> List[str]:
        
        choices = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            fw_match = FULLWIDTH_CHOICE_LINE_RE.match(line)
            hw_match = HALFWIDTH_CHOICE_LINE_RE.match(line)
            if fw_match:
                choices.append(f"{fw_match.group(1)} {fw_match.group(2)}")
            elif hw_match:
                choices.append(f"{hw_match.group(1)} {hw_match.group(2)}")
            elif line:
                choices.append(line)
        return choices

_CHOICE_NUMBER_PREFIX_RE = re.compile(
    r"^\s*(?:[1-4１-４][\.．\)）、\s]|[①②③④]\s*)\s*"
)

_STEM_NUMBER_PREFIX_RE = re.compile(
    r"^\s*(?:\d{1,2}[\.．\)）、]\s*)"
)

def clean_choices(choices: List[str]) -> List[str]:
    
    cleaned = []
    for choice in choices:
        text = _CHOICE_NUMBER_PREFIX_RE.sub("", choice).strip()
        if text:
            cleaned.append(text)
        else:
            cleaned.append(choice.strip())
    return cleaned

def clean_stem(stem: str) -> str:
    
    return _STEM_NUMBER_PREFIX_RE.sub("", stem).strip()

def clean_parsed_question(result: ParsedQuestion) -> ParsedQuestion:
    
    result.stem = clean_stem(result.stem)
    result.choices = clean_choices(result.choices)
    return result
