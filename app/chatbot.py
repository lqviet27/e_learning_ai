from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

import config
from app.llm_client import LLMClientError, DeepSeekClient
from app.tfidf_suggester import TFIDFSuggester
from app.vocab_db import VocabDB, VocabEntry
from app.vocab_search import VocabSearchEngine, SearchResult

logger = logging.getLogger(__name__)

def _trace_label(trace_id: Optional[str]) -> str:
    return f"[chat:{trace_id}]" if trace_id else "[chat]"

def _serialize_for_log(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)

class Intent:
    VOCAB_LOOKUP = "vocab_lookup"       
    VOCAB_COMPARE = "vocab_compare"     
    JLPT_LIST = "jlpt_list"            
    GRAMMAR_HINT = "grammar_hint"       
    GENERAL_JAPANESE = "general_jp"     
    GENERAL_CHAT = "general_chat"       
    OUT_OF_SCOPE = "out_of_scope"       

_JLPT_PATTERN = re.compile(
    r"(?:(?:từ vựng|vocab|vocabulary|danh sách|list|từ|cấp|level)\s*)?(?:N|n)[1-5]\b",
    re.IGNORECASE,
)
_JLPT_LEVEL_EXTRACT = re.compile(r"[Nn]([1-5])")

_COMPARE_PATTERN = re.compile(
    r"(?:khác|khác nhau|so sánh|compare|difference|giống|similar|vs|và)",
    re.IGNORECASE,
)

_GRAMMAR_PATTERN = re.compile(
    r"(?:chia|conjugat|thể|form|て形|た形|ない形|辞書形|可能形|受身|使役"
    r"|grammar|ngữ pháp|cấu trúc|sentence pattern|文法|mẫu câu)",
    re.IGNORECASE,
)

_GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|xin chào|chào|hey|こんにちは|おはよう|yo|ê)\s*[!?。！？]*$",
    re.IGNORECASE,
)

_LOOKUP_KEYWORDS = re.compile(
    r"(?:nghĩa|nghia|là gì|mean|dịch|translation|tra|look\s*up|search"
    r"|gì|what|how to say|cách nói|đọc|読み方|意味)",
    re.IGNORECASE,
)

_GENERAL_JP_PATTERN = re.compile(
    r"(?:sử dụng|cách dùng|usage|example|ví dụ|khi nào|when|tại sao"
    r"|why|文化|văn hóa|culture|khác biệt|difference|phân biệt"
    r"|mẹo|tip|trick|nhớ|memoriz|học|study|luyện|practice"
    r"|casual|formal|kính ngữ|keigo|敬語|thường|thông dụng|common)",
    re.IGNORECASE,
)

_HAS_JAPANESE_CHARS = re.compile(
    r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]"
)

_JAPANESE_CONTEXT_KEYWORDS = re.compile(
    r"(?:tiếng nhật|tiếng Nhật|japanese|nihongo"
    r"|nghĩa|nghia|dịch|translate|là gì|meaning|means"
    r"|từ vựng|vocab|vocabulary|từ điển|dictionary"
    r"|kanji|hiragana|katakana|romaji|furigana"
    r"|jlpt|N[1-5]"
    r"|日本語|漢字|ひらがな|カタカナ"
    r"|tra từ|look\s*up|search.*word"
    r"|đọc|phát âm|pronunc|読み方|意味"
    r"|cách nói|how to say|how do you say)",
    re.IGNORECASE,
)

def detect_intent(message: str) -> str:
    msg = message.strip()

    if _GREETING_PATTERN.match(msg):
        return Intent.GENERAL_CHAT

    has_jp = bool(_HAS_JAPANESE_CHARS.search(msg))
    has_jp_context = bool(_JAPANESE_CONTEXT_KEYWORDS.search(msg))

    if _JLPT_PATTERN.search(msg):
        return Intent.JLPT_LIST

    if _COMPARE_PATTERN.search(msg):
        return Intent.VOCAB_COMPARE

    if _GRAMMAR_PATTERN.search(msg):
        return Intent.GRAMMAR_HINT

    if _LOOKUP_KEYWORDS.search(msg):
        return Intent.VOCAB_LOOKUP

    if len(msg.split()) <= 3 and len(msg) <= 30:
        return Intent.VOCAB_LOOKUP

    if has_jp or has_jp_context:
        if _GENERAL_JP_PATTERN.search(msg):
            return Intent.GENERAL_JAPANESE
        return Intent.VOCAB_LOOKUP

    if _GENERAL_JP_PATTERN.search(msg):
        return Intent.GENERAL_JAPANESE

    return Intent.OUT_OF_SCOPE

def extract_search_query(message: str) -> str:
    msg = message.strip()

    m = re.search(r"['\"]([^'\"]+)['\"]", msg)
    if m:
        return m.group(1).strip()

    prefixes = [
        r"^hãy\s+", r"^làm ơn\s+", r"^cho(?: tôi| mình)? hỏi\s+", 
        r"^giúp(?: tôi| mình)?\s+", r"^bạn ơi\s+",
        r"^giải(?: nghĩa| thích)(?: từ| chữ)?\s+", 
        r"^dịch(?: từ| chữ)?\s+",
        r"^tra(?: từ| chữ)?\s+", 
        r"^tìm(?: từ| chữ)?\s+",
        r"^(?:ý )?nghĩa của(?: từ| chữ)?\s+", 
        r"^(?:ý )?nghĩa(?: từ| chữ)?\s+",
        r"^từ(?: nào| gì)?(?: có)? nghĩa là\s+",
        r"^có nghĩa là\s+", r"^nghĩa là\s+",
        r"^cách nói\s+",
        r"^từ\s+", r"^chữ\s+",
        r"^meaning of\s+", r"^how to say\s+"
    ]
    
    suffixes = [
        r"\s+sang tiếng nhật$", r"\s+trong tiếng nhật$", r"\s+tiếng nhật$",
        r"\s+cho(?: tôi| mình)$", r"\s+nhé$", r"\s+nha$", r"\s+ạ$", r"\s+với$", r"\s+đi$",
        r"\s+có nghĩa là gì$", r"\s+nghĩa là gì$", r"\s+nghĩa là$",
        r"\s+có nghĩa là$", r"\s+là gì$", r"\s+nghĩa$", r"\s+là sao$", r"\s+mean$", r"\s+means$"
    ]

    msg = msg.strip("?？.！! ")

    changed = True
    while changed:
        changed = False
        for p in prefixes:
            new_msg = re.sub(p, "", msg, flags=re.IGNORECASE)
            if new_msg != msg:
                msg = new_msg.strip()
                changed = True
        for s in suffixes:
            new_msg = re.sub(s, "", msg, flags=re.IGNORECASE)
            if new_msg != msg:
                msg = new_msg.strip("?？.！! ")
                changed = True

    return msg if msg else message.strip()

def extract_compare_words(message: str) -> List[str]:
    msg = message.strip()

    jp_words = re.findall(
        r'[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBF]+', msg
    )
    if len(jp_words) >= 2:
        return jp_words[:2]

    parts = re.split(
        r'\s+(?:và|vs\.?|and|với|hay|hoặc|or|&)\s+', msg, flags=re.IGNORECASE
    )
    if len(parts) >= 2:
        word1 = extract_search_query(parts[0])
        word2 = extract_search_query(parts[1])
        if word1 and word2:
            return [word1, word2]

    return [extract_search_query(msg)]

_BASE_PERSONA = """\
You are JapanBot, a Japanese language tutor for Vietnamese learners.
CRITICAL: You MUST respond in valid JSON format. No markdown, no emoji, no extra text outside JSON.
Word meanings MUST be translated from the provided English VOCABULARY DATA. Never invent meanings beyond that data.
Respond in Vietnamese. Keep explanation under 100 words."""

_JSON_INSTRUCTION = """
Respond with ONLY a JSON object (no markdown fences, no extra text):
{
  "meaning_vi": "Concise Vietnamese meaning of the main vocabulary entry; empty string if no matching vocabulary",
  "explanation": "Brief explanation in Vietnamese (plain text, no markdown)",
  "examples": ["日本語文 — Vietnamese meaning", ...],
  "notes": "Optional usage notes or tips (plain text)"
}"""

SYSTEM_PROMPTS = {
    Intent.VOCAB_LOOKUP: _BASE_PERSONA + """

YOUR ROLE: Explain vocabulary — give brief meaning explanation, common collocations, usage context.
""" + _JSON_INSTRUCTION + """

### Example ###
User: 食べる nghĩa là gì?
Data: 1. 食べる [たべる / taberu] = to eat (JLPT N5) <Ichidan verb>
Response:
{"meaning_vi": "ăn", "explanation": "食べる là động từ nhóm 2, nghĩa là ăn. Đây là từ cơ bản nhất liên quan đến ăn uống.", "examples": ["ご飯を食べる — ăn cơm", "朝ご飯を食べましたか？ — Bạn đã ăn sáng chưa?"], "notes": "Lịch sự hơn dùng 召し上がる, thân mật dùng 食う."}
""",

    Intent.VOCAB_COMPARE: _BASE_PERSONA + """

YOUR ROLE: Compare words — explain nuances, usage differences, formality level, when to use each.
""" + _JSON_INSTRUCTION + """

### Example ###
User: 食べる và 飲む khác nhau thế nào?
Data:
1. 食べる [たべる / taberu] = to eat (JLPT N5) <Ichidan verb>
2. 飲む [のむ / nomu] = to drink (JLPT N5) <Godan verb>
Response:
{"meaning_vi": "ăn", "explanation": "食べる (ăn) dùng khi có nhai, 飲む (uống) dùng khi nuốt/uống. Đặc biệt: thuốc dùng 飲む, súp dùng 飲む, nhưng ramen dùng 食べる vì có nhai.", "examples": ["薬を飲む — uống thuốc", "ラーメンを食べる — ăn ramen", "スープを飲む — uống súp"], "notes": "Quy tắc: nhai → 食べる, nuốt/uống → 飲む."}
""",

    Intent.GRAMMAR_HINT: _BASE_PERSONA + """

YOUR ROLE: Explain grammar points clearly with conjugation patterns.
You CAN use your own grammar knowledge freely — not limited to vocab data.
""" + _JSON_INSTRUCTION + """

### Example ###
User: cách chia thể て của 食べる
Data: 1. 食べる [たべる / taberu] = to eat (JLPT N5) <Ichidan verb>
Response:
{"meaning_vi": "ăn", "explanation": "食べる là động từ nhóm 2 (Ichidan), chia て形 rất đơn giản: bỏ る, thêm て → 食べて. Các thể khác: ない形 → 食べない, た形 → 食べた, 可能形 → 食べられる.", "examples": ["食べてから出かけます — Ăn xong rồi mới đi ra ngoài", "食べないでください — Xin đừng ăn"], "notes": "So sánh với nhóm 1: 走る → 走って (phải biến đổi âm), nhưng 食べる → 食べて (chỉ thay る thành て)."}
""",

    Intent.GENERAL_JAPANESE: _BASE_PERSONA + """

YOUR ROLE: Answer Japanese language/culture questions comprehensively.
Use vocab data as reference if relevant, freely explain grammar, culture, study tips.
""" + _JSON_INSTRUCTION + """

### Example ###
User: keigo là gì?
Data: (no matching vocabulary)
Response:
{"meaning_vi": "", "explanation": "Keigo (敬語) là hệ thống kính ngữ tiếng Nhật, gồm 3 loại: 丁寧語 (lịch sự thông thường, dùng ます/です), 尊敬語 (tôn kính ngữ, nâng cao hành động người khác), 謙譲語 (khiêm nhường ngữ, hạ thấp hành động của mình).", "examples": ["食べる → 召し上がる (尊敬語)", "食べる → いただく (謙譲語)"], "notes": "Level N5-N4 chỉ cần nắm 丁寧語 là đủ. Keigo nâng cao học ở N3-N2."}
""",
}

CHATBOT_SYSTEM_PROMPT = SYSTEM_PROMPTS[Intent.VOCAB_LOOKUP]

def _format_vocab_data(search_result: SearchResult) -> str:
    
    if not search_result.found:
        return "(No matching vocabulary found in database)"

    vocab_lines = []
    for i, entry in enumerate(search_result.entries[:5], 1):
        parts = [f"{i}. "]
        if entry.kanji:
            parts.append(f"{entry.kanji}")
        parts.append(f" [{entry.reading} / {entry.romaji}]")
        if entry.meaning_en:
            parts.append(f" = {entry.meaning_en}")
        if entry.jlpt_level:
            parts.append(f" (JLPT {entry.jlpt_level})")
        if entry.pos:
            parts.append(f" <{entry.pos[:60]}>")
        vocab_lines.append("".join(parts))

    return "\n".join(vocab_lines)

def _format_history(history: List[Dict[str, str]] | None) -> str:
    
    if not history:
        return ""
    recent = history[-config.CHAT_MAX_HISTORY:]
    lines = [f"{msg.get('role', 'user')}: {msg.get('content', '')}" for msg in recent]
    return "\nRecent conversation:\n" + "\n".join(lines)

def get_system_prompt_for_intent(intent: str) -> str:
    
    return SYSTEM_PROMPTS.get(intent, SYSTEM_PROMPTS[Intent.VOCAB_LOOKUP])

def build_vocab_response_prompt(
    message: str,
    search_result: SearchResult,
    intent: str,
    history: List[Dict[str, str]] | None = None,
) -> str:
    
    vocab_data = _format_vocab_data(search_result)
    history_text = _format_history(history)

    parts = [f"User question: {message}"]

    if history_text:
        parts.append(history_text)

    parts.append(f"\nVOCABULARY DATA (ground truth — use this for meanings):\n{vocab_data}")

    return "\n".join(parts)

def build_greeting_response() -> str:
    
    return (
        "Xin chào! Mình là MiraiBot, trợ lý học tiếng Nhật của bạn. "
        "Bạn có thể hỏi mình về: tra từ, ngữ pháp, so sánh từ, từ vựng JLPT, văn hóa Nhật."
    )

def build_out_of_scope_response() -> str:
    
    return (
        "Xin lỗi, mình chỉ hỗ trợ học tiếng Nhật thôi. "
        "Bạn có thể thử hỏi: tra từ tiếng Nhật, ngữ pháp, so sánh từ, hoặc từ vựng JLPT."
    )

def _normalize_llm_meaning_vi(value: Any) -> str:
    
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return "; ".join(parts)
    if isinstance(value, dict):
        parts = [str(item).strip() for item in value.values() if str(item).strip()]
        return "; ".join(parts)
    return ""

def _apply_generated_meaning_vi(
    word: Optional[Dict[str, Any]],
    vocab_data: List[Dict[str, Any]],
    meaning_vi: str,
) -> None:
    
    if not meaning_vi:
        return

    if word is not None:
        word["meaning_vi"] = meaning_vi
        word["meaning"] = meaning_vi

    if vocab_data:
        vocab_data[0]["meaning_vi"] = meaning_vi
        vocab_data[0]["meaning"] = meaning_vi

@dataclass
class ChatMessage:
    role: str  
    content: str

_INTENT_TO_RESPONSE_TYPE = {
    Intent.VOCAB_LOOKUP: "vocab_card",
    Intent.VOCAB_COMPARE: "comparison",
    Intent.GRAMMAR_HINT: "grammar",
    Intent.JLPT_LIST: "word_list",
    Intent.GENERAL_JAPANESE: "plain_text",
    Intent.GENERAL_CHAT: "plain_text",
    Intent.OUT_OF_SCOPE: "plain_text",
}

@dataclass
class ChatResponse:
    
    response_type: str
    text: str
    intent: str
    meaning_vi: Optional[str] = None
    word: Optional[Dict[str, Any]] = None
    vocab_data: List[Dict[str, Any]] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    search_elapsed_ms: float = 0.0
    llm_elapsed_ms: float = 0.0
    total_elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response_type": self.response_type,
            "text": self.text,
            "intent": self.intent,
            "meaning_vi": self.meaning_vi,
            "word": self.word,
            "vocab_data": self.vocab_data,
            "examples": self.examples,
            "suggestions": self.suggestions,
            "timing": {
                "search_ms": self.search_elapsed_ms,
                "llm_ms": self.llm_elapsed_ms,
                "total_ms": self.total_elapsed_ms,
            },
        }

class VocabChatbot:
    
    def __init__(
        self,
        search_engine: Optional[VocabSearchEngine] = None,
        llm_client: Optional[DeepSeekClient] = None,
        use_llm: bool = True,
    ):
        self.search_engine = search_engine or VocabSearchEngine()
        self.llm_client = llm_client or DeepSeekClient()
        self._tfidf_suggester = TFIDFSuggester()
        self.use_llm = use_llm

        self._conversations: Dict[str, List[ChatMessage]] = {}

    def chat(
        self,
        message: str,
        conversation_id: Optional[str] = None,
        jlpt_filter: Optional[str] = None,
        use_llm: Optional[bool] = None,
        trace_id: Optional[str] = None,
    ) -> ChatResponse:
        
        t_start = time.perf_counter()
        trace_id = trace_id or uuid4().hex[:12]
        trace_label = _trace_label(trace_id)

        if use_llm is None:
            use_llm = self.use_llm

        if conversation_id is None:
            conversation_id = str(uuid4())
        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = []

        history = self._conversations[conversation_id]
        logger.info(
            "%s request received | conversation_id=%s | jlpt_filter=%s | use_llm=%s | message=%s",
            trace_label,
            conversation_id,
            jlpt_filter,
            use_llm,
            message,
        )
        logger.info(
            "%s conversation ready | history_messages=%d",
            trace_label,
            len(history),
        )

        intent = detect_intent(message)
        logger.info("%s intent=%s", trace_label, intent)

        if intent == Intent.GENERAL_CHAT:
            text = build_greeting_response()
            self._add_to_history(history, message, text)
            response = ChatResponse(
                response_type="plain_text",
                text=text,
                intent=intent,
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1),
            )
            logger.info("%s history_size_after=%d", trace_label, len(history))
            logger.info("%s response=%s", trace_label, _serialize_for_log(response.to_dict()))
            return response

        if intent == Intent.OUT_OF_SCOPE:
            text = build_out_of_scope_response()
            self._add_to_history(history, message, text)
            response = ChatResponse(
                response_type="plain_text",
                text=text,
                intent=intent,
                total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1),
            )
            logger.info("%s history_size_after=%d", trace_label, len(history))
            logger.info("%s response=%s", trace_label, _serialize_for_log(response.to_dict()))
            return response

        if intent == Intent.JLPT_LIST:
            return self._handle_jlpt_list(message, history, t_start, trace_id)

        if intent == Intent.VOCAB_COMPARE:
            return self._handle_compare(
                message, history, jlpt_filter, use_llm, t_start, trace_id
            )

        search_query = extract_search_query(message)
        logger.info("%s extracted search_query=%s", trace_label, search_query)
        t_search = time.perf_counter()
        search_result = self.search_engine.search(
            search_query,
            jlpt_filter=jlpt_filter,
        )
        search_ms = round((time.perf_counter() - t_search) * 1000, 1)
        logger.info("%s search_result=%s", trace_label, _serialize_for_log(search_result.to_dict()))

        t_llm = time.perf_counter()
        llm_data: Dict[str, Any] = {
            "meaning_vi": "",
            "explanation": "",
            "examples": [],
            "notes": "",
        }

        if use_llm:
            try:
                llm_data = self._format_with_llm(
                    message, search_result, intent, history, trace_id
                )
            except LLMClientError as exc:
                logger.warning("%s LLM unavailable, using fallback: %s", trace_label, exc)
                if search_result.found:
                    llm_data["explanation"] = search_result.entries[0].meaning_en or ""
        else:
            logger.info("%s LLM disabled; using search-only fallback", trace_label)
            if search_result.found:
                llm_data["explanation"] = search_result.entries[0].meaning_en or ""

        llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        logger.info("%s llm_data=%s", trace_label, _serialize_for_log(llm_data))

        suggestions = self._build_suggestions(search_result, intent)

        response_type = _INTENT_TO_RESPONSE_TYPE.get(intent, "plain_text")
        explanation = llm_data.get("explanation", "").strip()
        notes = llm_data.get("notes", "").strip()
        meaning_vi = _normalize_llm_meaning_vi(llm_data.get("meaning_vi", ""))
        text = explanation + ("\n" + notes if notes else "")

        word = search_result.entries[0].to_dict() if search_result.found else None
        vocab_data = [e.to_dict() for e in search_result.entries[:5]]
        _apply_generated_meaning_vi(word, vocab_data, meaning_vi)

        self._add_to_history(history, message, text)

        response = ChatResponse(
            response_type=response_type,
            text=text,
            intent=intent,
            meaning_vi=meaning_vi or None,
            word=word,
            vocab_data=vocab_data,
            examples=llm_data.get("examples", []),
            suggestions=suggestions,
            search_elapsed_ms=search_ms,
            llm_elapsed_ms=llm_ms,
            total_elapsed_ms=total_ms,
        )
        logger.info("%s history_size_after=%d", trace_label, len(history))
        logger.info("%s response=%s", trace_label, _serialize_for_log(response.to_dict()))
        return response

    def _handle_compare(
        self,
        message: str,
        history: List[ChatMessage],
        jlpt_filter: Optional[str],
        use_llm: bool,
        t_start: float,
        trace_id: Optional[str] = None,
    ) -> ChatResponse:
        
        trace_label = _trace_label(trace_id)
        words = extract_compare_words(message)
        logger.info("%s compare_words=%s", trace_label, words)

        t_search = time.perf_counter()

        all_entries: List[VocabEntry] = []
        for word in words:
            result = self.search_engine.search(
                word, max_results=3, jlpt_filter=jlpt_filter
            )
            all_entries.extend(result.entries)

        search_ms = round((time.perf_counter() - t_search) * 1000, 1)

        combined_query = " vs ".join(words)
        search_result = SearchResult(
            entries=all_entries,
            query=combined_query,
            input_type="compare",
            elapsed_ms=search_ms,
        )
        logger.info("%s compare_search_result=%s", trace_label, _serialize_for_log(search_result.to_dict()))

        t_llm = time.perf_counter()
        intent = Intent.VOCAB_COMPARE
        llm_data: Dict[str, Any] = {
            "meaning_vi": "",
            "explanation": "",
            "examples": [],
            "notes": "",
        }

        if use_llm:
            try:
                llm_data = self._format_with_llm(
                    message, search_result, intent, history, trace_id
                )
            except LLMClientError as exc:
                logger.warning("%s LLM unavailable, using fallback: %s", trace_label, exc)
        else:
            logger.info("%s LLM disabled; using compare fallback", trace_label)

        llm_ms = round((time.perf_counter() - t_llm) * 1000, 1)
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        logger.info("%s compare_llm_data=%s", trace_label, _serialize_for_log(llm_data))

        explanation = llm_data.get("explanation", "").strip()
        notes = llm_data.get("notes", "").strip()
        meaning_vi = _normalize_llm_meaning_vi(llm_data.get("meaning_vi", ""))
        text = explanation + ("\n" + notes if notes else "")

        self._add_to_history(history, message, text)

        word = all_entries[0].to_dict() if all_entries else None
        vocab_data = [e.to_dict() for e in all_entries[:6]]
        _apply_generated_meaning_vi(word, vocab_data, meaning_vi)

        response = ChatResponse(
            response_type="comparison",
            text=text,
            intent=intent,
            meaning_vi=meaning_vi or None,
            word=word,
            vocab_data=vocab_data,
            examples=llm_data.get("examples", []),
            suggestions=[],
            search_elapsed_ms=search_ms,
            llm_elapsed_ms=llm_ms,
            total_elapsed_ms=total_ms,
        )
        logger.info("%s history_size_after=%d", trace_label, len(history))
        logger.info("%s response=%s", trace_label, _serialize_for_log(response.to_dict()))
        return response

    def _format_with_llm(
        self,
        message: str,
        search_result: SearchResult,
        intent: str,
        history: List[ChatMessage],
        trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        trace_label = _trace_label(trace_id)
        history_dicts = [
            {"role": m.role, "content": m.content}
            for m in history[-config.CHAT_MAX_HISTORY:]
        ]

        prompt = build_vocab_response_prompt(
            message, search_result, intent, history_dicts
        )

        system_prompt = get_system_prompt_for_intent(intent)
        logger.info(
            "%s llm_input | intent=%s | history_turns=%d | prompt=%s",
            trace_label,
            intent,
            len(history_dicts),
            prompt,
        )
        logger.info("%s llm_system_prompt_length=%d", trace_label, len(system_prompt))

        generation = self.llm_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            json_format=True,
        )
        logger.info("%s llm_raw_output=%s", trace_label, generation.text)

        try:
            parsed = json.loads(generation.text)
            result = {
                "meaning_vi": parsed.get("meaning_vi", ""),
                "explanation": parsed.get("explanation", ""),
                "examples": parsed.get("examples", []),
                "notes": parsed.get("notes", ""),
            }
            logger.info("%s llm_parsed=%s", trace_label, _serialize_for_log(result))
            return result
        except (json.JSONDecodeError, AttributeError):
            logger.warning("%s LLM output was not valid JSON; using raw text fallback", trace_label)
            result = {
                "meaning_vi": "",
                "explanation": generation.text,
                "examples": [],
                "notes": "",
            }
            logger.info("%s llm_fallback=%s", trace_label, _serialize_for_log(result))
            return result

    def _handle_jlpt_list(
        self,
        message: str,
        history: List[ChatMessage],
        t_start: float,
        trace_id: Optional[str] = None,
    ) -> ChatResponse:
        
        trace_label = _trace_label(trace_id)
        m = _JLPT_LEVEL_EXTRACT.search(message)
        level = f"N{m.group(1)}" if m else "N5"
        logger.info("%s jlpt_level=%s", trace_label, level)

        db = VocabDB.get_instance()
        entries = db.get_by_jlpt(level, limit=20)

        if not entries:
            text = f"Không tìm thấy từ vựng cho cấp độ {level}."
        else:
            text = f"Từ vựng {level} ({len(entries)} từ)"

        self._add_to_history(history, message, text)

        response = ChatResponse(
            response_type="word_list",
            text=text,
            intent=Intent.JLPT_LIST,
            vocab_data=[e.to_dict() for e in entries],
            total_elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1),
        )
        logger.info("%s history_size_after=%d", trace_label, len(history))
        logger.info("%s response=%s", trace_label, _serialize_for_log(response.to_dict()))
        return response

    def _build_suggestions(self, search_result: SearchResult, intent: str = "") -> List[str]:
        
        if not search_result.found:
            return []

        top_entry = search_result.entries[0]

        related = self._tfidf_suggester.suggest(
            vocab_id=top_entry.id,
            top_k=config.TFIDF_TOP_K,
            jlpt_level=top_entry.jlpt_level,
        )

        if related:
            related_ids = [rid for rid, _ in related]
            entries = self.search_engine.db.get_by_ids(related_ids)

            suggestions = []
            seen = {top_entry.kanji, top_entry.reading}
            for entry in entries:
                word = entry.kanji or entry.reading
                if word not in seen:
                    seen.add(word)
                    suggestions.append(word)
            return suggestions[:5]

        suggestions = []
        seen = set()
        for entry in search_result.entries[1:6]:
            word = entry.kanji or entry.reading
            if word not in seen:
                seen.add(word)
                suggestions.append(word)
            if len(suggestions) >= 3:
                break
        return suggestions

    def _add_to_history(
        self,
        history: List[ChatMessage],
        user_msg: str,
        assistant_msg: str,
    ) -> None:
        
        history.append(ChatMessage(role="user", content=user_msg))
        history.append(ChatMessage(role="assistant", content=assistant_msg))

        max_messages = config.CHAT_MAX_HISTORY * 2
        if len(history) > max_messages:
            del history[:len(history) - max_messages]
