from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import config

logger = logging.getLogger(__name__)

class LLMClientError(RuntimeError):
    pass
@dataclass
class LLMGeneration:
    text: str
    raw: Dict[str, Any]

JsonFormat = Union[bool, str, Dict[str, Any]]

class DeepSeekClient:

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        timeout_seconds: Optional[int] = None,
        max_tokens: Optional[int] = None,
    ):
        self.base_url = (base_url or config.LLM_BASE_URL).rstrip("/")
        self.api_key = api_key or config.LLM_API_KEY
        self.model = model or config.LLM_MODEL
        self.temperature = temperature if temperature is not None else config.LLM_TEMPERATURE
        self.timeout_seconds = timeout_seconds or config.LLM_TIMEOUT_SECONDS
        self.max_tokens = max_tokens or config.LLM_NUM_PREDICT
        logger.info("DeepSeek client initialized (model=%s)", self.model)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_format: JsonFormat = False,
    ) -> LLMGeneration:
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if json_format is True or json_format == "json" or isinstance(json_format, dict):
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        url = f"{self.base_url}/v1/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        request = urllib.request.Request(
            url, data=data, headers=headers, method="POST"
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise LLMClientError(
                f"HTTP {exc.code}: {error_body or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMClientError(
                f"Cannot connect to {url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise LLMClientError(
                f"Request timed out after {self.timeout_seconds}s."
            ) from exc

        try:
            response = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMClientError("Invalid JSON response.") from exc

        try:
            text = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMClientError("Unexpected response structure.") from exc

        if not text or not text.strip():
            raise LLMClientError("Empty response.")

        return LLMGeneration(text=text.strip(), raw=response)

LocalLLMClient = DeepSeekClient
