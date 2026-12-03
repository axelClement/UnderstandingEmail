"""Local-only LLM backends with strict privacy guard (Requirement R3, GDPR Art. 9).

Supports:
1. OllamaBackend      -> http://127.0.0.1:11434/api/chat
2. LlamaServerBackend -> http://127.0.0.1:8080/v1/chat/completions (llama.cpp OpenAI API)

Any attempt to point a backend at a non-loopback host raises PrivacyViolationError
before any network request is made.
"""

from __future__ import annotations

import ipaddress
import json
import re
import time
from typing import Any
from urllib.parse import urlparse

import requests

from src.schemas import PrivacyViolationError

ALLOWED_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


def assert_loopback_url(url: str) -> str:
    """Validate that `url` strictly targets a local loopback interface (R3)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise PrivacyViolationError(
            f"Esquema de red no permitido para datos sensibles: '{parsed.scheme}'."
        )
    host = (parsed.hostname or "").lower()
    is_loopback = host in ALLOWED_LOOPBACK_HOSTS
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise PrivacyViolationError(
            f"Bloqueado por privacidad (R3 / GDPR Art. 9): el host '{host}' no es local. "
            "Solo se permite inferencia en localhost / 127.0.0.1."
        )
    return url.rstrip("/")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, tolerating markdown fences or minor prose."""
    cleaned = raw_text.strip()
    # Strip markdown ```json ... ``` blocks
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    # Allow unescaped newlines/control chars inside strings (common in 2B-3B GGUF outputs)
    try:
        obj = json.loads(cleaned, strict=False)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        no_trailing = re.sub(r",\s*([}\]])", r"\1", cleaned)
        obj = json.loads(no_trailing, strict=False)
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Expected JSON object in LLM output, got: {raw_text[:200]}")


class LocalLLMBackend:
    """Base class for privacy-enforced local LLM backends."""

    backend_name: str = "base"

    def __init__(self, base_url: str, model_name: str, timeout: int = 90) -> None:
        self.base_url = assert_loopback_url(base_url)
        self.model_name = model_name
        self.timeout = timeout

    def is_available(self) -> bool:
        return False

    def list_models(self) -> list[str]:
        return []

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        raise NotImplementedError


class OllamaBackend(LocalLLMBackend):
    """Local Ollama server backend (default http://127.0.0.1:11434)."""

    backend_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "qwen2.5:3b",
        timeout: int = 90,
    ) -> None:
        super().__init__(base_url=base_url, model_name=model_name, timeout=timeout)

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except Exception:
            return []

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2)
            return resp.status_code == 200
        except Exception:
            return False

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        assert_loopback_url(self.base_url)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": temperature, "repeat_penalty": 1.15, "num_predict": 700},
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 400 and json_schema is not None:
            payload["format"] = "json"
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        elapsed = round(time.perf_counter() - t0, 3)
        content = resp.json().get("message", {}).get("content", "")
        return content, elapsed


class LlamaServerBackend(LocalLLMBackend):
    """Local llama.cpp OpenAI-compatible server (default http://127.0.0.1:8080)."""

    backend_name = "llama-server"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model_name: str = "local-gguf",
        timeout: int = 180,
    ) -> None:
        super().__init__(base_url=base_url, model_name=model_name, timeout=timeout)

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=2)
            if resp.status_code == 200:
                return True
            resp2 = requests.get(f"{self.base_url}/v1/models", timeout=2)
            return resp2.status_code == 200
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.base_url}/v1/models", timeout=3)
            resp.raise_for_status()
            return [m.get("id", self.model_name) for m in resp.json().get("data", [])]
        except Exception:
            return []

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, float]:
        assert_loopback_url(self.base_url)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "repeat_penalty": 1.15,
            "max_tokens": 700,
            "stop": ["<|im_end|>", "</s>", "<|endoftext|>"],
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": json_schema},
            }
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        # Fallback if a server rejects json_schema or json_object
        if resp.status_code == 400 and json_schema is not None and json_mode:
            payload["response_format"] = {"type": "json_object"}
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            )
        if resp.status_code == 400 and (json_schema is not None or json_mode):
            payload.pop("response_format", None)
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        elapsed = round(time.perf_counter() - t0, 3)
        choices = resp.json().get("choices", [])
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        return content, elapsed
