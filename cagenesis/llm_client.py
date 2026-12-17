"""Resilient OpenAI-compatible LLM client for CAGenesis closed-loop coordination."""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import httpx

from .config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_REASONING_EFFORT


class LLMClient:
    """Synchronous HTTP client with retry/backoff and complete physical request/token logging."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_LLM_BASE_URL,
        model: str = DEFAULT_LLM_MODEL,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        timeout_s: float = 90.0,
        max_retries: int = 6,
    ):
        self.api_key = api_key or os.environ.get("CAGENESIS_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("Missing API key: set CAGENESIS_API_KEY environment variable")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout_s, trust_env=False)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: int = 1600,
    ) -> Dict[str, Any]:
        """Execute one chat completion call and return normalized message + usage + transport metadata."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "required"

        attempts = []
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.monotonic()
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                dt = round(time.monotonic() - t0, 3)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    msg = choice["message"]
                    usage = data.get("usage") or {}
                    attempts.append({"attempt": attempt, "status": 200, "seconds": dt})
                    return {
                        "ok": True,
                        "requested_model": self.model,
                        "returned_model": data.get("model"),
                        "message": msg,
                        "finish_reason": choice.get("finish_reason"),
                        "usage": {
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "total_tokens": usage.get("total_tokens"),
                            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        },
                        "seconds": dt,
                        "attempts": attempts,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                attempts.append({"attempt": attempt, "status": resp.status_code, "seconds": dt, "error": last_err})
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2.0 * (2 ** (attempt - 1)), 20.0))
                    continue
                break
            except Exception as exc:
                dt = round(time.monotonic() - t0, 3)
                last_err = f"{type(exc).__name__}: {exc}"
                attempts.append({"attempt": attempt, "status": 0, "seconds": dt, "error": last_err})
                # Reset HTTP pool on transient SSL/EOF connection drops
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = httpx.Client(timeout=self.timeout_s, trust_env=False)
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 20.0))

        return {
            "ok": False,
            "requested_model": self.model,
            "returned_model": None,
            "error": last_err,
            "attempts": attempts,
            "usage": {},
            "seconds": sum(a["seconds"] for a in attempts),
        }

    def close(self):
        self._client.close()
