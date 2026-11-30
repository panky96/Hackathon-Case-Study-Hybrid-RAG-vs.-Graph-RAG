"""OpenRouter chat client. Every LLM call in the system goes through here.

`LLMClient` talks to OpenRouter over HTTP. `ScriptedLLM` is a deterministic stand-in for tests
and offline dev; it is selected automatically when no OPENROUTER_API_KEY is configured.
"""

from __future__ import annotations

import json
import re
from typing import Protocol

import httpx

from config import settings


class LLM(Protocol):
    def complete(self, model: str, messages: list[dict], *, json_mode: bool = False) -> str: ...


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None) -> None:
        self.api_key = api_key if api_key is not None else settings.openrouter_api_key
        self.base_url = (base_url or settings.openrouter_base_url).rstrip("/")
        self.tokens_used = 0

    def complete(self, model: str, messages: list[dict], *, json_mode: bool = False) -> str:
        if not self.api_key:
            raise LLMError("LLM key not configured: set OPENROUTER_API_KEY")
        payload: dict = {"model": model, "messages": messages}
        if settings.llm_temperature.strip().lower() != "omit":  # some models reject non-default temperature
            payload["temperature"] = float(settings.llm_temperature)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=90,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter call failed for {model}: {exc}") from exc
        body = resp.json()
        self.tokens_used += int(body.get("usage", {}).get("total_tokens", 0))
        return body["choices"][0]["message"]["content"] or ""


def parse_json(text: str):
    """Extract the first JSON object/array from model output."""
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    if not match:
        raise LLMError("model returned no JSON")
    return json.loads(match.group(0))


class ScriptedLLM:
    """Offline stand-in. Answers are derived from the prompt, so tests are deterministic."""

    def __init__(self) -> None:
        self.tokens_used = 0

    def complete(self, model: str, messages: list[dict], *, json_mode: bool = False) -> str:
        prompt = messages[-1]["content"]
        self.tokens_used += len(prompt.split())
        if "knowledge triples" in prompt.lower():
            return json.dumps(_scripted_triples(prompt))
        if "classify the user message" in prompt.lower():
            # Judge only the user message, not the instruction text that quotes attack names.
            user_msg = prompt.split("User message:", 1)[-1]
            from agents import (
                RULES,  # same rules the guard uses; avoids a second, drifting list
            )
            return "block" if any(p.search(user_msg) for p in RULES.values()) else "allow"
        return "Offline mode: no LLM key configured. Retrieved evidence is listed in the citations."


def _scripted_triples(prompt: str) -> list[dict]:
    triples = []
    chunk_match = re.search(r"\[Source: ([^\]]+)\]", prompt)
    source = chunk_match.group(1) if chunk_match else "unknown"
    for head, rel, tail in re.findall(r"(\w[\w ]*?) (?:is governed by|depends on|references|cites) (\w[\w ]*?)[.;]", prompt):
        triples.append({"head": head.strip(), "relation": "RELATED_TO", "tail": tail.strip(), "source_id": source})
    return triples


def default_llm() -> LLM:
    return LLMClient() if settings.openrouter_api_key else ScriptedLLM()
