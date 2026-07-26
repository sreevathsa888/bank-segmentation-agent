"""LLM adapter. Provider is chosen by env var; everything degrades to rules without a key.

Groq, xAI and Gemini all expose OpenAI-compatible endpoints, so one client covers
all three - only the base URL, key and model name change.

    LLM_PROVIDER=groq   GROQ_API_KEY=gsk_...     (default, free tier, no card)
    LLM_PROVIDER=xai    XAI_API_KEY=xai-...
    LLM_PROVIDER=gemini GEMINI_API_KEY=AIza...
"""
from __future__ import annotations

import json
import os
import re

from ..config import SETTINGS

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "keys": ("GROQ_API_KEY",),
        "default_model": "llama-3.3-70b-versatile",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        "keys": ("XAI_API_KEY", "GROK_API_KEY"),
        "default_model": "grok-4-1-fast",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "keys": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default_model": "gemini-2.0-flash",
    },
}


def provider() -> dict:
    name = os.getenv("LLM_PROVIDER", "groq").lower()
    return PROVIDERS.get(name, PROVIDERS["groq"])


def _key() -> str | None:
    for k in provider()["keys"]:
        if os.getenv(k):
            return os.getenv(k)
    return None


def model() -> str:
    return os.getenv("LLM_MODEL") or SETTINGS.model or provider()["default_model"]


def available() -> bool:
    if not _key():
        return False
    try:
        import openai  # noqa: F401
        return True
    except Exception:
        return False


def _client():
    from openai import OpenAI
    return OpenAI(api_key=_key(), base_url=provider()["base_url"],
                  timeout=30.0, max_retries=2)


def complete(system: str, user: str, max_tokens: int | None = None,
             as_json: bool = False) -> str | None:
    if not available():
        return None
    try:
        kwargs = {
            "model": model(),
            "max_tokens": max_tokens or SETTINGS.max_tokens,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if as_json:
            kwargs["response_format"] = {"type": "json_object"}
        resp = _client().chat.completions.create(**kwargs)
        text = resp.choices[0].message.content
        return text.strip() if text else None
    except Exception as e:      # bad key, retired model, 429 rate limit, network
        print(f"[llm] falling back to rules: {e}")
        return None


def complete_json(system: str, user: str) -> dict | None:
    txt = complete(system, user, as_json=True)
    if not txt:
        return None
    txt = re.sub(r"```(?:json)?|```", "", txt).strip()
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def list_models() -> list[str]:
    """What this key can actually call. Model names get deprecated; ask, don't guess."""
    if not available():
        return []
    try:
        return sorted(m.id for m in _client().models.list().data)
    except Exception as e:
        print(f"[llm] could not list models: {e}")
        return []