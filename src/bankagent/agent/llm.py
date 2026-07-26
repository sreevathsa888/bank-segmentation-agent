"""Thin Anthropic wrapper. Everything degrades gracefully when no key is present."""
from __future__ import annotations

import json
import os
import re

from ..config import SETTINGS


def available() -> bool:
    if not os.getenv("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except Exception:
        return False


def complete(system: str, user: str, max_tokens: int | None = None) -> str | None:
    if not available():
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        msg = client.messages.create(
            model=SETTINGS.model,
            max_tokens=max_tokens or SETTINGS.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    except Exception as e:  # pragma: no cover - network path
        print(f"[llm] falling back to rules: {e}")
        return None


def complete_json(system: str, user: str) -> dict | None:
    txt = complete(system, user)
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
