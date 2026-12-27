"""Escalation signals read from a wire payload, plus the bounds on acting on them.

Reads the history the client already sent. It never calls a model, runs a tool or
replays a request, and it returns counts and fixed codes, never prompt text.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .cli_classifier import text_blocks
from .complexity import user_text

DEFAULTS = {
    "enabled": False,
    "tool_failures": 3,          # failed tool results in a row, ending at the current turn
    "user_corrections": 2,       # corrections among the last CORRECTION_WINDOW user messages
    "max_turns": 20,             # turns one session may spend on the stronger route
    "max_elapsed_seconds": 1800,
    "max_extra_tokens": 500_000,  # tokens reported on those turns
}
CORRECTION_WINDOW = 4

# Anchored to the start of the message: "no, still failing" corrects, "there is no index" does not.
_CORRECTION = re.compile(
    r"^\W*(?:"
    r"no[,.!:]\s*(?!(?:thanks|thank you|problem|worries|need|rush|that'?s (?:fine|ok|okay|all|it|right|correct|good)|grazie|va bene|tranquillo)\b)\w"
    r"|nope\b|wrong\b(?! number)|(?:that|this|it)(?:'s| is) (?:still )?(?:wrong|incorrect|not (?:right|correct|working|what))"
    r"|(?:it |this |that |the \S+ )?(?:is )?still (?:not|doesn'?t|does not|fail\w*|broken|wrong|crash\w*|the same)"
    r"|(?:it |this |that )(?:doesn'?t|does not|didn'?t|did not) (?:work|compile|pass|fix|help)"
    r"|you (?:missed|broke|ignored|forgot|didn'?t)|not what i (?:asked|meant|wanted)|try again"
    r"|(?:ancora )?non (?:funziona|compila|passa|è (?:giusto|corretto|quello))|è (?:ancora )?sbagliat\w+|hai (?:sbagliato|rotto|dimenticato)|riprova\b"
    r"|toujours pas|ça ne marche pas|sigue sin|no funciona|geht (?:immer noch )?nicht|falsch\b"
    r")", re.I)
_EXIT_CODE = re.compile(r"\A\s*(?:exit code|process exited with code)\s*:?\s*([1-9]\d*)\b", re.I)


@dataclass(frozen=True)
class EscalationSignals:
    tool_failures: int
    user_corrections: int
    provider_bound: bool

    def reason(self, cfg: dict) -> Optional[str]:
        if self.tool_failures >= cfg["tool_failures"]:
            return "tool_failures"
        if self.user_corrections >= cfg["user_corrections"]:
            return "user_corrections"
        return None


def resolve_config(raw: Any, section: str = "escalation") -> dict:
    """Validated settings with defaults filled in; raises ValueError on bad input."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"{section} must be a mapping")
    if set(raw) - set(DEFAULTS):
        raise ValueError(f"Unknown {section} setting: {sorted(set(raw) - set(DEFAULTS))[0]}")
    cfg = {**DEFAULTS, **raw}
    if type(cfg["enabled"]) is not bool:
        raise ValueError(f"{section}.enabled must be a boolean")
    for key in set(DEFAULTS) - {"enabled"}:
        value = cfg[key]
        if type(value) not in {int, float} or not math.isfinite(value) or value < 1:
            raise ValueError(f"{section}.{key} must be a number >= 1")
    return cfg


def is_correction(text: str) -> bool:
    """Whether a user message opens by rejecting the previous answer."""
    return bool(_CORRECTION.search(user_text(text)[:200]))


def read(body: dict) -> EscalationSignals:
    items = [item for item in _items(body) if isinstance(item, dict)]
    failures = 0
    for failed in _tool_results(reversed(items)):
        if not failed:
            break
        failures += 1

    corrections, seen, answered = 0, 0, False
    texts = []
    for item in items:
        if item.get("role") == "assistant" or item.get("type") in {"function_call", "reasoning"}:
            answered = True
        elif item.get("role") == "user":
            text = user_text(_own_text(item.get("content")))
            if text and answered:
                texts.append(text)
    for text in reversed(texts):
        if seen == CORRECTION_WINDOW:
            break
        seen += 1
        corrections += is_correction(text)
    # Only a rejection the user just made matters; older ones were already answered.
    if not texts or not is_correction(texts[-1]):
        corrections = 0
    return EscalationSignals(failures, corrections, provider_bound(body))


def provider_bound(body: dict) -> bool:
    """Server-side continuations and signed or encrypted reasoning only work where they were made."""
    if body.get("previous_response_id") or body.get("conversation"):
        return True
    for item in _items(body):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "reasoning":
            return True
        content = item.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") in {"thinking", "redacted_thinking"} for block in content
        ):
            return True
    return False


def _items(body: dict) -> list:
    for key in ("messages", "input"):
        if isinstance(body.get(key), list):
            return body[key]
    return []


def _own_text(content: Any) -> str:
    """User-typed text only; tool results travel in user turns on the Messages wire."""
    if isinstance(content, list):
        content = [block for block in content if isinstance(block, dict) and block.get("type") in {"text", "input_text"}]
    return text_blocks(content)


def _tool_results(items: Iterable[dict]) -> Iterable[bool]:
    """Newest first: True for a failed tool result, False for a successful one."""
    for item in items:
        if item.get("type") == "function_call_output":
            yield item.get("status") == "failed" or _nonzero_exit(item.get("output"))
        elif item.get("role") == "tool":
            yield _nonzero_exit(item.get("content"))
        elif isinstance(item.get("content"), list):
            for block in reversed(item["content"]):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    yield block.get("is_error") is True


def _nonzero_exit(output: Any) -> bool:
    """Chat and Responses have no error flag: trust an explicit exit code, never error-looking text."""
    text = text_blocks(output)
    if text.lstrip().startswith("{"):
        try:
            code = (json.loads(text).get("metadata") or {}).get("exit_code")
        except (ValueError, AttributeError):
            return False
        return type(code) is int and code != 0
    return bool(_EXIT_CODE.search(text))
