"""Shared complexity signal for the core router, the CLI proxy and the gateway.

Deterministic and local: regular expressions over the instruction plus structural
pre-signals. It estimates how demanding the work is, never how sure a classifier
is. Results carry fixed reason codes only, so they are safe to persist.

Levels are heuristic and uncalibrated. `evidence=False` means nothing in the text
pointed either way: callers keep their own default instead of reading "medium" as
a finding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .types import PreSignals

MAX_CHARS = 4000
OPENING_CHARS = 120

# (reason, weight, pattern). A weight of 2 is demanding on its own.
_TOPICS = tuple((name, weight, re.compile(pattern, re.I)) for name, weight, pattern in (
    ("concurrency", 2, r"\b(?:race condition|data race|dead-?lock\w*|live-?lock\w*|thread[- ]?safe\w*|concurren\w+|mutex\w*"
                       r"|lock contention|corsa critica|concorrenza|stallo|concurrencia|nebenläufig\w*|concurrence)\b"),
    ("root_cause", 2, r"\b(?:root cause|causa radice|causa raíz|cause racine|ursache|intermittent\w*|flaky|heisenbug"
                      r"|memory leak\w*|non-?determinis\w+|perdita di memoria|a intermittenza)\b"),
    ("architecture", 2, r"\b(?:architect\w*|architett\w+|architektur\w*|arquitect\w+|system design|distributed (?:system|lock|transaction)\w*"
                        r"|microservi\w+|design (?:a|an|the|our) (?:\S+ ){0,4}(?:system|service|pipeline|schema|protocol|platform|api)"
                        r"|progett\w+ (?:\S+ ){0,4}(?:sistema|servizio|pipeline|schema|piattaforma|api))\b"),
    ("risk_analysis", 2, r"\b(?:risk assessment|threat model\w*|due diligence|valut\w+ (?:il |i |dei )?risch\w+|évalu\w+ les risques"
                         r"|evalu\w+ (?:los )?riesgos|contradictory|conflicting (?:evidence|requirements|sources))\b"),
    ("tradeoffs", 1, r"\b(?:trade-?offs?|pros and cons|pro e contro|compare (?:\S+ ){0,4}(?:approaches|options|designs|strategies))\b"),
    ("security", 1, r"\b(?:vulnerabilit\w+|security (?:audit|review)|privilege escalation|audit di sicurezza)\b"),
    ("migration", 1, r"\b(?:migrat(?:e|ion|ing)\b|zero[- ]downtime|backwards?[- ]compat\w+|migra(?:re|zione))\b"),
    ("performance", 1, r"\b(?:profil(?:e|ing) (?:the|our|this)|bottleneck\w*|throughput|optimi[sz]\w+|ottimizz\w+|collo di bottiglia)\b"),
    ("broad_scope", 1, r"\b(?:refactor\w*|rifattorizz\w+|end[- ]to[- ]end|entire (?:codebase|repo\w*|project)|across (?:all|the|every)"
                       r"|multi-?(?:service|tenant|region)|tutto il (?:progetto|codice|repo\w*))\b"),
))

_TRIVIAL = re.compile(
    r"\b(?:typos?|misspell\w*|spelling|rename|reword|rephrase|rewrite this (?:sentence|line|email)|reformat|translat(?:e|ion)|capitali[sz]e"
    r"|bump (?:the )?version|sort (?:the )?imports|fix (?:the )?(?:indentation|whitespace|formatting)|add a comment"
    r"|refus[oi]|errore di battitura|rinomina|traduci|formatta|riscrivi (?:questa|la) frase"
    r"|traduis|traduce|übersetze|corrige la (?:falta|faute))\b", re.I)
_SECOND_ACTION = re.compile(
    r"\b(?:and|then|also|plus|e|poi|y|und|et)\s+(?:\S+\s+){0,2}(?:fix|find|debug|diagnos\w*|design|redesign|investigat\w*|refactor|analy[sz]e"
    r"|correggi|trova|analizza|progetta|sistema)\b", re.I)
_DEFINITION = re.compile(
    r"^\W*(?:what(?:'s| is| are)|define|(?:che )?cos'è|qu'est-ce que|qué es|was ist)\s+(?:(?:a|an|the|un|una|uno|ein|eine)\s+)?"
    r"(?:[\w-]+\s*){1,3}\W*$", re.I)
_LOOKUP = re.compile(
    r"^\W*(?:when (?:is|was|did)|who (?:is|was)|how (?:many|much)|which version|what (?:time|day|version)|what's the (?:date|time)"
    r"|che (?:ore|giorno|versione)|quant[oiae]\b|quand[o']|chi è)", re.I)

_CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+\S", re.M)
# Text that CLIs inject into user turns; it is not the user's instruction.
_INJECTED = re.compile(r"<(system-reminder|command-\w+|local-command-\w+|environment_context|user_instructions)>.*?(?:</\1>|\Z)", re.S)


@dataclass(frozen=True)
class ComplexitySignal:
    level: str  # low|medium|high
    score: int
    reasons: tuple[str, ...]
    evidence: bool

    def explain(self) -> dict:
        return {"level": self.level, "score": self.score, "reasons": list(self.reasons),
                "evidence": self.evidence, "calibrated": False}


def resolve_config(raw: Optional[dict]) -> dict:
    """Core router settings (routing.yaml `scoring.complexity_signal`); off unless enabled."""
    raw = raw if isinstance(raw, dict) else {}
    try:
        tolerance = float(raw.get("low_quality_tolerance", 0.0))
    except (TypeError, ValueError):
        tolerance = 0.0
    return {
        "enabled": raw.get("enabled") is True,
        "escalate_on_correction": raw.get("escalate_on_correction") is True,
        # NaN fails the comparison and falls back to 0, the benchmark-first order.
        "low_quality_tolerance": tolerance if 0.0 <= tolerance <= 0.25 else 0.0,
    }


def user_text(text: str) -> str:
    """The instruction without CLI-injected blocks."""
    return _INJECTED.sub(" ", text or "").strip()


def assess(text: str, pre_signals: Optional[PreSignals] = None) -> ComplexitySignal:
    """Rate one instruction. Pasted code and logs count as structure, not as topics."""
    prose = " ".join(_CODE.sub(" ", user_text(text)[:MAX_CHARS]).split())
    lines = _CODE.sub(" ", user_text(text)[:MAX_CHARS])
    if len(prose) <= 160 and (_DEFINITION.search(prose) or _LOOKUP.search(prose)):
        return ComplexitySignal("low", 0, ("short_question",), True)

    topics = [(name, weight) for name, weight, pattern in _TOPICS if pattern.search(prose)]
    score = sum(weight for _, weight in topics)
    reasons = [name for name, _ in topics]

    second_task = bool(topics) and bool(_SECOND_ACTION.search(prose))
    if _TRIVIAL.search(prose[:OPENING_CHARS]) and "broad_scope" not in reasons and not second_task:
        # "Fix the typo in the deadlock section": the topic is mentioned, not worked on.
        return ComplexitySignal("low", 0, ("trivial_edit",), True)

    structure = []
    if pre_signals is not None and pre_signals.has_logs:
        structure.append("logs")
    if pre_signals is not None and pre_signals.estimated_tokens > 20_000:
        structure.append("large_input")
    if len(_LIST_ITEM.findall(lines)) >= 4:
        structure.append("many_requirements")
    # Structure alone (a long shopping list) never makes a task demanding.
    score += 1 if structure else 0
    level = "high" if topics and score >= 2 else "medium"
    return ComplexitySignal(level, score, tuple(reasons + structure), bool(topics))


def raise_one_level(signal: ComplexitySignal, reason: str) -> ComplexitySignal:
    """One bounded step up, e.g. after the user rejected the previous answer."""
    level = {"low": "medium", "medium": "high"}.get(signal.level, "high")
    return ComplexitySignal(level, signal.score, (*signal.reasons, reason), True)
