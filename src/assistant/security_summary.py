"""
assistant/security_summary.py

Plain-language summary of a user's recent security activity, for an
administrator.

WHAT IS SENT TO THE LLM, AND WHAT IS NOT
Only the structured audit fields the database already holds for display:
event types, severities, verdicts, the rule that decided each attempt, and
timestamps. Never audio, never embeddings, never transcripts. The summary is
an aid to reading the audit log; it has no effect on any decision, and when
the LLM is unavailable a deterministic summary is returned instead.
"""

from __future__ import annotations

import json
from collections import Counter

_SYSTEM = """You summarise a voice-authentication audit log for a security administrator.
You are given structured records only. Write 3-5 short sentences: what happened,
whether anything looks like an attack pattern (repeated replays, repeated
synthetic-speech flags, repeated identity mismatches, blocked template
replacement), and what the administrator might check. Do not invent events,
numbers or causes that are not in the records. Do not make authentication decisions."""


def _digest(attempts: list[dict], events: list[dict]) -> dict:
    return {
        "attempts": [{"ts": a["ts"][:19], "kind": a["kind"], "verdict": a["verdict"],
                      "decided_by": (a.get("reasons") or [{}])[0].get("rule", "")} for a in attempts],
        "events": [{"ts": e["ts"][:19], "type": e["event_type"], "severity": e["severity"]}
                   for e in events],
    }


def deterministic_summary(attempts: list[dict], events: list[dict]) -> str:
    v = Counter(a["verdict"] for a in attempts)
    e = Counter(x["event_type"] for x in events)
    crit = sum(1 for x in events if x["severity"] == "critical")
    parts = [f"{len(attempts)} recent attempts: " + (", ".join(f"{n} {k.lower()}" for k, n in v.most_common()) or "none") + "."]
    if e:
        parts.append("Security events: " + ", ".join(f"{k.replace('_', ' ')} x{n}" for k, n in e.most_common()) + ".")
    if crit:
        parts.append(f"{crit} critical event(s) -- review the replay / synthetic-speech entries first.")
    return " ".join(parts)


def summarise(assistant, attempts: list[dict], events: list[dict]) -> dict:
    fallback = deterministic_summary(attempts, events)
    text = assistant.chat(_SYSTEM, json.dumps(_digest(attempts, events)), max_tokens=400) \
        if assistant is not None and assistant.available else ""
    return {"summary": text or fallback, "source": "llm" if text else "template",
            "deterministic": fallback}
