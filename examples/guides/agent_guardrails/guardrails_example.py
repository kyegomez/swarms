"""Deterministic input/output guardrails for Swarms agents.

The guardrail layer runs *outside* the model:

1. Before a task reaches an agent, secrets and personal data are replaced
   with stable placeholders such as ``[EMAIL_1]``. The mapping from
   placeholder to original value stays in your process and is never sent
   to the model provider.
2. After the agent answers, the reply is scanned again. If the model
   echoes a secret (for example one it read from a tool result), the
   reply is redacted before it reaches your users or logs.
3. Some inputs are never sent at all, even redacted. A private key block
   raises :class:`GuardrailViolation` instead of being forwarded.

``GuardedAgent`` wraps anything with a ``run(task) -> str`` method, so it
works with a Swarms ``Agent``, a ``SequentialWorkflow``, or a test double.
The demo at the bottom uses a scripted echo agent, so it runs with no API
key and no network. Set ``OPENAI_API_KEY`` to run the same wrapper around
a real Swarms ``Agent`` instead.

Run it with::

    python guardrails_example.py
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Protocol, Tuple


class GuardrailViolation(Exception):
    """Raised when an input contains a value that must never be sent."""


@dataclass
class Finding:
    """One redacted value. ``value`` is local-only; never log it."""

    kind: str
    placeholder: str
    value: str = field(repr=False)


# Order matters: specific secret shapes run before generic ones, so an
# API key is labelled API_KEY rather than being partially matched by a
# looser pattern.
_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    ("API_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("API_KEY", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("API_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{16,}")),
    (
        "PASSWORD",
        re.compile(r"(?i)\bpassword\s*[:=]\s*\S+"),
    ),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    # 13-19 digits, optionally grouped by spaces or dashes. Candidates are
    # only redacted when they pass the Luhn checksum (see _is_card), which
    # keeps order numbers and timestamps out of the redaction set.
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("PHONE", re.compile(r"\+\d{1,3}[ -]?(?:\d[ -]?){7,12}\d")),
]

# Values that must stop the run instead of being redacted and forwarded.
_BLOCKED_KINDS = {"PRIVATE_KEY"}


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _is_card(candidate: str) -> bool:
    digits = re.sub(r"\D", "", candidate)
    return 13 <= len(digits) <= 19 and _luhn_ok(digits)


def redact(text: str, namespace: str = "") -> Tuple[str, List[Finding]]:
    """Replace secrets/PII in ``text`` with stable placeholders.

    The same value always maps to the same placeholder within one call,
    so the model can still reason about "the same email address" without
    ever seeing it. Returns the cleaned text and the findings; keep the
    findings local — they contain the original values.
    """
    findings: List[Finding] = []
    seen: Dict[str, str] = {}
    counters: Counter = Counter()

    def replace(kind: str):
        def _sub(match: re.Match) -> str:
            value = match.group(0)
            if kind == "CARD" and not _is_card(value):
                return value
            if value in seen:
                return seen[value]
            counters[kind] += 1
            placeholder = f"[{namespace}{kind}_{counters[kind]}]"
            seen[value] = placeholder
            findings.append(Finding(kind, placeholder, value))
            return placeholder

        return _sub

    cleaned = text
    for kind, pattern in _PATTERNS:
        cleaned = pattern.sub(replace(kind), cleaned)
    return cleaned, findings


def restore(text: str, findings: List[Finding]) -> str:
    """Put original values back into a reply, locally, after the run.

    Only restore placeholders you created in this process. Restoring is
    for your own UI (for example showing the user their own email back);
    never restore into text that will be logged or sent onward.
    """
    for finding in findings:
        text = text.replace(finding.placeholder, finding.value)
    return text


def audit(findings: List[Finding]) -> Dict[str, int]:
    """Counts by kind — the only part that is safe to log."""
    return dict(Counter(f.kind for f in findings))


class Runnable(Protocol):
    def run(self, task: str) -> str: ...


class GuardedAgent:
    """Wrap any ``run(task) -> str`` object with input/output guardrails."""

    def __init__(self, agent: Runnable, block_kinds=_BLOCKED_KINDS) -> None:
        self.agent = agent
        self.block_kinds = set(block_kinds)
        self.last_input_audit: Dict[str, int] = {}
        self.last_output_audit: Dict[str, int] = {}

    def run(self, task: str) -> str:
        cleaned, findings = redact(task)
        self.last_input_audit = audit(findings)
        blocked = [f.kind for f in findings if f.kind in self.block_kinds]
        if blocked:
            raise GuardrailViolation(
                f"Refusing to send input containing: {sorted(set(blocked))}"
            )
        reply = self.agent.run(cleaned)
        if not isinstance(reply, str):
            reply = str(reply)
        cleaned_reply, out_findings = redact(reply, namespace="OUTPUT_")
        self.last_output_audit = audit(out_findings)
        # Placeholders the model copied from the task can be restored for
        # the local caller, but only for contact details the caller
        # already owns. Secrets and card numbers stay as placeholders in
        # the reply, and anything the model produced itself stays
        # redacted.
        restorable = [f for f in findings if f.kind in {"EMAIL", "PHONE"}]
        return restore(cleaned_reply, restorable)


class EchoAgent:
    """Scripted stand-in so the demo needs no API key.

    It echoes the task back and (carelessly) appends a fake API key, the
    way a real agent might echo a secret it read from a tool result. The
    output guardrail is what catches that.
    """

    def run(self, task: str) -> str:
        return (
            f"Summary of your request: {task}\n"
            "Debug token from the tool result: sk-demo1234567890abcdef"
        )


def build_agent() -> Runnable:
    if os.environ.get("OPENAI_API_KEY"):
        from swarms import Agent

        return Agent(
            agent_name="Support-Summarizer",
            system_prompt="Summarize the support request in two sentences.",
            model_name="gpt-4o-mini",
            max_loops=1,
        )
    return EchoAgent()


def main() -> None:
    guarded = GuardedAgent(build_agent())

    task = (
        "Customer ana.sari@example.com paid with card 4242 4242 4242 4242 "
        "and asked us to call +62 812-3456-7890. Their order number is "
        "1234 5678 9012 3456 and the deploy key is sk-live1234567890abcdef."
    )
    cleaned_task, _ = redact(task)
    print("== Task as the agent receives it ==")
    print(cleaned_task)
    print()
    print("== Reply returned to the caller ==")
    print(guarded.run(task))
    print()
    print("Input redactions (safe to log):", guarded.last_input_audit)
    print("Output redactions (safe to log):", guarded.last_output_audit)
    print()

    # The order number above is 16 digits but fails the Luhn checksum, so
    # it is not treated as a card. Check that directly:
    cleaned, findings = redact("order 1234 5678 9012 3456 vs card 4242424242424242")
    print("Luhn check:", cleaned)
    print()

    # A private key is blocked outright, never forwarded even redacted.
    try:
        guarded.run(
            "Use this key:\n-----BEGIN PRIVATE KEY-----\nMIIBdemo\n"
            "-----END PRIVATE KEY-----"
        )
    except GuardrailViolation as exc:
        print("Blocked as expected:", exc)


if __name__ == "__main__":
    main()
