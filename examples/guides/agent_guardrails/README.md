# Agent Guardrails: Redact Secrets and PII Before They Reach the Model

Most agent demos paste the user's raw request straight into the prompt. In production that request often contains things the model never needed to see: a customer's email address, a phone number, a payment card, or — worse — an API key someone pasted into a support ticket. Once that text is sent to a model provider it can end up in provider logs, in your own conversation history, in telemetry spans, and in the agent's reply, where it may be shown to a different user than the one who provided it. A system prompt that says "never repeat secrets" does not fix this, because the secret has already left your process.

This guide builds a small, deterministic guardrail layer that sits **outside** the model, in your own code, on both sides of an agent run. It needs no extra dependencies, no API key to try, and it wraps any object with a `run(task) -> str` method — a Swarms `Agent`, a `SequentialWorkflow`, or a test double. The full runnable example is in [`guardrails_example.py`](guardrails_example.py).

## The three decisions a guardrail makes

For every value it recognises, the layer makes one of three decisions:

1. **Redact and forward.** Emails, phone numbers, payment cards, API keys, bearer tokens, and `password=...` assignments are replaced with stable placeholders such as `[EMAIL_1]` or `[API_KEY_1]` before the task is sent. "Stable" matters: the same value always maps to the same placeholder within a run, so the model can still reason about "the same customer" or "the key mentioned twice" without ever seeing the underlying value. The mapping from placeholder to original stays in your process memory and is never transmitted.
2. **Block outright.** Some inputs should not be forwarded even after redaction. A private key block is the example here: its presence means something is already wrong upstream, and silently redacting it would hide that. The wrapper raises `GuardrailViolation` instead of calling the agent, so the failure is loud and the run never happens.
3. **Restore locally, selectively.** When the agent's reply copies a placeholder from the task, you may put the original value back for the local caller — for example showing users their own email address in a summary. The example restores only contact details (`EMAIL`, `PHONE`). Secrets and card numbers stay as placeholders in the reply, because a summary that re-prints a card number has defeated the purpose of redacting it.

The output side gets the same treatment as the input side. Agents echo things: a tool result, a retrieved document, or a database row can contain a secret the user never typed, and the model may faithfully include it in its answer. So the reply is scanned and redacted again before it reaches your users or logs, using a separate placeholder namespace (`[OUTPUT_API_KEY_1]`) so an output finding is never confused with an input one.

## What gets detected, and how false positives are kept down

Detection is regex-based, ordered from most specific to most generic so an API key is labelled `API_KEY` rather than being partially matched by a looser pattern. The patterns cover common API key shapes (`sk-...`, GitHub tokens, AWS access key IDs), bearer tokens, password assignments, email addresses, international phone numbers, and payment cards.

The card pattern deserves a note, because naive digit matching is the fastest way to make a guardrail unusable. Order numbers, timestamps, and tracking IDs are all long digit strings. The example therefore treats a 13–19 digit candidate as a card only when it also passes the Luhn checksum. In the demo, the order number `1234 5678 9012 3456` passes through untouched while the test card `4242 4242 4242 4242` is redacted. That one check removes most of the false positives that make teams switch redaction off.

Finally, the layer produces an **audit record that is safe to log**: counts by kind, such as `{'API_KEY': 1, 'EMAIL': 1, 'CARD': 1, 'PHONE': 1}`, and never the values themselves. If your logs contain the secrets you redacted, you have moved the problem rather than solved it. The `Finding` dataclass enforces this by excluding the value from its `repr`.

## Running the example

The demo uses a scripted echo agent, so it runs offline with no key:

```bash
python guardrails_example.py
```

Verified output:

```text
== Task as the agent receives it ==
Customer [EMAIL_1] paid with card [CARD_1] and asked us to call [PHONE_1]. Their order number is 1234 5678 9012 3456 and the deploy key is [API_KEY_1].

== Reply returned to the caller ==
Summary of your request: Customer ana.sari@example.com paid with card [CARD_1] and asked us to call +62 812-3456-7890. Their order number is 1234 5678 9012 3456 and the deploy key is [API_KEY_1].
Debug token from the tool result: [OUTPUT_API_KEY_1]

Input redactions (safe to log): {'API_KEY': 1, 'EMAIL': 1, 'CARD': 1, 'PHONE': 1}
Output redactions (safe to log): {'API_KEY': 1}

Luhn check: order 1234 5678 9012 3456 vs card [CARD_1]

Blocked as expected: Refusing to send input containing: ['PRIVATE_KEY']
```

Read it as three proofs. First, the task the agent receives contains no email, card, phone, or key — only placeholders — while the order number survives. Second, the reply restores the customer's email and phone for the local caller, keeps the card and deploy key as placeholders, and redacts the fake token the echo agent appended, simulating a secret leaked through a tool result. Third, a private key input is refused before any agent call happens.

## Using it with a real Swarms agent

Set `OPENAI_API_KEY` and the same script builds a real `Agent` instead of the echo stand-in; nothing else changes, because the wrapper only relies on the `run` method:

```python
from swarms import Agent
from guardrails_example import GuardedAgent

agent = Agent(
    agent_name="Support-Summarizer",
    system_prompt="Summarize the support request in two sentences.",
    model_name="gpt-4o-mini",
    max_loops=1,
)
guarded = GuardedAgent(agent)
reply = guarded.run(raw_user_request)
print(guarded.last_input_audit, guarded.last_output_audit)
```

In a multi-agent setup, wrap the outermost entry point (for example the `SequentialWorkflow` your API handler calls) so the original task is cleaned once, before any agent in the chain sees it. If individual agents call tools that return sensitive records, wrap those tool functions with `redact()` as well: the input guardrail cannot clean data that enters mid-run through a tool result, which is exactly the leak the output scan is there to catch as a second line of defence.

## Limitations you should know before shipping this

Regex redaction is a seatbelt, not a data-loss-prevention product. It will miss names, postal addresses, and free-text identifiers; it will miss secrets that are encoded, split across lines, or in formats you have not written a pattern for; and it does nothing about prompt injection, which is a different problem. Locale-specific identifiers — national ID numbers, tax IDs, local phone formats without a country code — need patterns for your own jurisdiction, ideally with a checksum or context label the way the card pattern uses Luhn, so you do not redact every long number your users type. Treat the pattern list as a starting point to extend and test against your own traffic, keep the block list for values that should never appear at all, and keep logging counts rather than values.

## Checklist

- Redact on the way in **and** on the way out; tool results leak too.
- Block, don't redact, values whose presence signals an upstream failure.
- Restore only what the local caller already owns; never restore secrets.
- Log counts by kind, never values — including in exception messages.
- Test false positives (order numbers, timestamps) alongside true positives.
- Wrap the outermost workflow, and wrap sensitive tools individually.
