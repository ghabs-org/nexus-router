# Complexity signal and escalation

Everything here is off by default. With the flags off, routes match the previous behavior.

## How the classifiers compared

| Path | What it reads | What it called complexity |
| --- | --- | --- |
| Core, local model | message and context | its own confidence: 0.88 and above is `high`, below 0.72 is `low` |
| Core, Jev or LLM | message and context | a judgement of the task |
| Core, fallback | nothing | always `medium` |
| CLI proxy | wire payload shape | none; only a call category |
| Gateway | first paragraph of the first message | `high` for a short list of terms, otherwise by task type |

`src/complexity.py` is the shared signal. It is a set of regular expressions over the
instruction plus structural pre-signals, with no inference. It returns `low`, `medium`
or `high`, fixed reason codes, and `evidence`. `evidence: false` means the text pointed
neither way. Labelled examples are in `tests/fixtures/complexity_examples.json`.

The vocabulary is English and Italian with a few French, German and Spanish terms. It
found evidence in 39 of 1,526 stored messages (2.6%), so it mostly removes false labels
rather than adding new ones. Levels are not calibrated probabilities.

## Core router

```yaml
scoring:
  complexity_signal:
    enabled: true
    low_quality_tolerance: 0.05    # 0 to 0.25, default 0
    escalate_on_correction: true   # default false
```

- The signal replaces complexity only when the local model or the fallback supplied it.
  Explicit, Jev, LLM and heuristic values are kept.
- `low_quality_tolerance` applies to low-complexity turns: models within this distance
  of the best task benchmark tie on quality and rank by composite score. It has no effect
  while `quota_awareness` is on, because that policy already ranks by composite score.
- `escalate_on_correction` raises complexity one level when the message opens by
  rejecting the previous answer. It lasts for that turn.
- The setting sits under `scoring`, so an `experiment` variant can override it.
- Decisions record `explain.complexity_signal`, without message text.

`policies/` is mounted into the running container and reloads on change. Editing
`routing.yaml` in a checkout that backs a deployment changes live routing.

## CLI proxy

```yaml
cli_proxy:
  complexity_routing: {enabled: true}
  escalation:
    enabled: true
    tool_failures: 3           # failed tool results in a row
    user_corrections: 2        # among the last four user messages, including the current one
    max_turns: 20
    max_elapsed_seconds: 1800
    max_extra_tokens: 500000
```

`complexity_routing` starts a new session on the `MAIN_PLANNING` route when its first
message is demanding. Sessions that already have a pin are not moved.

`escalation` moves a pinned `MAIN_EXECUTION` session to the `MAIN_PLANNING` route after
repeated failures. It needs a healthy target that ranks ahead of the current one.

- **Context:** the client resends its history, and the proxy forwards it unchanged. The
  proxy never runs or repeats a tool call. There is still no retry after headers are sent.
- **Provider-bound sessions do not move:** `previous_response_id`, signed thinking blocks
  and Responses reasoning items keep a session where it is, even past the bounds.
- **Bounds:** a session escalates once. It returns to the execution route after
  `max_turns`, `max_elapsed_seconds` or `max_extra_tokens`, whichever comes first.
  Turns whose upstream reports no usage do not count toward the token bound.
- **Tool failures** use `is_error` on Messages. Chat and Responses need a failed status
  or an explicit non-zero exit code. A command that exits 1 normally, such as `grep`
  without a match, counts as a failure; that is why the default is three in a row.

`cli_proxy_turns.reason` and `/v1/nexus/cli-status` show `complexity:*` and `escalation:*`.

## Gateway

`classifier.use_complexity: true` consults the signal only where an instruction would
otherwise be ambiguous. Administrator rules and existing indicators keep precedence.

`escalation_signals: {enabled: true}` adds `X-Nexus-Escalation-Suggested` and an
explanation field to pinned `utility` and `standard` tasks. It is advice. Changing
profile still takes the explicit ticket in `gateway-controls.md`, which keeps its own
limits: two steps, ten-minute single-use tickets, and the original task's budget.
