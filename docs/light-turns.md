# Lighter models for short messages

`scoring.light_turns` answers short, plain messages with a lighter model whose benchmark is
close to the best one. It is off by default.

```yaml
scoring:
  light_turns:
    enabled: true
    max_chars: 40               # 1 to 500, default 40
    max_quality_gap: 0.10       # 0 to 0.25, default 0.10
    models: [openai/gpt-6.2-sol]  # tried in this order
    peer_max_chars: {lampo: 250}  # optional: a longer limit per A2A agent, 1 to 500
```

`peer_max_chars` is for agents that send the same routine message again and again. `lampo` sent
one 234-character check 213 times in 11 days, mostly to `gpt-6.3-astra`. Its longer messages keep
the strong model, and every other condition below still applies. The OpenClaw plugin names the
agent in `a2a_peer`.

It applies only in `auto` and `balanced` mode, to general chat, coding, code review and
reasoning. It leaves a turn alone when the message contains code, a file, a link or an image,
names a demanding topic, or rejects the last answer, and when the caller chose the task. The
stronger model stays first in the fallbacks. Decisions record `explain.light_turn`.

## Evidence (2026-12-23)

- **Feedback on the `astra` models:** of 85 turns with a verdict on the model, 65 were too
  powerful, 18 ok and 2 too cheap. The rule at 40 characters would have moved 34 of the too
  powerful turns and 4 of the ok ones.
- **Replay of 570 recorded turns:**

  | `max_chars` | Turns moved | Too powerful / ok among rated turns |
  |---|---|---|
  | 25 | 75 | 23 / 3 |
  | 40 | 103 | 34 / 4 |
  | 60 | 141 | 46 / 12 |

  The mean task benchmark of moved turns falls by 0.047. No turn became unroutable.

## Limits

- The rule fits the current strongest models. On older models, before December, short messages
  were more often ok (27) than too powerful (21).
- `gpt-6.2-sol` has only two verdicts, both ok. Its predecessor `gpt-6.1-sol` was called too
  cheap 5 times out of 11, so watch the feedback after turning this on.
- A short message can continue a hard task ("yes, do it"). The router sees only the message.
- Replays cannot show what the lighter model would have answered.

`complexity_signal` does not solve this: it rated 558 of 566 turns medium, so its quality band
changed only 32 picks, whatever the tolerance.

## Checking the result

`python scripts/light_turn_report.py --days 7` compares the moved turns with all others:
success, latency and your feedback. It only reads the database.
