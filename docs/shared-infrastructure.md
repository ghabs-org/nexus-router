# What the three routing paths share

Three paths choose a model: the core router (`POST /route`, advice only), the CLI proxy and the
gateway (both forward the request). `GatewayProxy` extends `CliProxy`, so those two already run
the same health check and attempt loop. `tests/test_cross_path_contract.py` holds the paths to
the table below.

| Concern | Core router | CLI proxy | Gateway |
|---|---|---|---|
| Provider state | `providers` and `provider_health_state` in SQLite | same | same |
| Switched off | `db.provider_switched_off` | same | same |
| May answer first, may be a fallback | `allow_primary`, `allow_fallback` | same | same |
| Expired sign-in, spent quota, active provider cooldown | excluded | skipped | skipped |
| Spent quota with no known reset time | believed for 24 hours | same | same |
| Model cooldown | per task type | per call category | per call category |
| Repeated failures over hours | blocked (`cooldowns.repeat_failures`) | not applied | not applied |
| Minimum health | 0.30, and a low score ranks lower | `min_health_score` (0.8) | `min_health_score` (0.8) |
| Provider with no database row | assumed to work | skipped | skipped |
| Candidate order | benchmark and score | configured route, or learned | profile, then economics |
| Session affinity | none | pin | stored pin with model and effort |
| Fallback | returned as a list; the caller acts on it | tries the next target | tries the next choice |
| Time limit | `classifier_budget_ms` for classification | `request_deadline_seconds` | `request_deadline_seconds` |
| Explanation | `explain` on the decision | reason and failures per turn | explanation on the pin and headers |

## Left separate on purpose

- **Minimum health.** The core router only gives advice, so a weak provider ranks lower. The
  other two would hand it a live request.
- **Model cooldown keys.** `provider/model` with a task type, and `provider:model` with a call
  category, describe different traffic. One path's failures do not cool the other's models.
- **Streaming, authentication and continuations.** Protocol conversion, client credentials,
  pinned reasoning and `previous_response_id` stay in their own modules.

## Request deadline

`request_deadline_seconds`, under `cli_proxy:` in `policies/routing.yaml` or at the top level of
the gateway configuration, limits one request from arrival to the first bytes of its answer. It
is off (0) by default. `src/deadline.py` uses the monotonic clock, so changing the system time
does not affect it.

- **One budget.** Classification, waiting for an earlier request of the same session, and every
  attempt draw from it. An attempt gets only what is left.
- **Active streams are never cut.** The deadline ends at the first bytes. After that the answer
  runs to its end, and only `read_timeout_seconds` limits a silent gap.
- **Headers do not count as an answer.** With a deadline set, the proxy waits for the first
  streamed bytes, or for the whole body of an unstreamed answer, before it commits. Another
  target can still take over until then. Nothing is replayed afterwards.
- **Running out returns 504** `timeout_error` with the attempts made. If every target fails
  earlier, the answer is still 503.
- **Blame.** A target cut off by the deadline counts as a timeout only if it had at least half
  of the budget. A target that got the tail end keeps its health.

Choose `read_timeout_seconds` below the deadline if a silent first target should leave time for
a fallback. Otherwise that target can use the whole budget. The same setting limits silent gaps
within a stream, so keep it longer than the longest pause you expect. SQLite calls and
classification count against the budget but are not interrupted.
