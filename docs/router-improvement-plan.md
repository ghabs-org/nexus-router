# Nexus Router improvement plan

Start with Phase 1. Deliver each fix with a regression test and keep policy changes separate from reliability fixes. Phases 2–6 are proposals. Check existing capabilities before adding new behavior, and keep new routing policies opt-in until evaluated.

## Baseline and setup

The review used revision `e41d41d`. Run from the Nexus Router repository root. Activate the environment so subprocesses also use its Python interpreter.

```sh
git status --short
source .venv/bin/activate
python -m pytest -q
```

The initial local run had 451 passes and seven failures. Rerunning those seven with the environment activated left four failures. Two auto-tune tests had lacked PyYAML in the subprocess interpreter. The provider-seeding test passed on rerun, so check for test-order or state dependence. Live providers were not tested.

## Phase 1 — Reliability and test stability

### 1. Make CLI configuration reload atomic

- [x] In `src/cli_proxy.py`, inspect `_apply` and `_reload_if_changed`. The current code publishes routes and providers before converting pin settings. An invalid `max_pins` can leave a rejected configuration partly active.
- [x] Validate the complete candidate in local variables, including numeric settings and YAML structure. Publish the validated settings together under the lock. Only then update the modification time and prune obsolete pins.
- [x] Test a changed route combined with invalid `max_pins`, invalid `pin_ttl_seconds`, and malformed route entries. Verify the prior routes, settings and pins remain usable after each failure and a subsequent valid edit takes effect.

### 2. Handle malformed upstream answers

- [x] In `src/cli_adapters.py`, `convert_response` indexes `choices[0]`. Reproduce with an upstream HTTP 200 containing `{"choices":[]}` during conversion to Messages.
- [x] Validate the response shape and raise a conversion error handled by `CliProxy._forward`. Exercise missing choices and missing messages as well. Preserve valid tool-only answers and explicit upstream errors.
- [x] Verify a compatible backup answers before headers are committed, exhausted candidates return a structured error, and a partial stream never triggers replay. Check health and turn records for duplicate entries.

### 3. Correct cooldown comparisons

- [x] Inspect `_seed_known_providers` in `src/db.py`. SQLite compares ISO timestamps containing T against space-separated `datetime('now')` as text. An 08:00 UTC expiry can still appear active at noon on the same day.
- [x] Compare normalized instants on both sides, for example with SQLite `julianday`. Check related SQL comparisons for the same issue.
- [x] Test expired, current, future, null and offset-bearing timestamps. Verify stored status and routing eligibility agree when other health controls are healthy.

### 4. Stabilize routing tests

Reproduce the four remaining failures individually and in the suite.

- [x] `tests/test_router.py::TestScorer::test_new_router_catalog_models_are_available` expects `openai-codex/gpt-5.4`.
- [x] `tests/test_router.py::TestScorer::test_code_review_prefers_claude` selected `cli-proxy/copilot:fable-5.2`.
- [x] `tests/test_router.py::TestScorer::test_vision_excludes_text_only_models` found no text-only Grok variants.
- [x] `tests/test_router_v2.py::test_http_route_explain_route_info_and_outcome_cooldown` received HTTP 409 for a Codex-only request.
- [x] Check intended catalog and provider policy before changing assertions. Fix genuine routing regressions. Use deterministic model, auth, health and benchmark fixtures for behavioral tests. Keep explicit catalog contracts in separate checks.
- [x] Investigate `test_provider_table_seed_enables_only_primary_runtime_providers` with isolated SQLite state and in suite order.

Run focused tests during development, then rerun the full suite.

```sh
python -m pytest -q tests/test_cli_adapters.py tests/test_cli_proxy*.py tests/test_router*.py tests/test_auto_tune.py
python -m pytest -q
```

**Exit criteria** — Regression tests demonstrate each fix. Record the full-suite result and explain any remaining failures before starting policy changes.

## Phase 2 — Subscription and quota awareness

- [x] Trace existing quota sync, subscription fallback, provider eligibility and pricing through `src/quota_sync.py`, `src/router.py`, `src/scorer.py` and the CLI proxy.
- [x] Rank eligible providers using remaining quota, reset time, expected quality, marginal cost and reliability. Define behavior for stale or missing quota and expose the reason in decision explanations.
- [x] Test fresh, stale, exhausted and reset quotas with a fixed clock. Verify disabled providers, fallback-only controls, budgets and continuation affinity remain enforced. With the feature off, route choices should match baseline.

## Phase 3 — Complexity and escalation

- [x] Compare core, CLI and gateway classifiers and existing gateway escalation. Define a shared complexity signal where the inputs support it. Include examples ranging from typo correction to concurrency debugging and architecture design.
- [x] Evaluate repeated failed attempts, tool failures and explicit user corrections as escalation signals. Preserve context and respect provider-bound continuations. Bound retries, total elapsed time and incremental spend. Avoid replaying side-effecting tool calls.
- [x] Test simple and complex prompts within the same category, false escalation cases, retry exhaustion and pinned sessions.
- [x] Compare routing quality, cost and latency against baseline before enabling changes: core router.
- [ ] The same comparison for the CLI proxy and gateway. Blocked until they have recorded traffic; keep their flags off until then.

## Phase 4 — Policy replay and regression checks

- [x] Build on dry runs, stored explanations, `scripts/golden_route_eval.py` and `tests/golden_route_set.json`. Replay identical sanitized inputs against current and candidate policies using fixed catalog and health snapshots.
- [x] Report route changes by task, estimated cost, latency, quality and fallback rate where data supports them. Separate observations from estimates and mark unavailable outcomes. Historical requests alone cannot establish how an untried model would have performed.
- [x] Verify deterministic results and no writes to production decisions, pins, feedback or health. Add automated comparisons for catalog, benchmark and scoring changes. Document thresholds before enforcing them.

## Phase 5 — Unified dashboard

- [x] Extend the existing gateway dashboard to cover core and CLI traffic. Show provider health, cooldowns, quota, model distribution, task performance, cost estimates and fallback chains.
- [x] Add searchable decision history with caller scoping and redaction. Define the baseline used for savings estimates.
- [x] Verify aggregate totals against fixture records and test cross-caller isolation, empty data and stale metrics.

## Phase 6 — Shared infrastructure and request deadlines

- [x] Map common eligibility, health, fallback and explanation logic across the core router, CLI proxy and gateway. Preserve protocol-specific streaming, authentication and continuation behavior.
- [x] Apply a monotonic end-to-end deadline across fallback attempts. Pass only the remaining time to each attempt and define how the deadline interacts with active streams.
- [x] Use slow mock upstreams to verify bounded total latency and no replay after commitment. Run cross-path contract tests before extracting shared code.

## Handoff after each phase

Record changed files, commands and results, unresolved risks, and any feature flags or rollback steps. Distinguish local mock coverage from live provider verification. Keep the checklist current so the next agent can resume from the first unfinished item.

### Phase 1 handoff (2026-12-21)

- **Scope completed:** Reliability fixes and test stabilization only. Phases 2–6 were not started and no routing policy or feature flag changes were introduced.
- **Root causes found:**
  - `CliProxy._apply` mutated `config`, `providers`, and `routes` before validating numeric pin/timeout/threshold settings or YAML mapping structure.
  - `convert_response` (and `convert_stream`) assumed well-formed `choices[0].message` / `content` shapes instead of raising `UnsupportedConversion`.
  - SQLite cooldown comparisons in `src/db.py`, `src/cooldowns.py`, and `src/schema.sql` compared ISO timestamps containing `T` or offsets against `datetime('now')` / ISO text; `src/health.py::_parse_iso8601` did not normalize naive or offset-bearing timestamps to UTC.
  - `tests/conftest.py` imported `src.correction_memory` before test files set `NEXUS_ROUTER_STATE_ROOT`, leaking the host registry at `~/.local/state/nexus-router` into tests. Additionally, `test_classify_with_model_falls_back_to_openclaw_cli` did not mock `_prepare_openclaw_profile` (causing `shutil.copytree` over `~/.openclaw`), `tests/test_auto_tune.py` invoked scripts via shebang instead of `sys.executable`, and several tests used `importlib.reload(paths); importlib.reload(db)` which leaked temp `db.DB_PATH` across the suite.
- **Changed files:**
  - Source: `src/cli_proxy.py`, `src/cli_adapters.py`, `src/db.py`, `src/health.py`, `src/cooldowns.py`, `src/schema.sql`
  - Tests: `tests/conftest.py`, `tests/test_cli_adapters.py`, `tests/test_cli_proxy_v2.py`, `tests/test_health_updater.py`, `tests/test_router.py`, `tests/test_router_v2.py`, `tests/test_auto_tune.py`, `tests/test_export_classifier_training_data.py`, `tests/test_cost_decision_logging.py`
  - Docs: `docs/router-improvement-plan.md`
- **Verification commands and results:** (from repo root with `source .venv/bin/activate`)
  - `python -m pytest -q tests/test_export_classifier_training_data.py tests/test_cost_decision_logging.py tests/test_router.py::test_router_applies_activated_fitted_weight_artifact` -> `7 passed in 0.31s`
  - `python -m pytest -q tests/test_cli_adapters.py tests/test_cli_proxy*.py tests/test_router*.py tests/test_health_updater.py tests/test_auto_tune.py` -> `202 passed in 78.95s`
  - `python -m pytest -q tests/test_router.py::test_provider_table_seed_enables_only_primary_runtime_providers` -> `1 passed in 0.12s`
  - `python -m pytest -q` -> `490 passed in 133.65s`
- **Coverage boundary:** All checks ran locally against mock upstreams, isolated SQLite databases, and synthetic or committed fixtures. Live providers were not tested.
- **Feature flags / rollback:** None added. Roll back by reverting the Phase 1 diff on the listed files.
- **Unresolved risks:** None blocking Phase 1. Ready to resume at Phase 2 (Subscription and quota awareness).

### Phase 2 handoff (2026-12-22)

- **Scope completed:** Opt-in subscription and quota-aware ranking across `quota_sync`, `health`, `pricing`, `scorer`, `router`, and `cli_proxy`. Default behavior is unchanged when disabled. Phases 3–6 were not started.
- **Changed / added files:**
  - New: `src/quota_policy.py`, `tests/test_quota_awareness.py`
  - Source: `src/types.py`, `src/schema.sql`, `src/db.py`, `src/health.py`, `src/quota_sync.py`, `src/pricing.py`, `src/scorer.py`, `src/router.py`, `src/cli_proxy.py`
  - Policy: `policies/routing.yaml` (`scoring.quota_awareness.enabled: false`)
  - Tests: `tests/test_quota_sync.py`, `tests/test_quota_awareness.py`
  - Docs: `docs/router-improvement-plan.md`
- **Behavior summary:**
  - Added `quota_reset_at` and `quota_updated_at` columns (with compat migrations before insert in `upsert_provider_health_state`), plus `allow_primary` / `allow_fallback` on `ProviderHealth` and `quota_explanation` on `ModelScore`.
  - `src/pricing.py::marginal_cost_score` returns `1.0` (`subscription`, `$0`) for subscription providers, a saturating tariff score for priced models, and a clamped proxy fallback otherwise.
  - `src/quota_policy.py` classifies quota as `reset`, `missing`, `exhausted`, `stale`, or `fresh` (with reset-soon boost and far-reset conservation penalty), combines quality, quota, marginal cost, and reliability, and emits structured reasons into `decision.reason`, `decision.explain["quota_awareness"]`, and CLI proxy `applied_order[*]["quota"]`.
  - Enforced `allow_primary` / `allow_fallback` in both `scorer.py` / `router.py` and `cli_proxy.py` (including keeping disabled providers behind enabled primary-eligible targets in `_ordered_with_meta`).
- **Verification commands and results:** (from repo root with `source .venv/bin/activate`)
  - `python -m pytest -q tests/test_quota_sync.py tests/test_quota_awareness.py tests/test_cli_proxy*.py tests/test_router*.py tests/test_health_updater.py tests/test_gateway_budget.py tests/test_gateway.py` -> `211 passed in 109.21s`
  - `python -m pytest -q` -> `500 passed in 134.79s`
- **Coverage boundary:** Local mock upstreams, isolated SQLite databases, fixed clocks, and synthetic registries only. Live providers were not tested.
- **Feature flags / rollback:** Off by default via `scoring.quota_awareness.enabled: false`, `cli_proxy.quota_awareness.enabled` (unset/false), and `NEXUS_ROUTER_QUOTA_AWARENESS=0`. Roll back by keeping those flags false or reverting the Phase 2 diff.
- **Unresolved risks:** Reset-window recovery requires upstream quota collectors to populate `quota_reset_at` / `reset_at` in snapshots. No live redeploy or commit performed yet. Ready to resume at Phase 3 (Complexity and escalation).

### Phase 1–2 verification (2026-12-23)

- The suite reproduced at `3975bb8`: `500 passed`.
- **Fixed:** when every eligible provider had `allow_primary=0`, `/route` returned HTTP 500 instead of 409. The server matched only the text `No eligible models`, and Phase 2 added `No eligible primary models`.
- **Corrected note:** `NEXUS_ROUTER_QUOTA_AWARENESS` is not a kill switch. A value in `routing.yaml` always wins, and the shipped file sets `enabled: false`, so the variable has no effect on the core router.
- **Corrected note:** Phase 1 and 2 are committed and live. The `nexus-router-1` image was built on 2026-12-22 00:14 UTC with identical `router.py`, `scorer.py` and `cli_proxy.py`.
- **Exceptions to "unchanged when disabled":** `allow_primary` and `allow_fallback` now apply in the core router, and an elapsed `quota_reset_at` clears an exhausted quota, both regardless of the flag. Neither changes a live route today: only `subscription` has `allow_primary=0` and it has no core models, and no provider has a reset time recorded.
- **Do not enable `quota_awareness` as it stands.** Replaying 627 recorded decisions changed 93% of routes, lowered the mean benchmark by up to 0.089 in the worst task, and multiplied mean estimated cost by about 27 (from $0.0005 to $0.014 per turn). Three thresholds fail. The cause is the sort in `score_models`: with the flag on, composite score ranks first and the task benchmark only breaks ties, so the flag does much more than react to quota. Restore benchmark priority there, or accept the change deliberately, before enabling it. `openai/*` is priced by API tariff, which overstates cost if that provider runs on a subscription.

### Phase 3 handoff (2026-12-23)

- **Scope completed:** a shared complexity signal, escalation signals, and opt-in use of both in the core router, CLI proxy and gateway. Details and settings are in `docs/complexity-and-escalation.md`.
- **Main finding:** the local model reported its own confidence as complexity. Of 157 stored turns it called `high`, 155 had no textual sign of difficulty. In the other direction, 11 turns that the shared signal rates `high` had been stored as `low` (7) or `medium` (4).
- **Changed files:** new `src/complexity.py`, `src/escalation.py`; `src/router.py`, `src/scorer.py`, `src/cli_classifier.py`, `src/cli_proxy.py`, `src/gateway.py`, `src/gateway_classifier.py`, `src/server.py`, `src/quota_policy.py` (docstring), `src/schema.sql` (one index on `cli_proxy_turns.session`); tests `test_complexity.py`, `test_escalation.py`, `test_router_v2.py` and `fixtures/complexity_examples.json`.
- **Comparison with baseline (core, 627 recorded decisions):** corrected levels alone change no routes, because benchmark order already decides. Adding `low_quality_tolerance: 0.05` changes 41 routes (6.5%) with no measurable cost saving and at most 0.003 lower estimated quality. There is no evidence yet for enabling it.
- **Not compared:** the CLI proxy has four recorded turns and the gateway has no local traffic, so their promotion and advice paths have only mock coverage.
- **Feature flags / rollback:** `scoring.complexity_signal.enabled`, `cli_proxy.complexity_routing.enabled`, `cli_proxy.escalation.enabled`, gateway `classifier.use_complexity` and `escalation_signals.enabled`. All default to off, and `policies/routing.yaml` is unchanged. Remove the key or revert the diff to roll back.
- **Unresolved risks:** correction and failure patterns are heuristic, and turns without reported usage do not count toward the token bound.

### Phase 4 handoff (2026-12-23)

- **Scope completed:** `scripts/policy_replay.py`, documented in `docs/policy-replay.md`. `Router(snapshot=...)` runs on frozen state and never opens the database.
- **Changed files:** new `scripts/policy_replay.py`, `tests/test_policy_replay.py`, `docs/policy-replay.md`; `src/router.py` and `src/scorer.py` accept a fixed clock.
- **Automated comparisons:** the tests cover a catalog, a benchmark and a scoring change, exact repetition, an unchanged database, and the absence of message text.
- **Limits:** the baseline reproduces only 14% of the recorded picks over 60 days, because policy, health and callers' own model lists have changed. Outcomes were available for about 12% of inputs. Thresholds are untuned and not enforced anywhere.

### Verification for Phases 3–4

- Full suite: `615 passed` of 615 collected, run as two parallel shards with separate state roots and a shorter poll interval for the local test servers.
- Three timing-sensitive tests failed in earlier runs while another job overloaded the host (load average 12 on two cores): `test_connect_failure_and_response_timeout_trip_circuit`, `test_slow_jev_still_persists_a_route_for_feedback` and `test_cold_local_classifier_does_not_block_a_route`. All three pass in the final run. Their time limits are tight, so expect failures on a busy machine.
- Six deliberate defects, one at a time in a private copy, each failed at least one new test.
- Local mock upstreams and a read-only copy of the live database only. No live provider was called, nothing was committed or deployed.

### Phase 5 handoff (2026-12-23)

- **Scope completed:** `/dashboard` on the router covers core and CLI traffic, with gateway totals. Definitions, privacy and access are in `docs/dashboard.md`. The gateway keeps its own per-caller page.
- **Changed files:** new `src/dashboard.py`, `src/router_dashboard.{html,js,css}`, `tests/test_dashboard.py`, `docs/dashboard.md`; `src/server.py`, `src/http_helpers.py` and `src/gateway.py` (shared page helper), `pyproject.toml`, `MANIFEST.in`, `README.md`.
- **Caller scoping:** the source filter is applied in every query and tested, but it is a reading aid. The router has one shared token and no caller identities, so anyone who can open the page can read every source.
- **Savings baseline:** the same recorded tokens on one selectable model at its API tariff, default `anthropic/claude-opus-5-5`. Few turns qualify: 22 of 532 in the last 30 days had both tokens and a known price, because `openai/gpt-6.2-*` and `gpt-6.3-*` have no tariff.
- **Access:** the live router has no `NEXUS_ROUTER_TOKEN`, so only the six dashboard paths may be proxied, for `GET` on the tailnet.
- **Verification:** full suite `630 passed`. The page was also driven in a headless browser on a copy of the live database with message text removed: light, dark and phone widths, paging, search, row details, table view and source filter, with no console errors.
- **Deployed:** 2026-12-23, `nexus-router-1` rebuilt from this branch, so the Phase 3 and 4 code and the 409 fix are live too, with every new flag off. Six dry-run routes were identical before and after. Served at `https://router.ghabs.me` through `vsc-server-infra/nginx/router-tailnet.conf`; other paths, `POST` requests and non-tailnet clients were refused.
- **Rollback:** the page adds no table, setting or routing change. Run `docker tag nexus-router:rollback-20261223 nexus-router:latest`, then `docker compose up -d nexus-router` in `deploy/`. Remove the `router-tailnet.conf` link and reload nginx to withdraw the page.
- **Finding:** `cli-proxy/copilot:fable-5.2` has never answered a turn. Copilot replies `Model "claude-fable-5.2" is not available`. `llm-cli-proxy` lists models from `copilot help config`, which names every model the CLI knows, not those the account may use, so the catalog marks 37 named Copilot models as available. The three recorded successes were answered by `openai/gpt-6.3-astra`: when the plugin swaps a recently failed model it does not tell the router, which credits the original pick.
- **Why routing keeps choosing it:** benchmark order decides, learned results weigh 5%, the router cooldown needs three failures within 60 seconds, and the plugin's block lasts 15 minutes per conversation. The failures come about an hour apart.
- **Fixed live on 2026-12-23:** the 37 named Copilot models were removed from the OpenClaw config and the `llm-cli-proxy` catalog, and the registry was rebuilt (127 to 90 models, no other entry changed). Backups: `~/.openclaw/backups/copilot-models-2026-12-23/`.
- **Deployed on 2026-12-23** (merged to `develop`):
  - Five failed turns in a row, over any time and all task types, block a model for an hour, doubling to a day. Replaying 30 days of outcomes through this code avoids 90 of 144 failed turns and blocks one turn that succeeded, not counting the three misattributed ones. What the replacement model would have answered is unknown.
  - Outcomes are credited to the model that ran. The plugin now sends the full model id and says when the router's pick never ran.
- **Deployed on 2026-12-23** (`llm-cli-proxy`, new branch `develop`; `main` does not have it): a model the login may not use returns 404 `model_not_found` instead of 502. In the gateway log, runs whose only error was a 404 made one request.
- **Rollback:** set `cooldowns.repeat_failures: 0` in `policies/routing.yaml` to turn off only the block. For the whole change, tag `nexus-router:rollback-20261223-dashboard` as `latest` and run `docker compose up -d nexus-router` in `deploy/`; revert `8b00a99` and restart `openclaw-gateway` for the plugin.
- **Fixed afterwards:** `llm-cli-proxy` restarts always waited five minutes, because `systemd/wait_idle.py` did not count the session cleanup thread. Feedback cards failed because the plugin used agent names such as `lampo` as Telegram user ids; it now skips the card for senders that are not Telegram users.
- **Next:** Phase 6, below.

### Phase 6 handoff (2026-12-23)

- **Scope completed:** the map of shared logic, an end-to-end request deadline for the CLI proxy and gateway, and contract tests across the three paths. Deployed on 2026-12-23 with the deadline off; rollback image `nexus-router:rollback-20261223-phase6`.
- **Finding:** the gateway already extends the CLI proxy, so both share one health check and attempt loop. The core router and the wire paths agreed on all 12 shared provider and model states before any change. They differ in two on purpose: minimum health, and providers with no database row. `docs/shared-infrastructure.md` has the full map.
- **Extracted:** only the rule for a switched-off provider, which was written out in five places (`db.provider_switched_off`). Nothing else was duplicated enough to justify moving it.
- **Deadline:** `request_deadline_seconds` covers classification, waiting for the same session, and all attempts, up to the first answer bytes. Streams that have started are never cut. Running out returns 504.
- **Changed files:** `src/deadline.py`, `src/cli_proxy.py`, `src/gateway.py`, `src/db.py`, `src/health.py`, `src/generate_registry.py`, `src/provider_freshness.py`, `policies/routing.yaml`, `tests/test_request_deadline.py`, `tests/test_cross_path_contract.py`, `docs/shared-infrastructure.md`, `docs/cowork-gateway.md`, `README.md`.
- **Verification:** 676 tests pass. The deadline tests use real local HTTP servers that hang before the headers, after the headers, or mid-stream. Ten deliberate defects were each caught. No live provider was tested.
- **Feature flag / rollback:** off by default (`request_deadline_seconds: 0`). With it off, attempts, streaming and commitment work as before.
- **Risks:** a silent first target can use the whole deadline unless `read_timeout_seconds` is shorter. SQLite calls and classification count against the deadline but are not interrupted.
- **Next:** all six phases are built. Still open: the Phase 3 comparison for the CLI proxy and gateway, and choosing a deadline value. Both need recorded CLI and gateway traffic.
