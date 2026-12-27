# Opt-in Orca worker routing

From a trusted checkout with Router's Python dependencies, run the isolated demo.

```sh
python -m pytest -q -s tests/test_orca_worker.py::test_cli_demo
python -m pytest -q tests/test_orca_worker.py
```

The demo uses a temporary SQLite database and a fake Orca executable as the only
command on PATH. It shows a zero balance on Codex, a Copilot recommendation over
CLI and MCP, one successful mock dispatch, then duplicate suppression.

Ghabs jobs are excluded from this generic launcher. See [pilot admission](ghabs-pilot.md).
The two adapters share the local directory lock and durable task, project and account
reservations under NEXUS_ROUTER_STATE_ROOT/orca. Use the same canonical account
aliases and canonical project identifiers for both, even across worktrees. Reconcile existing launches before migration. A ready receipt
or a timeout leaves the project and account reserved until a trusted operator verifies
settlement and retires both claim files under the lock. Preserve task files
and the SQLite ledger. Check and MCP recommendations do not acquire a slot.

## Activation boundary

Nothing is installed or intercepted. A trusted local supervisor can invoke the
command once per already-created, unstarted Orca task when it would normally
run worker-start. It can run independently of the model. The same task must
have one launch authority and one stable, private NEXUS_ROUTER_STATE_ROOT.
Keep code, PATH, policy, approvals and state outside agent-writable worktrees.
A same-user agent with arbitrary shell access is outside this trust boundary.
Never accept a job from a model, repository, transcript or MCP argument.

Before opting in, verify agent/model support on the target with
`orca agent installed --help` and `orca agent models --help`, then confirm the
actual inventory, subscription login, account correspondence, native approval
settings, data sharing permission and disabled paid overages for every route.
Orca 1.4.319 worker-start has no per-launch billing or account lock. A pricing
entry alone cannot establish entitlement. If any account can switch to API
billing, or if approvals differ, leave that route out. Some common key
environment variables also inhibit start. The adapter never sets credentials,
changes accounts, calls a provider API or passes approval overrides.

Set NEXUS_ROUTER_DB_PATH to a trusted local Router SQLite database with
structured same-account observations only. Exclude feeds inferred from message
text, aggregates, unrelated accounts and probes that synthesize HTTP codes.
Use existing Router quota sync or a trusted collector. The adapter opens the
database read-only, uses Router pricing subscription membership, provider
controls, quota evaluator and routing.yaml health threshold. It requires fresh
auth/health and quota samples within five minutes. A zero remaining ratio or
a current cooldown backed by a matching latest rate_limit HTTP 429 observation
and streak permits fallback. A timeout circuit, near-empty ratio, context
error, stale or absent primary observation, or unapproved primary stops routing.
A quota reset needs a newer sample. A rate cooldown expires by its timestamp
subject to health and freshness. No probing, sleeping or automatic resubmission.

Create an owner-only regular JSON file (mode 0600) from trusted bot policy and
an approved task. Replace all examples including the UTC expiry, which must be
within fifteen minutes. List the primary first, then authorized alternatives
in order. Use the actual item number for an item-linked worker, omit item for
standalone tasks. Use an exact existing local worktree selector.

```json
{
  "project": "nexus-router", "task": "task_example", "from": "orca_session_id:abc", "item": 12,
  "worktree": "path:/approved/worktree", "expires": "2026-01-01T00:00:00Z",
  "approved": false, "bot": "Router", "role": "build", "requires": ["tools"],
  "routes": [
    {"provider": "openai-codex", "model": "replace-me", "bot": "Router",
     "role": "build", "capabilities": ["tools"], "subscription_only": true},
    {"provider": "github-copilot", "model": "replace-me", "bot": "Router",
     "role": "build", "capabilities": ["tools"], "subscription_only": true}
  ]
}
```

For review use role `review` throughout and include top-level `builder_bot` and
`builder_provider`. Both must differ from the reviewer. Keep Atlas independent.
The trusted supervisor owns these assertions and must verify actual identities
and capabilities. Explicitly approve the entire ordered list before setting
approved true. Each invocation rereads the file and health.

### Separate supervisor approval

The supervisor must independently write a private 0600 file at
`$NEXUS_ROUTER_STATE_ROOT/orca/approvals/<task>.json` in a protected directory.
The following template is deliberately incomplete. Replace job with the entire
approved job object, including caller, task, worktree, item, expiry and ordered
routes. Include a proof for every provider. Use opaque account aliases only.
Do not place tokens, contact information or raw evidence here.

```json
{
  "job": {},
  "database": "/absolute/resolved/path/to/dedicated.sqlite",
  "source": "direct_provider_structured",
  "approvals_verified": true,
  "providers": {
    "openai-codex": {
      "model": "replace-me", "model_verified": true,
      "subscription_verified": true, "no_overage": true,
      "account": "slot-a", "observation_account": "slot-a"
    }
  }
}
```

The adapter compares exact job values, database path, source label, account
aliases, model IDs and boolean attestations. It cannot authenticate those
assertions or detect contamination of the health database. The supervisor
must control the only writer to a dedicated database, verify structured
provider evidence for that same account, exclude inferred and synthetic
observations, and recheck the selected account, model, approval scope and
billing controls before each authorization. Never relabel a mixed Router feed.
The supervisor must independently verify reviewer identity and independence.
Without that external trust boundary leave this disabled. No approval file
generator or collector is installed by this change.

```sh
python -m src.orca_worker check /private/job.json
python -m src.orca_worker mcp /private/job.json
# Only after approval, this starts a real worker
python -m src.orca_worker start /private/job.json
```

For stdio MCP use the second command with this checkout as cwd. Its only tool
is `orca_availability` with empty arguments. It returns fixed provider IDs,
states and recommendation only. No gateway or launch tool is exposed. A null
recommendation or human_required means hand off. Inspect Orca directly for
dispatch details. Both check and MCP consult the ledger read-only and withhold
recommendations for consumed attempts. Missing approval or invalid input can
produce a generic error. A recommendation reserves nothing.

Receipt parsing follows the installed Orca 1.4.319 CLI bundle
`orcad/out/cli/index.js`. The orchestration worker-start handler checks
`result.state`, the full JSON printer emits the RPC envelope, and the recovered
receipt validator checks dispatchId, taskId and state. A synthetic minimal
success fixture is shown below. No real launch was used to obtain it.

```json
{"ok":true,"result":{"state":"ready","taskId":"task_example","dispatchId":"ctx_example","launch":{"effective":{"agent":"codex","model":"replace-me"}}}}
```

Only exit zero with a matching ready receipt can atomically set the existing
reservation's dispatch ID and ready flag. Raw subprocess output is never
logged or returned. Ready does not establish completion or zero effects.
The effective agent and model must match, as must requested details when
present. A retry must explicitly name the original dispatch in retryOf.
Earlier ledger bindings cannot authorize retries under these checks. Reconcile them manually
and preserve their consumed attempts before any migration.

## Interrupted work and opt-out

The host's worker-start and worker-show help and agent-context schema do not
establish a quota event with proof of zero work. Never infer that proof from
silence, terminal output, an agent wait, a timeout or a missing receipt.
After a previously ready primary has definitively failed, a human must verify
the dispatch belongs to the task, has settled, and performed no work or side
effects. Check approvals again. Only then add this field to the same job,
renew expiry and replace the independent approval with the exact updated job
and top-level `settled_zero_effects_verified: true`. Invoke start once.
The supervisor must establish settled failure and zero effects externally.
A verified retry may retain its own project reservation. The wrapper checks that attestation and the exact original dispatch ID,
task, job binding, account proofs and database path. It never polls for
interruptions or automatically replays a partially executed task.

```json
{"retry":{"dispatch":"ctx_example","provider":"openai-codex","reason":"quota","state":"failed_before_execution"}}
```

The reason must match current Router evidence (quota or rate_limit).
Orca --task and --retry-of reuse the failed dispatch's workspace. The local
SQLite ledger commits before spawn and binds retries to the approved job.
There is at most one start and one verified primary retry. A crash, nonzero
exit or timeout consumes its attempt and blocks recovery. For partial work,
unknown effects, changed scope, exhausted alternatives or an interrupted
coordinator without a preapproved task, reconcile manually in Orca. There is
no cross-agent session migration, background monitor, new-worktree setup,
remote dispatch or replay of task content.

To opt out, stop invoking the wrapper and disconnect the optional stdio client.
Preserve the ledger under STATE_ROOT/orca/starts.sqlite and reconcile pending
tasks before resuming native starts. No Orca settings or services change.
