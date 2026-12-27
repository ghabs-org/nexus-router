# Ghabs pilot admission and offline preflight

This branch is disabled. Its only command is preflight, which always exits 2.
It never starts an agent, opens an account, reads a token or changes settings.
No SDK, service or plugin installation is required. Use the reviewed checkout
with Router's Python dependencies. The following commands generate local
protocol definitions under a disposable Codex home, inspect them and run mocks.

```sh
d=$(mktemp -d /var/tmp/ghabs-check.XXXXXX)
CODEX_HOME="$d" codex app-server generate-json-schema --out "$d/schema"
python -m src.ghabs_pilot preflight --state "$d/unused" --schema "$d/schema"
# Expected exit 2, dispatch disabled, approval absent, usage fields present.
python -m pytest -q tests/test_ghabs_pilot.py tests/test_ghabs_pilot_server.py \
  tests/test_ghabs_pilot_usage.py tests/test_orca_worker.py
```

Remove the disposable directory afterwards. Never use a disposable directory
for real launch state. No synthetic switch, fixture input, executable override,
host loader or start subcommand exists in the pilot CLI. The older generic
orca_worker command has its own trust assumptions and must not be used to
bypass these gates.

## What was verified

* Orca 1.4.319 worker-start help accepts task, caller, worktree, agent and model.
  It does not expose a conditional launch matching a fixed task text,
  the effective permission set, the selected subscription account and a
  zero-overage policy. Task-list and account-list are separate observations.
  Those limits apply to the one Orca server all bots share. A separate server is
  another possible route, described below, and nobody has run it.
  Agent models can start discovery, so this check used help only. The existing
  Ghabs Home session remains unchanged. This design handles new workers only.
* Codex CLI 0.180.0 generated v2 GetAccountRateLimitsResponse with accountId,
  ordinaryUsageAllowed, rateLimits, spendControlReached and reset windows.
  The installed schema describes ordinaryUsageAllowed as nullable. The
  [Codex App Server reference](https://developers.openai.com/codex/app-server/)
  documents account/rateLimits/read and model/list. The reader first needs
  account/read to report type chatgpt, the expected email and the same plan, and
  asks again at the end. An API key sign-in has another type. It accepts
  a Plus or Pro plan, explicit ordinary usage permission,
  an unambiguous Codex bucket and visible exact model. A reading
  is valid for 60 seconds, and no window may reset in that time. credits must be present with
  hasCredits and unlimited both false and no non-zero balance. The schema makes
  credits nullable, so null counts as unavailable and stops admission.
  rateLimitReachedType is optional in the JSON schema, but the generated
  TypeScript type always carries the key, as a value or null. Null therefore
  means the server reported no limit type, and it is accepted only together
  with ordinaryUsageAllowed true. An absent key is missing evidence and stops
  admission. Only explicit rate_limit_reached
  plus denial and a full window counts as limited, which allows the next
  approved provider to be checked. Nulls, mixed buckets, hidden models,
  pagination and uncertain resets stop admission.
  Any second usage bucket in rateLimitsByLimitId also stops admission, even when
  the Codex bucket is healthy. This is deliberate: the reader cannot tell which
  bucket the chosen model would use. An account that reports an extra bucket can
  never be admitted by this pilot.
  individualLimit must be present and null. A value means that a spending limit,
  and so paid use, was set up. spendControlReached false does not establish a hard
  overage prohibition.
* Copilot is excluded from this pilot by owner decision of 2026-12-25. Its
  reader was removed, so any route naming it is refused, whatever its quota says.
  This settles the review findings on paid use after an exhausted quota, token
  billing and the model multiplier. The generic orca_worker launcher refuses Ghabs jobs.
* Claude Agent SDK 0.3.358 declares claudeCodeVersion 2.1.358, the installed
  CLI. Its types document accountInfo (email, apiProvider, apiKeySource),
  supportedModels (resolvedModel) and get_usage. The usage reply has
  subscription_type, null for API keys, and extra_usage.is_enabled, which the
  [SDK reference](https://code.claude.com/docs/en/agent-sdk/typescript) says is
  false while usage credits cannot pay for requests. The reader needs that
  explicit false, a Pro or Max plan, the exact model and all windows. A full
  window that this code does not know stops the pilot. The reply has no time
  stamp. The SDK types say that model_scoped is absent in an answer from cached
  data and is an empty list only when the usage endpoint itself answered. The
  reader accepts that empty list as fresh and stops on everything else, so an
  account with weekly limits per model is refused. An account
  without an extra_usage block, or with a window that has no reset time yet, is
  refused. The SDK marks get_usage as experimental. Router's own price list does
  not count anthropic as a flat-rate login, so the shared launcher still refuses
  Claude. The pilot relies on this reader instead of that list.
* Antigravity requires an independent trusted reader. CLI 1.6.4 is insufficient. The
  [status line](https://antigravity.google/docs/cli/statusline) payload shows the
  plan label and the quota, but not when the quota was fetched. Nothing reports
  whether the account is personal or a Workspace account, where paid use can
  follow the quota without a pause. It can come back when a documented reply shows
  the time of the quota reading, the account type and that paid use is off.
* OpenCode 2.6.7 is left out. It can use many providers and API keys, and its Go
  subscription has a "Use balance" option that pays beyond the limits; its CLI
  help shows no command that reports the plan or that option.
* No actual account entitlement, model access or billing policy was established.
  Neither a simulated host nor a private approval file proves it.

## Providers

| Provider | Shown by the reader | Owner must confirm |
|---|---|---|
| Codex | ChatGPT sign-in, account, Plus or Pro, allowance left, no credits now, no individual limit | credit_auto_top_up_off |
| Claude | account, Pro or Max, no API key, fresh allowance left, usage credits off | usage_credits_off, usage_credit_auto_reload_off |
| Antigravity | trusted personal subscription and direct timed usage required | paid_overage_off, credit_auto_reload_off |
| Copilot, OpenCode, others | refused | - |

No reader has been run against a real program or account. Providers are tried in the
fixed order Codex, Antigravity, Claude. Approvals may truncate the list at the end. Only a full window moves on to the next one. Missing, unclear or
paid evidence stops the pilot and never selects another provider.

Codex can buy credits automatically
([OpenAI help](https://help.openai.com/en/articles/12642688-using-credits-for-flexible-usage-in-chatgpt-pluspro)),
and the usage reply does not show that setting.

Owner confirmations live in confirmations.json (mode 0600) in the state root.
They are checked before the usage read and again just before the start:

```json
{"pilot-server": {"server_id": "<saved server id>",
  "settings": {"agentPermissionDefault": "ask", "agentPermissionOverrides": {},
    "nativeChatPermissionMode": "ask", "nativeChatResumeWorkOnRestart": false,
    "nativeChatAutoContinueAfterUsageLimit": false, "automaticAccountSwitching": false},
  "date": "2026-12-25T12:00:00+00:00", "expires": "2026-12-28T12:00:00+00:00"},
 "openai-codex": {"account_alias": "first", "confirmed": ["credit_auto_top_up_off"],
  "date": "2026-12-25T12:00:00+00:00", "expires": "2026-12-28T12:00:00+00:00"}}
```

The alias must match the approved route and the server id the approved server. A
confirmation lasts at most seven days. It records what the owner said. It is not
proof.

permissions_sha256 in the approval must be the hash of exactly the settings above,
PERMISSIONS in src/ghabs_pilot.py. Orca 1.4.319 has no command that shows
settings, and the start receipt does not name the permission mode, so nothing
measures them. A new Orca profile has full access and automatic resume switched on.

## The two readers

The supervisor starts both. A worker never does. Both were tested against fake
programs only, and neither runs while the start switch is off.

* **Task reader**, read_task in src/ghabs_pilot_server.py. It runs two commands on
  the shared server: orchestration task-list for one run and dispatch-show for one
  task. It returns the task id, run, state, whether any dispatch exists and the
  SHA-256 of the text. Orca 1.4.319 returns the text of every task in that run, so
  the text is in the supervisor's memory for a moment. It is never returned or logged.
  The state must be ready and no dispatch may exist.
* **Usage reader**, src/ghabs_pilot_usage.py. One process per read, as the Linux user
  ghabs-pilot, with an empty working folder, 20 seconds and 1 MiB of output. It refuses
  any environment variable except HOME, PATH and LANG, a readable real home, extra
  groups, and a Codex config with another address, provider or key. It never opens
  a credential file. The provider's own program does that to sign its requests.
  The expected email comes from /etc/ghabs-pilot/accounts.json, which only root can
  write. The email is the check because the usage reply's accountId is shown nowhere
  else to the owner. That id must still be present.

For Codex it starts codex app-server and can send only initialize, account/read,
account/rateLimits/read and model/list, plus the initialized notice that the
protocol requires. A request from the server, or any sign of a thread or turn,
ends the read. For Claude it can send only the initialize and get_usage control
requests and never a user message. It stays switched off (CLAUDE_START_SHOWN_FREE)
until someone has shown that starting Claude Code makes no model request.

The usage reader prints one line: provider, account alias, included, limited or
stopped, a fixed reason code and the time. The supervisor checks that line and
appends it to pilot.log (mode 0600) in the state root. Nothing else is logged. A
reading is valid for 60 seconds, and a window that resets within that time stops
the pilot.

## Two routes to a real launch

Neither route is available today, and real dispatch stays disabled.

1. The Orca server all bots share. Here new Orca host support is required: an
   admission operation that pins the account, permissions and task text, as
   described in the next section.
2. A separate Orca server for the pilot, with its own ORCA_USER_DATA_PATH and its
   own Linux user, reached with worker-start --on. The owner approved preparing this
   route on 2026-12-25. See [the server guide](ghabs-pilot-server.md).

Both placements use the same internal supervisor and require an injected
trusted admission service. No implementation is installed. The adapter can
prepare arguments but cannot run worker-start on its own. Its only test
service calls a fake executable. The separate server still requires a saved
ghabs-pilot entry at ws://127.0.0.1:6790 with a distinct runtime id. Pairing
metadata alone cannot authenticate a running server.

The approved job must name a canonical project, an exact
`identity:wt2:<host>:<instance>` workspace and an explicit item value.
Use JSON null only for standalone tasks. A positive integer requires server
id `local` and passes `--environment local --item N`. A saved remote id uses
`--on` and rejects linked work. Both retain caller, task, run binding, text
hash and existing workspace. There is no replay, resume or context migration.

The host must supply timed structured subscription evidence for each route
considered, including exhausted predecessors. See FakeHost.subscription in
tests/test_ghabs_pilot.py for the exact fields. The host must independently
verify the account, model, task eligibility, direct quota source, absence of
API billing, switching and paid extras. Antigravity also requires personal
account proof. Local usage and all Antigravity usage require a trusted host
reader. The separate server still uses the pilot reader for Codex and Claude.
The real Claude reader remains disabled. No status line, plan label, cached
balance or owner confirmation alone meets these requirements.

## Supervisor contract and missing host support

The internal supervise function accepts a protected absolute 0700 directory,
a trusted host implementation and a clock returning UTC epoch seconds. A
trusted operator would opt in for one new task by installing a 0600 regular
enabled.json matching the job fixture in tests/test_ghabs_pilot.py. The
approval expires within five minutes. It must come from an independent review
of the task text (by hash, as Orca tasks have no revision), caller, run,
workspace identity, permissions, model, account aliases and pilot server. Only
Ghabs and the providers above are accepted. The file is separate from orca_worker's general approval format.

The host must derive the snapshot independently from an authenticated Ghabs
caller and authoritative task and permission records, including the actual
spec digest. It must establish that the task is new with no prior dispatches.
The reader must resolve its alias privately. The host must enforce a
subscription-only policy for the selected model and account, disable paid
extras and automatic switching, and issue a single-use grant bound to the
entire snapshot and freshness deadline. The grant is opaque to Python.
Only the issuer can validate and consume it atomically with compare_and_start,
including a final check for revocation, altered task, existing dispatch,
account change or permission change. A nonempty byte string by itself proves
nothing. Never substitute a caller flag, a local shell script that blindly
runs worker-start, or a previous health snapshot for this host guarantee.
No such production host is wired in this branch. The host must repeat every check inside its start transaction, including
predecessors, item linkage, real account identity, project occupancy and
all deadlines. Reject work already attempted through any launch authority.

Use the same private local directory at NEXUS_ROUTER_STATE_ROOT/orca for all
launches. The supervisor holds an exclusive directory lock through receipt,
checks the snapshot and all considered readings twice and commits fsynced task,
project and account reservations before handing the grant back. The generic
launcher shares the lock, task, project and account reservations. Require one canonical
alias per provider account across hosts and bots. The trusted host must also
exclude native starts and alternate aliases. Reconcile old SQLite entries and
existing workers before rollout. Keep task reservations permanently. Only a
trusted operator after verified settlement may retire the corresponding
account and project files under the same lock. No timeout frees them. It checks the full ready
receipt and effective agent/model. A failure at or after reservation consumes
the attempt. All exceptions require human reconciliation. Do not retry or
log raw exceptions, RPC replies, credentials or grants. Retain the same
protected state root across restarts. Withdraw enabled.json and stop invoking
the supervisor to disable admission. Preserve reservations and inspect any
in-flight worker separately. No background process requires shutdown.

On the shared server, the smallest remaining platform dependency is a trusted
host admission operation enforcing those launch conditions, backed by authoritative
account-specific billing and permission controls. A privileged wrapper alone
cannot create missing provider guarantees. Until these exist and Atlas and
the coordinator approve separately, use the synthetic rehearsal only.
