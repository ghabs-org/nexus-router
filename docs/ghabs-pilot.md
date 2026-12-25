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
python -m pytest -q tests/test_ghabs_pilot.py tests/test_orca_worker.py
```

Remove the disposable directory afterwards. Never use a disposable directory
for real launch state. No synthetic switch, fixture input, executable override,
host loader or start subcommand exists in the pilot CLI. The older generic
orca_worker command has its own trust assumptions and must not be used to
bypass these gates.

## What was verified

* Orca 1.4.319 worker-start help accepts task, caller, worktree, agent and model.
  It does not expose a conditional launch matching an immutable task revision,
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
  documents account/rateLimits/read and model/list. The reader accepts a
  matching account, a Plus or Pro plan, explicit ordinary usage permission,
  an unambiguous Codex bucket and visible exact model. It limits observation
  lifetime to 60 seconds or the earliest reset. credits must be present with
  hasCredits and unlimited both false and no non-zero balance. The schema makes
  credits nullable, so null counts as unavailable and stops admission.
  rateLimitReachedType is optional in the JSON schema, but the generated
  TypeScript type always carries the key, as a value or null. Null therefore
  means the server reported no limit type, and it is accepted only together
  with ordinaryUsageAllowed true. An absent key is missing evidence and stops
  admission. Only explicit rate_limit_reached
  plus denial and a full window counts as limited, which stops the pilot. Nulls, mixed
  buckets, hidden models, pagination and uncertain resets stop admission.
  Any second usage bucket in rateLimitsByLimitId also stops admission, even when
  the Codex bucket is healthy. This is deliberate: the reader cannot tell which
  bucket the chosen model would use. An account that reports an extra bucket can
  never be admitted by this pilot.
  spendControlReached false does not establish a hard overage prohibition.
* Copilot is excluded from this pilot by owner decision of 2026-12-25. Its
  reader was removed, so any route naming it is refused, whatever its quota says.
  This settles the review findings on paid use after an exhausted quota, token
  billing and the model multiplier. The shared orca_worker launcher is unchanged.
* Provider read adapters consume results in memory. An integration must supply
  trusted, bounded, uncached connections pinned to the same identities as
  launch. No actual account entitlement, model access or billing policy was
  established. Neither a simulated host nor a private approval file proves it.

## Two routes to a real launch

Neither route is available today, and real dispatch stays disabled.

1. The Orca server all bots share. Here new Orca host support is required: an
   admission operation that pins the account, permissions and task revision, as
   described in the next section.
2. A separate Orca server for the pilot. Orca 1.4.319 help says
   ORCA_USER_DATA_PATH selects a separate profile for orca serve. Such a server
   would get its own ORCA_USER_DATA_PATH and its own HOME, so that it does not
   use the shared Orca profile or the agent sign-ins in the shared home. It would
   be paired with the shared server and reached with worker-start --on. This
   might avoid the need for new host support, but that is unproven.

Limits of the second route:

* Nobody has run it. It comes from reading the Orca help only. Whether the
  separate HOME really isolates agent accounts and settings is untested.
* No adapter exists. Nothing in this branch starts such a server, pairs with it
  or calls worker-start --on.
* --item cannot be combined with --on, so a worker started this way cannot be
  linked to a bot's item by worker-start.
* Other bots could still see that server. A saved pairing is listed for everyone
  using the same Orca pairing store, and they could target it too. It separates
  accounts, not access, and it is not a Ghabs-only permission boundary.
* It adds no billing guarantee. The usage checks, the approval, the reservation
  and the independent review would still be needed.

The owner has not decided whether to try it.

## Supervisor contract and missing host support on the shared server

The internal supervise function accepts a protected absolute 0700 directory,
a trusted host implementation and a clock returning UTC epoch seconds. A
trusted operator would opt in for one new task by installing a 0600 regular
enabled.json matching the job fixture in tests/test_ghabs_pilot.py. The
approval expires within five minutes. It must come from an independent review
of the task text, caller, run, task revision, workspace identity, permissions,
model and account alias. Only Ghabs and a single Codex route are accepted. The file is separate from orca_worker's general approval format.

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
No such production host is wired in this branch. The fake exists only in tests.

The supervisor checks the snapshot twice and commits an exclusive fsynced
per-task reservation before handing that grant back. It checks the full ready
receipt and effective agent/model. A failure at or after reservation consumes
the attempt. All exceptions require human reconciliation. Do not retry or
log raw exceptions, RPC replies, credentials or grants. Retain the same
protected state root across restarts. Withdraw enabled.json and stop invoking
the supervisor to disable admission. Preserve reservations and inspect any
in-flight worker separately. No background process requires shutdown.

On the shared server, the smallest remaining platform dependency is a trusted host admission
operation enforcing those launch conditions, backed by authoritative
account-specific billing and permission controls. A privileged wrapper alone
cannot create missing provider guarantees. Until these exist and Atlas and
the coordinator approve separately, use the synthetic rehearsal only.
