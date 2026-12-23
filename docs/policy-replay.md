# Policy replay

`scripts/policy_replay.py` routes the same recorded inputs through two policies and
reports what changes. It does not call models and does not write to the router database.

```sh
python scripts/policy_replay.py snapshot --out snap.json --days 30
python scripts/policy_replay.py compare --snapshot snap.json --candidate routing-new.yaml
```

Keep the candidate outside `policies/`, which a running container may be watching.
Use `--candidate-registry` to compare a catalog or benchmark change, `--golden` for a
snapshot built only from committed files, and `--json` for machine-readable output.

## What a snapshot contains

Classifier results, numeric signals, recorded outcomes, provider health, learned
statistics, fitted weights and the model registry, all at one instant. It contains no
message text and no decision, session or user id. It does contain model names and usage
counts, so it is written with mode 0600.

The snapshot is read from a private copy of the database, because loading provider
health rewrites decayed scores. The replay then runs on the snapshot alone, with its
clock, exploration off and stable experiment keys, so results repeat exactly.
Tariffs come from the current `policies/pricing.yaml` for both sides.

## Reading the report

- **Observed** values are recorded outcomes. They count only where a policy picks the
  model that actually ran. Every other input is `unavailable`: a past request cannot
  show how a model that did not run would have done.
- **Estimated** values come from tariffs with the recorded token counts, median turn
  times, and task benchmarks. Means cover only inputs where both policies have an
  estimate. They assume the same token counts for both models.
- `Baseline repeats the recorded pick` shows how well the replay matches history. Policy,
  health and catalog move over time, and a caller's own model list is not recorded, so
  this is often low. Treat observed values with care when it is.
- Per-model cooldowns are ignored. They last minutes and describe an outage, not a policy.

## Thresholds

Advisory by default. `--check` exits 1 when one fails, and exits 2 on bad input.

| Threshold | Limit | Meaning |
| --- | --- | --- |
| `new_unroutable` | 0 | inputs only the candidate cannot route |
| `changed_share` | 0.30 | share of inputs that get another model |
| `quality_drop` | 0.02 | fall in mean task benchmark, for the worst task |
| `cost_increase` | 0.10 | relative change in mean estimated cost |
| `latency_increase` | 0.25 | relative change in mean estimated turn time |

A threshold with fewer than 20 paired estimates is `unknown`, which does not fail the
check. These limits are starting points and have not been tuned against real incidents.
Do not wire `--check` into a deployment until they have been reviewed.
