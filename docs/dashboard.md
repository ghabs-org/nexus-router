# Router dashboard

`GET /dashboard` on the router shows core and CLI traffic, with totals for the gateway
if it shares the same database. The gateway keeps its own page for its callers; see
[gateway controls](gateway-controls.md).

## What it shows

- Turns, first-try success, fallback rate, median turn time and estimated cost, for the
  last 24 hours, 7, 30 or 90 days, and optionally for one source.
- Turns over time, models chosen, tasks, and which fallback answered for which model.
- Enabled providers with state, sign-in, quota and the age of the last check. A check
  older than one hour is marked out of date.
- Models in a cooldown now, plugin alerts, and models that failed more than half of at
  least five recorded outcomes.
- A searchable decision history. Each row opens to the reasons for that route.

Shadow and off decisions served no traffic. They are counted separately and left out of
every other figure and of the history.

## How figures are defined

- **First-try success:** recorded outcomes that succeeded without a fallback. Turns with
  no recorded outcome are left out, not counted as failures.
- **Fallback:** another model answered. A CLI target skipped before any attempt, because
  it was disabled or had no credential, is not a fallback.
- **Estimated cost:** recorded tokens at the current `policies/pricing.yaml` tariffs for
  the model that ran. Subscription providers count as zero. Stored costs marked `proxy`
  are scores, not prices, so the page does not use them. Turns without a known price are
  left out and the page says how many were priced.
- **Estimated difference:** the same tokens on one baseline model at its API tariff,
  minus the estimated cost. The default baseline is `anthropic/claude-opus-5-5`; the page
  offers every priced model. It covers only turns with recorded tokens and a known price,
  assumes the baseline would use the same tokens, and is not extended to other turns.

## Privacy and access

Fields are allow-listed in `src/dashboard.py`. Message text, session keys, gateway
principals, source tags, issue links and raw upstream errors are never returned, and
search does not look at them. Gateway rows are reduced to counts per profile.

The source filter separates traffic for reading. It is not a security boundary: anyone
who can read the dashboard can read every source. If `NEXUS_ROUTER_TOKEN` is set, the
data endpoints require it and the page asks for it, keeping it in memory only. The page
files themselves hold no data and stay open.

Do not proxy the whole router to make this page reachable. The same port accepts model
requests and settings changes. Expose only these paths, for `GET`:

`/dashboard`, `/dashboard.js`, `/dashboard.css`, `/dashboard/data`,
`/dashboard/history`, `/dashboard/decision`
