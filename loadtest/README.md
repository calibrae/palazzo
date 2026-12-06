# palazzo load & endurance tests

k6 scenario covering Blueprint SC05 (2x nominal load) and SC06 (24h
endurance). Lives in `loadtest/palazzo.js`, no Rust changes needed.

## Prerequisites

- [k6](https://k6.io/) >= 0.50 (`k6 version`)
- A palazzo instance to point at (throwaway for the smoke/first runs — see
  "Validation" below — a prod-sized one for the real SC05/SC06 runs)
- Qdrant reachable from that palazzo instance, pre-loaded to a realistic
  point count for the environment under test (see "Nominal load" below)

## What it does

Simulates a fleet of MCP agents against palazzo:

- **~80%** semantic search — half via raw MCP (`POST /mcp`:
  `initialize` → `notifications/initialized` → `tools/call palace_find`,
  session reused for the life of each virtual user) and half via the plain
  REST sibling `GET /v1/find`
- **~10%** `palace_browse` (MCP) or `GET /v1/stats` (REST)
- **~5%** writes — `palace_store` (MCP only — there's no single-item REST
  store) into a dedicated `wing=loadtest room=loadtest` so they're trivial to
  find and purge afterwards. Never anything outside that wing.

Queries come from a small built-in French+English list — generic
infra/ops phrasing, no personal or customer data.

Exact split is tunable via `WRITE_RATIO` / `BROWSE_RATIO` env vars (search
gets the remainder). See the top of `palazzo.js` for the full env var list
and defaults.

## Running

```bash
# 1-minute smoke test, 1 VU, against anything
MODE=smoke BASE_URL=http://127.0.0.1:6334 k6 run loadtest/palazzo.js

# SC05: ramp to nominal, hold, ramp to 2x nominal, hold 15 min
MODE=load NOMINAL_RPS=5 BASE_URL=https://palazzo-host:6334 \
  TOKEN=$PALAZZO_TOKEN k6 run loadtest/palazzo.js

# SC06: 24h at nominal
MODE=endurance NOMINAL_RPS=5 BASE_URL=https://palazzo-host:6334 \
  TOKEN=$PALAZZO_TOKEN k6 run loadtest/palazzo.js
```

`TOKEN` is only needed when the target runs `PALAZZO_AUTH=email` (mint one at
`GET/POST /whoami`, or use a service token). Leave it unset for an
auth-off / LAN instance.

`NOMINAL_RPS` is specified as **search ops/second** — the script scales the
overall k6 arrival rate up so that, after splitting into search/browse/write,
actual search throughput lands on `NOMINAL_RPS` (and `2x NOMINAL_RPS` at
peak). `setup` prints the computed arrival rate at the start of every run.

Useful overrides: `RAMP_DURATION` (default `2m`), `HOLD_NOMINAL_DURATION`
(default `5m`, load mode only), `HOLD_PEAK_DURATION` (default `15m`, load
mode — this is the SC05 hold), `ENDURANCE_DURATION` (default `24h`,
endurance mode), `FIND_P95_MS` / `FIND_P99_MS` (thresholds, default
1500/3000), `PRE_ALLOCATED_VUS` / `MAX_VUS` (k6 arrival-rate VU pool sizing —
the script auto-sizes these from the peak rate, override if k6 logs
"dropped iterations" or over-allocates).

### Nominal load — what it should be, and where that number comes from

`NOMINAL_RPS` is a placeholder (default 5) until it's replaced with the
environment's actual expected load. Before a real SC05/SC06 run, fill in:

- **Source of the number**: production access logs / APM over a
  representative window (peak hour, not average), or the number of live MCP
  agent seats × their average search rate if no prod telemetry exists yet.
- **Where it's recorded**: write the number and its source into
  `report-template.md`'s "Nominal load" section before running — don't let
  it default silently.

## Watching memory during the 24h endurance run

**From palazzo v0.17**, `GET /metrics` exports `process_resident_memory_bytes`
(Linux, read from `/proc/self/status` `VmRSS` at each scrape). Scrape it every
minute during the run (Prometheus, or a loop of `curl -s $BASE_URL/metrics |
grep ^process_resident_memory_bytes`) for the report's 24 h curve. Expect a
sawtooth when the embedder recycles (`FASTEMBED_RECYCLE_RSS_MB`).

Older versions (≤ v0.16) export no memory gauge; sample from outside the process instead:

- **Kubernetes**: `kubectl top pod <pod> --containers --no-headers` on a
  cron/loop (e.g. every 5 min) appended to a CSV: `date +%s`, pod, CPU, RAM.
  Metrics-server must be running; if not, fall back to cgroup files inside
  the pod (`cat /sys/fs/cgroup/memory.current` or the v1 equivalent).
- **systemd / bare host**: `ps -o rss= -p $(pgrep -f 'target/release/palazzo')`
  every N minutes, or `systemctl status palazzo` for a point-in-time
  `Memory:` line, piped to the same CSV shape.
- **Docker**: `docker stats --no-stream <container>`.

Plot RSS/working-set over the 24h run; a flat or sawtooth (recycle-driven)
line is healthy, a monotonic climb is a leak — call it out in the report
even if thresholds otherwise pass.

## Thresholds

- `http_req_failed` < 1% (`HTTP_FAIL_RATE` env, tunable)
- `palazzo_find_duration` (combined MCP + HTTP find latency): p95 < 1500 ms,
  p99 < 3000 ms (`FIND_P95_MS` / `FIND_P99_MS`, tunable)
- `palazzo_errors` (custom shape/status check failures) < 1%
- `checks` pass rate > 99%

Per-operation `Trend` metrics are also recorded for the end-of-run summary
and for pulling into the report: `palazzo_find_duration` (tagged
`transport: mcp|http`), `palazzo_browse_duration`, `palazzo_stats_duration`,
`palazzo_write_duration`, `palazzo_mcp_init_duration`.

## Cleanup procedure (after any run that uses MODE=load or MODE=endurance)

The script **never deletes anything** — writes accumulate under
`wing=loadtest room=loadtest` and must be purged by hand:

```bash
# 1. Dry run — confirms the count and scope before touching anything.
#    Use the palace_delete_by_filter MCP tool (or ask an agent with the
#    palazzo MCP tools loaded to run it) against the TARGET instance only:
#    { "wing": "loadtest", "reason": "loadtest cleanup", "confirm": true, "dry_run": true }

# 2. Review the dry-run count. If it matches what you expect for the run
#    you just did, re-call with dry_run:false and expected_count set to
#    that exact number:
#    { "wing": "loadtest", "reason": "loadtest cleanup", "confirm": true,
#      "dry_run": false, "expected_count": <count from step 1> }
```

**Do not automate this.** Run it by hand, against the instance you actually
tested, after reading the dry-run output — `palace_delete_by_filter` is
mass-destructive and this repo's own rules (see `CLAUDE.md`) say never to
script a dry-run-then-delete sequence unattended against anything that might
be production. If the test ran against a genuinely throwaway instance
(e.g. a local smoke-test box), you can also just drop the Qdrant
collection instead.

## Report

Fill in `report-template.md` for every SC05/SC06 run. It expects: target
environment, palazzo version, Qdrant version + point count, CPU/RAM limits,
the nominal load figure and its source, a results table against each
threshold, a verdict per threshold, the 24h memory curve, and any incidents.
