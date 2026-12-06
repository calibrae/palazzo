# palazzo load/endurance test report — 
Copy this file per run (e.g. `report-2026-12-03-sc05.md`), fill every
section. Don't leave placeholders in a report that gets shared.

## Environment

| Field | Value |
|---|---|
| Date / time (start to end) | |
| Target | (host:port / cluster+namespace+pod) |
| palazzo version | (`GET /v1/stats` -> `version`, or `git describe`) |
| Embedder backend | (`GET /v1/stats` -> `embedder`) |
| Qdrant version | |
| Qdrant point count (collection under test) | |
| CPU limit / request | |
| RAM limit / request | |
| Qdrant CPU / RAM limit | |
| Auth mode | off / email |
| k6 version | |
| k6 run host | |

## Nominal load definition

| Field | Value |
|---|---|
| NOMINAL_RPS used | |
| Source of this number | (prod access logs window / APM / seat count x rate -- name it) |
| Peak rate tested (2x) | |

## Scenario config

| Field | Value |
|---|---|
| Mode | SC05 (load) / SC06 (endurance) |
| RAMP_DURATION | |
| HOLD_NOMINAL_DURATION | |
| HOLD_PEAK_DURATION | |
| ENDURANCE_DURATION | |
| WRITE_RATIO / BROWSE_RATIO | |
| preAllocatedVUs / maxVUs | |

## Results

| Metric | Threshold | Observed | Pass/Fail |
|---|---|---|---|
| http_req_failed | < 1% | | |
| palazzo_find_duration p95 | < 1500 ms | | |
| palazzo_find_duration p99 | < 3000 ms | | |
| palazzo_errors rate | < 1% | | |
| checks pass rate | > 99% | | |
| palazzo_browse_duration p95 | (informational) | | |
| palazzo_stats_duration p95 | (informational) | | |
| palazzo_write_duration p95 | (informational) | | |
| palazzo_mcp_init_duration p95 | (informational) | | |
| Total iterations / requests | | | |
| Dropped iterations (k6) | 0 expected | | |

## Verdict

- SC05 (2x nominal, 15 min hold): PASS / FAIL -- why
- SC06 (24h endurance): PASS / FAIL -- why

## Memory curve (SC06 only)

How it was sampled (`kubectl top pod` / `ps` / `docker stats`, interval):

Attach or paste the RSS-over-time data/plot here. Call out:
- Steady-state RSS after warmup
- Any sawtooth (recycle-driven, `FASTEMBED_RECYCLE_RSS_MB`) vs. monotonic
  climb (leak)
- Peak RSS vs. the container/pod RAM limit

## Incidents

Anything that happened during the run: restarts, OOMKills, Qdrant
disconnects, k6 itself falling behind (dropped iterations), network blips.
One line each, with timestamp.

## Cleanup

- [ ] Ran `palace_delete_by_filter` dry_run against the tested instance,
      wing=loadtest -- count: ____
- [ ] Reviewed the count, matches expectation for this run
- [ ] Ran the real delete with matching `expected_count` -- OR dropped the
      throwaway collection entirely
- [ ] Confirmed `palace_find`/`GET /v1/stats` no longer shows the loadtest
      wing on the target instance
