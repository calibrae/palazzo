// palazzo load/endurance test — Jira Blueprint SC05 (2x nominal load)
// and SC06 (24h endurance).
//
// Exercises palazzo the way a fleet of MCP agents actually would: mostly
// semantic search (half via raw MCP tools/call, half via the GET /v1/find REST
// sibling), a slice of browse/stats look-ups, and a thin trickle of writes
// into a dedicated throwaway room so they can be purged afterwards.
//
// Run with k6 (>= 0.50): `k6 run loadtest/palazzo.js`. See loadtest/README.md
// for the full how-to and the cleanup procedure. Do NOT point this at a
// production palazzo without reading that file first.
//
// ---------------------------------------------------------------------------
// Env vars (all optional, sane defaults below):
//   BASE_URL                 target palazzo, e.g. http://127.0.0.1:6334
//   TOKEN                    bearer token, only needed when PALAZZO_AUTH=email
//   MODE                     smoke | load | endurance            (default: smoke)
//   NOMINAL_RPS              target *search* ops/sec at nominal load (default: 5)
//   WRITE_RATIO              fraction of iterations that are writes (default: 0.05)
//   BROWSE_RATIO             fraction that are browse/stats          (default: 0.10)
//   RAMP_DURATION            ramp time between stages               (default: 2m)
//   HOLD_NOMINAL_DURATION    SC05 hold at 1x before ramping to 2x    (default: 5m)
//   HOLD_PEAK_DURATION       SC05 hold at 2x nominal                 (default: 15m)
//   ENDURANCE_DURATION       SC06 hold at nominal                    (default: 24h)
//   PRE_ALLOCATED_VUS        k6 ramping-arrival-rate preAllocatedVUs (default: auto)
//   MAX_VUS                  k6 ramping-arrival-rate maxVUs          (default: auto)
//   FIND_P95_MS / FIND_P99_MS  find latency thresholds (ms)          (default: 1500 / 3000)
//   HTTP_FAIL_RATE           max acceptable http_req_failed rate     (default: 0.01)
// ---------------------------------------------------------------------------

import http from 'k6/http';
import { check } from 'k6';
import { Trend, Rate } from 'k6/metrics';

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

const BASE_URL = (__ENV.BASE_URL || 'http://127.0.0.1:6334').replace(/\/+$/, '');
const TOKEN = __ENV.TOKEN || '';
const MODE = __ENV.MODE || 'smoke';

const NOMINAL_RPS = parseFloat(__ENV.NOMINAL_RPS || '5');
const WRITE_RATIO = parseFloat(__ENV.WRITE_RATIO || '0.05');
const BROWSE_RATIO = parseFloat(__ENV.BROWSE_RATIO || '0.10');
const SEARCH_RATIO = Math.max(0, 1 - WRITE_RATIO - BROWSE_RATIO); // ~0.85 by default

// NOMINAL_RPS is specified as *search* ops/sec. Searches are only
// SEARCH_RATIO of all iterations (the rest are browse/stats/writes), so the
// iteration arrival rate needs to be scaled up to hit that search rate.
// k6 wants integer stage targets (a float like 5.88 fails to parse at startup).
const ARRIVAL_RATE_NOMINAL = Math.max(1, Math.round(NOMINAL_RPS / SEARCH_RATIO));
const ARRIVAL_RATE_PEAK = ARRIVAL_RATE_NOMINAL * 2;

const RAMP_DURATION = __ENV.RAMP_DURATION || '2m';
const HOLD_NOMINAL_DURATION = __ENV.HOLD_NOMINAL_DURATION || '5m';
const HOLD_PEAK_DURATION = __ENV.HOLD_PEAK_DURATION || '15m';
const ENDURANCE_DURATION = __ENV.ENDURANCE_DURATION || '24h';

const FIND_P95_MS = parseInt(__ENV.FIND_P95_MS || '1500', 10);
const FIND_P99_MS = parseInt(__ENV.FIND_P99_MS || '3000', 10);
const HTTP_FAIL_RATE = parseFloat(__ENV.HTTP_FAIL_RATE || '0.01');

// Rough VU sizing: assume worst-case ~2s per request (cold search / slow MCP
// round trip under load) and keep a healthy buffer. Override via env if the
// auto numbers under- or over-allocate for your target.
function autoVus(peakRate) {
  return Math.max(10, Math.ceil(peakRate * 4));
}
const PRE_ALLOCATED_VUS = parseInt(
  __ENV.PRE_ALLOCATED_VUS || String(autoVus(ARRIVAL_RATE_PEAK)),
  10,
);
const MAX_VUS = parseInt(__ENV.MAX_VUS || String(PRE_ALLOCATED_VUS * 3), 10);

// Test data is isolated under this wing/room so it can be found and purged
// in one filter. Never reuse these for anything real.
const LOADTEST_WING = 'loadtest';
const LOADTEST_ROOM = 'loadtest';
const LOADTEST_HALL = 'facts';
const LOADTEST_CATEGORY = 'loadtest';

// Small, generic FR+EN query mix — no personal or customer data.
const QUERIES = [
  'deployment pipeline configuration',
  'comment configurer le token vault',
  'qdrant collection backup procedure',
  'self-hosted runner registration steps',
  'quel est le statut du projet en cours',
  'memory palace schema fields explained',
  'how to restart the MCP server safely',
  'procédure de sauvegarde quotidienne',
  'nginx reverse proxy configuration',
  'mise à jour de la configuration réseau',
  'service token rotation policy',
  "comment fonctionne l'authentification OAuth",
  'incident response runbook steps',
  'résumé de la réunion hebdomadaire',
  'database connection pooling best practices',
  'palace find recency boost explained',
  'comment purger les anciennes données',
  'systemd service hardening checklist',
];

function randomItem(arr) {
  return arr[Math.floor(Math.random * arr.length)];
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

const findTrend = new Trend('palazzo_find_duration', true);
const browseTrend = new Trend('palazzo_browse_duration', true);
const statsTrend = new Trend('palazzo_stats_duration', true);
const writeTrend = new Trend('palazzo_write_duration', true);
const mcpInitTrend = new Trend('palazzo_mcp_init_duration', true);
const errorRate = new Rate('palazzo_errors');

// ---------------------------------------------------------------------------
// Scenario / threshold config
// ---------------------------------------------------------------------------

function buildScenario {
  if (MODE === 'smoke') {
    return {
      executor: 'constant-vus',
      vus: 1,
      duration: '1m',
    };
  }

  if (MODE === 'endurance') {
    return {
      executor: 'ramping-arrival-rate',
      startRate: 0,
      timeUnit: '1s',
      preAllocatedVUs: PRE_ALLOCATED_VUS,
      maxVUs: MAX_VUS,
      stages: [
        { target: ARRIVAL_RATE_NOMINAL, duration: RAMP_DURATION },
        { target: ARRIVAL_RATE_NOMINAL, duration: ENDURANCE_DURATION },
      ],
    };
  }

  // 'load' — SC05: ramp to nominal, hold, ramp to 2x nominal, hold 15 min.
  return {
    executor: 'ramping-arrival-rate',
    startRate: 0,
    timeUnit: '1s',
    preAllocatedVUs: PRE_ALLOCATED_VUS,
    maxVUs: MAX_VUS,
    stages: [
      { target: ARRIVAL_RATE_NOMINAL, duration: RAMP_DURATION },
      { target: ARRIVAL_RATE_NOMINAL, duration: HOLD_NOMINAL_DURATION },
      { target: ARRIVAL_RATE_PEAK, duration: RAMP_DURATION },
      { target: ARRIVAL_RATE_PEAK, duration: HOLD_PEAK_DURATION },
    ],
  };
}

export const options = {
  scenarios: {
    palazzo: Object.assign({ exec: 'default' }, buildScenario),
  },
  thresholds: {
    http_req_failed: [`rate<${HTTP_FAIL_RATE}`],
    palazzo_find_duration: [`p(95)<${FIND_P95_MS}`, `p(99)<${FIND_P99_MS}`],
    palazzo_errors: ['rate<0.01'],
    checks: ['rate>0.99'],
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max', 'count'],
};

// ---------------------------------------------------------------------------
// HTTP / MCP helpers
// ---------------------------------------------------------------------------

function authHeaders(extra) {
  const h = Object.assign({}, extra);
  if (TOKEN) h['Authorization'] = `Bearer ${TOKEN}`;
  return h;
}

function mcpHeaders(sessionId, extra) {
  const h = authHeaders(
    Object.assign(
      {
        'Content-Type': 'application/json',
        Accept: 'application/json, text/event-stream',
      },
      extra,
    ),
  );
  if (sessionId) h['Mcp-Session-Id'] = sessionId;
  return h;
}

// Case-insensitive response header lookup — k6/the server may vary casing.
function getRespHeader(res, name) {
  const lname = name.toLowerCase;
  const hdrs = res.headers || {};
  for (const k of Object.keys(hdrs)) {
    if (k.toLowerCase === lname) return hdrs[k];
  }
  return undefined;
}

// MCP Streamable HTTP responses are either a plain JSON-RPC object
// (Content-Type: application/json) or an SSE stream of JSON-RPC messages
// (Content-Type: text/event-stream, lines prefixed `data: `). Parse either.
function parseMcpBody(res) {
  const ct = (getRespHeader(res, 'Content-Type') || '').toLowerCase;
  if (ct.indexOf('text/event-stream') !== -1) {
    let lastData = null;
    const lines = (res.body || '').split('\n');
    for (const line of lines) {
      if (line.indexOf('data:') === 0) {
        lastData = line.slice(5).trim;
      }
    }
    if (!lastData) return null;
    try {
      return JSON.parse(lastData);
    } catch (e) {
      return null;
    }
  }
  try {
    return JSON.parse(res.body);
  } catch (e) {
    return null;
  }
}

// Per-VU state. k6 runs each VU in its own JS runtime instance, so these
// module-level variables are effectively per-VU (persist across that VU's
// iterations, never shared with other VUs) — the standard k6 session-reuse
// pattern.
let mcpSessionId = null;
// Stateless servers (default since v0.19.1) issue no Mcp-Session-Id, so "ready"
// cannot be inferred from the id: track initialize success separately.
let mcpReady = false;
let mcpNextId = 1;

function mcpInitialize {
  const url = `${BASE_URL}/mcp`;
  const initBody = JSON.stringify({
    jsonrpc: '2.0',
    id: mcpNextId++,
    method: 'initialize',
    params: {
      protocolVersion: '2025-06-18',
      capabilities: {},
      clientInfo: { name: 'palazzo-k6-loadtest', version: '1.0.0' },
    },
  });

  const res = http.post(url, initBody, {
    headers: mcpHeaders(null),
    tags: { operation: 'mcp_init' },
  });
  mcpInitTrend.add(res.timings.duration);

  const parsed = parseMcpBody(res);
  const sid = getRespHeader(res, 'Mcp-Session-Id');
  const ok = check(res, {
    'mcp initialize 200': (r) => r.status === 200,
    'mcp initialize has result':  => !!(parsed && parsed.result), // session id optional (absent in stateless mode)
  });
  errorRate.add(ok ? 0 : 1);
  if (!ok) return null;
  mcpReady = true;

  // Required follow-up notification; it's a notification (no `id`), server
  // replies 202 with an empty body — fire and forget.
  http.post(
    url,
    JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
    { headers: mcpHeaders(sid), tags: { operation: 'mcp_init' } },
  );

  return sid;
}

function ensureMcpSession {
  if (!mcpReady) {
    mcpSessionId = mcpInitialize || null;
  }
  return mcpReady;
}

// A 404 on an authenticated-session call means the server restarted (or this
// VU's session was never valid) — per palazzo's own guidance, drop it and
// reinitialize on the next call.
function dropSessionOn404(res) {
  if (res.status === 404) {
    mcpSessionId = null;
    mcpReady = false;
  }
}

function mcpToolCall(sessionId, toolName, args, operationTag) {
  const url = `${BASE_URL}/mcp`;
  const body = JSON.stringify({
    jsonrpc: '2.0',
    id: mcpNextId++,
    method: 'tools/call',
    params: { name: toolName, arguments: args },
  });
  return http.post(url, body, {
    headers: mcpHeaders(sessionId),
    tags: { operation: operationTag },
  });
}

// Extracts the JSON payload a palace_* tool returned (it comes back as
// result.content[0].text, a JSON string) from a parsed JSON-RPC response.
function toolResultJson(parsed) {
  try {
    const text = parsed.result.content[0].text;
    return JSON.parse(text);
  } catch (e) {
    return null;
  }
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

function httpFind(query) {
  const url = `${BASE_URL}/v1/find?query=${encodeURIComponent(query)}&limit=5`;
  const res = http.get(url, { headers: authHeaders({}), tags: { operation: 'find_http' } });
  findTrend.add(res.timings.duration, { transport: 'http' });

  const ok = check(res, {
    'GET /v1/find 200': (r) => r.status === 200,
    'GET /v1/find returns an array': (r) => {
      try {
        return (function (j) { return Array.isArray(j) || (j && Array.isArray(j.hits)); })(JSON.parse(r.body));
      } catch (e) {
        return false;
      }
    },
  });
  errorRate.add(ok ? 0 : 1);
}

function mcpFind(sessionId, query) {
  const res = mcpToolCall(sessionId, 'palace_find', { query, limit: 5 }, 'find_mcp');
  findTrend.add(res.timings.duration, { transport: 'mcp' });
  dropSessionOn404(res);

  const ok = check(res, {
    'mcp palace_find 200': (r) => r.status === 200,
    'mcp palace_find shape': (r) => {
      const parsed = parseMcpBody(r);
      if (!parsed || !parsed.result || !parsed.result.content) return false;
      const data = toolResultJson(parsed);
      return Array.isArray(data) || (data && Array.isArray(data.hits));
    },
  });
  errorRate.add(ok ? 0 : 1);
}

function doSearch(ready, query) {
  // Half MCP, half HTTP — falls back to HTTP if this VU has no live MCP
  // session (e.g. the initial handshake failed).
  if (ready && Math.random < 0.5) {
    mcpFind(mcpSessionId, query);
  } else {
    httpFind(query);
  }
}

function httpStats {
  const res = http.get(`${BASE_URL}/v1/stats`, {
    headers: authHeaders({}),
    tags: { operation: 'stats_http' },
  });
  statsTrend.add(res.timings.duration);
  const ok = check(res, {
    'GET /v1/stats 200': (r) => r.status === 200,
    'GET /v1/stats shape': (r) => {
      try {
        const j = JSON.parse(r.body);
        return typeof j.total === 'number' && typeof j.collection === 'string';
      } catch (e) {
        return false;
      }
    },
  });
  errorRate.add(ok ? 0 : 1);
}

function mcpBrowse(sessionId) {
  const res = mcpToolCall(sessionId, 'palace_browse', { limit: 10 }, 'browse_mcp');
  browseTrend.add(res.timings.duration);
  dropSessionOn404(res);
  const ok = check(res, {
    'mcp palace_browse 200': (r) => r.status === 200,
    'mcp palace_browse shape': (r) => {
      const parsed = parseMcpBody(r);
      if (!parsed || !parsed.result) return false;
      return toolResultJson(parsed) !== null;
    },
  });
  errorRate.add(ok ? 0 : 1);
}

function doBrowseOrStats(ready) {
  if (ready && Math.random < 0.5) {
    mcpBrowse(mcpSessionId);
  } else {
    httpStats;
  }
}

function doWrite(ready, vu, iter) {
  const sessionId = mcpSessionId;
  if (!ready) {
    // No MCP session available — skip rather than fail the iteration; writes
    // only go through palace_store (MCP), there's no plain-HTTP single-store.
    return;
  }
  const text =
    `k6 loadtest synthetic memory — VU ${vu} iter ${iter} @ ${new Date.toISOString}. ` +
    'Generic placeholder content, no personal or customer data. Safe to purge ' +
    `(filter: wing=${LOADTEST_WING}).`;
  const res = mcpToolCall(
    sessionId,
    'palace_store',
    {
      text,
      category: LOADTEST_CATEGORY,
      wing: LOADTEST_WING,
      room: LOADTEST_ROOM,
      hall: LOADTEST_HALL,
      session: `k6-loadtest-vu${vu}`,
    },
    'write_mcp',
  );
  writeTrend.add(res.timings.duration);
  dropSessionOn404(res);
  const ok = check(res, {
    'mcp palace_store 200': (r) => r.status === 200,
    'mcp palace_store has id': (r) => {
      const parsed = parseMcpBody(r);
      const data = parsed && toolResultJson(parsed);
      return !!(data && (data.id || data.duplicate_of));
    },
  });
  errorRate.add(ok ? 0 : 1);
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

export function setup {
  const res = http.get(`${BASE_URL}/health/ready`);
  if (res.status !== 200) {
    console.warn(
      `WARNING: GET /health/ready returned ${res.status} — palazzo may not be ` +
        'ready (Qdrant unreachable?). Continuing anyway; expect elevated error rates.',
    );
  }
  console.log(
    `palazzo loadtest starting: mode=${MODE} base_url=${BASE_URL} ` +
      `nominal_rps(search)=${NOMINAL_RPS} arrival_rate_nominal=${ARRIVAL_RATE_NOMINAL.toFixed(2)}/s ` +
      `search_ratio=${SEARCH_RATIO.toFixed(2)} browse_ratio=${BROWSE_RATIO} write_ratio=${WRITE_RATIO}`,
  );
}

export default function  {
  const sessionId = ensureMcpSession; // boolean: MCP ready
  const r = Math.random;

  if (r < SEARCH_RATIO) {
    doSearch(sessionId, randomItem(QUERIES));
  } else if (r < SEARCH_RATIO + BROWSE_RATIO) {
    doBrowseOrStats(sessionId);
  } else {
    doWrite(sessionId, __VU, __ITER);
  }
}

export function teardown {
  console.log(
    'palazzo loadtest finished. Writes were filed under ' +
      `wing="${LOADTEST_WING}" room="${LOADTEST_ROOM}" — this script does NOT ` +
      'delete them. Run the cleanup procedure in loadtest/README.md ' +
      '(palace_delete_by_filter with dry_run:true first) by hand, and never ' +
      'against a production palace without reviewing the dry-run count.',
  );
}
