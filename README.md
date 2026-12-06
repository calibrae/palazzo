<p align="center">
  <img src=".assets/hero.png" alt="palazzo" width="100%">
</p>

<h1 align="center">
  <img src=".assets/logo.png" alt="" width="64" align="middle">
  &nbsp;palazzo
</h1>

<p align="center">
  Canonical upstream: <a href="https://github.com/calibrae/palazzo"><strong>github.com/calibrae/palazzo</strong></a>
</p>

> [!WARNING]
> **Auth is off and TLS is absent by default.** With `PALAZZO_AUTH=off`, anyone who can reach the HTTP port can read, store, supersede, and **hard-delete** anything in the palace. Bind to `127.0.0.1` (the default) for single-user setups; before exposing the port off-host, enable `PALAZZO_AUTH=email` or `PALAZZO_AUTH=oidc` (see [Authentication](#authentication-optional) and [OIDC](#oidc-palazzo_authoidc)) **and** put it behind a TLS-terminating reverse proxy. Even with auth on, every authenticated user reads the whole palace. `PALAZZO_ALLOWED_HOSTS` is a DNS-rebinding guard, *not* auth.

MCP server exposing a Qdrant-backed memory palace — typed wings, rooms, and halls instead of a generic blob store.

A Rust daemon. Stdio or Streamable HTTP. No web UI, optional auth, no drama.

## What it is

A single-binary Rust MCP server that:

- Speaks MCP over **stdio** (run locally) or **Streamable HTTP** (run as a service for a team or a homelab)
- Embeds text via one of two backends — local ONNX (`fastembed-rs`, fully self-contained) or a remote Ollama (`nomic-embed-text`). Either way: 768-dim, same vector space.
- Stores and retrieves points in [Qdrant](https://qdrant.tech/) (**≥ 1.10**: search uses the Query API, `POST /points/query`; tested up to 1.20) with a **structured palace schema** (wing → room → hall) and **temporal validity** (`valid_until` / `superseded_by`) so the palace is a journal, not a snapshot
- Detects near-duplicates before writing (cosine ≥ 0.95 + exact text match)
- Keeps an append-only JSONL write-ahead log for every mutation

It is intentionally opinionated. If you want a generic `(text, metadata)` store, use [`qdrant/mcp-server-qdrant`](https://github.com/qdrant/mcp-server-qdrant) — this project starts from that interface and replaces the untyped metadata with a structured palace schema (free-text `wing` / `room` / `hall` / `category` labels, validated and indexed).

## Inspiration and prior art

- [`qdrant/mcp-server-qdrant`](https://github.com/qdrant/mcp-server-qdrant) — the official Qdrant MCP server (Python, FastMCP). palazzo borrows its `store` / `find` tool shape, collection configuration, and filter-wrapping pattern.
- [`MemPalace/mempalace`](https://github.com/MemPalace/mempalace) — the wing / room / drawer terminology and the read-tool set (`status`, `taxonomy`, `check_duplicate`) are lifted from MemPalace's 29-tool MCP server. If you want a full palace with an agentic knowledge graph, cross-wing tunnels, and 96.6% R@5 retrieval on LongMemEval, go use MemPalace directly. palazzo is the minimum-viable single-user flavour of the same idea, Rust-native, Qdrant-backed.

Neither upstream is vendored. Both are linked above; please follow and star their work.

## Tools

| Tool | What it does |
|---|---|
| `palace_store` | File a verbatim memory into a wing/room/hall. Accepts an optional `event_time` (the original event time, e.g. an email's Date header) alongside the always-write-time `timestamp`. Returns a new point ID or the existing one on near-duplicate. |
| `palace_find` | Semantic search. Optional typed filters: `wing`, `category`, `room`, `hall`, `version` (exact match on `meta.version`), `since`, `until`, `time_field`, `recency_half_life_days`. `widen_on_miss` adds unfiltered hits (`outside_filter: true`) when a filtered search finds nothing good. **Hybrid search:** pass `keywords` (up to 8 exact tokens) or `hybrid=true` to also require/boost a full-text match on `text`, fused with the vector search via Qdrant RRF — see [Hybrid keyword + vector search](#hybrid-keyword--vector-search). **Per-call include-any / exclude:** `wing_any`/`category_any`/`room_any`/`hall_any` and `exclude_wing`/`exclude_category`/`exclude_room`/`exclude_hall` — see [Include-any / exclude filters](#include-any--exclude-filters). |
| `palace_browse` | List memories by filter only (no query, no embedding), newest first: a room's current state. 300-character previews unless `full`. Same `_any`/`exclude_*` list filters as `palace_find` (no relevance scoring, so no `excluded` counts). |
| `palace_recall` | Fetch by explicit IDs. Cheap — no embedding. |
| `palace_status` | Total point count plus facet breakdown by wing, hall, category. |
| `palace_taxonomy` | Flat facet dump of wing / room / hall / category counts. `with_last_write` adds each room's newest write date. |
| `palace_check_duplicate` | Probe whether candidate text already exists above the 0.95 cosine threshold. |
| `palace_supersede` | Replace one or more existing memories with a corrected version. Marks the old points with `valid_until`, `superseded_by`, `superseded_reason`; default `palace_find` hides them. |
| `palace_delete` | **DESTRUCTIVE — hard-delete by ID.** Requires explicit operator approval; both `confirm: true` and a `reason` are required and WAL-logged before the Qdrant call. Use for PII scrubs / garbage / mistakes only — prefer `palace_supersede` for fact corrections. Vectors are NOT recoverable. Cap: 100 IDs per call. |
| `palace_delete_by_filter` | **MASS-DESTRUCTIVE — hard-delete every point matching a filter** (wing / category / room / hall / since / until). Required `confirm: true` + `reason`. Two-step flow: `dry_run: true` to learn the count, then real call with `expected_count` matching exactly. Cap: 1000 per call. WAL-logs every deletion. |
| `palace_retag` | Re-file memories by filter — change `wing`/`room`/`hall`/`category`, payload only, vectors untouched (search quality unaffected). Required: a filter (wing/room/hall/category/author, at least one), at least one `set_wing`/`set_room`/`set_hall`/`set_category`, and a `reason`. `dry_run` has no default — `true` first returns `{matched, sample, would_set}`; `false` executes. Applies to current AND superseded points, so a correction's history moves with it. Reversible: every batch is WAL-logged with the previous wing/room/hall/category of every point before the write. Cap: `limit` (default 10,000, max 50,000) matching points per call. |
| `palace_store_batch` | Bulk-ingest up to 256 memories in one call. Embeds the whole batch in one ONNX/Ollama inference pass and bulk-upserts to Qdrant in one HTTP call (~3-5× faster than N single-item calls). Per-item dedup against the live palace; result returns per-item status, IDs, and dedup hits. Designed for migrations and bulk imports. |
| `palace_gain` | Token-savings report. Aggregates the per-tool gain log and returns a `Summary` of how many tokens of agent context this server saved versus a hand-coded SSH+curl+jq equivalent. Optional `since` (RFC3339) and `include_text` flags. |
| `palace_store_image` | _(opt-in, `PALAZZO_VISION=1`)_ File an **image memory** into the separate image collection: base64 image, required `source` reference, wing/room/hall/category, optional caption and `event_time`. Stores the vector and metadata, never the bytes. Identical images (SHA-256) return the existing ID. Prefer `POST /images` for anything bigger than a small screenshot. |
| `palace_find_images` | _(opt-in)_ Search image memories by **text description**, ranked only against images. Same filters as `palace_find` (`wing` / `category` / `room` / `hall` / `author` / `since` / `until` / `time_field`). |
| `palace_delete_images` | _(opt-in)_ **DESTRUCTIVE.** Hard-delete image memories by ID, with the same `confirm` + `reason` + WAL-before-delete rules as `palace_delete`. Cap: 100 IDs per call. |

Input caps: 32 KB per text body, 100 IDs per recall batch, 1–20 results per find.

### Temporal filtering on `palace_find`

- `since` / `until` — inclusive RFC3339 second-precision UTC timestamps (e.g. `2026-04-01T00:00:00Z`). Filter memories by `time_field` (see below). Bad format is rejected with an explicit error.
- `time_field` — which timestamp `since`/`until` and `recency_half_life_days` operate on: `"timestamp"` (default — when the memory was written) or `"event_time"` (when the underlying event actually happened, e.g. an email's Date header). Omit for today's default behavior; any other value is rejected. Under `time_field="event_time"`, a `since`/`until` range naturally excludes points with no `event_time` set (Qdrant range conditions only match points that have the key), and such points get no recency boost.
- `recency_half_life_days` (f64) — opt-in recency bias. When set, palazzo fetches up to 4× the requested limit from Qdrant (capped at 80), re-ranks each hit by `score × exp(-age_days / half_life)` against `time_field`, then returns the top `limit`. Omit or pass `0` for pure cosine. Typical values: `30` (aggressive), `90` (moderate), `365` (gentle — a year-old memory gets half its raw score).

These knobs work alongside the wing/category/room/hall filters — they compose.

### Hybrid keyword + vector search

Pure cosine search can lose an exact token — an Oracle error code, a batch job name, a table name — to a looser but semantically-similar match. `palace_find` / `GET /find` support opt-in hybrid search to fix that:

- `keywords` — up to 8 exact tokens (trimmed, non-empty, ≤64 bytes each). Each keyword is matched against a full-text index on `text` (word tokenizer, lowercased, 2–40 char tokens); Qdrant's Query API fuses a plain dense (vector) prefetch with a dense-plus-keyword-filtered prefetch via **RRF** (Reciprocal Rank Fusion). Setting `keywords` always enables hybrid search, regardless of `hybrid`.
- `hybrid: true` — auto-extracts keywords from `query` instead of requiring an explicit list: tokens containing a digit or `_` (error codes, table/batch names like `ORA-01438`, `BZARC001`, `INDI_INDIVI`), ALL-CAPS tokens of 4+ letters, and `"quoted phrases"`. Hybrid search only actually runs if at least one keyword was found — an ordinary query (no such tokens) falls back to plain vector search at no extra cost.
- `PALAZZO_HYBRID_AUTO=1` — instance default: run the same auto-extraction whenever the caller passed neither `keywords` nor `hybrid`, again only running hybrid if a keyword was found. Off by default, so existing deployments (e.g. NXP) see no behaviour change until the operator opts in.

**Score semantics.** Once hybrid search actually runs, `score` on returned hits is Qdrant's RRF fusion score — rank-based (`1/(k+rank)` summed per contributing prefetch), not cosine. It has no absolute scale and is only meaningful compared within one response. Two consequences: `min_score` (a cosine threshold) is **not applied** when hybrid ran, and `widen_on_miss`'s "best hit below `PALAZZO_FIND_WIDEN_MIN_SCORE`" check is skipped too — `widen_on_miss` still widens on a genuinely empty result either way. `recency_half_life_days` keeps working as-is: it re-ranks whatever `score` is present (RRF or cosine) by the same age-decay multiplier.

**Additive by construction.** Each prefetch pulls `max(limit*4, 20)` candidates before fusion; the plain-dense prefetch always contributes its own ranked candidates, so a keyword that matches nothing just means the keyword-filtered prefetch contributes zero extra points — RRF fusion against an empty second list preserves the first list's rank order. Hybrid search never returns fewer or materially worse-ranked hits than plain dense search would at the same candidate depth.

```
curl 'http://palazzo-host:6334/v1/find?query=le%20traitement%20plante%20avec%20ORA-01438&hybrid=true'
curl 'http://palazzo-host:6334/v1/find?query=recherche%20phon%C3%A9tique&keywords=phon%C3%A9tique'
```

### Include-any / exclude filters

The singular `wing`/`category`/`room`/`hall` filters are exact-match-one. For "any of these" or "none of these" scopes without a standing server-side exclusion, `palace_find` (and `palace_browse`) also accept:

- `wing_any`, `category_any`, `room_any`, `hall_any` — match ANY of up to 16 values (OR, via Qdrant `match: {any: [...]}`). AND'd with the singular filter on the same field when both are given. Each value is validated like a tag (trimmed, non-empty, ≤64 bytes).
- `exclude_wing`, `exclude_category`, `exclude_room`, `exclude_hall` — exclude hits matching ANY of up to 16 values (`must_not`, same validation). An exclusion is an explicit wish, not a narrowing guess: `widen_on_miss`'s unfiltered re-search still honors every `exclude_*`, while it drops the singular and `_any` includes.

Typical pattern: "how does X work" reads better pointed at docs than tickets — `category_any: ["domain-lore", "technical"]` or `exclude_wing: ["support"]`, whichever scope is easier to name. "Has this happened before" usually means tickets, so the opposite.

**`excluded` (compact format only).** When a call sets any `exclude_*` filter, the compact `palace_find`/`GET /find` response adds `excluded: {"<field>:<value>": n}` — how many hits each excluded value actually removed from the top-`limit`. It costs exactly one extra Qdrant query per call: the same search re-run with the excludes turned into an inclusion scope (`should` instead of `must_not`) at `limit` results, bucketed per excluded value from the returned payloads. In plain (non-hybrid) mode, a hit only counts if its score (after the same recency decay as the primary hits) is at or above the lowest score among the primary hits — i.e. it would genuinely have displaced something; if the primary search didn't fill `limit`, nothing was crowded out, so every excluded-scope hit counts. In hybrid mode, RRF fusion scores from the two separately-fused queries aren't comparable, so every excluded-scope hit returned (capped at `limit`) counts, same caveat as `min_score` elsewhere. Full format never gets this field — it stays a bare array.

`GET /find` (and `/{extra}/find`) accept all eight as repeated params (`wing_any=a&wing_any=b`) or one comma-separated value (`wing_any=a,b`), same convention as `keywords`.

### Original event time (`event_time`)

`timestamp` is always stamped when a memory is written and never repurposed. `palace_store`, `palace_store_batch`, and `POST /ingest` also accept an optional `event_time` — an RFC3339 second-precision UTC timestamp for when the underlying event actually happened (e.g. an email's Date header when ingesting a comms archive), independent of when it was filed into the palace. Omit it when there's no meaningful original time: nothing is written to the point's payload (Qdrant is schemaless per-point), so old memories and anything without `event_time` are simply absent the key — there is no backfill. Use `time_field="event_time"` on `palace_find`/`GET /find` to query and rerank by it instead of `timestamp`.

### Destructive operations

`palace_delete` and `palace_delete_by_filter` are the only tools that physically remove data. Both require `confirm: true` and a `reason`; every deletion is WAL-logged before the Qdrant call, but vectors are not recoverable from the WAL. Configure your MCP client to require human approval for both — in Claude Code, set them to ask each time via `~/.claude/settings.json` or project settings.

For known IDs, use `palace_delete` (cap 100/call). For filter-based deletions, use `palace_delete_by_filter` with the two-step pattern: first call with `dry_run: true` to learn the matched count and per-wing/per-hall breakdown; then call again with `dry_run: false` and `expected_count` set to the dry-run result. The mismatch check refuses if the filter changed between calls. Cap: 1000 matching points per call — for larger filters, split the range (via `since`/`until`) or use the Qdrant dashboard.

For any reversible change, use `palace_supersede` instead. To move memories into a different wing/room/hall/category without deleting or re-embedding them, use `palace_retag` — payload-only and reversible from the WAL (not in `WRITE_TOOLS`' destructive sense: nothing is removed, vectors are untouched).

### Temporal validity (`palace_supersede`)

Memories become wrong over time — infra gets renamed, services get rebuilt, decisions get reversed. `palace_supersede` lets you replace an old entry with a corrected one without losing the history:

- The new text is embedded and stored as a fresh point with `supersedes: [<old_id>, ...]`.
- Each old point gets marked with `valid_until = now`, `superseded_by = <new_id>`, and your free-text `reason`.
- Default `palace_find` excludes any point with a past `valid_until` — agents only see current truth. Pass `include_superseded: true` to surface the full timeline for archaeology.
- `palace_recall` always exposes `valid_until` / `superseded_by` / `superseded_reason` on the returned point, so you can tell current-from-stale at a glance.
- Every point carries `created_at` and `updated_at` (RFC 3339 UTC). Superseding a point moves its `updated_at`. Points written before v0.16 get them from `palazzo backfill-timestamps` (payload only, no re-embedding).

The palace becomes a journal, not a snapshot — every correction is an append, never a delete.

## Palace schema

Every point carries:

```
category:    free-text — conventionally person | career | technical | infrastructure | project-memory | vibe | project
wing:        free-text — conventionally projects | infrastructure | personal | career | vibe
room:        free-text (project or topic)
hall:        free-text — conventionally facts | events | decisions | discoveries | preferences
text:        the memory itself, verbatim
timestamp:   RFC3339 UTC — always write time, never repurposed
event_time:  optional RFC3339 UTC — the original event time (e.g. an email's Date
             header), when there is one; absent (no backfill) otherwise
session:     optional conversation identifier
source_file: optional MD path when imported
```

`category` / `wing` / `room` / `hall` are all free-text — the conventional values above are suggestions, not constraints; organise the palace however suits you. They are validated only for non-emptiness and a 64-byte length cap. IDs ≥ `1_000_000_000` are reserved for auto-generation (unix-millis). The palace `Payload` / `Memory` structs are defined in [`src/schema.rs`](src/schema.rs).

## Config

All via environment variables:

| Variable | Default | Notes |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant ≥ 1.10 |
| `QDRANT_API_KEY` | _(unset)_ | Qdrant API key, sent as the `api-key` header on every Qdrant request. Unset means no key, for a Qdrant without auth. The header is marked sensitive and never logged. |
| `PALAZZO_HNSW_EF` | _(unset)_ | HNSW search beam width sent to Qdrant as `params.hnsw_ef` (never below the request's limit). Unset means Qdrant's default. Raise it when a large cluster of near-identical points makes unfiltered finds miss better matches that a room/wing filter finds. Diagnose with `palazzo probe-find "<query>"` (recall of default and each `--ef` against exact search; ids/scores/rooms only). On a 264k-point palace with 255k short chat messages: default 13/20, `512` 14/20, `2048` 20/20 at ~0.2 s. |
| `PALAZZO_FIND_WIDEN` | _(off)_ | `1` makes `palace_find` widen on miss by default (callers can still pass `widen_on_miss`): a filtered find whose best hit is under `PALAZZO_FIND_WIDEN_MIN_SCORE` (default `0.5`) also searches without wing/room/hall/category and appends those hits marked `outside_filter: true`. |
| `PALAZZO_DISABLED_TOOLS` | _(unset)_ | Comma-separated MCP tool names removed from this instance, e.g. `palace_delete,palace_delete_by_filter` so no MCP client can hard-delete. Calls to a removed tool fail with "tool not found". |
| `PALAZZO_WAL_REDACT` | _(off)_ | `1` writes memory content in the WAL audit log (`text`, `text_preview`, `query`, `caption`, `meta` values) as `{"sha256","chars"}` instead of clear text. Who, what, ids, when and the reason stay readable. Use it wherever stored memories may contain personal data. |
| `PALAZZO_COMPACT` | _(off)_ | `1` makes `palace_find` / `GET /find` return compact hits by default (`{hits:[{id, score, room, hall, date, text}], dropped?}`, with text as a ~400-char query-centred snippet), and stops write tools echoing the stored text. Callers override per call with `format=full` or `format=compact`. About −73% bytes per find. |
| `PALAZZO_EXTRA_COLLECTIONS` | _(unset)_ | `name=collection[:ro],…`: serve extra existing collections under `/<name>/mcp`, `/<name>/v1/find`, `/<name>/v1/stats`, each gated by service tokens with `aud` = that collection (see *Extra collections*). |
| `PALAZZO_FIND_MIN_SCORE` | _(unset)_ | Default `min_score` for finds: hits under this raw cosine are dropped (counted in compact output as `dropped`). Not applied once hybrid search actually ran (RRF scores aren't cosine-comparable). |
| `PALAZZO_HYBRID_AUTO` | _(off)_ | `1` auto-extracts hybrid-search keywords from the query (see [Hybrid keyword + vector search](#hybrid-keyword--vector-search)) whenever a `palace_find`/`GET /find` caller passed neither `keywords` nor `hybrid`; hybrid search still only runs if extraction actually found a keyword. |
| `PALAZZO_SERVICE_PUBKEYS` | _(build: `service-trust.pub`)_ | Trusted Ed25519 public keys (base64, comma-separated) for `/docs` service tokens. Overrides the baked-in list; empty = none (API off). |
| `PALAZZO_SERVICE_REVOKED_FILE` | `/var/lib/palazzo/service-revoked.txt` | Revoked service-token jtis, written by `POST /v1/admin/service-tokens/revoke`. |
| `COLLECTION` | `claude-memory` | |
| `PALAZZO_WAL` | `~/.palazzo/wal.jsonl` | |
| `PALAZZO_BIND` | `127.0.0.1:6334` | only used by `serve` |
| `PALAZZO_ALLOWED_HOSTS` | `localhost,127.0.0.1,::1` | DNS-rebinding guard for `serve`; set to `*` to disable |
| `OLLAMA_URL` | `http://localhost:11434` | only read by the `ollama` backend |
| `OLLAMA_MODEL` | `nomic-embed-text` | only read by the `ollama` backend |
| `FASTEMBED_CACHE_DIR` | `~/.cache/fastembed` | only used by the `fastembed` backend |
| `PALAZZO_USAGE_LOG` | `/var/lib/palazzo/usage.jsonl` | append-only JSONL backing `palace_gain` |
| `PALAZZO_GAIN_ENABLED` | `1` | set to `0`/`false`/`no`/`off` to disable per-call recording |
| `PALAZZO_MAX_INGEST_BYTES` | `67108864` (64 MiB) | body cap for `POST /ingest` (32 KB/item still enforced) |
| `PALAZZO_VISION` | _(off)_ | `1` enables image support: `POST /v1/image-embeddings`, image memories (`palace_*_image` tools, `POST /images`) and makes `palazzo warm` fetch the vision model |
| `PALAZZO_IMAGE_COLLECTION` | `<COLLECTION>-images` | Qdrant collection for image memories (only with `PALAZZO_VISION=1`) |
| `PALAZZO_LEGACY_SESSION_MODE` | `false` | Streamable HTTP sessions. Default is stateless: no session id, any request on any replica, no `Session not found` after a restart; `GET /mcp` answers 405. `true` restores in-memory sessions for legacy clients that need a standalone `GET /mcp` SSE stream. |
| `PALAZZO_AUTH` | `off` | `off` = no auth; `email` = built-in OAuth 2.1 server + per-write email attribution; `oidc` = validate JWT access tokens from an external OIDC provider (see [Authentication](#authentication-optional) and [OIDC](#oidc-palazzo_authoidc)) |
| `PALAZZO_AUTH_SIGNING_KEY` | — | required when `PALAZZO_AUTH=email`; ≥ 16 bytes (e.g. `openssl rand -base64 48`). Rotating it invalidates every live token |
| `PALAZZO_AUTH_ISSUER` | _(derived from request)_ | public base URL used in OAuth discovery metadata, when behind a reverse proxy |
| `PALAZZO_ALLOWED_EMAIL_DOMAINS` | _(empty = any)_ | comma-separated; logins outside these domains are rejected |
| `PALAZZO_ACCESS_TTL_SECS` | `3600` | OAuth access-token lifetime |
| `PALAZZO_REFRESH_TTL_SECS` | `7776000` (90 d) | OAuth refresh-token lifetime |
| `PALAZZO_TOKEN_TTL_SECS` | `2592000` (30 d) | lifetime of static paste-tokens minted at `/whoami` |
| `PALAZZO_OIDC_ISSUER` | — | required when `PALAZZO_AUTH=oidc`; e.g. `https://kc.example/realms/adp`. Must exactly match the token's `iss` claim |
| `PALAZZO_OIDC_AUDIENCE` | — | required when `PALAZZO_AUTH=oidc`; accepted when the token's `aud` (string or array) contains this value |
| `PALAZZO_OIDC_ACCEPT_AZP` | _(off)_ | `1` also accepts `azp == PALAZZO_OIDC_AUDIENCE` — needed for IdPs (Keycloak by default) that put the real client in `azp` with `aud` fixed to something else (e.g. `account`) |
| `PALAZZO_OIDC_JWKS_URL` | _(discovered)_ | fixed JWKS URL; when unset, discovered once per refresh from `PALAZZO_OIDC_ISSUER`'s `/.well-known/openid-configuration` → `jwks_uri` |
| `PALAZZO_OIDC_USERNAME_CLAIM` | `preferred_username` | claim used for the attributed identity; falls back to `email`, then `sub`, if the configured/preferred claim is absent or empty |
| `PALAZZO_OIDC_LEEWAY_SECS` | `30` | clock-skew tolerance applied to `exp`/`nbf`/`iat` |
| `PALAZZO_LOG_FORMAT` | `text` | `json` switches logging to JSON lines. In `serve` mode, JSON goes to **stdout** (k8s log collectors expect that) — recommended for `serve` deployments. stdio MCP mode (no subcommand) always stays on stderr regardless of this setting, since stdout is the MCP transport. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | _(unset = off)_ | Set to an OTLP/HTTP collector URL (e.g. `http://localhost:4318`) to turn on OpenTelemetry trace export (any subcommand, including stdio). HTTP/protobuf transport, rustls — never tonic/grpc, never native-tls. |
| `OTEL_SERVICE_NAME` | `palazzo` | `service.name` resource attribute on exported spans |
| `RUST_LOG` | `palazzo=info` | |

Logging goes to **stderr** by default, and always in stdio MCP mode — stdout there is the MCP transport; anything written to it corrupts the JSON-RPC stream. `serve` mode with `PALAZZO_LOG_FORMAT=json` is the one case that logs to stdout instead (see the table above).

### Tracing

Every HTTP response carries a `traceparent` header (W3C Trace Context): echoed back when the request arrived with a valid one (`00-<32 hex trace id>-<16 hex parent id>-<2 hex flags>`), generated fresh otherwise. It's recorded on the request's tracing span, so `PALAZZO_LOG_FORMAT=json` log lines for that request carry it, and it's propagated (as a new child span id) to the Qdrant calls made while handling the request. None of this needs OpenTelemetry — it works whether or not `OTEL_EXPORTER_OTLP_ENDPOINT` is set. When it is, the same trace id is also used as the parent of the exported OTel span, so a trace collected by a collector lines up with the W3C header seen at the edge. When `PALAZZO_AUTH=email` is on, an authenticated request's span also carries `preferred_username` (the attributed email).

On startup, palazzo creates keyword payload indexes on `wing`, `category`, `room`, `hall` if they're missing. Idempotent; required for the facet-based tools. Adding indexes to an existing collection is non-destructive — Qdrant builds them in place and existing points stay.

## Embedding backends

palazzo ships two backends behind mutually-exclusive cargo features. Pick one at build time.

| Feature | How it embeds | When to use |
|---|---|---|
| `fastembed` (default) | Local ONNX inference of `nomic-embed-text-v1.5-Q` (INT8 dynamic-quantised) via [`fastembed-rs`](https://github.com/Anush008/fastembed-rs) | You want palazzo fully self-contained — zero external services. Single binary (glibc ≥ 2.38 + libstdc++), ~110 MB one-time model download into `FASTEMBED_CACHE_DIR`, ~1 GB resident. **This is what every deployed palazzo runs.** |
| `ollama` | HTTP calls to an Ollama server running `nomic-embed-text` | You already run Ollama on your LAN and prefer a tiny no-native-deps binary. Useful for dev rigs that don't want to pay the model-download / RSS cost. |

Select the variant via cargo features (release archives publish both per-platform):

```
cargo build --release                                          # fastembed (default)
cargo build --release --no-default-features --features ollama
```

Both backends produce 768-dim vectors in the **same vector space** (nomic-embed-text-v1.5 architecture). Existing points embedded with one backend stay searchable with the other — including across the f32 → INT8-quantised swap that landed in v0.5.1. Expect ~0.98–0.99 cosine on the same text between any two precision combos, which is below the noise floor of typical palace queries.

## Build

```
cargo build --release
```

Release profile is LTO-thin, single codegen unit, stripped. Binary ~28 MB with `fastembed` (default — static ONNX runtime included), ~8 MB with `ollama`. Resident memory at idle: ~1 GB (fastembed, model loaded) or ~30 MB (ollama).

## Running

palazzo speaks two transports; pick one.

### stdio (local)

```
palazzo
```

Stdout is the MCP channel — logging always goes to stderr. This is the default mode when the binary is invoked with no arguments. Best for single-user laptop use: no port to bind, no service to manage.

Register with Claude Code:

```
claude mcp add palazzo -- /path/to/target/release/palazzo
claude mcp list
```

Override env vars with `-e KEY=VALUE` before the `--`:

```
claude mcp add palazzo \
  -e COLLECTION=my-palace \
  -e OLLAMA_URL=http://localhost:11434 \
  -- /path/to/target/release/palazzo
```

### Streamable HTTP (service)

```
palazzo serve --bind 0.0.0.0:6334
```

Serves MCP over Streamable HTTP at `POST /mcp`. Useful when the binary lives on a server co-located with Qdrant, and your laptop (or multiple clients) connect over the network.

Register with Claude Code as a remote server:

```
claude mcp add --transport http palazzo http://your-server:6334/mcp
```

Bind address can also be set via `PALAZZO_BIND`. Default is `127.0.0.1:6334`.

Sessions: the server is stateless by default (`PALAZZO_LEGACY_SESSION_MODE=false`). It issues no `Mcp-Session-Id`, every request stands alone, and a session id left over from before a restart is ignored, so redeploys don't interrupt clients and replicas need no shared state. `GET /mcp` answers 405 (no standalone SSE stream), which the MCP spec allows; Claude Code and spec-following clients handle it. Set `PALAZZO_LEGACY_SESSION_MODE=true` to restore in-memory sessions for a legacy client that needs that stream.

### Authentication (optional)

Off by default (`PALAZZO_AUTH=off`) — fine for a trusted LAN or homelab. Set `PALAZZO_AUTH=email` (plus `PALAZZO_AUTH_SIGNING_KEY`) for a shared, team instance:

- **Built-in OAuth 2.1 authorization server** — RFC 9728 / RFC 8414 discovery, dynamic client registration, PKCE, access + refresh tokens. MCP clients that support it (e.g. Claude's *Authenticate* button) log in with no extra setup.
- **Paste-token path** — `GET/POST /whoami` mints a static bearer token for clients that only take a header.
- **Per-write attribution** — every stored memory gets an `author` field (the logged-in email), filterable in `palace_find`, `palace_taxonomy`, `GET /export` and `palace_delete_by_filter`.
- `PALAZZO_ALLOWED_EMAIL_DOMAINS` restricts logins to your domains. `/mcp`, `/ingest`, `/find`, `/stats`, `/openapi.json`, `/images` and `/export` require a token; `/health`, `/metrics` and the OpenAI-compatible `/v1/embeddings`, `/v1/models`, `/v1/image-embeddings` stay open.

> **This is attribution, not identity verification.** There is no email confirmation step: anyone who can reach the login page can claim any address in an allowed domain. It gives you provenance ("who wrote this memory") and keeps casual outsiders out — it is not a defence against a malicious insider. Put it behind a network you already control. Design notes: [`docs/auth-v1.md`](docs/auth-v1.md).

### OIDC (`PALAZZO_AUTH=oidc`)

For deployments that already have a real IdP (Keycloak, Entra, etc.) and a gateway that forwards its access tokens. This is a different posture from `PALAZZO_AUTH=email`: palazzo stops being its own identity provider and becomes a plain OIDC **resource server**. It mints nothing, hosts no login page, and does not run its own OAuth AS — it only validates a JWT the caller already has.

```
PALAZZO_AUTH=oidc
PALAZZO_OIDC_ISSUER=https://kc.example/realms/adp
PALAZZO_OIDC_AUDIENCE=palazzo
```

- **Validation is entirely server-side**, against the issuer's own keys — no shared secret, no palazzo-side token minting. palazzo fetches the issuer's JWKS (from `PALAZZO_OIDC_JWKS_URL`, or discovered from `{issuer}/.well-known/openid-configuration`) at startup and caches it by `kid`; it refreshes hourly, on an unknown `kid` (rate-limited to once a minute, so a flood of tokens signed by a key it doesn't have can't be used to hammer the IdP), and retries every 30s on failure without ever giving up. Until the first fetch succeeds, every request gets `503 jwks_unavailable` — **never "accept unverified"**.
- **Algorithms**: RS256, RS384, RS512, PS256, ES256, ES384. `none` and `HS*` (the classic alg-confusion attack against a JWKS-backed verifier) are refused outright — they never reach signature verification.
- **Checked on every token**: signature (RSA via the JWK's `n`/`e`, EC via `x`/`y`), `iss` (exact match), `aud` (string or array, must contain `PALAZZO_OIDC_AUDIENCE`), `exp` (required), `nbf`/`iat` (if present) — the last three with `PALAZZO_OIDC_LEEWAY_SECS` (default 30s) of clock-skew tolerance.
- **Keycloak note**: Keycloak's default client-credentials tokens put the real client in `azp` while `aud` stays `"account"`. Either add an audience mapper to your client (adds `palazzo` to `aud` directly — the strict default works unchanged), or set `PALAZZO_OIDC_ACCEPT_AZP=1` to accept `azp == PALAZZO_OIDC_AUDIENCE` as well. Off by default — it's a wider trust surface, so it's an explicit opt-in.
- **Identity**: resolved from `PALAZZO_OIDC_USERNAME_CLAIM` (default `preferred_username`), falling back to `email`, then `sub`, lowercased — same `author` attribution and `preferred_username` tracing-span field as `email` mode.
- **No palazzo-hosted login.** `/whoami` and palazzo's own OAuth AS endpoints (`/authorize`, `/token`, `/register`, `/.well-known/oauth-authorization-server`) are not mounted in this mode. `GET /.well-known/oauth-protected-resource` (RFC 9728) still is, so MCP clients can discover *where* to log in — it points `authorization_servers` at your configured `PALAZZO_OIDC_ISSUER` instead of at palazzo itself.
- A rejected token gets a generic `401 unauthorized` (problem+json, `WWW-Authenticate: Bearer error="invalid_token"`) — the precise reason (expired, wrong issuer, bad signature, …) is logged server-side at debug, never returned to the caller.

### REST version prefix (`/v1`)

Every REST route lives under `/v1`: `/v1/find`, `/v1/stats`, `/v1/export`, `/v1/ingest`, `/v1/images`, `/v1/openapi.json`, `/v1/docs/*`, `/v1/admin/service-tokens/*`, and `/<name>/v1/find` + `/<name>/v1/stats` for extra collections (`/v1/embeddings`, `/v1/models` and `/v1/image-embeddings` always had it). Same handlers, same auth gates.

The old unprefixed paths (`/find`, `/stats`, `/export`, `/ingest`, `/images`, `/openapi.json`, `/docs/*`, `/admin/service-tokens/*`, `/<name>/find`, `/<name>/stats`) keep working for one more version as aliases. Their responses carry `Deprecation: true` and `Link: </v1/find>; rel="successor-version"`; no `Sunset` date is set yet. Not versioned: `/mcp` and `/<name>/mcp`, `/health*`, `/metrics`, `/whoami`, the OAuth routes (`/.well-known/*`, `/register`, `/authorize`, `/token`).

The examples below use the `/v1` paths.

### Bulk ingest over HTTP (`POST /v1/ingest`)

The `serve` mode exposes a sibling REST endpoint alongside `/mcp`:

```
curl -X POST http://palazzo-host:6334/v1/ingest \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary @batch.jsonl
```

Same backend as `palace_store_batch` — embed, dedup, WAL, upsert — but delivered as a plain HTTP request. When invoked from an MCP client via `Bash(curl)`, the agent transcript only carries the curl command and the JSON response summary; the file's bytes flow through curl's body stream and never touch the LLM tokenizer. Use this for any bulk migration where the source data already exists on disk or a reachable URL. Same `PALAZZO_ALLOWED_HOSTS` allowlist as `/mcp`.

The response is **streamed NDJSON** — one progress line per processed batch (default 256 items each), then a final `{"done": true, ...}` line:

```
{"chunk":0,"items_in_chunk":256,"counts":{"stored":256,...},"dedup_against":[],"running":{"stored":256,...}}
{"chunk":1,"items_in_chunk":256,"counts":{...},"dedup_against":[1000001,1000002],"running":{"stored":512,...}}
{"chunk":2,"items_in_chunk":88,"counts":{...},"dedup_against":[],"running":{"stored":600,...}}
{"done":true,"total":600,"counts":{"stored":600,"duplicates_returned":2,"skipped_duplicates":0,"failed":0}}
```

Each per-chunk progress line carries a `dedup_against` array — the existing point IDs that the chunk's items matched (cosine ≥ 0.95 + exact text). Empty when no dedup hits; non-empty when `counts.duplicates_returned > 0`. Use this to distinguish "all items deduplicated against existing memories" from "nothing happened". Use `curl -N` to disable client-side buffering and watch progress live. Errors during processing emit a `{"chunk":N,"error":"..."}` line and close the stream. Body parse failures still return `400` with a plain-text body before any streaming starts.

### Semantic search over HTTP (`GET /v1/find`)

The HTTP sibling of the `palace_find` MCP tool — semantic search over the palace for clients that speak plain HTTP rather than MCP (e.g. a workflow-engine node). Same server-side embedding (fastembed `nomic-embed-text-v1.5`) and the same filters as `palace_find`; no client-side embedding needed.

```
curl 'http://palazzo-host:6334/v1/find?query=vault%20token%20handling&limit=5&wing=infrastructure'
```

Query params:
- `query` — **required**, the natural-language search string (max 32 KB)
- `limit` — optional, default **10**, clamped to `1..=20`
- `wing`, `category`, `room`, `hall` — optional exact-match facet filters
- `author` — optional exact-match (the email stamped at write time; lowercased to match)
- `version` — optional exact-match on payload `meta.version`
- `since`, `until` — optional RFC3339 second-precision UTC bounds (e.g. `2026-04-20T00:00:00Z`)
- `time_field` — optional, `"timestamp"` (default) or `"event_time"`; selects which field `since`/`until` and `recency_half_life_days` operate on. Any other value returns `400`.
- `recency_half_life_days` — optional float; re-ranks by `score · exp(-age_days / half_life)` against `time_field`. Omit or `0` for pure cosine.
- `include_superseded` — optional bool, default **false**
- `keywords` — optional, up to 8 exact tokens for hybrid search: repeated params (`keywords=a&keywords=b`) or one comma-separated value (`keywords=a,b`). Always enables hybrid search when present. See [Hybrid keyword + vector search](#hybrid-keyword--vector-search).
- `hybrid` — optional bool; auto-extracts keywords from `query` instead of requiring an explicit list (only runs hybrid if it found one). Ignored when `keywords` is set.
- `wing_any`, `category_any`, `room_any`, `hall_any`, `exclude_wing`, `exclude_category`, `exclude_room`, `exclude_hall` — optional, up to 16 values each, same repeated-param-or-comma-separated convention as `keywords`. See [Include-any / exclude filters](#include-any--exclude-filters).

Returns a JSON **array** of hits (relevance-ordered) in full format, each in the `Memory` shape — compact format (`format=compact`, or the instance's `PALAZZO_COMPACT`) returns `{"hits": [...], "dropped"?, "excluded"?}` instead, with `excluded` present only when an `exclude_*` param was set:

```
[{"id":1777152233431,"score":0.63,"text":"…","category":"project","wing":"projects",
  "room":"palazzo","hall":"decisions","timestamp":"2026-04-25T21:23:53Z","session":"…"}]
```

Core fields (`id`, `score`, `text`, `wing`/`room`/`hall`/`category`, `timestamp`) are always present; optional fields (`event_time`, `author`, `session`, `source_file`, and supersede metadata) appear only when set. A missing/oversized `query` or a malformed param returns `400` (plain text). Gated by the bearer middleware when `PALAZZO_AUTH=email` or `oidc` (like `/ingest` and `/mcp`), open when auth is off.

### Palace stats as JSON (`GET /v1/stats`)

A JSON snapshot of the palace — the `palace_status` view over HTTP, plus the running version and embedder backend:

```
curl http://palazzo-host:6334/v1/stats
```

```
{"collection":"claude-memory","total":3353,
 "wings":{"projects":143,"infrastructure":17,"work":14,...},
 "halls":{"facts":111,"events":55,"decisions":20,...},
 "categories":{"technical":...,"project":...,...},
 "version":"0.14.2","embedder":"fastembed:NomicEmbedTextV15Q"}
```

Gated by the bearer middleware when `PALAZZO_AUTH=email` or `oidc` (like `/find`, `/ingest`, `/mcp`), open when auth is off. Returns `503` if Qdrant is unreachable. For time-series scrape metrics (tool-call counts, latencies, embed/ingest durations) use `GET /metrics` (Prometheus) instead — `/stats` is a point-in-time palace snapshot, not a metrics feed.

### Export collection as NDJSON (`GET /v1/export`)

Stream the entire collection (or filtered subset) as **NDJSON**, one point per line. Pagination via Qdrant's scroll API keeps memory bounded:

```
curl 'http://palazzo-host:6334/v1/export?vectors=false&wing=projects' | head -5
```

Query params (all optional):
- `vectors=true|false` (default **true** — include the 768-dim embedding vector)
- `wing`, `category`, `room`, `hall`, `author`, `since`, `until` — same semantics as `palace_find`. Values are trimmed (`author` is lowercased to match stored emails).
- `include_superseded=true|false` (default **false** — by default, only current-truth memories)

Each line is a JSON object with all point fields plus optional `vector`. Errors emit `{"error":"..."}` and close the stream. Bad RFC3339 timestamps return `400` before streaming starts. Same `PALAZZO_ALLOWED_HOSTS` allowlist as `/mcp`.

### OpenAI-compatible embeddings (`POST /v1/embeddings`)

A thin shim over the shared fastembed model, so any client speaking the OpenAI embeddings wire shape can borrow palazzo's embedder as "just a URL" — no palazzo-specific code on the caller side.

```
curl http://palazzo-host:6334/v1/embeddings -X POST -H 'content-type: application/json' \
  -d '{"model":"nomic-embed-text","input":["text one","text two"],"input_type":"document"}'
```

Response is the standard `{"object":"list","data":[{"object":"embedding","index":0,"embedding":[...]}],"model":...}`. `input` accepts a bare string or an array of strings; `model` is echoed back (palazzo runs a single model, so the value is informational).

**Prefix asymmetry.** nomic-embed-text-v1.5 wants `search_query:` / `search_document:` instruction prefixes, which this endpoint applies server-side. The optional `input_type` field (`"query"` | `"document"`) picks one. Stock OpenAI clients can't send extra fields, so the model name works too: `nomic-embed-text-query` gets the query prefix, and `nomic-embed-text` / `nomic-embed-text-document` get the document prefix (the default). `input_type` wins when both are given, and `/v1/models` lists all three names. Responses carry an OpenAI `usage` block; palazzo doesn't count tokens, so both counts are 0. Token-array `input` isn't supported: with LangChain's `OpenAIEmbeddings`, set `check_embedding_ctx_length=False` so it sends strings. Note this is a **different vector space** from the palace's own memories: `palace_*` embeds prefix-free to stay compatible with the existing `claude-memory` collection, while `/v1/embeddings` is prefixed for retrieval quality — never mix the two in one collection. Caps: 512 inputs/request, 32 KB/item. Same `PALAZZO_ALLOWED_HOSTS` allowlist as `/mcp`.

### Image embeddings (`POST /v1/image-embeddings`, opt-in)

With `PALAZZO_VISION=1`, palazzo also serves [nomic-embed-vision-v1.5](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5), which was trained into the **same 768-dim space as nomic-embed-text-v1.5**. An image vector is directly comparable to a text vector from `POST /v1/embeddings` with `"input_type":"query"`, so you can search images with text, or find documents that match an image. Nothing is stored.

```
curl http://palazzo-host:6334/v1/image-embeddings -X POST -H 'content-type: application/json' \
  -d '{"input":["data:image/png;base64,iVBORw0KGgo...", "<raw base64 jpeg>"]}'
```

The response has the same shape as `/v1/embeddings`, with `model` set to `nomic-embed-vision-v1.5`. `input` is a string or an array; each item is raw base64 or a `data:image/...;base64,` URL.

- **Formats:** PNG, JPEG, WebP, GIF. Anything else gets a `400`.
- **Caps:** 16 images per request, 8 MiB per decoded image, 40 MP per image. The pixel cap is read from the header before anything is decoded, so a small file can't inflate into a huge bitmap. The route has its own body cap, sized for the worst case.
- **Cost:** the model is 368 MB on disk and adds a few hundred MB of RSS once loaded. It loads on the **first** image request (expect a few seconds), then takes roughly a second per large image on CPU. It has its own lock, so image traffic never queues behind text embeds.
- **Scores:** text↔image cosines are small in absolute terms (≈0.03–0.10), while text↔text and image↔image run 0.5–0.8. Rank within one modality, and keep images in a **separate collection** from text: in a mixed collection, text documents will always outrank images.
- **Language:** the text side is English-first. English queries match images well; French queries are noticeably weaker. Translate the query first if precision matters.
- **Deploy:** `palazzo warm` also fetches the vision model when `PALAZZO_VISION=1` is set. For `Dockerfile.cloud`, build with `--build-arg PALAZZO_VISION=1` to bake it in (the default image carries only the text model).

### Image memories (`palace_*_image` tools, `POST /v1/images`, opt-in)

`PALAZZO_VISION=1` also turns on **image memories**: a separate Qdrant collection, `<COLLECTION>-images` (override with `PALAZZO_IMAGE_COLLECTION`), created on startup like the main one. Images live apart from text memories on purpose. The vision space lines up with *prefixed* text queries, while the palace embeds without prefixes, and text↔image scores are an order of magnitude below text↔text, so in a shared collection images would always rank last.

- **What's stored:** the nomic-embed-vision-v1.5 vector plus `source` (where the image lives: URL, path or reference), wing/room/hall/category, optional `caption` and `event_time`, and `sha256`, `format`, `width`, `height`, `bytes`, `timestamp` and `author`. **Never the image bytes.**
- **Dedup:** exact SHA-256 of the bytes. Re-storing the same image returns the existing ID without embedding it again.
- **Search:** `palace_find_images` embeds the text query with the `search_query:` prefix and ranks it against images only. Scores of ~0.03–0.10 are real matches, so compare them with each other, not with `palace_find` scores. English queries work best.
- **Bulk upload:** `POST /images` takes NDJSON, one `palace_store_image` item per line, max 16 per request, and returns per-item results plus counts. It sits behind the same auth gate as `/ingest`. Base64 passed as MCP tool arguments costs a lot of context; through curl, the bytes never touch the transcript:

```
curl -X POST http://palazzo-host:6334/v1/images -H 'Content-Type: application/x-ndjson' --data-binary @images.ndjson
# {"collection":"claude-memory-images","counts":{"stored":2,"duplicates":1,"failed":0},"items":[...]}
```

Without `PALAZZO_VISION`, none of this is mounted: the three tools are removed from the MCP tool list and `/images` doesn't exist.

### Service document API (`/v1/docs`, opt-in)

For services that own their documents (not MCP agents): write, replace and retract documents by **your own stable key**, in one wing bound to a token. **No deployment config and no cluster access:** tokens are Ed25519-signed and minted offline by whoever holds the private key.

```
# on the operator's machine (private key: ~/.config/palazzo/service-signing.key or --key / PALAZZO_SERVICE_SIGNING_KEY_FILE)
palazzo service-token mint --name my-svc --wing my-svc --mode rw            # prints the token
palazzo service-token mint --name my-svc-ro --wing my-svc --mode ro --aud my-collection --days 90
palazzo service-token inspect <token>                                         # claims, incl. jti
palazzo service-token revoke --url https://<instance> <jti>                  # over HTTP, effective immediately
palazzo service-token pubkey                                                  # public key of --key
```

- **Trust:**
  - The server accepts tokens signed by any public key in `service-trust.pub`, which build.rs bakes into the binary.
  - `PALAZZO_SERVICE_PUBKEYS` overrides that list; set it empty to trust nothing.
  - No trusted key → every `/docs` call answers 404 `not_enabled`.
  - The private key never goes near the server. To rotate, add the new public key to the trust file, deploy, re-mint, then drop the old key.
- **Service tokens:**
  - Bound to **one wing** and a mode: `rw` (writes + reads) or `ro` (reads).
  - Optional `--aud <collection>` limits a token to one instance; without it, the token works on every instance that trusts the key.
  - 365 days by default (`--days N`, `--no-expiry`).
- **Revocation:**
  - `revoke --url` mints a 10-minute **admin token** and calls `POST /v1/admin/service-tokens/revoke {"jti"}`.
  - Revoked jtis are stored on the instance's state volume (`PALAZZO_SERVICE_REVOKED_FILE`, default `/var/lib/palazzo/service-revoked.txt`).
  - `GET /v1/admin/service-tokens/revoked` lists them.
  - Admin tokens live at most 1 h and are only accepted on these routes. Revoke on each instance a token was used against.
- **Logging:** revocations are WAL-logged by jti; tokens are never logged.
- Requests use `Authorization: Bearer <token>`.

| Route | Token | Does |
|---|---|---|
| `PUT /v1/docs/{external_id}` | rw | Create or update. Body: `{text, room, hall, category, meta?, valid_from?, valid_until?, event_time?}`. The wing is always the token's; any other field is a 400. |
| `GET /v1/docs/{external_id}` | ro/rw | The current version: `id` + the same keys as a `/find` hit. |
| `DELETE /v1/docs/{external_id}?reason=…` | rw | Hard-deletes **every** version of the key (current + superseded history), each WAL-logged with its full payload first. |
| `POST /v1/docs/batch` | rw | `{"items": [{external_id, …same fields}]}`, up to 256, applied in order. Returns per-item results + counts. |
| `POST /v1/docs/delete` | rw | `{"external_ids": […], "reason"?}`, up to 256. Returns `{deleted: [{external_id, ids}], missing: […]}`. |
| `POST /v1/docs/search` | ro/rw | Scoped search in the token's wing. Body: `{"query", "scope": ["<room>:<hall>" \| "<room>:*", …], "limit"?, "category"?: […]}`. **`scope` is mandatory** (up to 1000 pairs), and the request is refused without it. Returns the same array as `/find` (best first, with `external_id` and `meta`). `limit` is 1–20, default 10. Same embedding as `palace_find`. |

- **Keyed identity:** `external_id` (1–128 chars of `[A-Za-z0-9._:@-]`) is unique among the wing's *current* points. `PUT` returns `status`:
  - `created`
  - `unchanged`: same text and metadata
  - `updated`: same text, new metadata; the payload is rewritten in place, no re-embed
  - `replaced`: new text; a new point is created and the old one is superseded and kept for audit, with `replaced_id` returned

  This path does no cosine dedup.
- **`meta`:** string → string, at most 2 KB as JSON, keys up to 64 bytes. Stored and returned verbatim (in `/find` hits too), never embedded.
- **Validity:** `valid_from`/`valid_until` are RFC3339 UTC, and `valid_until` must be after `valid_from`. Default searches (`/docs/search`, `/find`, `palace_find`) show only current truth: a past `valid_until` (expired or superseded) or a future `valid_from` (not yet valid) hides the point.
- **Errors:** always `{"error": {"code", "message"}}`. Codes: `bad_request` (400), `unauthorized` (401: missing, invalid, expired or revoked token), `forbidden` (403: a ro token on a write), `not_found` (404), `not_enabled` (404: no trusted public key), `internal` (500).
- **Visibility:** the wing is *readable by everyone* through the instance's normal `/find` and MCP tools. Tokens control who can write it, not who can read it.
- Points are stamped `author: "service:<name>"`. Assumes a single replica: writes to one key are serialised in-process.

### Bulk ingest from a file (`palazzo ingest`)

```
palazzo ingest --file batch.jsonl
palazzo ingest --json < batch.jsonl
```

Same backend as `palace_store_batch` — embedding, dedup, WAL, upsert — but the texts never round-trip through the MCP transcript. Use this from migration scripts when the agent context can't afford the per-call cost of carrying the payloads. Input is JSON-Lines (`{"text":..., "category":..., "wing":..., "room":..., "hall":...}` per line, blank/`#`-prefixed lines ignored). Items are chunked into `MAX_STORE_BATCH` (256) groups and processed sequentially. Default output is a one-line summary on stderr; `--json` emits the full per-item result on stdout.

## Deploy

palazzo is a single binary; two supported paths to put it on a host.

### API reference (`GET /v1/openapi.json`)

Every HTTP route above (and the `/mcp` transport operation itself) is described in an OpenAPI 3.1 document served at `GET /v1/openapi.json` and committed at [`docs/openapi.json`](docs/openapi.json) — request/response schemas, which routes need which bearer token, and which are opt-in (`PALAZZO_AUTH=email`/`oidc`, `PALAZZO_VISION=1`, the service `/docs` API, extra collections). A test (`src/openapi.rs`) reads the router-building code at test time and fails the build if a route and the spec ever disagree. The `/v1` paths are the documented ones; the old unprefixed paths are listed as `deprecated`. Gated the same as `GET /v1/find`: a bearer token when `PALAZZO_AUTH=email` or `oidc`, open otherwise. Feed the URL (or the file) to any OpenAPI-aware client or codegen tool.

### Error responses (`application/problem+json`)

Every REST error is [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) Problem Details: `Content-Type: application/problem+json` (plus `; charset=utf-8`, see below), body `{"type", "title", "status", "detail", "code"}`. `type` is a stable, informational URI (`https://palazzo/errors/<code>`), never dereferenced. `code` is the existing short machine code (`bad_request`, `unauthorized`, `forbidden`, `not_enabled`, `internal`, `qdrant_unavailable`, `embedder_error`, ...) — kept as an extension member for callers already matching on it. `detail` is a user-facing message; it never carries a stack trace, a Rust type name, a Qdrant URL, or any other internal detail — a 5xx answers with a generic detail (e.g. `"internal error"`, `"qdrant unavailable"`) and the real cause is logged server-side via `tracing::error!`. Covers `/find`, `/stats`, `/export` and `/ingest` (their pre-stream validation only — see below), `/openapi.json`, `/images`, `/v1/image-embeddings`, the `require_auth` 401 (still carries `WWW-Authenticate`), and every extra collection's gate.

**Justified exceptions** (checked against real consumers before deciding, not left by omission):
- **OAuth 2.1 endpoints** (`/token`, `/register`, `/authorize`, `/.well-known/*`) keep the RFC 6749/7591 shapes (`{"error","error_description"}` or RFC 7591's registration response) — MCP clients' OAuth stacks parse those exact shapes.
- **`/v1/embeddings` + `/v1/models`** keep the OpenAI-compatible `{"error":{"message","type"}}` shape — OpenAI SDK clients (and anything speaking the OpenAI wire protocol) parse that, not problem+json. `/v1/image-embeddings` is NOT an OpenAI endpoint (OpenAI has no such route, so nothing depends on that shape) and uses problem+json like the rest of the surface.
- **`/docs/*` + `/admin/service-tokens/*`** keep the legacy `{"error":{"code","message"}}` shape — it's consumed in production by an existing client; changing it is a breaking change with no upside. Its `Content-Type` still gets `; charset=utf-8` (see below).
- **`/mcp`** is a JSON-RPC 2.0 transport (Streamable HTTP) — errors inside the JSON-RPC envelope are untouched; only the transport-level 401 from `require_auth` (before any JSON-RPC is parsed) is problem+json.
- **Streamed NDJSON** (`/ingest`'s per-chunk lines, `/export`'s per-point lines) can still end with a trailing `{"error": "..."}` line inside an otherwise-200 stream — that's inside the stream body, not an HTTP-level error, and changing it would break consumers parsing line-by-line.

**Charset.** Every response whose `Content-Type` is exactly `application/json` or `application/problem+json` (no existing parameters) gets `; charset=utf-8` appended by a single router-wide layer (`src/problem.rs::add_json_charset`), installed once on the fully-assembled router — so it covers every route above, the `/docs` legacy shape, the OAuth shapes, and the MCP Streamable-HTTP transport's own JSON responses (harmless per RFC 8259/9110). `application/x-ndjson`, `text/event-stream`, `text/plain` and `text/html` are left alone.

### Extra collections (`/<name>/…`, opt-in, token-gated)

Serve more collections from the same process, e.g. an archive kept out of the main palace so it doesn't crowd unfiltered searches. They share the loaded embedding model, so each extra costs a Qdrant client, not another model.

```bash
PALAZZO_EXTRA_COLLECTIONS="archive=archive-messages:ro"   # name=collection[:ro], comma-separated
PALAZZO_SERVICE_PUBKEYS="<base64 Ed25519 public key>"      # who may mint access tokens
```

- Mounts `/archive/mcp` (all read tools: `palace_find`, `palace_browse`, `palace_recall`, …), `GET /archive/v1/find` and `GET /archive/v1/stats` (the unprefixed `/archive/find` and `/archive/stats` are deprecated aliases). `:ro` removes the write tools.
- **Every request needs a service token whose `aud` is exactly that collection**, whatever `PALAZZO_AUTH` is set to. Tokens without `aud` (valid on any instance's `/docs`) and tokens for other collections are refused. A writable extra also needs `mode: rw`.
- Mint per client: `palazzo service-token mint --name <client> --wing <any> --mode ro --aud archive-messages --days 90`. Revoke: `palazzo service-token revoke --url https://<instance> <jti>`, same list as `/docs`.
- Clients: `claude mcp add --transport http palazzo-archive https://<host>/archive/mcp --header "Authorization: Bearer <token>"`.
- Fails closed: with no trusted public key, or a collection that doesn't exist, the extra isn't mounted (startup warning). Extra collections are never created; payload indexes are added if missing.
- Each admitted request is WAL-logged (`extra_access`: subject, jti, path). Tokens are never logged.

### Deploy as a systemd service

The `deploy/` directory contains a hardened systemd unit, an env-file template, and an installer. On Debian / Ubuntu / any systemd host:

```
# On the target host, after placing the binary at e.g. ~/palazzo
sudo ./deploy/install.sh ~/palazzo
# Review /etc/palazzo/env, then:
sudo systemctl enable --now palazzo
```

The unit runs as a dedicated `palazzo` user, drops all needless privileges (`ProtectSystem=strict`, `MemoryDenyWriteExecute=true`, `RestrictNamespaces=true`, etc.), and persists the WAL at `/var/lib/palazzo/wal.jsonl`.

If you expose the service beyond a trusted LAN, put a TLS reverse proxy in front of `:6334` and either enable the built-in [authentication](#authentication-optional) (`PALAZZO_AUTH=email`) or an identity-aware proxy. With auth off (the default), palazzo assumes a trusted network.

Pre-built release binaries are published on each tag at <https://github.com/calibrae/palazzo/releases>. The `palazzo-fastembed-<version>-x86_64-unknown-linux-gnu.tar.gz` artifact is the production target (glibc ≥ 2.38).

### Container image for orchestrators (`Dockerfile.cloud`)

A minimal, hardened image for Kubernetes and other orchestrators. It packages a **prebuilt** binary (`cargo build --release` → `target/release/palazzo`) instead of compiling inside Docker:

```
cargo build --release
docker build -f Dockerfile.cloud -t palazzo:latest .
```

- **Runtime base:** Chainguard `glibc-dynamic` — glibc, libstdc++, libgcc_s and CA certificates only. No shell, no package manager, no curl; a vulnerability scan of the base comes back clean.
- **Model baked in** at build time (a throwaway Debian stage runs `palazzo warm`), so the container needs no HuggingFace egress at runtime Add `--build-arg PALAZZO_VISION=1` to also bake the vision model (+~370 MB) for deployments that enable image embeddings.
- Runs as **uid/gid 1000**; state (WAL, usage log, model cache) under `/var/lib/palazzo` — mount a volume there and set `fsGroup: 1000`.
- **No Docker `HEALTHCHECK`** (there is no curl inside). Use your orchestrator's HTTP probes instead: Kubernetes `livenessProbe` on `GET /health/live` (process up) and `readinessProbe` on `GET /health/ready` (503 while Qdrant is unreachable), port 6334. `GET /health` stays as a status summary.

### Deploy with Docker Compose

`Dockerfile` + `docker-compose.yml` at the repo root deploy the whole stack — palazzo plus, optionally, a bundled Qdrant and/or Ollama. The runtime image is Debian trixie (glibc 2.41); fastembed's ONNX prebuilts need glibc ≥ 2.38.

**Quick start** — fully self-contained (fastembed + bundled Qdrant, zero external dependencies):

```
git clone https://github.com/calibrae/palazzo && cd palazzo
cp .env.example .env             # default: COMPOSE_PROFILES=qdrant
docker compose up -d --build
curl http://localhost:6334/health
```

Then register the MCP endpoint with your client (Claude Code shown):

```
claude mcp add --transport http palazzo http://<host>:6334/mcp
```

**Three common shapes** — pick one in `.env`:

| Want | `.env` settings |
|---|---|
| Self-contained (default) | `PALAZZO_BACKEND=fastembed` · `COMPOSE_PROFILES=qdrant` |
| Against an existing Qdrant | `PALAZZO_BACKEND=fastembed` · `COMPOSE_PROFILES=` · `QDRANT_URL=http://your-qdrant:6333` |
| Ollama backend, bundled | `PALAZZO_BACKEND=ollama` · `COMPOSE_PROFILES=qdrant,ollama` · then `docker compose exec ollama ollama pull nomic-embed-text` |

**Two axes**, both driven by `.env`:

- **Embedding backend** — `PALAZZO_BACKEND=fastembed` (local ONNX, default) or `ollama` (HTTP to an Ollama server). **Baked into the image at build time** via the `BACKEND` build arg — switching backends requires `docker compose build`.
- **Bundled services** — `COMPOSE_PROFILES` activates the `qdrant` and/or `ollama` containers. Omit a profile to point at an external service via its `*_URL` instead.

**Persistence** — three named volumes survive `docker compose down`; only `docker compose down -v` wipes them:

- `palazzo-data` — WAL (`wal.jsonl`), fastembed model cache, usage log.
- `qdrant-data` — Qdrant storage (only when the `qdrant` profile is active).
- `ollama-data` — Ollama model cache (only when the `ollama` profile is active).

**Updating to a new palazzo release**:

```
git pull
docker compose up -d --build       # rebuilds the image, restarts the service
```

palazzo tolerates Qdrant being unreachable at boot, so container start order is not constrained. The container binds `0.0.0.0:6334` internally and publishes to the host port `PALAZZO_PORT` (default `6334`) — change it in `.env` if that port is taken on the host.

## Testing

End-to-end smoke test against a throwaway Qdrant collection:

```
cargo build --release
python3 scripts/smoke.py
```

It creates `palazzo-test`, boots the binary, round-trips store / find / recall / status / check_duplicate / duplicate-skip / filtered find / since-until / recency-boost / supersede / superseded-hidden / superseded-surfaced / recall-temporal-metadata, and drops the collection. Fails loudly on any mismatch.

Requires live Qdrant (≥ 1.10; set `QDRANT_API_KEY` if it enforces a key, and the script sends it too) and, for the `ollama` backend, Ollama reachable at the configured URLs. Point it at a throwaway Qdrant (e.g. `docker run -p 6333:6333 qdrant/qdrant`), never a production one. The `fastembed` backend has no external service requirement once the model cache is warm.

## Security notes

- Stdio transport: single-user threat model, no network listener. `serve` (Streamable HTTP) binds `127.0.0.1` by default; auth is opt-in via `PALAZZO_AUTH=email` (attribution + domain allow-list, not per-user read isolation).
- Dependencies audited with `cargo audit` on every build bump.
- Every write goes through a WAL (`~/.palazzo/wal.jsonl` by default) with content previews truncated to 120 chars.
- **Lock down Qdrant itself.** Qdrant has no auth by default, and anyone who can reach its port can read or wipe the palace without going through palazzo's guards (WAL, confirm flags). Bind it to `127.0.0.1` (or a private network) and enable `service.api_key`; palazzo sends the key on every request via `QDRANT_API_KEY`.
- `OLLAMA_URL` and `QDRANT_URL` are environment-controlled — anyone who can set env vars on this binary can already execute code as you, so the SSRF surface is accepted.
- MCP tool outputs (including stored text) are echoed back through the protocol; treat them as untrusted input to whatever LLM consumes them. This is a generic MCP concern, not specific to palazzo.

## Non-goals

- **Auth is attribution (or, with `oidc`, real authentication), not isolation.** With `PALAZZO_AUTH=off` (the default) anyone who can reach the listener can read and write the palace — use a localhost bind, a VPN, or a reverse proxy. With `PALAZZO_AUTH=email`, writes are attributed and logins domain-restricted but unverified. With `PALAZZO_AUTH=oidc`, the caller's identity is cryptographically verified against a real IdP — but either way, every authenticated user still reads the whole palace (single shared collection, no per-user read isolation).
- **No web UI.** Use the Qdrant dashboard for raw inspection; the MCP tools are the supported interface.
- **No knowledge graph, no agent diaries, no LLM rerankers, no embedding-model swaps to a different architecture.** The palace stays a single 768-dim collection on nomic-embed-text. If you want any of those layers, [MemPalace](https://github.com/MemPalace/mempalace) is purpose-built for it.
- **No automatic collection migrations across architecture changes.** Compatible variants of the same model (V15 ↔ V15Q) work in the same collection because the vector space is identical. A different architecture would invalidate the existing points and isn't supported.

## License

MIT — see [LICENSE](LICENSE).

## Credits

- [`qdrant/mcp-server-qdrant`](https://github.com/qdrant/mcp-server-qdrant) (Apache-2.0) for the MCP-over-Qdrant baseline.
- [`MemPalace/mempalace`](https://github.com/MemPalace/mempalace) (MIT) for the palace terminology, read-tool set, and the idea that verbatim beats summarised.
- The [MCP Rust SDK](https://github.com/modelcontextprotocol/rust-sdk) for the server harness.
