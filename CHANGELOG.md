# Release notes

One entry per iteration, newest first. Every commit that changes behaviour adds
its note here in the same commit (see `CLAUDE.md` → "Release notes"). Entries
under **Unreleased** roll up into the next tagged version. Pre-v0.14.2 history
lives in the git log.

## Unreleased

## v0.22.1 — 2026-12-06

Highlights: `/export` requires a token whenever auth is on (`email`, `oidc`); load-test plan for SC05/SC06. No tool contract change; nothing changes for instances running with `PALAZZO_AUTH=off`.

- Security: `GET /export` (and `/v1/export`) now requires a token in `PALAZZO_AUTH=email` and `oidc` modes, like `/find` and `/stats`. It streamed the whole collection to anyone. `off` mode is unchanged; a script that pulls exports from an authenticated instance must now send its bearer.

## v0.22.0 — 2026-12-05

Highlights: REST routes under `/v1` (Blueprint PL10); the unprefixed paths keep working as deprecated aliases (`Deprecation` + `Link` headers) for one version. No tool contract change, no client change required.

### Features
- REST routes now live under `/v1` (Blueprint PL10): `/v1/find`, `/v1/stats`, `/v1/export`, `/v1/ingest`, `/v1/images`, `/v1/openapi.json`, `/v1/docs/*`, `/v1/admin/service-tokens/*`, and `/<name>/v1/find|stats` for extra collections. Same handlers and gates. The old unprefixed paths keep working for one version and answer with `Deprecation: true` and `Link: <...>; rel="successor-version"` (no `Sunset` date yet). `/mcp`, `/health*`, `/metrics`, `/whoami` and the OAuth routes are not versioned. OpenAPI documents the `/v1` paths and marks the old ones `deprecated`.

## v0.21.0 — 2026-12-04

Highlights: per-call include-any / exclude filters with `excluded` counts. **Tool contracts changed: palace_find, palace_browse** (new optional list filters): clients that pin tool digests must re-run discovery.

### Features
- Feat: per-call include-any / exclude filters on `palace_find` (and `palace_browse`): `wing_any`/`category_any`/`room_any`/`hall_any` (up to 16 values each, OR'd via Qdrant `match: {any: [...]}`, AND'd with the singular filter when both are given) steer a search TOWARD a scope; `exclude_wing`/`exclude_category`/`exclude_room`/`exclude_hall` (same shape, `must_not`) steer it AWAY from one — no more choosing between a static exclusion and no targeting at all. Excludes are an explicit wish: `widen_on_miss`'s unfiltered re-search still honors them (only the includes are dropped). Compact-format responses gain `excluded`: `{"<field>:<value>": n}` reporting how many hits each exclude_* value actually removed from the top-`limit`, computed with exactly one extra Qdrant query restricted to the excluded scope (full format is unaffected — still a bare array, no new field). `GET /find` (and `/{extra}/find`) accept the same eight params as repeated query params or one comma-separated value, same convention as `keywords`. Tool contracts changed: palace_find, palace_browse.

## v0.20.0 — 2026-12-04

Highlights: hybrid keyword + vector search; tool-contract snapshot. **Tool contracts changed: palace_find** (new optional args `keywords`, `hybrid`, `version`): clients that pin tool digests must re-run discovery.

### Features
- Feat: hybrid keyword + vector search on `palace_find` / `GET /find` (opt-in). An explicit `keywords` list (max 8, trimmed, ≤64 bytes each), or `hybrid=true`/`PALAZZO_HYBRID_AUTO=1` to auto-extract from the query (digit/`_`-bearing tokens, ALL-CAPS tokens of 4+ letters, "quoted phrases"), fuses a plain vector search with a full-text-indexed keyword search via Qdrant's RRF — so a query quoting an exact error code, batch name, or table (`ORA-01438`, `BZARC001`, `INDI_INDIVI`) reliably surfaces the point that literally contains it, instead of losing to looser cosine matches. Auto-extraction only runs hybrid if it actually found a keyword, so an ordinary query costs nothing extra. New full-text payload index on `text` (word tokenizer, lowercased, 2–40 char tokens), created on the main collection and every `PALAZZO_EXTRA_COLLECTIONS` sibling. `GET /find` accepts `keywords` as repeated params (`keywords=a&keywords=b`) or one comma-separated value, plus `hybrid=true`. Once hybrid actually runs, `score` on returned hits is Qdrant's rank-based RRF fusion score, not cosine — `min_score` and `widen_on_miss`'s cosine-miss check are skipped in that case (widen_on_miss still widens on a genuinely empty result). Tool contracts changed: palace_find.
- Feat: `version` filter on `palace_find` / `GET /find` — exact match on payload `meta.version` (the `/docs` service API's metadata map), with a new keyword index on `meta.version`. Applied in both hybrid prefetches alongside the other filters.
- Tool-contract snapshot (`docs/tool-contracts.json`, sha256 per MCP tool definition) with a test that fails when a tool's description or schema changes. Clients that pin tool digests (e.g. agent platforms) refuse a changed tool until discovery is re-run, so every contract change must now be deliberate and listed in the release notes as "Tool contracts changed: …".

## v0.19.1 — 2026-12-04

### Changes
- MCP over HTTP is stateless by default: no session id is issued, and a session id left over from before a restart is ignored instead of answering 404 "Session not found". Redeploys no longer break MCP conversations, and any replica can serve any request (Blueprint SC01/SC02). Checked with a raw 2025-06-18 client and with Claude Code. `PALAZZO_LEGACY_SESSION_MODE=true` restores in-memory sessions.

## v0.19.0 — 2026-12-04

### Features
- Feat: `palace_retag` — re-file memories (change wing/room/hall/category) by filter, payload only, no re-embedding. Applies to current AND superseded points so a correction's history moves with it; reversible via the WAL, which logs the previous wing/room/hall/category of every point before each batch write. `dry_run` is a required field (no default) — `true` returns `{matched, sample, would_set}` without writing. Capped at `limit` (default 10,000, max 50,000) matching points per call. Removed from read-only sibling collections like the other write tools.

## v0.18.0 — 2026-12-04

Highlights: `PALAZZO_AUTH=oidc`, palazzo as an OIDC resource server (Blueprint PL21/PL34, SE22).

### Features
### Features
- Feat: `PALAZZO_AUTH=oidc` — a third auth mode alongside `off`/`email`: palazzo validates JWT access tokens from an external OIDC provider (Keycloak, Entra, etc.) itself, server-side, against the issuer's JWKS (fetched at startup, cached by `kid`, refreshed hourly and on unknown `kid`). No palazzo-hosted login, no palazzo-minted tokens — `/mcp`, `/ingest`, `/find`, `/stats`, `/openapi.json`, `/images` require a valid bearer JWT (`iss`/`aud`/`exp`/`nbf`/`iat` checked, RS256/RS384/RS512/PS256/ES256/ES384 only — `none` and HS* are refused), and `GET /.well-known/oauth-protected-resource` points MCP clients at the configured issuer.

## v0.17.1 — 2026-12-04

### Fixes
- Fix: a malformed or missing query parameter on `GET /find` (and `/<extra>/find`) or `GET /export` now answers `application/problem+json` too; axum's extractor had answered it in plain text before the handler ran.

## v0.17.0 — 2026-12-03

Highlights: the rest of the palazzo-side Blueprint work for NXP: RFC 9457 errors, JSON logs and W3C trace context (optional OTLP export), load and endurance scenarios, and a blocking SAST gate, SBOM and CalVer release tags in CI.

### Changes
- REST errors are RFC 9457 Problem Details (`application/problem+json`, `{"type","title","status","detail","code"}`) across `/find`, `/stats`, `/export`, `/ingest` (pre-stream only), `/openapi.json`, `/images`, `/v1/image-embeddings`, the `require_auth` 401 (keeps `WWW-Authenticate`), and extras (`extra.rs`'s `deny`); 5xx bodies now carry a generic detail with the real cause logged via `tracing::error!`, instead of an anyhow chain (which could leak a Qdrant URL or a Rust type name) landing straight in the response. Every bare `application/json` and `application/problem+json` response also gets `; charset=utf-8` router-wide. OAuth endpoints, `/v1/embeddings`+`/v1/models` (OpenAI shape), `/docs`+`/admin/service-tokens` (legacy shape, used by an existing client), `/mcp`'s JSON-RPC envelope, and the NDJSON/SSE streams are unchanged by design — see README for the full exceptions list.
  Note for API clients: error *bodies* on these routes change from plain text to `application/problem+json`; status codes are unchanged, and the `/docs`, `/v1/embeddings`, OAuth and `/mcp` error shapes are untouched.

### Features
- `PALAZZO_LOG_FORMAT=json` emits JSON log lines (on stdout in `serve` mode, stderr everywhere else, including stdio MCP which never touches stdout); every HTTP response carries a W3C `traceparent` header (echoed or generated, recorded on the request's tracing span, propagated to outbound Qdrant calls) with `preferred_username` added once auth resolves an identity; and `OTEL_EXPORTER_OTLP_ENDPOINT` opts into OpenTelemetry trace export over OTLP/HTTP with a trace id matching the `traceparent` header.
- `/metrics` exports `process_resident_memory_bytes` (Linux), so a 24 h endurance run can chart memory without cluster access.
- `loadtest/` adds a k6 scenario (`palazzo.js`) plus a report template for Blueprint SC05 (2x nominal load) and SC06 (24h endurance): a realistic MCP+REST agent mix (search/browse-stats/writes), ramp/hold profiles per scenario, and a documented cleanup procedure for the writes it leaves behind. No runtime code changed.
- CI (GitLab): blocking Semgrep SAST gate on the Rust code plus GitLab SAST report, CycloneDX SBOM archived with every pipeline, CalVer image tags (`palazzo-AAAA.MM.N`) on release tags, and deploys only from `main` (branch and tag pipelines never roll an environment).

## v0.16.0 — 2026-12-03

Highlights: Blueprint fixes for NXP (OpenAPI spec, readiness probe, created/updated timestamps, audit log without personal data, per-instance tool switch), token-gated extra collections, and much smaller search output for agents.

### Features
- Every HTTP route is documented in an OpenAPI 3.1 spec served at `GET /openapi.json` (also committed at `docs/openapi.json`): schemas, auth per route, opt-in routes. A test reads the router source and fails when the spec and the routes drift apart.
- `GET /health/live` (process up, never checks dependencies) and `GET /health/ready` (503 while Qdrant is unreachable), so orchestrators stop routing to a pod that can't search, without restarting it. `GET /health` is unchanged.
- Every point carries `created_at` and `updated_at` (RFC 3339 UTC): set on creation, `updated_at` moves on supersede and on `/docs` metadata updates. `palazzo backfill-timestamps` fills them on existing points from `timestamp`/`valid_until`, payload only, no re-embedding.
- `PALAZZO_WAL_REDACT=1` keeps personal data out of the WAL audit log: memory text, previews, queries, captions and meta values are written as a SHA-256 hash and a length, while who, what, ids, when and why stay readable.
- `PALAZZO_DISABLED_TOOLS` removes MCP tools from an instance, e.g. the hard-delete tools, so no MCP client can wipe data there.
- Extra collections (`PALAZZO_EXTRA_COLLECTIONS="archive=archive-messages:ro"`): one process serves more collections under `/<name>/mcp`, `/<name>/find` and `/<name>/stats`, sharing the loaded model. Each extra requires a service token bound to exactly that collection (`aud`), whatever `PALAZZO_AUTH` says, and fails closed (not mounted) without a trusted key or with a missing collection. `:ro` removes the write tools. Revocation is shared with `/docs` and immediate.
- Compact search output (`PALAZZO_COMPACT=1`, or `format=compact` per call on `palace_find` and `GET /find`): each hit is `{id, score, room, hall, date, text}` plus flags, with `text` a ~400-character snippet centred on the query. Write tools stop echoing the stored text back. Benchmark: a 5-hit find drops from 8.7 KB to 2.4 KB (−73%) with the same hits. Off by default.
- `min_score` (instance default `PALAZZO_FIND_MIN_SCORE`) drops hits below a raw cosine score, judged before any recency decay; compact output reports how many as `dropped`.
- New `palace_browse` tool: memories by filter only, newest first, with 300-character previews.
- `palace_find` gains opt-in `widen_on_miss` (instance default `PALAZZO_FIND_WIDEN`): a weak filtered search also returns unfiltered hits marked `outside_filter: true`.
- `palace_taxonomy` gains `with_last_write`: each room's newest write date.
- Opt-in `PALAZZO_HNSW_EF` raises Qdrant's search beam width for palaces with large clusters of near-identical points; `palazzo probe-find` measures search recall against exact search. The recency re-rank draws from a 10× pool (max 200).

### Changes
- Server instructions and docs use neutral wording (no personal nickname in user-facing text).

### Security
- Bump pin-project-lite 0.2.19 (0.2.17 was yanked; the CI audit gate denies yanked crates).

## v0.15.0 — 2026-11-23

Highlights:

- palazzo can now be a knowledge store for services. They write documents under their own keys and search them by scope through the `/docs` API, using Ed25519 tokens minted offline, so there's no per-service config.
- Optional image support (`PALAZZO_VISION=1`): image embeddings and searchable image memories in a separate collection.
- Original-time support (`event_time`) and REST siblings of the MCP tools (`GET /find`, `GET /stats`).
- Qdrant hardening: API key support (`QDRANT_API_KEY`), and compatibility with Qdrant 1.19+ through the Query API.
- MCP transport on vanilla rmcp 3.x (3.11), plus a steady run of security bumps. `/health` now shows the exact build (`<version>+<sha>`).

All new features are opt-in: an instance that doesn't enable them behaves as before, apart from the two items under **Changes** and **Breaking**.

### Breaking

- **feat!: migrate MCP transport to vanilla rmcp 3.1.2** — drop the `calibrae/rmcp`
  fork + the `[patch.crates-io]` pin. `legacy_session_mode` stays ON by default
  (stateful): access logs show ~997 real `GET /mcp` SSE-stream opens from live Claude
  Code clients, which sessionless would 405 — so we keep serving them; modern
  2026-07-28 clients get the stateless path regardless (the flag only governs legacy
  clients). Override with `PALAZZO_LEGACY_SESSION_MODE=false` for sessionless without
  a rebuild. The retired fork's `accept_unknown_sessions` is gone, so the redeploy-404
  blip returns (a stale session 404s once, then the client re-initializes) — accepted.
  Pins `ProtocolVersion::V_2025_11_25`. One shared `Palace` built once and cloned per
  request (shared embedder/qdrant/wal/tracker), required under the per-request factory.
  `Content`→`ContentBlock` (3.x rename).

### Features

- **feat: `POST /docs/search`**: scoped search for services in their token's wing. The `scope` list of `room:hall` / `room:*` pairs is mandatory (up to 1000, grouped into one Qdrant filter), with an optional category any-of and `limit` 1–20. Hits come back in the `/find` shape, including `external_id` and `meta`.
- **feat: service document API `/docs` with Ed25519 service tokens**: services can create, replace and retract documents by their own `external_id` in one wing bound to a token (`rw` or `ro`, optionally limited to one instance with `aud`). `PUT`/`GET`/`DELETE /docs/{external_id}`, `POST /docs/batch` and `POST /docs/delete`. Keyed identity reports created, unchanged, updated (metadata only, no re-embed) or replaced (old version superseded). Deletes remove all versions after logging each to the WAL. Tokens are minted offline by the private-key holder (`palazzo service-token mint|revoke|inspect|pubkey`). The server trusts the public keys in `service-trust.pub` (baked in at build) or `PALAZZO_SERVICE_PUBKEYS`, so there's no per-service config and no cluster access. Revocation goes through `POST /admin/service-tokens/revoke`, using short-lived admin tokens, with the list stored on the state volume. Points gain two optional fields, `external_id` and a `meta` map, returned in `/find` hits when set. With no trusted key, `/docs` answers 404 `not_enabled`.
- **feat: commit hash in the version**: `/health`, `/stats` and `--version` report `<version>+<8-char commit>` (e.g. `0.14.2+4aafed5a`, matching the `palazzo-<sha>` image tag), so you can tell which build a pod or host is serving. `build.rs` takes it from `PALAZZO_GIT_SHA`, then GitLab's `CI_COMMIT_SHA`, then `git rev-parse` (with `-dirty` for uncommitted changes), then the `GIT_COMMIT` file that `git archive` stamps. The MCP server version stays plain semver.
- **feat: `QDRANT_API_KEY`**: when set, every Qdrant request carries an `api-key` header, so palazzo works with a Qdrant that has `service.api_key` enabled. That covers MCP tools, `/ingest`, `/find`, `/export`, `/stats`, the health poll, collection provisioning and image memories. The header is marked sensitive and never logged. Unset keeps today's behaviour. `scripts/smoke.py` honours it too.
- **feat: `/v1/embeddings` works with stock OpenAI clients**: responses now include the `usage` block the OpenAI SDK expects (tokens aren't counted, so both values are 0). Clients that can't send `input_type` can pick the nomic prefix by model name instead: `nomic-embed-text-query` gets the query prefix, `nomic-embed-text` / `nomic-embed-text-document` the document prefix (the default). `input_type` still wins when given.
- **feat: image memories (opt-in with `PALAZZO_VISION=1`)**: three new MCP tools, `palace_store_image`, `palace_find_images` (search by text description) and `palace_delete_images`, plus `POST /images` (NDJSON, 16 per request) for bulk uploads. Images go into a separate `<COLLECTION>-images` collection and are never mixed into text search. Each point stores the vision vector, metadata and a `source` reference, never the bytes. Dedup is by SHA-256, and deletes are WAL-logged first. Without the flag, the tools aren't listed and the route isn't mounted.
- **feat: image embeddings (`POST /v1/image-embeddings`, opt-in `PALAZZO_VISION=1`)**: nomic-embed-vision-v1.5, in the same 768-dim space as the text model, so images can be searched with text queries. Nothing is stored. Input is base64 or a data URL; PNG/JPEG/WebP/GIF only; 16 images, 8 MiB and 40 MP per image, with the pixel cap checked from the header before decoding. The model loads on first use; `Dockerfile.cloud` bakes it only with `--build-arg PALAZZO_VISION=1`.
- **feat: nullable `event_time` on stored memories + `time_field` selector on `palace_find`/`GET /find`** —
  `palace_store`/`palace_store_batch`/`POST /ingest` accept an optional `event_time`
  (RFC3339), the original time the underlying event happened (e.g. an email's Date
  header), independent of `timestamp` (still always the write-time stamp, unchanged).
  Omitted `event_time` writes no key to Qdrant — old points are untouched, no backfill.
  `palace_find`/`GET /find` gain `time_field` ("timestamp" default, or "event_time") to
  redirect `since`/`until` range filtering and the recency re-rank onto whichever field
  you mean; `since`/`until` with `time_field=event_time` naturally excludes points with
  no `event_time` set, and such points get no recency boost. Default behavior is
  byte-for-byte unchanged.
- **feat: `GET /stats` endpoint** — JSON palace stats (the `palace_status` view over
  HTTP): `collection`, `total`, facet counts by `wings`/`halls`/`categories`, plus
  `version` and `embedder`. Reuses `do_status`; shares the `/ingest` Palace. Auth-gated
  when `PALAZZO_AUTH=email`, open otherwise. Returns 503 if Qdrant is down. (`GET
  /metrics` remains the Prometheus scrape endpoint for time-series.)
- **feat: `GET /find` REST endpoint** — HTTP sibling of the `palace_find` MCP
  tool. Semantic search over the palace for non-MCP clients (built for the fugo
  workflow engine's palazzo RAG node). Query params map 1:1 to `palace_find`
  (`query` + `wing`/`category`/`room`/`hall`/`author`/`since`/`until`/`limit`/
  `recency_half_life_days`/`include_superseded`); returns a JSON array of
  `Memory` hits. Server-side fastembed; shares the `/ingest` Palace. Gated by
  `require_auth` when `PALAZZO_AUTH=email`, open when auth is off.

### Changes

- **change (all instances): searches hide not-yet-valid points**: default `palace_find`, `GET /find` and `/docs/search` now also exclude points whose `valid_from` is in the future, on top of those whose `valid_until` has passed. palazzo itself only ever writes `valid_from` as "now", so existing data is unaffected. New `valid_from` datetime index.

### Fixes

- **fix: Qdrant 1.19+ compatibility**: vector search moves from the legacy `POST /points/search` to the Query API (`POST /points/query`, available since Qdrant 1.10), because Qdrant 1.19 drops the search endpoints from its API. That covers `palace_find`, `GET /find`, dedup checks and `palace_find_images`. The smoke test passes against Qdrant 1.13.5, 1.17.1, 1.18.3, 1.19.2 and 1.20.2.
- **fix: image tools no longer advertised when vision is off**: `#[tool_handler]` defaults to a fresh full router on every call, so `palace_store_image`, `palace_find_images` and `palace_delete_images` were listed even without `PALAZZO_VISION` (calls failed with "disabled"). It now serves the trimmed router.
- **fix: embedder recycle loop**: after a recycle, the RSS watcher waits for 256 MB of new growth before recycling again, so a baseline above the threshold no longer rebuilds the text model on every idle tick. The default threshold rises to 2000 MB when vision is enabled.

### Security

- **security: bump `cookie` 0.18.1 → 0.18.3 (RUSTSEC-2026-0594, private-cookie nonces can repeat after fork) and `url` 2.5.8 → 2.5.9 (RUSTSEC-2026-0592, stack overflow in `Url::origin` on nested `blob:` URLs)**.
- **security: bump `rmcp` 3.1.2 → 3.11.0** (RUSTSEC-2026-0461: unbounded tool-schema cache in the Streamable HTTP server transport; also -0457 and -0462 in client code we don't use) **and `quinn-udp` 0.5.14 → 0.5.16** (RUSTSEC-2026-0538). Behaviour changes from rmcp: methods the server doesn't advertise (e.g. `resources/list`) return -32601. Checked: stdio smoke test, plus HTTP on protocols 2025-06-18 and 2025-11-25 and stale-session-after-restart (404, then re-initialize).
- **security: bump `tokio` 1.52.1 → 1.54.1** (RUSTSEC-2026-0386: `AsyncFd::new` and related constructors violate I/O safety). CI runs `cargo audit --deny warnings`, so this was blocking the pipeline.
- **security: bump `quinn-proto` 0.11.15 → 0.11.19 and `rustls` 0.23.45 → 0.23.46** (RUSTSEC-2026-0338..0342, -0346..0349: QUIC frame-handling panics/memory exhaustion; rustls secret-leaking `Debug`, ECH data leak, pre-auth Brotli allocation, key-exchange downgrade).
- **security: eMudhra CA distrust** — bump `rustls-webpki` 0.103.15 → 0.103.16 and `webpki-roots` / `webpki-root-certs` 1.0.7 → 1.0.10 (RUSTSEC-2026-0382 / CVE-2026-111943: compromised eMudhra intermediates). Outbound TLS (Qdrant, Ollama, HF model download) now refuses certs chaining to them.
- **security: hardened container image** — `Dockerfile.cloud` runtime moves from `debian:trixie-slim`
  to Chainguard `glibc-dynamic` (glibc, libstdc++, libgcc_s, CA certs; no shell, no package
  manager, no curl). Trivy: 188 OS vulns → 0. The Docker `HEALTHCHECK` is dropped (no curl in the
  image; Kubernetes uses its own HTTP probes on `/health`). Also `fastembed` now uses its rustls
  features instead of native-tls and drops the unused `image-models` default, so the binary no
  longer links OpenSSL (`libssl`/`libcrypto`) and the dependency tree shrinks 456 → 377 crates.
- **fix(deps): clear `cargo audit` gate** — bump `h2` 0.4.13 → 0.4.19 (RUSTSEC-2026-0258,
  unbounded empty DATA frames) and `rustls` 0.23.38 → 0.23.45 (RUSTSEC-2026-0285, TLS 1.3
  handshake messages accepted across encryption levels; pulls `aws-lc-rs`/`aws-lc-sys` and
  `rustls-webpki` forward). Also replaces yanked `chacha20` 0.10.0 → 0.10.2 and `der` 0.8.0 →
  0.8.2. Lockfile-only; unblocks the CI security stage.
- **fix(deps): bump `crossbeam-epoch` 0.9.18 → 0.9.20** — RUSTSEC-2026-0204
  (invalid pointer deref in the `fmt::Pointer` impl for `Atomic`/`Shared`).
  Semver-compatible patch bump; clears the `cargo_audit` gate that had been
  failing the CI `security` stage since early July and blocking the
  downstream package/deploy stages.

### Maintenance

- **chore: `.cargo/audit.toml`**: ignores RUSTSEC-2026-0543 (chrono unmaintained; informational, pulled in by rmcp, schemars and mcp-gain). It would otherwise fail CI's `cargo audit --deny warnings`.
- **chore: Rust 1.99 compatibility** — `AtomicU64::fetch_update` → `try_update` (deprecated in 1.99; CI builds with `-D warnings`).

## v0.14.2 — 2026-07-02

- Security + hardening pass: OAuth `redirect_uri` now host-exact validated
  (open-redirect / auth-code-capture fix), dep-free fixed-window rate limiting
  on `/authorize` `/token` `/whoami` `/register`, dedup widened top-1 → top-K
  plus intra-batch dedup, `palace_supersede` reports `ok:false` on nonexistent
  IDs, `Dockerfile.cloud` bakes the fastembed model at build time (no runtime
  HuggingFace egress). Bumped anyhow for RUSTSEC-2026-0190.
