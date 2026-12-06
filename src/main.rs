mod auth;
mod baselines;
mod compact;
mod docs;
mod embed;
mod embeddings;
mod extra;
mod image_args;
#[cfg(feature = "fastembed")]
mod images;
mod mcp;
mod oauth;
mod oidc;
mod openapi;
mod problem;
mod qdrant;
mod ratelimit;
mod schema;
mod svctoken;
mod telemetry;
#[cfg(test)]
mod testmock;
mod trace;
mod util;
mod v1;
#[cfg(feature = "fastembed")]
mod vision;
mod wal;

#[cfg(all(feature = "ollama", feature = "fastembed"))]
compile_error!(
    "features `ollama` and `fastembed` are mutually exclusive — pick one with --features, and --no-default-features if you want fastembed."
);

#[cfg(not(any(feature = "ollama", feature = "fastembed")))]
compile_error!("enable one of the embedding features: `ollama` (default) or `fastembed`.");

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use mcp_gain::Tracker;
use rmcp::{
    ServiceExt,
    transport::{
        stdio,
        streamable_http_server::{
            StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
        },
    },
};
use tokio_util::sync::CancellationToken;

use crate::embed::Embedder;
use crate::mcp::{MAX_STORE_BATCH, Palace, StoreBatchArgs, StoreBatchItem};
use crate::qdrant::{FindFilter, Qdrant};
use crate::wal::Wal;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string)
}

struct Config {
    #[cfg(all(feature = "ollama", not(feature = "fastembed")))]
    ollama_url: String,
    #[cfg(all(feature = "ollama", not(feature = "fastembed")))]
    ollama_model: String,
    qdrant_url: String,
    collection: String,
}

impl Config {
    fn from_env -> Self {
        Self {
            #[cfg(all(feature = "ollama", not(feature = "fastembed")))]
            ollama_url: env_or("OLLAMA_URL", "http://localhost:11434"),
            #[cfg(all(feature = "ollama", not(feature = "fastembed")))]
            ollama_model: env_or("OLLAMA_MODEL", "nomic-embed-text"),
            qdrant_url: env_or("QDRANT_URL", "http://localhost:6333"),
            collection: env_or("COLLECTION", "claude-memory"),
        }
    }

    fn make_palace(&self) -> Result<Palace> {
        self.make_palace_with_embedder(make_embedder(self)?)
    }

    fn make_palace_with_embedder(&self, embedder: Embedder) -> Result<Palace> {
        let qdrant = Qdrant::new(&self.qdrant_url, &self.collection);
        let wal = Wal::from_env;
        let tracker = make_tracker;
        Ok(Palace::new(embedder, qdrant, wal, tracker))
    }

    fn make_qdrant(&self) -> Qdrant {
        Qdrant::new(&self.qdrant_url, &self.collection)
    }
}

/// Where the gain analytics log lives. Defaults to `/var/lib/palazzo/usage.jsonl`
/// (matches the systemd unit's ReadWritePaths) but is overridable for local dev
/// or relocated deployments.
fn usage_log_path -> PathBuf {
    std::env::var("PALAZZO_USAGE_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/var/lib/palazzo/usage.jsonl"))
}

fn gain_enabled -> bool {
    !matches!(
        std::env::var("PALAZZO_GAIN_ENABLED").as_deref,
        Ok("0" | "false" | "no" | "off")
    )
}

fn make_tracker -> Tracker {
    Tracker::new(usage_log_path, gain_enabled, baselines::BASELINES)
}

/// `<crate version>+<8-char commit>` (see build.rs), e.g. `0.14.2+4aafed5a`. The
/// `+` suffix is semver build metadata, so it matches the `palazzo-<sha>` image tag.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+", env!("PALAZZO_GIT_SHA"));

const BACKEND: &str = if cfg!(feature = "fastembed") {
    "fastembed:NomicEmbedTextV15Q"
} else {
    "ollama"
};

#[cfg(all(feature = "ollama", not(feature = "fastembed")))]
fn make_embedder(cfg: &Config) -> Result<Embedder> {
    Ok(Embedder::new(&cfg.ollama_url, &cfg.ollama_model))
}

#[cfg(feature = "fastembed")]
fn make_embedder(_cfg: &Config) -> Result<Embedder> {
    Embedder::new
}

/// Attach image memories (separate `<COLLECTION>-images` collection) when
/// PALAZZO_VISION is on. Provisioning failures are logged, not fatal — same
/// policy as the text collection's ensure_indexes.
#[cfg(feature = "fastembed")]
async fn attach_images(cfg: &Config, palace: Palace) -> Palace {
    if !crate::vision::enabled {
        return palace;
    }
    let coll = crate::images::collection_name(&cfg.collection);
    let ip = crate::images::ImagePalace::new(
        crate::vision::VisionEmbedder::new,
        palace.embedder_arc,
        Qdrant::new(&cfg.qdrant_url, &coll),
        palace.wal_arc,
    );
    if let Err(e) = ip.ensure_indexes.await {
        tracing::warn!(collection = %coll, "image collection ensure_indexes: {e:#}");
    }
    tracing::info!(collection = %coll, "image memories enabled (palace_*_image tools, POST /images)");
    palace.with_images(ip)
}

#[cfg(not(feature = "fastembed"))]
async fn attach_images(_cfg: &Config, palace: Palace) -> Palace {
    palace
}

fn print_help {
    eprintln!(
        "palazzo {} — MCP server over Qdrant memory palace
Usage:
  palazzo                      Serve MCP over stdio (default)
  palazzo serve [--bind ADDR]  Serve MCP over Streamable HTTP at POST /mcp, plus sibling
                               HTTP endpoints, all under /v1: POST /v1/ingest (NDJSON bulk),
                               GET /v1/find, GET /v1/stats, GET /v1/export (NDJSON stream),
                               GET /v1/openapi.json, POST /v1/images, /v1/docs/* and
                               /v1/admin/service-tokens/* (service tokens), and
                               POST /v1/embeddings (OpenAI-compatible embeddings over the
                               shared fastembed model). The old unprefixed paths (/ingest,
                               /find, ...) still work for one version and answer with
                               `Deprecation: true` + `Link: <...>; rel=\"successor-version\"`.
                               /mcp, /health*, /metrics, /whoami and the OAuth routes are not versioned.
                               (default ADDR: 127.0.0.1:6334, override with PALAZZO_BIND)
  palazzo warm                 Download/load the embedding model into FASTEMBED_CACHE_DIR and exit (bake the model into a container image at build time).
  palazzo gain [--since-secs N] [--json]
                               Render the token-savings report from PALAZZO_USAGE_LOG.
                               Defaults to all-time text rendering; --json emits the structured Summary.
  palazzo ingest [--file PATH] [--json]
                               Bulk-ingest JSONL of palace_store_batch items. One item per line:
                               {{\"text\":...,\"category\":...,\"wing\":...,\"room\":...,\"hall\":...}}.
                               Reads stdin when --file is omitted. Chunks into MAX_STORE_BATCH groups.
                               Bypasses the MCP transcript — use this instead of palace_store_batch
                               when the agent context can't afford the round-trip cost of the texts.
  palazzo backfill-timestamps [--dry-run]
                               Set created_at/updated_at on points written before those fields
                               existed (from timestamp / valid_until). Payload only, idempotent.
  palazzo probe-find <query> [--limit N] [--ef a,b,c] [--vector-file F] [--dump-vector]
                               Search-recall diagnostic: unfiltered find with Qdrant defaults, each
                               hnsw_ef and exact search. Prints ids/scores/rooms only (see PALAZZO_HNSW_EF).
  palazzo --help               Show this message

Environment:
  OLLAMA_URL    (default http://localhost:11434)
  OLLAMA_MODEL  (default nomic-embed-text)
  QDRANT_URL    (default http://localhost:6333)
  COLLECTION    (default claude-memory)
  PALAZZO_WAL   (default ~/.palazzo/wal.jsonl)
  PALAZZO_BIND  (default 127.0.0.1:6334 in serve mode)
  PALAZZO_AUTH  (default off; 'email' gates /mcp + /ingest, stamps the author, and serves the
                OAuth Authenticate flow — clients hit /mcp, get a 401, and drive the browser login;
                'oidc' gates the same routes by validating a JWT access token from an external
                OIDC provider — no palazzo-hosted login, see PALAZZO_OIDC_* below)
  PALAZZO_AUTH_SIGNING_KEY (required when PALAZZO_AUTH=email; >=16 bytes, e.g. `openssl rand -base64 48`)
  PALAZZO_ALLOWED_EMAIL_DOMAINS (comma-separated allowlist for /whoami and OAuth /authorize; empty = any)
  PALAZZO_AUTH_ISSUER (canonical public base URL in OAuth metadata; default: derived from Host/X-Forwarded-Proto)
  PALAZZO_TOKEN_TTL_SECS (default 2592000 = 30 days; static /whoami paste-token lifetime)
  PALAZZO_ACCESS_TTL_SECS (default 3600 = 1 h; OAuth access-token lifetime, refreshed silently)
  PALAZZO_REFRESH_TTL_SECS (default 7776000 = 90 days; OAuth refresh-token lifetime)
  PALAZZO_OIDC_ISSUER  (required when PALAZZO_AUTH=oidc; e.g. https://kc.example/realms/adp)
  PALAZZO_OIDC_AUDIENCE (required when PALAZZO_AUTH=oidc; accepted if the token's aud contains it)
  PALAZZO_OIDC_ACCEPT_AZP (default off; 1 also accepts azp==audience — Keycloak often puts the
                client there with aud fixed to e.g. \"account\")
  PALAZZO_OIDC_JWKS_URL (default: discovered from PALAZZO_OIDC_ISSUER's /.well-known/openid-configuration)
  PALAZZO_OIDC_USERNAME_CLAIM (default preferred_username; falls back to email, then sub)
  PALAZZO_OIDC_LEEWAY_SECS (default 30; clock-skew tolerance for exp/nbf/iat)
  PALAZZO_ALLOWED_HOSTS (default localhost,127.0.0.1,::1 — set to \"*\" to disable DNS rebinding check)
  PALAZZO_MAX_INGEST_BYTES (default 67108864 = 64 MiB — body cap for POST /ingest; 32KB/item still enforced)
  FASTEMBED_BATCH_CHUNK (default 16 — fastembed sub-batch size; smaller = lower RSS, larger = faster)
  FASTEMBED_RECYCLE_RSS_MB (default 1500 — recycle the embedder when process RSS exceeds this; 0 disables)
  FASTEMBED_RECYCLE_IDLE_SECS (default 30 — only recycle after this many seconds with no embed activity)
  PALAZZO_USAGE_LOG (default /var/lib/palazzo/usage.jsonl — gain analytics JSONL)
  PALAZZO_GAIN_ENABLED (default 1; set 0/false/no/off to disable per-call recording)
  PALAZZO_HNSW_EF (unset = Qdrant default; Qdrant search beam width, e.g. 2048 for big dense palaces)
  PALAZZO_LOG_FORMAT (default text; 'json' switches to JSON lines — on stdout in `serve` mode,
                recommended for k8s log collection; stdio MCP mode always stays on stderr,
                whatever the format, since stdout is the MCP transport)
  OTEL_EXPORTER_OTLP_ENDPOINT (unset = no trace export; set to an OTLP/HTTP collector URL,
                e.g. http://localhost:4318, to enable OTLP trace export in any subcommand)
  OTEL_SERVICE_NAME (default palazzo; service.name reported on exported spans)
  RUST_LOG      (default palazzo=info)
",
        VERSION
    );
}

#[tokio::main]
async fn main -> Result<> {
    // nosemgrep: rust.lang.security.args.args -- argv is only matched against known subcommands; argv[0] is never used
    let args: Vec<String> = std::env::args.skip(1).collect;
    let subcommand = args.first.map(String::as_str);
    // JSON-on-stdout (O03/O04) is only ever selected for `serve`; every other
    // mode — stdio MCP in particular, where stdout is the transport — stays
    // on stderr regardless of PALAZZO_LOG_FORMAT. See src/telemetry.rs.
    let is_serve = matches!(subcommand, Some("serve"));
    let tracer_provider = crate::telemetry::init(is_serve);

    let result = match subcommand {
        None => run_stdio.await,
        Some("serve") => run_http(&args[1..]).await,
        Some("warm") => run_warm.await,
        Some("gain") => run_gain(&args[1..]),
        Some("ingest") => run_ingest(&args[1..]).await,
        Some("service-token") => crate::svctoken::run_cli(&args[1..]).await,
        Some("probe-find") => run_probe_find(&args[1..]).await,
        Some("backfill-timestamps") => run_backfill_timestamps(&args[1..]).await,
        Some("--help" | "-h") => {
            print_help;
            Ok()
        }
        Some("--version" | "-V") => {
            println!("palazzo {VERSION}");
            Ok()
        }
        Some(other) => {
            eprintln!("unknown argument: {other}");
            print_help;
            std::process::exit(2);
        }
    };

    // Flush any pending spans before exit (no-op when OTLP export is off).
    if let Some(provider) = tracer_provider {
        let _ = provider.shutdown;
    }
    result
}

async fn run_warm -> Result<> {
    let cfg = Config::from_env;
    let _ = make_embedder(&cfg)?;
    tracing::info!("fastembed model warmed into cache");
    #[cfg(feature = "fastembed")]
    if vision::enabled {
        let _ = vision::build_model?;
        tracing::info!("vision model (nomic-embed-vision-v1.5) warmed into cache");
    }
    Ok()
}

fn run_gain(rest: &[String]) -> Result<> {
    let mut since_secs: Option<u64> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < rest.len {
        match rest[i].as_str {
            "--since-secs" => {
                since_secs = Some(
                    rest.get(i + 1)
                        .ok_or_else(|| anyhow::anyhow!("--since-secs requires a value"))?
                        .parse
                        .context("--since-secs must be a non-negative integer")?,
                );
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => anyhow::bail!("unknown gain argument: {other}"),
        }
    }
    let since = since_secs.map(|s| chrono::Utc::now - chrono::Duration::seconds(s as i64));
    let tracker = make_tracker;
    let summary = tracker.summary(since)?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        print!("{}", mcp_gain::render_text(&summary, &baselines::header));
    }
    Ok()
}

async fn run_ingest(rest: &[String]) -> Result<> {
    use std::io::Read;

    let mut path: Option<PathBuf> = None;
    let mut as_json = false;
    let mut i = 0;
    while i < rest.len {
        match rest[i].as_str {
            "--file" => {
                path = Some(PathBuf::from(
                    rest.get(i + 1)
                        .ok_or_else(|| anyhow::anyhow!("--file requires a path"))?,
                ));
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => anyhow::bail!("unknown ingest argument: {other}"),
        }
    }

    let mut raw = String::new;
    match path.as_ref {
        Some(p) => {
            std::fs::File::open(p)
                .with_context(|| format!("open {p:?}"))?
                .read_to_string(&mut raw)?;
        }
        None => {
            std::io::stdin.read_to_string(&mut raw)?;
        }
    }
    let mut items: Vec<StoreBatchItem> = Vec::new;
    for (lineno, line) in raw.lines.enumerate {
        let trimmed = line.trim;
        if trimmed.is_empty || trimmed.starts_with('#') {
            continue;
        }
        let item: StoreBatchItem = serde_json::from_str(trimmed)
            .with_context(|| format!("parse item on line {}", lineno + 1))?;
        items.push(item);
    }
    if items.is_empty {
        anyhow::bail!("no items to ingest (input had no JSONL records)");
    }

    let cfg = Config::from_env;
    tracing::info!(
        backend = BACKEND,
        qdrant = %cfg.qdrant_url,
        collection = %cfg.collection,
        items = items.len,
        mode = "ingest",
        "palazzo ingest"
    );
    if let Err(e) = cfg.make_qdrant.ensure_indexes.await {
        tracing::warn!("ensure_indexes: {e:#}");
    }
    let palace = cfg.make_palace?;

    let total = items.len;
    let mut all_entries: Vec<crate::mcp::BatchStoreEntry> = Vec::with_capacity(total);
    let mut totals = crate::mcp::BatchCounts::default;
    let mut base_index: u32 = 0;
    while !items.is_empty {
        let take = items.len.min(MAX_STORE_BATCH);
        let chunk: Vec<StoreBatchItem> = items.drain(..take).collect;
        let args = StoreBatchArgs {
            items: chunk,
            skip_duplicates: None,
        };
        // CLI ingest is unauthenticated — no attributed author.
        let result = palace.do_store_batch(args, None).await?;
        totals.stored += result.counts.stored;
        totals.duplicates_returned += result.counts.duplicates_returned;
        totals.skipped_duplicates += result.counts.skipped_duplicates;
        totals.failed += result.counts.failed;
        for mut entry in result.items {
            entry.index += base_index;
            all_entries.push(entry);
        }
        base_index += MAX_STORE_BATCH as u32;
    }

    if as_json {
        let result = crate::mcp::BatchStoreResult {
            items: all_entries,
            counts: totals,
        };
        println!("{}", serde_json::to_string(&result)?);
    } else {
        eprintln!(
            "ingest: total={total} stored={} duplicates_returned={} skipped_duplicates={} failed={}",
            totals.stored, totals.duplicates_returned, totals.skipped_duplicates, totals.failed,
        );
        if totals.failed > 0 {
            for entry in all_entries.iter.filter(|e| !e.ok) {
                eprintln!(
                    "  [{}] FAILED: {}",
                    entry.index,
                    entry.error.as_deref.unwrap_or("(no error message)"),
                );
            }
            anyhow::bail!("{} item(s) failed", totals.failed);
        }
    }
    Ok()
}

/// POST /ingest handler. Accepts NDJSON in the body — one StoreBatchItem per line.
///
/// Streams progress as NDJSON: one `{"chunk":N,"counts":{...},"running":{...}}` line
/// per processed batch (default 256 items each), then a final
/// `{"done":true,"total":N,"counts":{...}}` line. Errors during processing emit a
/// `{"error":"..."}` line and close the response. Body parse failures still come
/// back as 400 with a plain-text body before any streaming starts.
///
/// The payload bytes flow through the HTTP body and never need to enter an MCP
/// transcript. Use this from agents for bulk migrations: `Bash(curl --data-binary)`
/// only puts the curl command in the conversation, not the file content.
/// `POST /images` — NDJSON, one `palace_store_image` item per line (max 16).
/// Stores sequentially (vision inference is CPU-heavy) and answers with a
/// per-item result plus counts.
#[cfg(feature = "fastembed")]
async fn images_handler(
    axum::extract::State(palace): axum::extract::State<std::sync::Arc<Palace>>,
    identity: Option<axum::Extension<crate::auth::AuthIdentity>>,
    body: String,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let Some(ip) = palace.images else {
        return crate::problem::problem(
            axum::http::StatusCode::NOT_FOUND,
            "not_enabled",
            "image memories are disabled (set PALAZZO_VISION=1)",
        );
    };
    let items = match crate::images::parse_ndjson(&body) {
        Ok(i) => i,
        Err(e) => {
            return crate::problem::problem(
                axum::http::StatusCode::BAD_REQUEST,
                "bad_request",
                e.to_string,
            );
        }
    };
    let author = identity.map(|axum::Extension(a)| a.0);
    let (mut stored, mut duplicates, mut failed) = (0u32, 0u32, 0u32);
    let mut out = Vec::with_capacity(items.len);
    for (index, item) in items.into_iter.enumerate {
        match ip.store(item, author.clone).await {
            Ok(r) => {
                if r.duplicate_of.is_some {
                    duplicates += 1;
                } else {
                    stored += 1;
                }
                out.push(serde_json::json!({"index": index, "ok": true, "result": r}));
            }
            Err(e) => {
                failed += 1;
                out.push(
                    serde_json::json!({"index": index, "ok": false, "error": format!("{e:#}")}),
                );
            }
        }
    }
    axum::Json(serde_json::json!({
        "collection": ip.collection,
        "items": out,
        "counts": {"stored": stored, "duplicates": duplicates, "failed": failed},
    }))
    .into_response
}

async fn ingest_handler(
    axum::extract::State(palace): axum::extract::State<std::sync::Arc<Palace>>,
    identity: Option<axum::Extension<crate::auth::AuthIdentity>>,
    body: String,
) -> axum::response::Response {
    // Present only when auth is enabled and the request carried a valid bearer
    // (the require_auth middleware injects it). None for unauthenticated ingest.
    let author = identity.map(|axum::Extension(a)| a.0);

    let mut items: Vec<StoreBatchItem> = Vec::new;
    for (lineno, line) in body.lines.enumerate {
        let trimmed = line.trim;
        if trimmed.is_empty || trimmed.starts_with('#') {
            continue;
        }
        match serde_json::from_str::<StoreBatchItem>(trimmed) {
            Ok(it) => items.push(it),
            Err(e) => {
                return crate::problem::problem(
                    axum::http::StatusCode::BAD_REQUEST,
                    "bad_request",
                    format!("parse error on line {}: {e}", lineno + 1),
                );
            }
        }
    }
    if items.is_empty {
        return crate::problem::problem(
            axum::http::StatusCode::BAD_REQUEST,
            "bad_request",
            "empty body — expected NDJSON of StoreBatchItem records",
        );
    }

    let total = items.len;
    metrics::counter!("palazzo_ingest_items_total").increment(total as u64);
    tracing::info!(items = total, "POST /ingest streaming start");

    let stream = async_stream::stream! {
        let mut totals = crate::mcp::BatchCounts::default;
        let mut chunk_idx: u32 = 0;
        while !items.is_empty {
            let take = items.len.min(MAX_STORE_BATCH);
            let chunk: Vec<StoreBatchItem> = items.drain(..take).collect;
            let chunk_len = chunk.len;
            let args = StoreBatchArgs {
                items: chunk,
                skip_duplicates: None,
            };
            match palace.do_store_batch(args, author.clone).await {
                Ok(result) => {
                    totals.stored += result.counts.stored;
                    totals.duplicates_returned += result.counts.duplicates_returned;
                    totals.skipped_duplicates += result.counts.skipped_duplicates;
                    totals.failed += result.counts.failed;
                    let dedup_against: Vec<u64> = result
                        .items
                        .iter
                        .filter_map(|e| e.duplicate_of)
                        .collect;
                    let line = serde_json::json!({
                        "chunk": chunk_idx,
                        "items_in_chunk": chunk_len,
                        "counts": result.counts,
                        "dedup_against": dedup_against,
                        "running": totals,
                    });
                    yield Ok::<_, std::io::Error>(axum::body::Bytes::from(format!("{line}\n")));
                }
                Err(e) => {
                    let line = serde_json::json!({
                        "chunk": chunk_idx,
                        "error": format!("{e:#}"),
                        "running": totals,
                    });
                    yield Ok(axum::body::Bytes::from(format!("{line}\n")));
                    return;
                }
            }
            chunk_idx += 1;
        }
        let line = serde_json::json!({
            "done": true,
            "total": total,
            "counts": totals,
        });
        yield Ok(axum::body::Bytes::from(format!("{line}\n")));
    };

    axum::response::Response::builder
        .status(axum::http::StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "application/x-ndjson")
        .header("X-Accel-Buffering", "no")
        .body(axum::body::Body::from_stream(stream))
        .unwrap
}

/// GET /find handler. HTTP sibling of the palace_find MCP tool: semantic search
/// over the palace via the same server-side fastembed embed + Qdrant search path,
/// with the same filters. Query params map 1:1 to FindArgs
/// (query required; wing/category/room/hall/version/since/until/limit/
/// recency_half_life_days/include_superseded/keywords/hybrid/wing_any/
/// category_any/room_any/hall_any/exclude_wing/exclude_category/exclude_room/
/// exclude_hall optional — the `_any`/`exclude_*` ones accept repeated params
/// or one comma-separated value, same as `keywords`). Returns a JSON array of
/// hits in the Memory shape (id, score, text, wing/room/hall/category,
/// timestamp, plus any optional fields) in full format; compact format adds
/// `excluded` when an exclude_* filter was set. Auth-gated when
/// PALAZZO_AUTH=email, open otherwise.
/// 400 problem+json for a query string the `Query` extractor rejected
/// (missing or mistyped parameter). The rejection text names the parameter.
fn bad_query(rej: axum::extract::rejection::QueryRejection) -> axum::response::Response {
    crate::problem::problem(
        axum::http::StatusCode::BAD_REQUEST,
        "bad_request",
        rej.body_text,
    )
}

/// Every `FindArgs` field that's a `Vec<String>` under the hood (deserialized
/// via `de_string_list`) — each needs its repeated-param form pre-merged by
/// `merge_repeated_query_param` before `serde_urlencoded` ever sees it.
const LIST_QUERY_PARAMS: [&str; 9] = [
    "keywords",
    "wing_any",
    "category_any",
    "room_any",
    "hall_any",
    "exclude_wing",
    "exclude_category",
    "exclude_room",
    "exclude_hall",
];

/// Merge repeated `key=` pairs in a raw query string into one comma-joined
/// pair. `serde_urlencoded` (which GET /find deserializes `FindArgs` through
/// directly, see below) errors on a duplicate struct field — `keywords=a&
/// keywords=b` would otherwise fail with "duplicate field" rather than
/// populating `Vec<String>` — so the repeated-param form is folded into the
/// single comma-separated form `FindArgs::keywords`'s deserializer already
/// accepts (the same form a caller can pass directly: `keywords=a,b`).
fn merge_repeated_query_param(raw: &str, key: &str) -> String {
    let mut others: Vec<&str> = Vec::new;
    let mut matched: Vec<String> = Vec::new;
    for pair in raw.split('&') {
        if pair.is_empty {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let decoded_key = percent_encoding::percent_decode_str(k).decode_utf8_lossy;
        if decoded_key == key {
            let decoded_val = percent_encoding::percent_decode_str(v)
                .decode_utf8_lossy
                .replace('+', " ");
            if !decoded_val.trim.is_empty {
                matched.push(decoded_val.trim.to_string);
            }
        } else {
            others.push(pair);
        }
    }
    if matched.is_empty {
        return raw.to_string;
    }
    let joined = matched.join(",");
    let encoded =
        percent_encoding::utf8_percent_encode(&joined, percent_encoding::NON_ALPHANUMERIC);
    let mut out = others.join("&");
    if !out.is_empty {
        out.push('&');
    }
    out.push_str(key);
    out.push('=');
    out.push_str(&encoded.to_string);
    out
}

async fn find_handler(
    axum::extract::State(palace): axum::extract::State<std::sync::Arc<Palace>>,
    uri: axum::http::Uri,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    // Manual deserialization (not axum's Query<FindArgs> extractor) so a
    // repeated `keywords=` param can be pre-merged into one comma-joined
    // value before serde_urlencoded ever sees the struct — see
    // merge_repeated_query_param's doc comment.
    let raw = uri.query.unwrap_or("");
    let mut merged = raw.to_string;
    for key in LIST_QUERY_PARAMS {
        merged = merge_repeated_query_param(&merged, key);
    }
    let mut args: crate::mcp::FindArgs = match serde_urlencoded::from_str(&merged) {
        Ok(a) => a,
        Err(e) => {
            return crate::problem::problem(
                axum::http::StatusCode::BAD_REQUEST,
                "bad_request",
                e.to_string,
            );
        }
    };
    // REST default limit is 10 (the MCP tool defaults to 5); do_find clamps 1..=20.
    args.limit.get_or_insert(10);
    metrics::counter!("palazzo_http_find_total").increment(1);
    let compact = match crate::compact::is_compact(args.format.as_deref) {
        Ok(c) => c,
        Err(e) => {
            return crate::problem::problem(
                axum::http::StatusCode::BAD_REQUEST,
                "bad_request",
                format!("{e:#}"),
            );
        }
    };
    let query = args.query.clone;
    match palace.do_find_counted(args).await {
        Ok((hits, dropped, excluded)) if compact => axum::Json(crate::compact::compact_find(
            &hits,
            &query,
            dropped,
            excluded.as_ref,
        ))
        .into_response,
        Ok((hits, _, _)) => axum::Json(hits).into_response,
        Err(e) => crate::problem::problem(
            axum::http::StatusCode::BAD_REQUEST,
            "bad_request",
            format!("{e:#}"),
        ),
    }
}

/// GET /stats handler. JSON palace stats — the palace_status view over HTTP:
/// `collection`, `total` point count, and facet counts by `wings`/`halls`/
/// `categories`, plus the running `version` and `embedder` backend. Reuses
/// do_status; shares the /ingest Palace. Auth-gated when PALAZZO_AUTH=email.
async fn stats_handler(
    axum::extract::State(palace): axum::extract::State<std::sync::Arc<Palace>>,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    match palace.do_status.await {
        Ok(mut v) => {
            if let Some(obj) = v.as_object_mut {
                obj.insert("version".into, VERSION.into);
                obj.insert("embedder".into, BACKEND.into);
            }
            axum::Json(v).into_response
        }
        Err(e) => crate::problem::internal_error(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "qdrant_unavailable",
            "qdrant unavailable",
            e,
        ),
    }
}

/// `POST /v1/ingest` (+ the deprecated `/ingest` alias).
fn ingest_router(palace: Arc<Palace>, max_ingest: usize) -> axum::Router {
    axum::Router::new
        .route("/v1/ingest", axum::routing::post(ingest_handler))
        .route("/ingest", axum::routing::post(ingest_handler))
        .layer(axum::extract::DefaultBodyLimit::max(max_ingest))
        .with_state(palace)
}

/// `GET /v1/find` (+ the deprecated `/find` alias).
fn find_router(palace: Arc<Palace>) -> axum::Router {
    axum::Router::new
        .route("/v1/find", axum::routing::get(find_handler))
        .route("/find", axum::routing::get(find_handler))
        .with_state(palace)
}

/// `GET /v1/stats` (+ the deprecated `/stats` alias).
fn stats_router(palace: Arc<Palace>) -> axum::Router {
    axum::Router::new
        .route("/v1/stats", axum::routing::get(stats_handler))
        .route("/stats", axum::routing::get(stats_handler))
        .with_state(palace)
}

/// `GET /v1/export` (+ the deprecated `/export` alias).
fn export_router(qdrant: Arc<Qdrant>) -> axum::Router {
    axum::Router::new
        .route("/v1/export", axum::routing::get(export_handler))
        .route("/export", axum::routing::get(export_handler))
        .with_state(qdrant)
}

/// `GET /v1/openapi.json` (+ the deprecated `/openapi.json` alias).
fn openapi_router -> axum::Router {
    axum::Router::new
        .route(
            "/v1/openapi.json",
            axum::routing::get(crate::openapi::openapi_handler),
        )
        .route(
            "/openapi.json",
            axum::routing::get(crate::openapi::openapi_handler),
        )
}

struct HealthState {
    qdrant_up: Arc<AtomicBool>,
}

async fn health_handler(
    axum::extract::State(state): axum::extract::State<Arc<HealthState>>,
) -> axum::Json<serde_json::Value> {
    let qdrant = if state.qdrant_up.load(Ordering::Relaxed) {
        "up"
    } else {
        "down"
    };
    // The embedder is constructed before the listener binds, so reaching this
    // handler implies it loaded; report the backend rather than a fake status.
    axum::Json(serde_json::json!({
        "status": "ok",
        "version": VERSION,
        "qdrant": qdrant,
        "embedder": BACKEND,
    }))
}

/// `GET /health/live`: the process is up and serving. Never checks
/// dependencies, so a Qdrant outage doesn't get the pod restarted.
async fn health_live_handler -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({ "status": "ok", "version": VERSION }))
}

/// `GET /health/ready`: 200 when Qdrant answered the last check (every 30 s),
/// 503 otherwise, so the platform stops routing traffic to a pod that can't
/// serve searches. The embedder is loaded before the listener binds.
async fn health_ready_handler(
    axum::extract::State(state): axum::extract::State<Arc<HealthState>>,
) -> (axum::http::StatusCode, axum::Json<serde_json::Value>) {
    if state.qdrant_up.load(Ordering::Relaxed) {
        (
            axum::http::StatusCode::OK,
            axum::Json(
                serde_json::json!({ "status": "ready", "qdrant": "up", "version": VERSION }),
            ),
        )
    } else {
        (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(
                serde_json::json!({ "status": "unavailable", "qdrant": "down", "version": VERSION }),
            ),
        )
    }
}

/// Query params for `GET /export`.
#[derive(serde::Deserialize)]
struct ExportParams {
    #[serde(default = "default_true")]
    vectors: bool,
    #[serde(default)]
    wing: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    room: Option<String>,
    #[serde(default)]
    hall: Option<String>,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    since: Option<String>,
    #[serde(default)]
    until: Option<String>,
    #[serde(default)]
    include_superseded: bool,
}

fn default_true -> bool {
    true
}

/// GET /export handler. Streams the collection as NDJSON via the scroll API.
async fn export_handler(
    axum::extract::State(qdrant): axum::extract::State<Arc<Qdrant>>,
    query: Result<axum::extract::Query<ExportParams>, axum::extract::rejection::QueryRejection>,
) -> axum::response::Response {
    let params = match query {
        Ok(axum::extract::Query(p)) => p,
        Err(rej) => return bad_query(rej),
    };
    // Validate RFC3339 timestamps up front.
    for (name, val) in [("since", &params.since), ("until", &params.until)] {
        if let Some(s) = val
            && crate::util::parse_rfc3339(s).is_none
        {
            return crate::problem::problem(
                axum::http::StatusCode::BAD_REQUEST,
                "bad_request",
                format!(
                    "{name} must be RFC3339 second-precision UTC (e.g. 2026-04-20T00:00:00Z), got {s:?}"
                ),
            );
        }
    }

    // Build the filter.
    let exclude_superseded_before = if params.include_superseded {
        None
    } else {
        Some(crate::util::now_rfc3339)
    };
    let filter = FindFilter {
        wing: params.wing.map(|w| w.trim.to_string),
        category: params.category.map(|c| c.trim.to_string),
        room: params.room.map(|r| r.trim.to_string),
        hall: params.hall.map(|h| h.trim.to_string),
        author: params.author.map(|a| a.trim.to_lowercase),
        since: params.since,
        until: params.until,
        exclude_superseded_before,
        ..FindFilter::default
    };

    metrics::counter!("palazzo_export_requests_total").increment(1);
    tracing::info!(vectors = params.vectors, "GET /export streaming start");

    const PAGE_SIZE: usize = 256;
    let qdrant_for_stream = qdrant.clone;
    let stream = async_stream::stream! {
        let mut offset: Option<serde_json::Value> = None;
        let mut total_points = 0u64;

        loop {
            match qdrant_for_stream.scroll(PAGE_SIZE, offset.clone, &filter, params.vectors).await {
                Ok((points, next_offset)) => {
                    let page_count = points.len;
                    for pt in points {
                        total_points += 1;
                        match serde_json::to_string(&pt) {
                            Ok(line) => {
                                yield Ok::<_, std::io::Error>(
                                    axum::body::Bytes::from(format!("{line}\n"))
                                );
                                metrics::counter!("palazzo_export_points_total").increment(1);
                            }
                            Err(e) => {
                                let err_line = serde_json::json!({
                                    "error": format!("serialize point: {e}"),
                                });
                                yield Ok(axum::body::Bytes::from(format!("{err_line}\n")));
                                return;
                            }
                        }
                    }
                    if next_offset.is_none || page_count < PAGE_SIZE {
                        // No more pages.
                        break;
                    }
                    offset = next_offset;
                }
                Err(e) => {
                    let err_line = serde_json::json!({
                        "error": format!("{e:#}"),
                    });
                    yield Ok(axum::body::Bytes::from(format!("{err_line}\n")));
                    return;
                }
            }
        }

        tracing::info!(total = total_points, "GET /export streaming complete");
    };

    axum::response::Response::builder
        .status(axum::http::StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "application/x-ndjson")
        .header("X-Accel-Buffering", "no")
        .body(axum::body::Body::from_stream(stream))
        .unwrap
}

async fn run_stdio -> Result<> {
    let cfg = Config::from_env;
    tracing::info!(
        backend = BACKEND,
        qdrant = %cfg.qdrant_url,
        collection = %cfg.collection,
        mode = "stdio",
        "palazzo starting"
    );

    if let Err(e) = cfg.make_qdrant.ensure_indexes.await {
        tracing::warn!("ensure_indexes: {e:#}");
    }

    let palace = attach_images(&cfg, cfg.make_palace?).await;
    let service = palace.serve(stdio).await.inspect_err(|e| {
        tracing::error!("mcp serve: {e:?}");
    })?;
    service.waiting.await?;
    Ok()
}

async fn run_http(rest: &[String]) -> Result<> {
    let mut bind = std::env::var("PALAZZO_BIND").unwrap_or_else(|_| "127.0.0.1:6334".into);
    let mut i = 0;
    while i < rest.len {
        match rest[i].as_str {
            "--bind" => {
                bind = rest
                    .get(i + 1)
                    .ok_or_else(|| anyhow::anyhow!("--bind requires an address"))?
                    .clone;
                i += 2;
            }
            other => anyhow::bail!("unknown serve argument: {other}"),
        }
    }

    let cfg = Config::from_env;
    let auth = crate::auth::AuthConfig::from_env?;
    // Only built in oidc mode: JWKS-backed JWT verifier (src/oidc.rs). The
    // background refresh loop is started further down, once logging for it
    // is in place.
    let oidc_verifier: Option<crate::oidc::OidcVerifier> = match auth.mode {
        crate::auth::AuthMode::Oidc => Some(crate::oidc::OidcVerifier::from_env?),
        crate::auth::AuthMode::Off | crate::auth::AuthMode::Email => None,
    };
    tracing::info!(
        backend = BACKEND,
        qdrant = %cfg.qdrant_url,
        collection = %cfg.collection,
        bind = %bind,
        mode = "streamable-http",
        auth = match auth.mode {
            crate::auth::AuthMode::Off => "off",
            crate::auth::AuthMode::Email => "email",
            crate::auth::AuthMode::Oidc => "oidc",
        },
        "palazzo starting"
    );
    match (&auth.mode, &oidc_verifier) {
        (crate::auth::AuthMode::Email, _) => {
            tracing::info!(
                "attribution ON: /mcp and /ingest require a bearer token; mint one at GET /whoami"
            );
        }
        (crate::auth::AuthMode::Oidc, Some(v)) => {
            tracing::info!(
                issuer = %v.issuer,
                "auth ON (oidc): /mcp and /ingest require a valid OIDC access token from this issuer"
            );
            // Fetch now; retry on failure; refresh hourly on success. Requests
            // 503 with jwks_unavailable until the first fetch lands.
            v.spawn_background_refresh;
        }
        _ => {}
    }

    if let Err(e) = cfg.make_qdrant.ensure_indexes.await {
        tracing::warn!("ensure_indexes: {e:#}");
    }

    let metrics_handle = metrics_exporter_prometheus::PrometheusBuilder::new
        .install_recorder
        .expect("prometheus recorder");

    let ct = CancellationToken::new;
    let ct_child = ct.child_token;
    // Stateless by default since v0.19.1: no Mcp-Session-Id is issued, every
    // request stands alone, and a stale session id from before a restart is
    // ignored instead of answering 404. Redeploys no longer cut MCP
    // conversations, and any replica can serve any request (Blueprint SC01/SC02).
    // Verified with a raw 2025-06-18 client and with Claude Code (GET /mcp
    // answers 405, which the spec allows and both clients handle). Clients on
    // the 2026-07-28 protocol were stateless already. PALAZZO_LEGACY_SESSION_MODE=true
    // restores the old in-memory sessions.
    let legacy_session_mode = std::env::var("PALAZZO_LEGACY_SESSION_MODE")
        .map(|v| matches!(v.trim, "true" | "1" | "on"))
        .unwrap_or(false);
    let mut http_config = StreamableHttpServerConfig::default
        .with_cancellation_token(ct_child)
        .with_legacy_session_mode(legacy_session_mode);
    match std::env::var("PALAZZO_ALLOWED_HOSTS") {
        Ok(raw) if raw.trim == "*" => {
            tracing::warn!(
                "PALAZZO_ALLOWED_HOSTS=* — DNS rebinding protection DISABLED. Ensure the listener is behind a trusted reverse proxy or firewall."
            );
            http_config = http_config.disable_allowed_hosts;
        }
        Ok(raw) => {
            let hosts: Vec<String> = raw
                .split(',')
                .map(|s| s.trim.to_string)
                .filter(|s| !s.is_empty)
                .collect;
            tracing::info!(?hosts, "Host header allowlist");
            http_config = http_config.with_allowed_hosts(hosts);
        }
        Err(_) => {
            tracing::info!(
                "Host header allowlist defaults to localhost/127.0.0.1/::1 — set PALAZZO_ALLOWED_HOSTS to accept remote clients."
            );
        }
    }

    // Single Embedder shared across all MCP sessions and /ingest.
    // Embedder::Clone shares the inner Arc<Mutex<TextEmbedding>> and Arc<AtomicU64>
    // so there is exactly one TextEmbedding in memory and one background watcher,
    // regardless of how many concurrent sessions are open. Per-session Palace
    // instances each hold a clone of this same Arc — no additional model loads.
    let shared_embedder = make_embedder(&cfg)?;
    // Build ONE Palace and share it everywhere. Every field (embedder/qdrant/wal/
    // tracker) is Arc-backed, so `Palace: Clone` is a cheap Arc-bump and all clones
    // share the same Qdrant client, WAL, tracker and embedder. This is load-bearing
    // under rmcp 3.x's stateless streamable-HTTP transport: the service factory runs
    // per REQUEST, so building a Palace per call would spin up a fresh reqwest/Qdrant
    // client on every tool call. Build once, clone in.
    let palace = attach_images(
        &cfg,
        cfg.make_palace_with_embedder(shared_embedder.clone)?,
    )
    .await;
    let ingest_palace = std::sync::Arc::new(palace.clone);
    // Clone for the /v1/embeddings route. Embedder::Clone shares the inner model Arc.
    let embed_for_v1 = shared_embedder.clone;
    let cfg = std::sync::Arc::new(cfg);
    // The factory returns a fresh Palace handle per request — a cheap clone of the
    // shared one. No idle-session TTL: rmcp's default keep_alive is 300s, after which
    // an idle session is evicted and the client's next call 404s (agents idle between
    // tool calls — the "lose MCP mid-insertion" annoyance). With keep_alive=None a
    // session ends only when the process restarts, so the sole 404 window is a
    // redeploy/crash. Zombie sessions from crashed clients are cheap (one HashMap
    // entry) and cleared on the next restart. (No-op when legacy_session_mode=false.)
    let mut session_mgr = LocalSessionManager::default;
    session_mgr.session_config.keep_alive = None;
    let extra_http_config = http_config.clone;
    let service = StreamableHttpService::new(
        move || Ok(palace.clone),
        std::sync::Arc::new(session_mgr),
        http_config,
    );

    let max_ingest = std::env::var("PALAZZO_MAX_INGEST_BYTES")
        .ok
        .and_then(|s| s.parse::<usize>.ok)
        .unwrap_or(64 * 1024 * 1024);
    tracing::info!(max_ingest_bytes = max_ingest, "POST /ingest body cap");

    // Qdrant liveness poller — cached, refreshed every 30 s. /health reads the flag
    // without touching Qdrant, so the probe is cheap regardless of poll cadence.
    let qdrant_for_health = cfg.make_qdrant;
    let qdrant_up = Arc::new(AtomicBool::new(false));
    {
        let ok = qdrant_for_health
            .count(&FindFilter::default)
            .await
            .is_ok;
        qdrant_up.store(ok, Ordering::Relaxed);
        tracing::info!(qdrant_up = ok, "initial qdrant health check");
    }
    {
        let poller_qdrant = qdrant_for_health;
        let flag = qdrant_up.clone;
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_secs(30));
            ticker.tick.await; // skip first immediate tick — already checked above
            loop {
                ticker.tick.await;
                let ok = poller_qdrant.count(&FindFilter::default).await.is_ok;
                flag.store(ok, Ordering::Relaxed);
                tracing::debug!(qdrant_up = ok, "qdrant health poll");
            }
        });
    }
    let health_state = Arc::new(HealthState { qdrant_up });

    let mut ingest_route = ingest_router(ingest_palace.clone, max_ingest);
    // GET /find — HTTP sibling of palace_find (semantic search). Shares the same
    // Palace (embedder + Qdrant) as /ingest. Gated by require_auth when
    // PALAZZO_AUTH=email (like /ingest and /mcp), open when auth is off.
    let mut find_route = find_router(ingest_palace.clone);
    // GET /openapi.json — the OpenAPI 3.1 document (docs/openapi.json).
    // Gated the same as /find when PALAZZO_AUTH=email, open otherwise.
    let mut openapi_route = openapi_router;
    // GET /stats — JSON palace stats (palace_status over HTTP): collection, total,
    // facet counts by wing/hall/category, + version & embedder. Shares the Palace;
    // gated like /find (auth when PALAZZO_AUTH=email, open otherwise).
    let mut stats_route = stats_router(ingest_palace.clone);
    // POST /images — NDJSON bulk store of image memories (the /ingest of the
    // image collection). Mounted only when image memories are on; gated like
    // /ingest when PALAZZO_AUTH=email.
    #[cfg(feature = "fastembed")]
    let mut images_route = if ingest_palace.images.is_some {
        axum::Router::new
            .route("/v1/images", axum::routing::post(images_handler))
            .route("/images", axum::routing::post(images_handler))
            .layer(axum::extract::DefaultBodyLimit::max(
                crate::vision::MAX_BODY_BYTES,
            ))
            .with_state(ingest_palace.clone)
    } else {
        axum::Router::new
    };
    #[cfg(not(feature = "fastembed"))]
    let mut images_route = axum::Router::new;
    // Service /docs API: verifies Ed25519 service tokens against the public keys
    // baked into the build (service-trust.pub) or PALAZZO_SERVICE_PUBKEYS. No key
    // → 404 not_enabled. Tokens are minted offline by the private-key holder.
    let docs_keys = match crate::svctoken::trusted_pubkeys {
        Ok(k) => k,
        Err(e) => {
            tracing::error!("service token public keys invalid, service /docs API DISABLED: {e:#}");
            Vec::new
        }
    };
    let docs_verifier = std::sync::Arc::new(crate::svctoken::Verifier::new(
        docs_keys,
        cfg.collection.clone,
        crate::svctoken::default_revoked_path,
    ));
    tracing::info!(
        enabled = docs_verifier.is_enabled,
        trusted_keys = docs_verifier.key_count,
        audience = %cfg.collection,
        "service /docs API"
    );
    // Extra collections (e.g. an archive) under /<name>/…, gated by service
    // tokens bound to that collection (same keys and revocation list as /docs).
    // Same embedder; never self-provisioned.
    let extras_route = crate::extra::mount_all(
        &crate::extra::from_env,
        &ingest_palace,
        &cfg.qdrant_url,
        &docs_verifier,
        &extra_http_config,
    )
    .await;
    let docs_route = crate::docs::router(crate::docs::DocsState::new(
        ingest_palace.embedder_arc,
        std::sync::Arc::new(cfg.make_qdrant),
        ingest_palace.wal_arc,
        docs_verifier,
    ));
    let health_route = axum::Router::new
        .route("/health", axum::routing::get(health_handler))
        .route("/health/live", axum::routing::get(health_live_handler))
        .route("/health/ready", axum::routing::get(health_ready_handler))
        .with_state(health_state);
    let qdrant_for_export = Arc::new(cfg.make_qdrant);
    let mut export_route = export_router(qdrant_for_export);
    let metrics_route = axum::Router::new.route(
        "/metrics",
        axum::routing::get(move || {
            if let Some(rss) = crate::util::process_rss_bytes {
                metrics::gauge!("process_resident_memory_bytes").set(rss as f64);
            }
            let body = metrics_handle.render;
            async move { body }
        }),
    );
    #[cfg(feature = "fastembed")]
    let vision_on = crate::vision::enabled;
    #[cfg(not(feature = "fastembed"))]
    let vision_on = false;
    let embeddings_route = axum::Router::new
        .route(
            "/v1/embeddings",
            axum::routing::post(crate::embeddings::embeddings_handler),
        )
        .route(
            "/v1/models",
            axum::routing::get(move || async move {
                axum::Json(crate::embeddings::models_body(vision_on))
            }),
        )
        .with_state(embed_for_v1);
    // POST /v1/image-embeddings — opt-in (PALAZZO_VISION), open like /v1/embeddings.
    // Own body cap: images are far larger than the default 2 MB axum limit.
    #[cfg(feature = "fastembed")]
    let embeddings_route = if vision_on {
        tracing::info!(
            max_images = crate::vision::MAX_IMAGES,
            max_image_bytes = crate::vision::MAX_IMAGE_BYTES,
            "POST /v1/image-embeddings enabled (model loads on first request)"
        );
        embeddings_route.merge(
            axum::Router::new
                .route(
                    "/v1/image-embeddings",
                    axum::routing::post(crate::vision::image_embeddings_handler),
                )
                .with_state(
                    ingest_palace
                        .images
                        .map(|ip| ip.vision.clone)
                        .unwrap_or_else(crate::vision::VisionEmbedder::new),
                )
                .layer(axum::extract::DefaultBodyLimit::max(
                    crate::vision::MAX_BODY_BYTES,
                )),
        )
    } else {
        embeddings_route
    };

    // MCP, ingest, find, stats, openapi, images and export are gated with a bearer
    // middleware whenever auth isn't off — which middleware depends on the
    // mode: `email` validates palazzo's own HS256 tokens (src/auth.rs),
    // `oidc` validates an external IdP's JWTs against its JWKS
    // (src/oidc.rs). /export (+ /v1/export) is gated too: it streams the
    // whole collection. /health, /metrics and the OpenAI-compatible /v1
    // embedding routes stay open in both modes. /whoami and palazzo's own OAuth AS routes are `email`-only
    // — in `oidc` mode there is no palazzo-hosted login, only the RFC 9728
    // protected-resource document pointing at the external issuer.
    let limiter = crate::ratelimit::RateLimiter::new(60, 60);
    let mut mcp_route = axum::Router::new.nest_service("/mcp", service);
    match (&auth.mode, &oidc_verifier) {
        (crate::auth::AuthMode::Email, _) => {
            mcp_route = mcp_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            ingest_route = ingest_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            find_route = find_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            openapi_route = openapi_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            stats_route = stats_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            images_route = images_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
            export_route = export_route.layer(axum::middleware::from_fn_with_state(
                auth.clone,
                crate::auth::require_auth,
            ));
        }
        (crate::auth::AuthMode::Oidc, Some(v)) => {
            mcp_route = mcp_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            ingest_route = ingest_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            find_route = find_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            openapi_route = openapi_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            stats_route = stats_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            images_route = images_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
            export_route = export_route.layer(axum::middleware::from_fn_with_state(
                v.clone,
                crate::oidc::require_auth_oidc,
            ));
        }
        (crate::auth::AuthMode::Oidc, None) => unreachable!("oidc mode always builds a verifier"),
        (crate::auth::AuthMode::Off, _) => {}
    }

    // Static token-mint page — only exists for `email` mode (palazzo IS the
    // IdP there). In `oidc` mode tokens come from the external issuer.
    let whoami_route = if auth.mode == crate::auth::AuthMode::Email {
        axum::Router::new
            .route(
                "/whoami",
                axum::routing::get(crate::auth::whoami_get).post(crate::auth::whoami_post),
            )
            .with_state(auth.clone)
            .layer(axum::middleware::from_fn_with_state(
                limiter.clone,
                crate::ratelimit::rate_limit,
            ))
    } else {
        axum::Router::new
    };

    // OAuth 2.1 Authorization Server endpoints (the "Authenticate" button
    // flow) — `email` mode only: that's palazzo acting as its own AS. In
    // `oidc` mode palazzo is a resource server, not an AS, so only the RFC
    // 9728 protected-resource document is served (pointing at the external
    // issuer so MCP clients can still discover where to log in).
    let oauth_routes = match (&auth.mode, &oidc_verifier) {
        (crate::auth::AuthMode::Email, _) => {
            let st = crate::oauth::OAuthState::new(auth.clone);
            axum::Router::new
                .route(
                    "/.well-known/oauth-protected-resource",
                    axum::routing::get(crate::oauth::protected_resource),
                )
                .route(
                    "/.well-known/oauth-authorization-server",
                    axum::routing::get(crate::oauth::authorization_server),
                )
                .route("/register", axum::routing::post(crate::oauth::register))
                .route(
                    "/authorize",
                    axum::routing::get(crate::oauth::authorize_get)
                        .post(crate::oauth::authorize_post),
                )
                .route("/token", axum::routing::post(crate::oauth::token))
                .with_state(st)
                .layer(axum::middleware::from_fn_with_state(
                    limiter.clone,
                    crate::ratelimit::rate_limit,
                ))
        }
        (crate::auth::AuthMode::Oidc, Some(v)) => {
            let st = crate::oidc::ProtectedResourceState {
                auth: auth.clone,
                issuer: v.issuer.to_string,
            };
            axum::Router::new
                .route(
                    "/.well-known/oauth-protected-resource",
                    axum::routing::get(crate::oidc::protected_resource),
                )
                .with_state(st)
        }
        (crate::auth::AuthMode::Oidc, None) => unreachable!("oidc mode always builds a verifier"),
        (crate::auth::AuthMode::Off, _) => axum::Router::new,
    };

    let router = axum::Router::new
        .merge(mcp_route)
        .merge(ingest_route)
        .merge(find_route)
        .merge(openapi_route)
        .merge(stats_route)
        .merge(images_route)
        .merge(docs_route)
        .merge(extras_route)
        .merge(health_route)
        .merge(export_route)
        .merge(metrics_route)
        .merge(embeddings_route)
        .merge(whoami_route)
        .merge(oauth_routes)
        // PL7: every bare `application/json` / `application/problem+json`
        // response gets `; charset=utf-8`, across every route above
        // (including the MCP Streamable-HTTP transport's own JSON
        // responses). NDJSON/SSE/plain-text/HTML pass through untouched.
        .layer(axum::middleware::from_fn(crate::problem::add_json_charset))
        // /v1: the old unprefixed REST paths stay for one version and say so
        // (Deprecation + Link: successor-version), src/v1.rs.
        .layer(axum::middleware::from_fn(crate::v1::deprecation_headers))
        // Outermost so every route — including /health and /metrics — gets a
        // traceparent: echoed/generated, recorded on the request's tracing
        // span, and propagated to outbound Qdrant calls (O09).
        .layer(axum::middleware::from_fn(
            crate::trace::traceparent_middleware,
        ));
    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .with_context(|| format!("bind {bind}"))?;
    tracing::info!(
        "listening on {bind}: POST /mcp (MCP), POST /v1/ingest (NDJSON bulk), GET /v1/find (semantic search), GET /v1/stats (JSON stats), GET /v1/export (NDJSON stream), GET /v1/openapi.json, /v1/docs/* + /v1/admin/service-tokens/* (service tokens), POST /v1/embeddings + GET /v1/models (OpenAI-compatible); the unprefixed /ingest /find /stats /export /images /openapi.json /docs/* /admin/* paths still answer, with Deprecation headers{}",
        match auth.mode {
            crate::auth::AuthMode::Email => ", GET/POST /whoami (token mint)",
            crate::auth::AuthMode::Oidc =>
                ", GET /.well-known/oauth-protected-resource (points at the OIDC issuer)",
            crate::auth::AuthMode::Off => "",
        }
    );

    let shutdown = ct.clone;
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c.await;
            tracing::info!("shutdown signal received");
            shutdown.cancel;
        })
        .await?;
    Ok()
}

/// `created_at`/`updated_at` for a point written before those fields existed:
/// creation = `timestamp`; last change = `valid_until` when superseded, else
/// `timestamp`.
fn backfill_fields(p: &crate::schema::Payload) -> serde_json::Value {
    let updated = p.valid_until.clone.unwrap_or_else(|| p.timestamp.clone);
    serde_json::json!({ "created_at": p.timestamp, "updated_at": updated })
}

/// `palazzo backfill-timestamps [--dry-run]`: sets `created_at` and
/// `updated_at` on every point of COLLECTION that lacks `created_at`. Payload
/// only, no re-embedding; idempotent (filled points leave the filter).
async fn run_backfill_timestamps(args: &[String]) -> Result<> {
    let dry_run = args.iter.any(|a| a == "--dry-run");
    if let Some(other) = args.iter.find(|a| *a != "--dry-run") {
        anyhow::bail!(
            "unexpected argument {other:?} (usage: palazzo backfill-timestamps [--dry-run])"
        );
    }
    let cfg = Config::from_env;
    let qdrant = Qdrant::new(&cfg.qdrant_url, &cfg.collection);
    let missing = serde_json::json!({ "must": [{ "is_empty": { "key": "created_at" } }] });
    if dry_run {
        let n = qdrant.scroll_filter(missing, 100_000).await?.len;
        println!(
            "collection={} points without created_at: {n} (dry run, nothing written)",
            cfg.collection
        );
        return Ok();
    }
    let mut total = 0usize;
    loop {
        let batch = qdrant.scroll_filter(missing.clone, 256).await?;
        if batch.is_empty {
            break;
        }
        let items: Vec<(u64, serde_json::Value)> = batch
            .iter
            .map(|(id, p)| (*id, backfill_fields(p)))
            .collect;
        qdrant.set_payload_many(&items).await?;
        total += items.len;
        eprintln!("backfilled {total}");
    }
    println!("collection={} backfilled {total} points", cfg.collection);
    Ok()
}

/// `palazzo probe-find <query> [--limit N] [--ef 128,512,2048] [--vector-file F] [--dump-vector]`: diagnoses
/// approximate-search recall. Runs palace_find's unfiltered search (current
/// truth, prefix-free embedding) with Qdrant's default params, each `--ef`,
/// and `exact=true` as ground truth. Prints only ids, scores and rooms (no
/// payload text, no env), plus each run's overlap with the exact top-N.
async fn run_probe_find(args: &[String]) -> Result<> {
    let mut query = None;
    let mut limit: u32 = 20;
    let mut efs: Vec<u32> = vec![128, 512, 2048];
    let mut vector_file: Option<String> = None;
    let mut dump = false;
    let mut it = args.iter;
    while let Some(a) = it.next {
        match a.as_str {
            "--limit" => limit = it.next.context("--limit N")?.parse?,
            "--ef" => {
                efs = it
                    .next
                    .context("--ef a,b,c")?
                    .split(',')
                    .map(|v| v.trim.parse)
                    .collect::<Result<_, _>>?
            }
            "--vector-file" => vector_file = Some(it.next.context("--vector-file PATH")?.clone),
            "--dump-vector" => dump = true,
            q if query.is_none => query = Some(q.to_string),
            other => anyhow::bail!("unexpected argument {other:?}"),
        }
    }
    let query = query.context("usage: palazzo probe-find <query> [--limit N] [--ef a,b,c]")?;
    let cfg = Config::from_env;
    let qdrant = Qdrant::new(&cfg.qdrant_url, &cfg.collection);
    let vec: Vec<f32> = match &vector_file {
        // A query vector computed elsewhere (e.g. another embedder backend).
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        None => make_embedder(&cfg)?.embed(&query).await?,
    };
    if dump {
        println!("{}", serde_json::to_string(&vec)?);
        return Ok();
    }
    let filter = crate::qdrant::FindFilter {
        exclude_superseded_before: Some(crate::util::now_rfc3339),
        ..Default::default
    };
    let mut runs: Vec<(String, Option<serde_json::Value>)> = vec![("default".into, None)];
    for ef in efs {
        runs.push((
            format!("hnsw_ef={ef}"),
            Some(serde_json::json!({ "hnsw_ef": ef })),
        ));
    }
    runs.push(("exact".into, Some(serde_json::json!({ "exact": true }))));
    let mut results = Vec::new;
    for (name, params) in runs {
        let t0 = std::time::Instant::now;
        let hits = qdrant
            .search_params(vec.clone, limit, &filter, params)
            .await?;
        results.push((name, t0.elapsed.as_millis, hits));
    }
    let exact: std::collections::HashSet<u64> = results
        .last
        .map(|r| r.2.iter.map(|m| m.id).collect)
        .unwrap_or_default;
    println!("collection={} limit={limit}", cfg.collection);
    for (name, ms, hits) in &results {
        let overlap = hits.iter.filter(|m| exact.contains(&m.id)).count;
        println!(
            "\n== {name}: {ms} ms, recall vs exact {overlap}/{}",
            exact.len
        );
        for m in hits {
            println!(
                "{:>15} {:.4} {}/{}",
                m.id,
                m.score.unwrap_or(0.0),
                m.wing,
                m.room
            );
        }
    }
    Ok()
}

#[cfg(test)]
mod version_tests {
    #[test]
    fn backfill_uses_timestamp_and_valid_until {
        let mut p: crate::schema::Payload = serde_json::from_value(serde_json::json!({
            "category": "c", "wing": "w", "room": "r", "hall": "h", "text": "t",
            "timestamp": "2026-01-02T03:04:05Z",
        }))
        .unwrap;
        assert_eq!(
            super::backfill_fields(&p),
            serde_json::json!({"created_at": "2026-01-02T03:04:05Z", "updated_at": "2026-01-02T03:04:05Z"})
        );
        p.valid_until = Some("2026-02-01T00:00:00Z".into);
        assert_eq!(
            super::backfill_fields(&p)["updated_at"],
            "2026-02-01T00:00:00Z"
        );
    }

    #[tokio::test]
    async fn ready_follows_qdrant_live_does_not {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let up = Arc::new(super::HealthState {
            qdrant_up: Arc::new(AtomicBool::new(true)),
        });
        let (code, _) = super::health_ready_handler(axum::extract::State(up.clone)).await;
        assert_eq!(code, axum::http::StatusCode::OK);
        up.qdrant_up.store(false, Ordering::Relaxed);
        let (code, body) = super::health_ready_handler(axum::extract::State(up)).await;
        assert_eq!(code, axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body.0["qdrant"], "down");
        assert_eq!(super::health_live_handler.await.0["status"], "ok");
    }

    #[test]
    fn version_carries_commit_suffix {
        let (semver, sha) = super::VERSION
            .split_once('+')
            .expect("version has a +sha suffix");
        assert_eq!(semver, env!("CARGO_PKG_VERSION"));
        let core = sha.strip_suffix("-dirty").unwrap_or(sha);
        assert!(
            core == "unknown" || (core.len == 8 && core.chars.all(|c| c.is_ascii_hexdigit)),
            "unexpected commit suffix {sha:?}"
        );
    }
}

/// (PL7 + PL22): problem+json error shapes and `; charset=utf-8` on
/// JSON responses, exercised over real HTTP against a router built the same
/// way `run_http` builds it (routes + the `add_json_charset` layer).
#[cfg(test)]
mod http_error_tests {
    use super::*;
    use crate::testmock::MockQdrant;

    fn tmp(tag: &str) -> std::path::PathBuf {
        // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
        std::env::temp_dir.join(format!(
            "palazzo-http-err-{tag}-{}-{}",
            std::process::id,
            crate::mcp::new_id
        ))
    }

    fn fake_palace(url: &str) -> Arc<Palace> {
        Arc::new(Palace::new(
            crate::embed::Embedder::fake,
            Qdrant::new(url, "main"),
            Wal::with_path(Some(tmp("wal"))),
            mcp_gain::Tracker::new(tmp("usage"), false, crate::baselines::BASELINES),
        ))
    }

    /// The `/find` route plus the same router-wide charset layer `run_http`
    /// installs — the minimum needed to exercise both PL22 (problem+json)
    /// and PL7 (charset) the way they actually run in production.
    async fn find_test_router(url: &str) -> String {
        let palace = fake_palace(url);
        let router = axum::Router::new
            .route("/find", axum::routing::get(find_handler))
            .with_state(palace)
            .layer(axum::middleware::from_fn(crate::problem::add_json_charset));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap;
        let base = format!("http://{}", listener.local_addr.unwrap);
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap });
        base
    }

    #[tokio::test]
    async fn find_bad_param_is_problem_json_with_charset {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let c = reqwest::Client::new;
        let r = c
            .get(format!("{base}/find?query=hi&format=bogus"))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 400);
        assert_eq!(
            r.headers.get("content-type").unwrap,
            "application/problem+json; charset=utf-8"
        );
        let v: serde_json::Value = r.json.await.unwrap;
        assert_eq!(v["status"], 400);
        assert_eq!(v["code"], "bad_request");
        assert!(v["title"].is_string);
        assert!(v["type"].as_str.unwrap.starts_with("https://"));
        let detail = v["detail"].as_str.unwrap;
        assert!(detail.contains("bogus"), "{detail}");
        // No stack trace / Rust type name / file path leaked.
        assert!(!detail.contains(".rs:"), "{detail}");
    }

    #[tokio::test]
    async fn find_missing_query_param_is_problem_json {
        let q = crate::testmock::MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!("{base}/find"))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 400);
        let ct = r.headers["content-type"].to_str.unwrap.to_string;
        assert!(ct.starts_with("application/problem+json"), "{ct}");
        let v: serde_json::Value = r.json.await.unwrap;
        assert_eq!(
            (v["status"].as_u64, v["code"].as_str),
            (Some(400), Some("bad_request"))
        );
        assert!(v["detail"].as_str.unwrap.contains("query"), "{v}");
    }

    #[tokio::test]
    async fn find_success_response_has_json_charset {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let c = reqwest::Client::new;
        let r = c.get(format!("{base}/find?query=hi")).send.await.unwrap;
        assert_eq!(r.status, 200);
        assert_eq!(
            r.headers.get("content-type").unwrap,
            "application/json; charset=utf-8"
        );
    }

    #[test]
    fn merge_repeated_query_param_folds_duplicates {
        assert_eq!(
            merge_repeated_query_param("query=hi&keywords=ORA-01438&keywords=BZARC001", "keywords"),
            "query=hi&keywords=ORA%2D01438%2CBZARC001"
        );
        // a single already-comma-joined value passes through unchanged in spirit
        // (re-encoded, but decodes back to the same string).
        let merged = merge_repeated_query_param("keywords=a%2Cb", "keywords");
        assert_eq!(merged, "keywords=a%2Cb");
        // no occurrences at all: untouched.
        assert_eq!(
            merge_repeated_query_param("query=hi", "keywords"),
            "query=hi"
        );
    }

    #[tokio::test]
    async fn find_keywords_repeated_param_becomes_hybrid_prefetch {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!(
                "{base}/find?query=le+traitement+plante&keywords=ORA-01438&keywords=BZARC001"
            ))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let reqs = q.requests_for("POST /points/query");
        assert_eq!(reqs.len, 1);
        let body = &reqs[0];
        assert!(body["prefetch"].is_array, "{body}");
        assert_eq!(body["query"], serde_json::json!({"fusion": "rrf"}));
        let text_filter = &body["prefetch"][1]["filter"];
        let must = text_filter["must"].as_array.unwrap;
        let should = must
            .iter
            .find_map(|c| c.get("should"))
            .and_then(|s| s.as_array)
            .expect("should group");
        assert!(
            should.contains(&serde_json::json!({"key": "text", "match": {"text": "ORA-01438"}}))
        );
        assert!(
            should.contains(&serde_json::json!({"key": "text", "match": {"text": "BZARC001"}}))
        );
    }

    #[tokio::test]
    async fn find_keywords_comma_separated_same_as_repeated {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!("{base}/find?query=hi&keywords=ORA-01438,BZARC001"))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let reqs = q.requests_for("POST /points/query");
        let body = &reqs[0];
        let should = body["prefetch"][1]["filter"]["must"]
            .as_array
            .unwrap
            .iter
            .find_map(|c| c.get("should"))
            .and_then(|s| s.as_array)
            .expect("should group");
        assert_eq!(should.len, 2);
    }

    #[tokio::test]
    async fn find_any_and_exclude_params_repeated_form {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!(
                "{base}/find?query=hi&wing_any=projects&wing_any=personal&exclude_wing=support"
            ))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let reqs = q.requests_for("POST /points/query");
        let must = reqs[0]["filter"]["must"].as_array.unwrap;
        assert!(must.contains(
            &serde_json::json!({"key": "wing", "match": {"any": ["projects", "personal"]}})
        ));
        let must_not = reqs[0]["filter"]["must_not"].as_array.unwrap;
        assert!(
            must_not.contains(&serde_json::json!({"key": "wing", "match": {"any": ["support"]}}))
        );
    }

    #[tokio::test]
    async fn find_any_and_exclude_params_comma_separated_same_as_repeated {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!(
                "{base}/find?query=hi&category_any=domain-lore,technical&exclude_category=spam,test"
            ))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let reqs = q.requests_for("POST /points/query");
        let must = reqs[0]["filter"]["must"].as_array.unwrap;
        assert!(must.contains(&serde_json::json!(
            {"key": "category", "match": {"any": ["domain-lore", "technical"]}}
        )));
        let must_not = reqs[0]["filter"]["must_not"].as_array.unwrap;
        assert!(must_not.contains(&serde_json::json!(
            {"key": "category", "match": {"any": ["spam", "test"]}}
        )));
    }

    #[tokio::test]
    async fn find_excluded_field_present_in_compact_response {
        let q = MockQdrant::start.await;
        q.push(
            "POST /points/query",
            serde_json::json!({"result": [
                {"id": 1, "score": 0.9, "payload": {
                    "category": "domain-lore", "wing": "demo", "room": "docs",
                    "hall": "facts", "text": "doc", "timestamp": "2026-04-20T00:00:00Z",
                }},
            ]}),
        );
        q.push(
            "POST /points/query",
            serde_json::json!({"result": [
                {"id": 2, "score": 0.5, "payload": {
                    "category": "support-incident", "wing": "support", "room": "tickets",
                    "hall": "facts", "text": "ticket", "timestamp": "2026-04-20T00:00:00Z",
                }},
            ]}),
        );
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!(
                "{base}/find?query=hi&exclude_wing=support&format=compact"
            ))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let v: serde_json::Value = r.json.await.unwrap;
        assert_eq!(v["excluded"]["wing:support"], 1);
    }

    #[tokio::test]
    async fn find_no_keywords_no_hybrid_sends_plain_dense_request {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!("{base}/find?query=hi"))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200);
        let reqs = q.requests_for("POST /points/query");
        assert_eq!(reqs.len, 1);
        assert!(reqs[0].get("prefetch").is_none, "{:?}", reqs[0]);
    }

    #[tokio::test]
    async fn find_version_param_becomes_meta_version_filter {
        let q = MockQdrant::start.await;
        let base = find_test_router(&q.url).await;
        let r = reqwest::Client::new
            .get(format!("{base}/find?query=hi&version=1.2.3"))
            .send
            .await
            .unwrap;
        assert_eq!(r.status, 200, "{:?}", r.text.await);
        let reqs = q.requests_for("POST /points/query");
        let must = reqs[0]["filter"]["must"].as_array.unwrap;
        assert!(
            must.contains(&serde_json::json!({"key": "meta.version", "match": {"value": "1.2.3"}}))
        );
    }

    #[tokio::test]
    async fn ndjson_stream_is_not_given_a_json_charset {
        // The charset layer must not touch application/x-ndjson — /export's
        // streamed success response stays exactly as it was.
        let qdrant = Arc::new(Qdrant::new("http://127.0.0.1:9", "main"));
        let router = axum::Router::new
            .route("/export", axum::routing::get(export_handler))
            .with_state(qdrant)
            .layer(axum::middleware::from_fn(crate::problem::add_json_charset));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap;
        let base = format!("http://{}", listener.local_addr.unwrap);
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap });
        let c = reqwest::Client::new;
        let r = c.get(format!("{base}/export")).send.await.unwrap;
        assert_eq!(
            r.headers.get("content-type").unwrap,
            "application/x-ndjson"
        );
    }

    /// Same handlers behind `/v1/...` and the old unprefixed alias; only the
    /// alias carries `Deprecation` + `Link: successor-version`; `/mcp` is
    /// left alone.
    #[tokio::test]
    async fn v1_paths_and_deprecated_aliases_behave_alike {
        use tower::ServiceExt;
        let q = MockQdrant::start.await;
        let palace = fake_palace(&q.url);
        let key = crate::svctoken::SigningKey::generate;
        let verifier = Arc::new(crate::svctoken::Verifier::new(
            crate::svctoken::parse_pubkeys(&key.public_b64).unwrap,
            "main",
            tmp("revoked"),
        ));
        let docs = crate::docs::router(crate::docs::DocsState::new(
            palace.embedder_arc,
            Arc::new(Qdrant::new(&q.url, "main")),
            palace.wal_arc,
            verifier.clone,
        ));
        let spec = crate::extra::ExtraSpec {
            name: "arch".into,
            collection: "arch".into,
            read_only: true,
        };
        let extras = crate::extra::router(
            &spec,
            palace.sibling(Qdrant::new(&q.url, "arch"), true),
            Arc::new(verifier.for_audience("arch")),
            palace.wal_arc,
            StreamableHttpServerConfig::default,
        );
        let router = axum::Router::new
            .merge(ingest_router(palace.clone, 1 << 20))
            .merge(find_router(palace.clone))
            .merge(stats_router(palace.clone))
            .merge(export_router(Arc::new(Qdrant::new(&q.url, "main"))))
            .merge(openapi_router)
            .merge(docs)
            .merge(extras)
            .merge(axum::Router::new.nest_service("/mcp", axum::routing::any(|| async { "mcp" })))
            .layer(axum::middleware::from_fn(crate::v1::deprecation_headers));

        let call = |method: &'static str, path: String| {
            let router = router.clone;
            async move {
                let resp = router
                    .oneshot(
                        axum::http::Request::builder
                            .method(method)
                            .uri(path)
                            .header("content-type", "application/x-ndjson")
                            .body(axum::body::Body::empty)
                            .unwrap,
                    )
                    .await
                    .unwrap;
                let status = resp.status;
                let headers = resp.headers.clone;
                let body = axum::body::to_bytes(resp.into_body, 1 << 20)
                    .await
                    .unwrap;
                (status, headers, body)
            }
        };

        let cases = [
            ("GET", "/v1/find?query=hi"),
            ("GET", "/v1/stats"),
            ("GET", "/v1/export"),
            ("POST", "/v1/ingest"),
            ("GET", "/v1/openapi.json"),
            ("POST", "/v1/docs/batch"),
            ("POST", "/v1/docs/delete"),
            ("POST", "/v1/docs/search"),
            ("GET", "/v1/docs/abc"),
            ("PUT", "/v1/docs/abc"),
            ("DELETE", "/v1/docs/abc"),
            ("POST", "/v1/admin/service-tokens/revoke"),
            ("GET", "/v1/admin/service-tokens/revoked"),
            ("GET", "/arch/v1/find?query=hi"),
            ("GET", "/arch/v1/stats"),
        ];
        for (method, new) in cases {
            let old = new.replacen("/v1", "", 1);
            let (ns, nh, nb) = call(method, new.to_string).await;
            let (os, oh, ob) = call(method, old.clone).await;
            assert!(ns != 404 && ns != 405, "{method} {new} not mounted ({ns})");
            assert_eq!(ns, os, "{method} {old} vs {new}: status");
            assert_eq!(nb, ob, "{method} {old} vs {new}: body");
            assert!(
                nh.get("deprecation").is_none,
                "{new} must not be deprecated"
            );
            assert!(nh.get("link").is_none, "{new} must not carry a Link");
            assert_eq!(oh.get("deprecation").unwrap, "true", "{old}");
            let want = format!(
                "<{}>; rel=\"successor-version\"",
                new.split('?').next.unwrap
            );
            assert_eq!(oh.get("link").unwrap.to_str.unwrap, want, "{old}");
        }

        // /mcp is not versioned and not deprecated.
        let (s, h, b) = call("POST", "/mcp".to_string).await;
        assert_eq!((s.as_u16, &b[..]), (200, &b"mcp"[..]));
        assert!(h.get("deprecation").is_none && h.get("link").is_none);
        // Nothing mounted: no deprecation noise.
        let (s, h, _) = call("GET", "/nope/find".to_string).await;
        assert_eq!(s, 404);
        assert!(h.get("deprecation").is_none);
    }
}
