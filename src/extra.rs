//! Extra collections served by the same process under `/<name>/…`, e.g. an
//! archive kept out of the main palace. One embedder (one model in memory) for
//! all of them. Every extra route requires an Ed25519 service token whose `aud`
//! is exactly that collection, whatever `PALAZZO_AUTH` says: a path is not a gate.
//!
//! `PALAZZO_EXTRA_COLLECTIONS="archive=archive-messages:ro"` (comma-separated
//! `name=collection[:ro]`) mounts `/archive/mcp`, `/archive/find`, `/archive/stats`.
//! `:ro` removes the write tools. An extra is skipped (startup warning, never
//! served open) when no service public key is trusted or its collection is
//! missing — it is never self-provisioned.

use std::sync::Arc;

use anyhow::{Result, bail};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::Response;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde_json::json;

use crate::mcp::Palace;
use crate::qdrant::Qdrant;
use crate::svctoken::{Verdict, Verifier};
use crate::wal::Wal;

#[derive(Debug, Clone, PartialEq)]
pub struct ExtraSpec {
    pub name: String,
    pub collection: String,
    pub read_only: bool,
}

/// Route names an extra can't take (they'd shadow the main instance's paths).
const RESERVED: &[&str] = &[
    "mcp",
    "find",
    "stats",
    "ingest",
    "export",
    "docs",
    "admin",
    "health",
    "metrics",
    "v1",
    "images",
    "whoami",
    "authorize",
    "token",
    "register",
    "well-known",
];

pub fn parse(raw: &str) -> Result<Vec<ExtraSpec>> {
    let mut out: Vec<ExtraSpec> = Vec::new;
    for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty) {
        let Some((name, rest)) = item.split_once('=') else {
            bail!("extra collection {item:?}: expected name=collection[:ro]");
        };
        let (collection, read_only) = match rest.trim.rsplit_once(':') {
            Some((c, "ro")) => (c, true),
            Some((_, flag)) => bail!("extra collection {item:?}: unknown flag {flag:?}"),
            None => (rest.trim, false),
        };
        let name = name.trim;
        let ok_name = !name.is_empty
            && name.len <= 32
            && name
                .chars
                .all(|c| c.is_ascii_lowercase || c.is_ascii_digit || c == '-');
        if !ok_name || RESERVED.contains(&name) {
            bail!("extra collection name {name:?}: [a-z0-9-]{{1,32}}, not a reserved path");
        }
        let collection = crate::mcp::validate_tag("collection", collection)?;
        if out.iter.any(|s| s.name == name) {
            bail!("extra collection name {name:?} given twice");
        }
        out.push(ExtraSpec {
            name: name.to_string,
            collection,
            read_only,
        });
    }
    Ok(out)
}

/// `PALAZZO_EXTRA_COLLECTIONS`, parsed. A bad value mounts nothing (logged).
pub fn from_env -> Vec<ExtraSpec> {
    match std::env::var("PALAZZO_EXTRA_COLLECTIONS") {
        Ok(raw) => parse(&raw).unwrap_or_else(|e| {
            tracing::error!("PALAZZO_EXTRA_COLLECTIONS ignored: {e:#}");
            Vec::new
        }),
        Err(_) => Vec::new,
    }
}

#[derive(Clone)]
struct Gate {
    name: String,
    collection: String,
    read_only: bool,
    verifier: Arc<Verifier>,
    wal: Arc<Wal>,
}

/// Extras are new in v0.16.0 and have no consumers depending on a legacy
/// error shape yet, so their errors go straight to RFC 9457 problem+json
/// (PL22) rather than inheriting `/docs`'s legacy
/// `{"error":{"code","message"}}` shape.
fn deny(status: StatusCode, code: &str, message: &str) -> Response {
    crate::problem::problem(status, code, message)
}

/// Bearer service token with `aud` == this collection (a token without `aud`
/// is NOT enough here), unexpired, not revoked. A writable extra also needs
/// `mode: rw`. Each admitted request is WAL-logged by jti.
async fn gate(State(g): State<Gate>, req: Request, next: Next) -> Response {
    let token = req
        .headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str.ok)
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    let Some(token) = token else {
        return deny(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "missing bearer token",
        );
    };
    let claims = match g.verifier.check_service(token) {
        Verdict::Valid(c) if c.aud.as_deref == Some(g.collection.as_str) => c,
        Verdict::NotEnabled => {
            return deny(
                StatusCode::NOT_FOUND,
                "not_enabled",
                "no trusted service key",
            );
        }
        _ => {
            return deny(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "invalid, expired, revoked or wrong-audience token",
            );
        }
    };
    if !g.read_only && claims.mode.as_deref != Some("rw") {
        return deny(StatusCode::FORBIDDEN, "forbidden", "read-only token");
    }
    g.wal.log(
        "extra_access",
        &json!({
            "extra": g.name,
            "collection": g.collection,
            "sub": claims.sub,
            "jti": claims.jti,
            "method": req.method.as_str,
            "path": req.uri.path,
        }),
    );
    next.run(req).await
}

/// The gated router for one extra over an already-built sibling palace.
pub fn router(
    spec: &ExtraSpec,
    palace: Palace,
    verifier: Arc<Verifier>,
    wal: Arc<Wal>,
    http_config: StreamableHttpServerConfig,
) -> axum::Router {
    let mut session_mgr = LocalSessionManager::default;
    session_mgr.session_config.keep_alive = None;
    let for_mcp = palace.clone;
    let service = StreamableHttpService::new(
        move || Ok(for_mcp.clone),
        Arc::new(session_mgr),
        http_config,
    );
    let n = &spec.name;
    let rest = axum::Router::new
        .route(
            &format!("/{n}/v1/find"),
            axum::routing::get(crate::find_handler),
        )
        .route(
            &format!("/{n}/find"),
            axum::routing::get(crate::find_handler),
        )
        .route(
            &format!("/{n}/v1/stats"),
            axum::routing::get(crate::stats_handler),
        )
        .route(
            &format!("/{n}/stats"),
            axum::routing::get(crate::stats_handler),
        )
        .with_state(Arc::new(palace));
    axum::Router::new
        .nest_service(&format!("/{n}/mcp"), service)
        .merge(rest)
        .layer(axum::middleware::from_fn_with_state(
            Gate {
                name: spec.name.clone,
                collection: spec.collection.clone,
                read_only: spec.read_only,
                verifier,
                wal,
            },
            gate,
        ))
}

/// Build and mount every configured extra that is safe to serve.
pub async fn mount_all(
    specs: &[ExtraSpec],
    base: &Palace,
    qdrant_url: &str,
    verifier: &Verifier,
    http_config: &StreamableHttpServerConfig,
) -> axum::Router {
    let mut out = axum::Router::new;
    for spec in specs {
        if !verifier.is_enabled {
            tracing::warn!(extra = %spec.name, "extra collection NOT mounted: no trusted service public key (PALAZZO_SERVICE_PUBKEYS)");
            continue;
        }
        let qdrant = Qdrant::new(qdrant_url, &spec.collection);
        match qdrant.collection_exists.await {
            Ok(true) => {}
            Ok(false) => {
                tracing::warn!(extra = %spec.name, collection = %spec.collection, "extra collection NOT mounted: collection missing (never self-provisioned)");
                continue;
            }
            Err(e) => {
                tracing::warn!(extra = %spec.name, "extra collection NOT mounted: {e:#}");
                continue;
            }
        }
        if let Err(e) = qdrant.create_indexes(&crate::qdrant::TEXT_INDEXES).await {
            tracing::warn!(extra = %spec.name, "payload indexes on extra collection: {e:#}");
        }
        let verifier = Arc::new(verifier.for_audience(spec.collection.clone));
        let palace = base.sibling(qdrant, spec.read_only);
        let wal = palace.wal_arc;
        tracing::info!(extra = %spec.name, collection = %spec.collection, read_only = spec.read_only, "extra collection mounted at /{}/mcp, /{}/find, /{}/stats (service token with aud={} required)", spec.name, spec.name, spec.name, spec.collection);
        out = out.merge(router(spec, palace, verifier, wal, http_config.clone));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svctoken::SigningKey;
    use crate::testmock::MockQdrant;
    use serde_json::Value;

    fn tmp(tag: &str) -> std::path::PathBuf {
        // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
        std::env::temp_dir.join(format!(
            "palazzo-extra-{tag}-{}-{}",
            std::process::id,
            crate::mcp::new_id
        ))
    }

    fn base_palace(url: &str) -> Palace {
        Palace::new(
            crate::embed::Embedder::fake,
            Qdrant::new(url, "main"),
            Wal::with_path(Some(tmp("wal"))),
            mcp_gain::Tracker::new(tmp("usage"), false, crate::baselines::BASELINES),
        )
    }

    #[test]
    fn read_only_sibling_drops_write_tools {
        let base = base_palace("http://127.0.0.1:9");
        let ro = base.sibling(Qdrant::new("http://127.0.0.1:9", "arch"), true);
        for t in crate::mcp::WRITE_TOOLS {
            assert!(!ro.serves_tool(t), "{t} must be hidden");
        }
        assert!(ro.serves_tool("palace_find") && ro.serves_tool("palace_browse"));
        let rw = base.sibling(Qdrant::new("http://127.0.0.1:9", "arch"), false);
        assert!(rw.serves_tool("palace_store"));
    }

    #[tokio::test]
    async fn gate_requires_exact_audience {
        let q = MockQdrant::start.await;
        let key = SigningKey::generate;
        let revoked = tmp("revoked");
        let verifier = Arc::new(Verifier::new(
            crate::svctoken::parse_pubkeys(&key.public_b64).unwrap,
            "arch",
            revoked.clone,
        ));
        let spec = ExtraSpec {
            name: "archive".into,
            collection: "arch".into,
            read_only: true,
        };
        let base = base_palace(&q.url);
        let palace = base.sibling(Qdrant::new(&q.url, "arch"), true);
        let wal_path = tmp("gate-wal");
        let app = router(
            &spec,
            palace,
            verifier.clone,
            Arc::new(Wal::with_path(Some(wal_path.clone))),
            StreamableHttpServerConfig::default,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap;
        let base_url = format!("http://{}", listener.local_addr.unwrap);
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap });
        let c = reqwest::Client::new;
        let find = format!("{base_url}/archive/find?query=hello");
        let status = |tok: Option<String>| {
            let c = c.clone;
            let find = find.clone;
            async move {
                let mut r = c.get(&find);
                if let Some(t) = tok {
                    r = r.bearer_auth(t);
                }
                r.send.await.unwrap.status.as_u16
            }
        };
        let mint = |aud: Option<&str>| {
            key.mint_service("reader", "personal", "ro", aud, Some(1))
                .unwrap
        };

        // The 401 denial is RFC 9457 problem+json, not the legacy
        // /docs {"error":{"code","message"}} shape — extras are new in
        // v0.16.0 and have no consumer depending on that legacy shape.
        let denied = c.get(&find).send.await.unwrap;
        assert_eq!(denied.status, 401);
        assert_eq!(
            denied.headers.get("content-type").unwrap,
            "application/problem+json"
        );
        let body: Value = denied.json.await.unwrap;
        assert_eq!(body["status"], 401);
        assert_eq!(body["code"], "unauthorized");
        assert!(body["type"].as_str.unwrap.starts_with("https://"));
        assert!(body["title"].is_string);
        assert!(body["detail"].is_string);

        assert_eq!(status(None).await, 401);
        assert_eq!(status(Some("garbage".into)).await, 401);
        // "any instance" tokens (no aud) and other collections' tokens don't open it.
        assert_eq!(status(Some(mint(None).0)).await, 401);
        assert_eq!(status(Some(mint(Some("claude-memory")).0)).await, 401);
        let other = SigningKey::generate
            .mint_service("x", "personal", "ro", Some("arch"), Some(1))
            .unwrap
            .0;
        assert_eq!(status(Some(other)).await, 401, "untrusted key");

        let (good, claims) = mint(Some("arch"));
        assert_eq!(status(Some(good.clone)).await, 200);
        // The search went to the extra collection, not the main one.
        let searches = q.requests_for("POST /points/query");
        assert_eq!(searches.len, 1);
        let wal = std::fs::read_to_string(&wal_path).unwrap;
        assert!(
            wal.contains("extra_access") && wal.contains(&claims.jti),
            "{wal}"
        );
        assert!(!wal.contains(&good), "token must never be logged");

        verifier.revoke(&claims.jti).unwrap;
        assert_eq!(status(Some(good)).await, 401, "revoked");

        // MCP endpoint is gated too.
        let r = c
            .post(format!("{base_url}/archive/mcp"))
            .header("content-type", "application/json")
            .body("{}")
            .send
            .await
            .unwrap;
        assert_eq!(r.status.as_u16, 401);
        let _ = std::fs::remove_file(revoked);
    }

    #[test]
    fn parse_specs {
        assert_eq!(
            parse("archive=archive-messages:ro, old=claude-old").unwrap,
            vec![
                ExtraSpec {
                    name: "archive".into,
                    collection: "archive-messages".into,
                    read_only: true
                },
                ExtraSpec {
                    name: "old".into,
                    collection: "claude-old".into,
                    read_only: false
                },
            ]
        );
        assert!(parse("").unwrap.is_empty);
        for bad in ["archive", "mcp=x", "Arch=x", "a=x:rw", "a=x,a=y", "a="] {
            assert!(parse(bad).is_err, "{bad}");
        }
    }
}
