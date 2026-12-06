//! `/v1` version prefix for the REST routes (Blueprint PL10).
//!
//! Every REST route is mounted twice: under `/v1/...` (the documented one)
//! and at its old unprefixed path, kept as an alias for one more version.
//! The alias answers exactly like the `/v1` route (same handler, same gate);
//! this middleware only adds the `Deprecation` and `Link` headers on it.
//!
//! Not versioned, by design: `/mcp` and `/{name}/mcp`, `/health*`,
//! `/metrics`, the OAuth well-known documents, `/register`, `/authorize`,
//! `/token`, `/auth/*`, `/account*`, `/whoami`, and the `/v1/embeddings`,
//! `/v1/models`, `/v1/image-embeddings` routes that always had the prefix.

use axum::extract::Request;
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;

/// The `/v1` successor of a legacy REST path, or `None` when `path` is not a
/// legacy alias (already prefixed, or a route that stays unversioned).
pub fn successor(path: &str) -> Option<String> {
    if matches!(
        path,
        "/find" | "/stats" | "/export" | "/ingest" | "/images" | "/openapi.json"
    ) || path.starts_with("/docs/")
        || path.starts_with("/admin/service-tokens/")
    {
        return Some(format!("/v1{path}"));
    }
    // Extra collections: /{name}/find and /{name}/stats become /{name}/v1/...
    let mut seg = path.strip_prefix('/')?.split('/');
    let (name, leaf) = (seg.next()?, seg.next()?);
    if seg.next().is_some() || name.is_empty() || name == "v1" {
        return None;
    }
    matches!(leaf, "find" | "stats").then(|| format!("/{name}/v1/{leaf}"))
}

/// Adds `Deprecation: true` and `Link: <successor>; rel="successor-version"`
/// to responses on a legacy path. A 404 is left alone: nothing is mounted
/// there (an extra that doesn't exist, `/docs` switched off), so there is
/// nothing to migrate.
pub async fn deprecation_headers(req: Request, next: Next) -> Response {
    let successor = successor(req.uri().path());
    let mut resp = next.run(req).await;
    if let Some(s) = successor
        && resp.status() != StatusCode::NOT_FOUND
    {
        let h = resp.headers_mut();
        h.insert("deprecation", HeaderValue::from_static("true"));
        if let Ok(v) = HeaderValue::from_str(&format!("<{s}>; rel=\"successor-version\"")) {
            h.append(header::LINK, v);
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_paths_map_to_v1() {
        for (old, new) in [
            ("/find", "/v1/find"),
            ("/stats", "/v1/stats"),
            ("/export", "/v1/export"),
            ("/ingest", "/v1/ingest"),
            ("/images", "/v1/images"),
            ("/openapi.json", "/v1/openapi.json"),
            ("/docs/abc", "/v1/docs/abc"),
            ("/docs/batch", "/v1/docs/batch"),
            ("/docs/delete", "/v1/docs/delete"),
            ("/docs/search", "/v1/docs/search"),
            (
                "/admin/service-tokens/revoke",
                "/v1/admin/service-tokens/revoke",
            ),
            (
                "/admin/service-tokens/revoked",
                "/v1/admin/service-tokens/revoked",
            ),
            ("/archive/find", "/archive/v1/find"),
            ("/archive/stats", "/archive/v1/stats"),
        ] {
            assert_eq!(successor(old).as_deref(), Some(new), "{old}");
        }
    }

    #[test]
    fn new_and_unversioned_paths_are_not_legacy() {
        for p in [
            "/v1/find",
            "/v1/stats",
            "/v1/export",
            "/v1/docs/abc",
            "/v1/embeddings",
            "/v1/models",
            "/archive/v1/find",
            "/archive/mcp",
            "/mcp",
            "/health",
            "/health/live",
            "/health/ready",
            "/metrics",
            "/whoami",
            "/register",
            "/authorize",
            "/token",
            "/auth/callback",
            "/account",
            "/account/tokens",
            "/.well-known/oauth-protected-resource",
            "/",
        ] {
            assert_eq!(successor(p), None, "{p}");
        }
    }
}
