//! RFC 9457 Problem Details (`application/problem+json`) for palazzo's REST
//! routes (Blueprint PL22).
//!
//! Every REST error response — except the documented exceptions (OAuth 2.1
//! endpoints, the OpenAI-compatible `/v1/embeddings` + `/v1/models`, the
//! legacy `/docs` + `/admin/service-tokens` shape, and `/mcp`'s JSON-RPC
//! envelope; see `README.md`) — is shaped
//! `{"type","title","status","detail"}` plus an extension member `"code"`
//! carrying the existing short machine code (`bad_request`, `unauthorized`,
//! `forbidden`, `not_enabled`, `internal`, ...).
//!
//! `detail` is a user-facing message. It must never carry a stack trace, a
//! Rust type name, a Qdrant URL, or any other internal detail — for a 5xx,
//! log the real cause with `tracing::error!` and answer with a generic
//! `"internal error"` detail (see [`internal_error`]).
//!
//! Charset is deliberately NOT added here: a single router-wide layer
//! ([`add_json_charset`], installed once on the assembled router in
//! `main.rs`) rewrites bare `application/json` and `application/problem+json`
//! on every outgoing response to carry `; charset=utf-8` (Blueprint PL7), so
//! this module only ever sets the plain media type.

use axum::extract::Request;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// Build an RFC 9457 `application/problem+json` response.
///
/// `code` is the existing short machine code — kept as an extension member so
/// callers that already match on it keep working. `type` is a stable,
/// never-dereferenced URI-ish string built from it (`about:blank` would be
/// equally valid per the RFC; a per-code URI is more useful for humans
/// skimming logs). `detail` is the human-facing message.
pub fn problem(status: StatusCode, code: &str, detail: impl Into<String>) -> Response {
    let body = json!({
        "type": format!("https://palazzo/errors/{code}"),
        "title": status.canonical_reason.unwrap_or("Error"),
        "status": status.as_u16,
        "detail": detail.into,
        "code": code,
    });
    let mut resp = (status, axum::Json(body)).into_response;
    resp.headers_mut.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/problem+json"),
    );
    resp
}

/// Same as [`problem`], with extra response headers merged in afterwards
/// (e.g. `WWW-Authenticate` on a 401).
pub fn problem_with_headers(
    status: StatusCode,
    code: &str,
    detail: impl Into<String>,
    extra: HeaderMap,
) -> Response {
    let mut resp = problem(status, code, detail);
    resp.headers_mut.extend(extra);
    resp
}

/// Generic server-side failure (5xx, or a 503 "dependency down"): the real
/// cause goes to `tracing::error!` (never to the caller); the response
/// body's `detail` is the given generic, user-facing phrase. Use this instead
/// of formatting an anyhow chain straight into a response body
/// (`format!("{e:#}")`), which leaks Rust type names, Qdrant URLs, and the
/// like to callers.
pub fn internal_error(
    status: StatusCode,
    code: &str,
    detail: &str,
    cause: impl std::fmt::Display,
) -> Response {
    tracing::error!(error = %cause, code, "{detail}");
    problem(status, code, detail)
}

/// Router-wide response layer (Blueprint PL7): rewrites a response whose
/// `Content-Type` is EXACTLY `application/json` or `application/problem+json`
/// (no existing parameters) to add `; charset=utf-8`. Everything else —
/// `application/x-ndjson`, `text/event-stream`, `text/plain`, `text/html`,
/// and any content type that already carries a charset or other parameter —
/// passes through untouched. Covers every route, including the MCP
/// Streamable-HTTP transport's own JSON responses (fine per RFC 8259/9110;
/// its SSE responses are a different media type and are left alone).
pub async fn add_json_charset(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    if let Some(ct) = resp.headers.get(header::CONTENT_TYPE) {
        let new = match ct.as_bytes {
            b"application/json" => Some("application/json; charset=utf-8"),
            b"application/problem+json" => Some("application/problem+json; charset=utf-8"),
            _ => None,
        };
        if let Some(new) = new {
            resp.headers_mut
                .insert(header::CONTENT_TYPE, HeaderValue::from_static(new));
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn problem_body_and_content_type {
        let resp = problem(StatusCode::BAD_REQUEST, "bad_request", "nope");
        assert_eq!(
            resp.headers.get(header::CONTENT_TYPE).unwrap,
            "application/problem+json"
        );
        let body = axum::body::to_bytes(resp.into_body, usize::MAX)
            .await
            .unwrap;
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap;
        assert_eq!(v["status"], 400);
        assert_eq!(v["code"], "bad_request");
        assert_eq!(v["detail"], "nope");
        assert_eq!(v["title"], "Bad Request");
        assert!(v["type"].as_str.unwrap.ends_with("bad_request"));
    }

    #[tokio::test]
    async fn internal_error_never_echoes_the_cause {
        // Whatever the cause says, the body only ever carries the generic
        // detail string — never the Qdrant URL, a Rust type name, etc.
        let resp = internal_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "internal error",
            "qdrant: http://10.10.0.3:6333 timed out",
        );
        assert_eq!(resp.status, StatusCode::INTERNAL_SERVER_ERROR);
        let body = axum::body::to_bytes(resp.into_body, usize::MAX)
            .await
            .unwrap;
        let text = String::from_utf8(body.to_vec).unwrap;
        assert!(!text.contains("10.10.0.3"), "{text}");
        assert!(text.contains("internal error"), "{text}");
    }
}
