//! W3C Trace Context (`traceparent`) parse/generate/propagate (O09).
//!
//! This is deliberately independent of OpenTelemetry: parsing, generation, the
//! per-request tracing-span field, the response echo, and propagation to
//! outbound Qdrant calls all work whether or not OTLP export (`src/telemetry.rs`)
//! is on. When it IS on, [`TraceParent::as_otel_parent`] bridges the same ids
//! into an OpenTelemetry parent `Context` so the exported span's trace id
//! matches the W3C header; `Span::set_parent` is a documented no-op when the
//! OTel layer isn't installed, so this stays correct either way.

use axum::extract::Request;
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;
use tracing::Instrument;

pub const HEADER_NAME: &str = "traceparent";

/// A W3C `traceparent`: `00-<32 hex trace-id>-<16 hex parent-id>-<2 hex flags>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceParent {
    pub trace_id: [u8; 16],
    pub span_id: [u8; 8],
    pub flags: u8,
}

impl TraceParent {
    /// Strict parse of `00-<32hex>-<16hex>-<2hex>`. Rejects any other version,
    /// wrong field lengths, non-hex characters, and all-zero trace/span ids
    /// (invalid per the W3C spec).
    pub fn parse(s: &str) -> Option<Self> {
        let parts: Vec<&str> = s.trim.split('-').collect;
        if parts.len != 4 {
            return None;
        }
        if parts[0] != "00" {
            return None;
        }
        if parts[1].len != 32 || parts[2].len != 16 || parts[3].len != 2 {
            return None;
        }
        let trace_id: [u8; 16] = decode_hex(parts[1])?.try_into.ok?;
        let span_id: [u8; 8] = decode_hex(parts[2])?.try_into.ok?;
        let flags = u8::from_str_radix(parts[3], 16).ok?;
        if trace_id == [0u8; 16] || span_id == [0u8; 8] {
            return None;
        }
        Some(Self {
            trace_id,
            span_id,
            flags,
        })
    }

    /// A fresh root: random non-zero trace id and span id, sampled flag set.
    pub fn generate -> Self {
        Self {
            trace_id: random_bytes,
            span_id: random_bytes,
            flags: 0x01,
        }
    }

    /// A new span under the same trace — used for the header sent on an
    /// outbound call so it carries a distinct (child) span id.
    pub fn child(&self) -> Self {
        Self {
            trace_id: self.trace_id,
            span_id: random_bytes,
            flags: self.flags,
        }
    }

    pub fn header_value(&self) -> String {
        format!(
            "00-{}-{}-{:02x}",
            hex(&self.trace_id),
            hex(&self.span_id),
            self.flags
        )
    }

    /// This id pair as an OpenTelemetry *remote* parent context. Used to make
    /// the request's OTel span (when the OTel layer is installed) carry the
    /// same trace id as the W3C header we echo and log.
    fn as_otel_parent(&self) -> opentelemetry::Context {
        use opentelemetry::trace::{
            SpanContext, SpanId, TraceContextExt, TraceFlags, TraceId, TraceState,
        };
        let sc = SpanContext::new(
            TraceId::from_bytes(self.trace_id),
            SpanId::from_bytes(self.span_id),
            TraceFlags::new(self.flags),
            true,
            TraceState::NONE,
        );
        opentelemetry::Context::new.with_remote_span_context(sc)
    }
}

fn hex<const N: usize>(bytes: &[u8; N]) -> String {
    bytes.iter.map(|b| format!("{b:02x}")).collect
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    if !s.len.is_multiple_of(2) || !s.bytes.all(|c| c.is_ascii_hexdigit) {
        return None;
    }
    (0..s.len)
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok)
        .collect
}

fn random_bytes<const N: usize> -> [u8; N] {
    loop {
        let mut buf = [0u8; N];
        getrandom::getrandom(&mut buf).expect("getrandom");
        if buf != [0u8; N] {
            return buf;
        }
    }
}

tokio::task_local! {
    /// The traceparent of the request currently being handled, set by
    /// [`traceparent_middleware`] for the duration of the handler.
    static CURRENT: TraceParent;
}

/// `traceparent` header value for an outbound call made while handling the
/// current request: a fresh child span id under the same trace. `None`
/// outside a request (CLI subcommands, the background Qdrant health poller)
/// — callers (src/qdrant.rs) just skip the header in that case, today's
/// behaviour.
pub fn outbound_header -> Option<String> {
    CURRENT.try_with(|tp| tp.child.header_value).ok
}

/// Axum middleware (O09), mounted on the whole router: reads the
/// incoming `traceparent` header (validating it), or generates a fresh one;
/// records it on a per-request tracing span so JSON log lines emitted while
/// handling the request carry it (`src/telemetry.rs`); echoes it on the
/// response; and makes it available to outbound Qdrant calls via
/// [`outbound_header`]. Also stamps `preferred_username` on the span once
/// `src/auth.rs::require_auth` resolves an identity (O10).
pub async fn traceparent_middleware(req: Request, next: Next) -> Response {
    let incoming = req
        .headers
        .get(HEADER_NAME)
        .and_then(|h| h.to_str.ok)
        .and_then(TraceParent::parse);
    let tp = incoming.unwrap_or_else(TraceParent::generate);
    let header_value = tp.header_value;

    let span = tracing::info_span!(
        "http_request",
        traceparent = %header_value,
        preferred_username = tracing::field::Empty,
    );
    {
        use tracing_opentelemetry::OpenTelemetrySpanExt;
        // No-op when the OTel layer isn't installed (OTLP export off).
        let _ = span.set_parent(tp.as_otel_parent);
    }

    let mut response = CURRENT.scope(tp, next.run(req)).instrument(span).await;

    if let Ok(value) = HeaderValue::from_str(&header_value) {
        response
            .headers_mut
            .insert(HeaderName::from_static(HEADER_NAME), value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use axum::routing::get;
    use tower::ServiceExt;

    fn app -> Router {
        Router::new
            .route("/", get(|| async { "ok" }))
            .layer(axum::middleware::from_fn(traceparent_middleware))
    }

    #[test]
    fn parse_rejects_wrong_version {
        assert!(
            TraceParent::parse("01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01").is_none
        );
    }

    #[test]
    fn parse_rejects_wrong_lengths {
        assert!(TraceParent::parse("00-abcd-00f067aa0ba902b7-01").is_none);
        assert!(
            TraceParent::parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-1").is_none
        );
    }

    #[test]
    fn parse_rejects_non_hex {
        assert!(
            TraceParent::parse("00-zzf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01").is_none
        );
    }

    #[test]
    fn parse_rejects_all_zero_ids {
        assert!(
            TraceParent::parse("00-00000000000000000000000000000000-00f067aa0ba902b7-01").is_none
        );
        assert!(
            TraceParent::parse("00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01").is_none
        );
    }

    #[test]
    fn parse_accepts_valid {
        let p = TraceParent::parse("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
            .expect("valid traceparent");
        assert_eq!(p.flags, 0x01);
        assert_eq!(
            p.header_value,
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
        );
    }

    #[test]
    fn generate_is_valid_and_distinct {
        let a = TraceParent::generate;
        let b = TraceParent::generate;
        assert_ne!(a.trace_id, b.trace_id);
        assert_ne!(a.span_id, b.span_id);
        assert!(TraceParent::parse(&a.header_value).is_some);
    }

    #[test]
    fn child_keeps_trace_id_and_changes_span_id {
        let p = TraceParent::generate;
        let c = p.child;
        assert_eq!(p.trace_id, c.trace_id);
        assert_ne!(p.span_id, c.span_id);
        assert_eq!(c.flags, p.flags);
    }

    #[test]
    fn header_value_roundtrips_through_parse {
        let p = TraceParent::generate;
        let parsed = TraceParent::parse(&p.header_value).expect("roundtrip");
        assert_eq!(p, parsed);
    }

    #[test]
    fn outbound_header_none_outside_request_scope {
        assert!(outbound_header.is_none);
    }

    #[tokio::test]
    async fn outbound_header_is_a_child_within_scope {
        let tp = TraceParent::generate;
        let got = CURRENT.scope(tp, async { outbound_header }).await;
        let parsed = TraceParent::parse(&got.expect("Some inside scope")).expect("valid");
        assert_eq!(parsed.trace_id, tp.trace_id);
        assert_ne!(parsed.span_id, tp.span_id);
    }

    #[tokio::test]
    async fn middleware_generates_when_header_missing {
        let resp = app
            .oneshot(HttpRequest::builder.uri("/").body(Body::empty).unwrap)
            .await
            .unwrap;
        assert_eq!(resp.status, StatusCode::OK);
        let hv = resp
            .headers
            .get(HEADER_NAME)
            .expect("traceparent echoed")
            .to_str
            .unwrap;
        assert!(TraceParent::parse(hv).is_some);
    }

    #[tokio::test]
    async fn middleware_echoes_valid_incoming_header {
        let tp = TraceParent::generate;
        let hv = tp.header_value;
        let resp = app
            .oneshot(
                HttpRequest::builder
                    .uri("/")
                    .header(HEADER_NAME, hv.clone)
                    .body(Body::empty)
                    .unwrap,
            )
            .await
            .unwrap;
        let got = resp
            .headers
            .get(HEADER_NAME)
            .expect("traceparent echoed")
            .to_str
            .unwrap;
        assert_eq!(got, hv);
    }

    #[tokio::test]
    async fn middleware_replaces_invalid_incoming_header {
        let resp = app
            .oneshot(
                HttpRequest::builder
                    .uri("/")
                    .header(HEADER_NAME, "not-a-traceparent")
                    .body(Body::empty)
                    .unwrap,
            )
            .await
            .unwrap;
        let got = resp
            .headers
            .get(HEADER_NAME)
            .expect("traceparent echoed")
            .to_str
            .unwrap
            .to_string;
        assert_ne!(got, "not-a-traceparent");
        assert!(TraceParent::parse(&got).is_some);
    }
}
