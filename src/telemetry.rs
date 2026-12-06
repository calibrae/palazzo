//! Tracing subscriber wiring.
//!
//! O03/O04: in `serve` (HTTP) mode, `PALAZZO_LOG_FORMAT=json` switches the
//! formatter to JSON lines on **stdout** (k8s-friendly structured logs);
//! unset/anything else keeps today's plain-text-on-stderr. Every other mode
//! — stdio MCP in particular, where stdout is the transport — always logs to
//! stderr, whatever the format, so a `PALAZZO_LOG_FORMAT=json` left in the
//! environment can never corrupt the MCP stream.
//!
//! O02: opt-in OTLP trace export. Installed only when
//! `OTEL_EXPORTER_OTLP_ENDPOINT` is set, in every subcommand (not just
//! `serve`) — a stdio MCP session's spans are just as exportable, and OTLP
//! export goes over the network, never stdout. `service.name` defaults to
//! `palazzo`, override with `OTEL_SERVICE_NAME`.

use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::writer::BoxMakeWriter;
use tracing_subscriber::prelude::*;

fn json_format -> bool {
    std::env::var("PALAZZO_LOG_FORMAT")
        .map(|v| v.trim.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
}

/// Initializes the global tracing subscriber. `is_serve` is true only for the
/// `serve` subcommand — stdout+JSON is only ever selected there; every other
/// mode stays on stderr regardless of `PALAZZO_LOG_FORMAT`.
///
/// Returns the OTel tracer provider when OTLP export is enabled; the caller
/// must `shutdown` it before the process exits to flush pending spans.
pub fn init(is_serve: bool) -> Option<SdkTracerProvider> {
    let env_filter =
        EnvFilter::try_from_default_env.unwrap_or_else(|_| EnvFilter::new("palazzo=info"));
    let json = json_format;
    let use_stdout = is_serve && json; // stdio mode (and every other subcommand) never qualifies.
    let writer = if use_stdout {
        BoxMakeWriter::new(std::io::stdout)
    } else {
        BoxMakeWriter::new(std::io::stderr)
    };

    // Every layer below targets the same `S` (`Registry`) and is applied via a
    // single `.with` call directly on `tracing_subscriber::registry` — the
    // chained `.with(a).with(b)` form changes `S` at each step (it becomes
    // `Layered<A, Registry>`, then `Layered<B, Layered<A, Registry>>`, ...),
    // which a `Box<dyn Layer<Registry>>` fixed upfront can't satisfy.
    type DynLayer = Box<dyn tracing_subscriber::Layer<tracing_subscriber::Registry> + Send + Sync>;

    let fmt_layer: DynLayer = if json {
        Box::new(
            tracing_subscriber::fmt::layer
                .json
                .with_writer(writer)
                .with_ansi(false),
        )
    } else {
        Box::new(
            tracing_subscriber::fmt::layer
                .with_writer(writer)
                .with_ansi(false),
        )
    };

    let (otel_layer, provider) = build_otel_layer;

    let mut layers: Vec<DynLayer> = vec![Box::new(env_filter), fmt_layer];
    if let Some(l) = otel_layer {
        layers.push(Box::new(l));
    }

    tracing_subscriber::registry.with(layers).init;

    provider
}

/// `None` when `OTEL_EXPORTER_OTLP_ENDPOINT` is unset/empty (the default —
/// no OTel layer installed, no exporter thread started). On a build error
/// (bad endpoint, etc.) logs to stderr and disables export rather than
/// failing startup.
fn build_otel_layer -> (
    Option<
        tracing_opentelemetry::OpenTelemetryLayer<
            tracing_subscriber::Registry,
            opentelemetry_sdk::trace::SdkTracer,
        >,
    >,
    Option<SdkTracerProvider>,
) {
    let endpoint = match std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT") {
        Ok(v) if !v.trim.is_empty => v,
        _ => return (None, None),
    };

    let exporter = match opentelemetry_otlp::SpanExporter::builder
        .with_http
        .build
    {
        Ok(e) => e,
        Err(e) => {
            // The real tracing subscriber isn't installed yet at this point —
            // stderr directly, same as any other pre-init startup failure.
            eprintln!(
                "OTEL_EXPORTER_OTLP_ENDPOINT={endpoint:?} but the OTLP exporter failed to build: {e:#} — trace export disabled"
            );
            return (None, None);
        }
    };

    let service_name = std::env::var("OTEL_SERVICE_NAME").unwrap_or_else(|_| "palazzo".to_string);
    let resource = Resource::builder.with_service_name(service_name).build;

    let provider = SdkTracerProvider::builder
        .with_resource(resource)
        .with_batch_exporter(exporter)
        .build;

    let tracer = provider.tracer("palazzo");
    let layer = tracing_opentelemetry::layer.with_tracer(tracer);
    (Some(layer), Some(provider))
}
