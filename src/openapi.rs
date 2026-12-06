//! `GET /openapi.json` — serves the static OpenAPI 3.1 document at
//! `docs/openapi.json`, committed alongside the code it describes (Blueprint
//! criterion PL6: "the REST APIs are documented with OpenAPI 3.x").
//!
//! The document is NOT generated at build or request time — it's a plain
//! asset, reviewed and edited like any other source file. What keeps it from
//! drifting out of sync with the router is the `drift` test below: it reads
//! `src/main.rs`, `src/docs.rs` and `src/extra.rs` at test time, extracts every
//! `(METHOD, path)` pair actually registered with axum, and asserts that set
//! equals the set of operations in the spec.

use axum::http::header;
use axum::response::IntoResponse;

/// The OpenAPI 3.1 document, verbatim. Kept as a file under `docs/` (rather
/// than inlined here) so it's easy to open, diff, and feed to external
/// tooling (`openapi-generator`, Redoc, etc.) without extracting it first.
pub const SPEC: &str = include_str!("../docs/openapi.json");

/// `GET /openapi.json`. Gated the same as `GET /find` when `PALAZZO_AUTH=email`
/// (see `run_http` in `main.rs`); open otherwise.
pub async fn openapi_handler() -> impl IntoResponse {
    (
        axum::http::StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        SPEC,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    type Route = (String, String); // (METHOD, path), METHOD upper-case

    fn methods_in(expr: &str) -> BTreeSet<&'static str> {
        const CANDIDATES: [&str; 5] = ["get", "post", "put", "delete", "patch"];
        // `expr` is everything after the path's closing quote, so it starts
        // with the `,` that separates axum's `.route(path, ...)` arguments
        // (plus whitespace/newlines). Trim that off so a bare, directly
        // imported `put(put_doc).get(get_doc)` chain (docs.rs imports
        // `put`/`post` unqualified) is recognised at its true start — idx==0
        // below means "start of the method-chain expression", not "start of
        // the raw remainder text".
        let expr = expr.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        let mut found = BTreeSet::new();
        for name in CANDIDATES {
            let pat = format!("{name}(");
            let mut from = 0;
            while let Some(rel) = expr[from..].find(pat.as_str()) {
                let idx = from + rel;
                let preceding = expr[..idx].chars().next_back();
                if idx == 0 || matches!(preceding, Some('.') | Some(':')) {
                    found.insert(match name {
                        "get" => "GET",
                        "post" => "POST",
                        "put" => "PUT",
                        "delete" => "DELETE",
                        "patch" => "PATCH",
                        _ => unreachable!(),
                    });
                }
                from = idx + pat.len();
            }
        }
        found
    }

    /// Byte index of the `(` immediately after `.route(` / `.nest_service(`,
    /// then the index one past its matching `)` — skipping parens inside
    /// string literals so a path like `"/v1/models"` can't desync the count.
    fn call_span(src: &str, open_paren: usize) -> Option<(usize, usize)> {
        let bytes = src.as_bytes();
        debug_assert_eq!(bytes[open_paren], b'(');
        let mut depth: i32 = 0;
        let mut in_string = false;
        let mut i = open_paren;
        while i < bytes.len() {
            let c = bytes[i] as char;
            if in_string {
                if c == '\\' {
                    i += 1; // skip the escaped char too
                } else if c == '"' {
                    in_string = false;
                }
            } else {
                match c {
                    '"' => in_string = true,
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some((open_paren + 1, i));
                        }
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        None
    }

    /// First quoted string literal in `s`: returns (contents, byte index just
    /// past its closing quote).
    fn first_string_literal(s: &str) -> Option<(&str, usize)> {
        let start = s.find('"')?;
        let rest = &s[start + 1..];
        let end_rel = rest.find('"')?;
        Some((&rest[..end_rel], start + 1 + end_rel + 1))
    }

    /// Scans `src` for every `.route("<path>", <method-chain>)` and
    /// `.nest_service("<path>", <service>)` call, returning the `(METHOD,
    /// path)` pairs they register. `nest_service` is special-cased to
    /// GET+POST+DELETE: that's always a `StreamableHttpService` mount in this
    /// codebase (the Streamable HTTP MCP transport), never a plain static
    /// file service.
    fn extract_routes(src: &str) -> BTreeSet<Route> {
        let mut out = BTreeSet::new();
        for (pat, is_nest) in [(".route(", false), (".nest_service(", true)] {
            let mut from = 0;
            while let Some(rel) = src[from..].find(pat) {
                let match_start = from + rel;
                let open_paren = match_start + pat.len() - 1;
                let Some((args_start, close_paren)) = call_span(src, open_paren) else {
                    panic!("unbalanced parens scanning {pat} at byte {match_start}");
                };
                let args = &src[args_start..close_paren];
                let Some((path, path_end)) = first_string_literal(args) else {
                    panic!("no path string literal in {pat} call at byte {match_start}: {args:?}");
                };
                if is_nest {
                    for m in ["GET", "POST", "DELETE"] {
                        out.insert((m.to_string(), path.to_string()));
                    }
                } else {
                    let rest = &args[path_end..];
                    let methods = methods_in(rest);
                    assert!(
                        !methods.is_empty(),
                        "no HTTP method recognised for .route({path:?}, ...) — chain text was {rest:?}"
                    );
                    for m in methods {
                        out.insert((m.to_string(), path.to_string()));
                    }
                }
                from = close_paren + 1;
            }
        }
        out
    }

    fn spec_routes() -> BTreeSet<Route> {
        let v: serde_json::Value = serde_json::from_str(SPEC).expect("SPEC parses as JSON");
        const METHODS: [&str; 7] = ["get", "post", "put", "delete", "patch", "head", "options"];
        let mut out = BTreeSet::new();
        let paths = v["paths"].as_object().expect("paths is an object");
        for (path, ops) in paths {
            let ops = ops.as_object().expect("path item is an object");
            for method in METHODS {
                if ops.contains_key(method) {
                    out.insert((method.to_uppercase(), path.clone()));
                }
            }
        }
        out
    }

    #[test]
    fn spec_is_valid_json_311_with_summaries_and_responses() {
        let v: serde_json::Value = serde_json::from_str(SPEC).expect("valid JSON");
        let openapi = v["openapi"].as_str().expect("openapi field is a string");
        assert!(
            openapi.starts_with("3.1"),
            "expected an OpenAPI 3.1.x document, got {openapi:?}"
        );
        assert_eq!(v["info"]["title"].as_str(), Some("palazzo"));
        assert!(
            !v["info"]["version"].as_str().unwrap_or("").is_empty(),
            "info.version must be set"
        );

        const METHODS: [&str; 7] = ["get", "post", "put", "delete", "patch", "head", "options"];
        let paths = v["paths"].as_object().expect("paths is an object");
        assert!(!paths.is_empty(), "spec has no paths");
        for (path, ops) in paths {
            let ops = ops.as_object().expect("path item is an object");
            let mut saw_op = false;
            for method in METHODS {
                let Some(op) = ops.get(method) else { continue };
                saw_op = true;
                let summary = op["summary"].as_str().unwrap_or("");
                assert!(
                    !summary.trim().is_empty(),
                    "{} {path} has no summary",
                    method.to_uppercase()
                );
                let responses = op["responses"].as_object();
                assert!(
                    responses.is_some_and(|r| !r.is_empty()),
                    "{} {path} has no responses",
                    method.to_uppercase()
                );
            }
            assert!(saw_op, "{path} has no recognised HTTP method");
        }
    }

    /// Drift guard: every route axum actually serves must appear in the spec,
    /// and vice versa. Reads the router-building source at test time rather
    /// than hardcoding a route list, so a route added to `main.rs` or
    /// `docs.rs` without a matching spec update fails CI here instead of
    /// silently going undocumented.
    ///
    /// `src/extra.rs` registers per-collection routes with `format!("/{n}/…")`;
    /// the spec names that segment `{extra}`.
    #[test]
    fn spec_matches_router_exactly() {
        let main_src = include_str!("main.rs");
        let docs_src = include_str!("docs.rs");
        let extra_src = include_str!("extra.rs");

        // GET /openapi.json itself is mounted in `run_http` via an ordinary
        // `.route(` call, so scanning `main.rs` picks it up with everything
        // else — no manual insert needed.
        let mut from_source = extract_routes(main_src);
        from_source.extend(extract_routes(docs_src));
        from_source.extend(
            extract_routes(extra_src)
                .into_iter()
                .map(|(m, p)| (m, p.replace("{n}", "{extra}"))),
        );

        let from_spec = spec_routes();

        let missing_from_spec: Vec<&Route> = from_source.difference(&from_spec).collect();
        let extra_in_spec: Vec<&Route> = from_spec.difference(&from_source).collect();

        assert!(
            missing_from_spec.is_empty() && extra_in_spec.is_empty(),
            "openapi.json is out of sync with the router.\n\
             In code but missing from docs/openapi.json: {missing_from_spec:?}\n\
             In docs/openapi.json but not registered in code: {extra_in_spec:?}"
        );
    }
}
