//! `PALAZZO_AUTH=oidc` (Blueprint PL21/PL34/SE22): issuer-agnostic,
//! server-side validation of OIDC access tokens (JWTs minted by an external
//! IdP such as Keycloak and forwarded by a gateway) — no palazzo-minted
//! tokens, no palazzo-hosted login page, no palazzo OAuth AS.
//!
//! Contrast with `PALAZZO_AUTH=email` (`src/auth.rs` + `src/oauth.rs`):
//! that mode is palazzo acting as its *own* unverified-attribution IdP.
//! This mode is palazzo acting as a *resource server*: it trusts whatever
//! the configured issuer signs, and never mints a token itself. Both modes
//! land the same [`crate::auth::AuthIdentity`] in the request extensions and
//! the same `preferred_username` span field, so `author` stamping and
//! tracing are unchanged regardless of which mode is on.
//!
//! Validation, in order: `alg` allowlist (RS256/RS384/RS512/PS256/ES256/
//! ES384 — never `none`, never HS*), `typ` header (if present), signature
//! (JWKS, keyed by `kid`; RSA via `aws_lc_rs::signature::RsaPublicKeyComponents`
//! from the JWK's `n`/`e`, EC via an uncompressed point built from `x`/`y`),
//! `iss` (exact match), `aud` (string-or-array contains the configured
//! audience, or — opt-in — `azp == audience`), `exp` (required), `nbf`/`iat`
//! (if present), all three with `PALAZZO_OIDC_LEEWAY_SECS` skew. On success
//! the identity is resolved from a claim fallback chain (configured claim →
//! `preferred_username` → `email` → `sub`), lowercased like `/whoami` email
//! identities.
//!
//! JWKS keys are fetched at startup and cached by `kid`; a request that
//! arrives before the first successful fetch gets `503 jwks_unavailable`
//! (never "accept unverified"). An unknown `kid` triggers at most one
//! on-demand refresh per minute; a background task refreshes hourly
//! regardless, and retries every 30s on failure without ever giving up.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use aws_lc_rs::signature;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as B64;
use serde::Deserialize;
use serde_json::Value;

const ALLOWED_ALGS: &[&str] = &["RS256", "RS384", "RS512", "PS256", "ES256", "ES384"];
/// Periodic JWKS refresh cadence once a fetch has succeeded at least once.
const REFRESH_INTERVAL: Duration = Duration::from_secs(3600);
/// Retry cadence while the JWKS has never been fetched successfully (or a
/// periodic refresh failed) — short, so a transient IdP outage at startup
/// clears itself quickly instead of serving 503s for an hour.
const RETRY_INTERVAL: Duration = Duration::from_secs(30);
/// An unknown `kid` forces at most one on-demand refresh per this interval,
/// so a flood of tokens signed by a key we don't have yet can't be used to
/// hammer the IdP's JWKS endpoint.
const UNKNOWN_KID_MIN_INTERVAL: Duration = Duration::from_secs(60);

fn now -> u64 {
    SystemTime::now
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs)
        .unwrap_or(0)
}

fn decode_b64url(s: &str) -> Option<Vec<u8>> {
    B64.decode(s).ok
}

// ---------------------------------------------------------------------------
// Config.

#[derive(Clone)]
pub struct OidcConfig {
    pub issuer: String,
    pub audience: String,
    /// Keycloak (and others) often put the actual client in `azp` with
    /// `aud` fixed to e.g. "account". Off by default — strict `aud` match
    /// only — since accepting `azp` widens who's trusted; the operator has
    /// to opt in once they've checked their IdP's token shape.
    pub accept_azp: bool,
    /// Fixed JWKS URL; when unset, discovered from `{issuer}/.well-known/openid-configuration`.
    pub jwks_url: Option<String>,
    pub username_claim: String,
    pub leeway_secs: u64,
}

impl OidcConfig {
    pub fn from_env -> anyhow::Result<Self> {
        let issuer = std::env::var("PALAZZO_OIDC_ISSUER")
            .ok
            .map(|s| s.trim.to_string)
            .filter(|s| !s.is_empty)
            .ok_or_else(|| anyhow::anyhow!("PALAZZO_AUTH=oidc requires PALAZZO_OIDC_ISSUER"))?
            .trim_end_matches('/')
            .to_string;
        let audience = std::env::var("PALAZZO_OIDC_AUDIENCE")
            .ok
            .map(|s| s.trim.to_string)
            .filter(|s| !s.is_empty)
            .ok_or_else(|| anyhow::anyhow!("PALAZZO_AUTH=oidc requires PALAZZO_OIDC_AUDIENCE"))?;
        let accept_azp = matches!(
            std::env::var("PALAZZO_OIDC_ACCEPT_AZP").ok.as_deref,
            Some("1" | "true" | "yes" | "on")
        );
        let jwks_url = std::env::var("PALAZZO_OIDC_JWKS_URL")
            .ok
            .map(|s| s.trim.to_string)
            .filter(|s| !s.is_empty);
        let username_claim = std::env::var("PALAZZO_OIDC_USERNAME_CLAIM")
            .ok
            .map(|s| s.trim.to_string)
            .filter(|s| !s.is_empty)
            .unwrap_or_else(|| "preferred_username".to_string);
        let leeway_secs = std::env::var("PALAZZO_OIDC_LEEWAY_SECS")
            .ok
            .and_then(|s| s.trim.parse.ok)
            .unwrap_or(30);
        Ok(Self {
            issuer,
            audience,
            accept_azp,
            jwks_url,
            username_claim,
            leeway_secs,
        })
    }

    #[cfg(test)]
    fn test(issuer: &str, audience: &str) -> Self {
        Self {
            issuer: issuer.to_string,
            audience: audience.to_string,
            accept_azp: false,
            jwks_url: None,
            username_claim: "preferred_username".to_string,
            leeway_secs: 30,
        }
    }
}

// ---------------------------------------------------------------------------
// JWKS shapes.

#[derive(Debug, Clone, Deserialize)]
struct Jwk {
    kty: String,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    alg: Option<String>,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    e: Option<String>,
    #[serde(default)]
    crv: Option<String>,
    #[serde(default)]
    x: Option<String>,
    #[serde(default)]
    y: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JwksDoc {
    #[serde(default)]
    keys: Vec<Jwk>,
}

#[derive(Debug, Deserialize)]
struct DiscoveryDoc {
    jwks_uri: String,
}

#[derive(Debug, Default, Deserialize)]
struct JwtHeader {
    #[serde(default)]
    alg: String,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    typ: Option<String>,
}

// ---------------------------------------------------------------------------
// Verifier.

#[derive(Clone)]
pub struct OidcVerifier {
    cfg: Arc<OidcConfig>,
    client: reqwest::Client,
    keys: Arc<RwLock<HashMap<String, Jwk>>>,
    last_refresh_attempt: Arc<Mutex<Instant>>,
}

/// Outcome of validating a bearer token against the current key set.
pub enum Verdict {
    /// Resolved identity (username claim, lowercased).
    Valid(String),
    /// No JWKS keys loaded yet (startup, or every fetch so far has failed) —
    /// the caller answers 503, never "accept unverified".
    JwksUnavailable,
    /// Rejected for the given short reason (logged at debug, never in the
    /// response body).
    Invalid(&'static str),
}

impl OidcVerifier {
    pub fn from_env -> anyhow::Result<Self> {
        Self::new(OidcConfig::from_env?)
    }

    pub fn new(cfg: OidcConfig) -> anyhow::Result<Self> {
        let client = reqwest::Client::builder
            .timeout(Duration::from_secs(10))
            .build
            .context("build reqwest client for OIDC JWKS fetch")?;
        Ok(Self {
            cfg: Arc::new(cfg),
            client,
            keys: Arc::new(RwLock::new(HashMap::new)),
            // Far enough in the past that the very first unknown-kid hit is
            // allowed to force a refresh immediately.
            last_refresh_attempt: Arc::new(Mutex::new(
                Instant::now
                    .checked_sub(UNKNOWN_KID_MIN_INTERVAL)
                    .unwrap_or_else(Instant::now),
            )),
        })
    }

    pub fn issuer(&self) -> &str {
        &self.cfg.issuer
    }

    pub fn has_keys(&self) -> bool {
        !self.keys.read.expect("oidc keys lock").is_empty
    }

    async fn jwks_url(&self) -> anyhow::Result<String> {
        if let Some(u) = &self.cfg.jwks_url {
            return Ok(u.clone);
        }
        let disco_url = format!("{}/.well-known/openid-configuration", self.cfg.issuer);
        let doc: DiscoveryDoc = self
            .client
            .get(&disco_url)
            .send
            .await
            .with_context(|| format!("GET {disco_url}"))?
            .error_for_status
            .with_context(|| format!("GET {disco_url}"))?
            .json
            .await
            .with_context(|| format!("parse OIDC discovery document from {disco_url}"))?;
        Ok(doc.jwks_uri)
    }

    /// Fetch + replace the cached key set. Does not touch the rate-limit
    /// clock — callers ([`refresh`](Self::refresh) and the unknown-kid path)
    /// stamp it themselves so the gate means what it says regardless of
    /// which caller triggered the fetch.
    async fn refresh_inner(&self) -> anyhow::Result<usize> {
        let url = self.jwks_url.await?;
        let doc: JwksDoc = self
            .client
            .get(&url)
            .send
            .await
            .with_context(|| format!("GET {url}"))?
            .error_for_status
            .with_context(|| format!("GET {url}"))?
            .json
            .await
            .with_context(|| format!("parse JWKS from {url}"))?;
        let mut map = HashMap::new;
        for jwk in doc.keys {
            if let Some(kid) = jwk.kid.clone {
                map.insert(kid, jwk);
            }
        }
        let n = map.len;
        *self.keys.write.expect("oidc keys lock") = map;
        Ok(n)
    }

    /// Unconditional refresh (used by the background loop).
    pub async fn refresh(&self) -> anyhow::Result<usize> {
        *self.last_refresh_attempt.lock.expect("oidc refresh lock") = Instant::now;
        self.refresh_inner.await
    }

    /// Spawn the background refresh loop: refresh now, then every
    /// [`REFRESH_INTERVAL`] on success; on failure, log and retry every
    /// [`RETRY_INTERVAL`] — never gives up.
    pub fn spawn_background_refresh(&self) {
        let this = self.clone;
        tokio::spawn(async move {
            loop {
                match this.refresh.await {
                    Ok(n) => {
                        tracing::info!(keys = n, issuer = %this.cfg.issuer, "oidc: JWKS refreshed");
                        tokio::time::sleep(REFRESH_INTERVAL).await;
                    }
                    Err(e) => {
                        tracing::error!(
                            issuer = %this.cfg.issuer,
                            error = %e,
                            "oidc: JWKS fetch failed, requests get 503 until it succeeds; retrying"
                        );
                        tokio::time::sleep(RETRY_INTERVAL).await;
                    }
                }
            }
        });
    }

    /// On an unknown `kid`, refresh at most once per [`UNKNOWN_KID_MIN_INTERVAL`].
    async fn maybe_refresh_for_unknown_kid(&self) {
        let allowed = {
            let mut last = self.last_refresh_attempt.lock.expect("oidc refresh lock");
            if last.elapsed >= UNKNOWN_KID_MIN_INTERVAL {
                *last = Instant::now;
                true
            } else {
                false
            }
        };
        if allowed && let Err(e) = self.refresh_inner.await {
            tracing::warn!(error = %e, "oidc: on-demand JWKS refresh (unknown kid) failed");
        }
    }

    /// Validate a compact JWT against the current key set and config.
    pub async fn verify(&self, token: &str) -> Verdict {
        if !self.has_keys {
            return Verdict::JwksUnavailable;
        }
        let parts: Vec<&str> = token.split('.').collect;
        if parts.len != 3 {
            return Verdict::Invalid("malformed");
        }
        let Some(header_bytes) = decode_b64url(parts[0]) else {
            return Verdict::Invalid("header_encoding");
        };
        let Ok(header) = serde_json::from_slice::<JwtHeader>(&header_bytes) else {
            return Verdict::Invalid("header_json");
        };
        if !ALLOWED_ALGS.contains(&header.alg.as_str) {
            return Verdict::Invalid("alg");
        }
        if let Some(typ) = &header.typ
            && !typ.eq_ignore_ascii_case("JWT")
            && !typ.eq_ignore_ascii_case("at+jwt")
        {
            return Verdict::Invalid("typ");
        }
        let Some(sig) = decode_b64url(parts[2]) else {
            return Verdict::Invalid("sig_encoding");
        };
        let signing_input = format!("{}.{}", parts[0], parts[1]);

        let candidates: Vec<Jwk> = match &header.kid {
            Some(kid) => {
                let mut found = self.keys.read.expect("oidc keys lock").get(kid).cloned;
                if found.is_none {
                    self.maybe_refresh_for_unknown_kid.await;
                    found = self.keys.read.expect("oidc keys lock").get(kid).cloned;
                }
                found.into_iter.collect
            }
            // No kid in the header: try every cached key (small JWKS, rare shape).
            None => self
                .keys
                .read
                .expect("oidc keys lock")
                .values
                .cloned
                .collect,
        };
        if candidates.is_empty {
            return Verdict::Invalid("unknown_kid");
        }
        let sig_ok = candidates
            .iter
            .any(|jwk| verify_sig(jwk, &header.alg, signing_input.as_bytes, &sig));
        if !sig_ok {
            return Verdict::Invalid("bad_signature");
        }

        let Some(payload_bytes) = decode_b64url(parts[1]) else {
            return Verdict::Invalid("payload_encoding");
        };
        let Ok(claims) = serde_json::from_slice::<Value>(&payload_bytes) else {
            return Verdict::Invalid("payload_json");
        };

        if claims.get("iss").and_then(Value::as_str) != Some(self.cfg.issuer.as_str) {
            return Verdict::Invalid("iss");
        }
        if !aud_ok(&claims, &self.cfg.audience, self.cfg.accept_azp) {
            return Verdict::Invalid("aud");
        }

        let at = now;
        let leeway = self.cfg.leeway_secs;
        let Some(exp) = claims.get("exp").and_then(Value::as_u64) else {
            return Verdict::Invalid("missing_exp");
        };
        if at > exp.saturating_add(leeway) {
            return Verdict::Invalid("expired");
        }
        if let Some(nbf) = claims.get("nbf").and_then(Value::as_u64)
            && at.saturating_add(leeway) < nbf
        {
            return Verdict::Invalid("nbf");
        }
        if let Some(iat) = claims.get("iat").and_then(Value::as_u64)
            && at.saturating_add(leeway) < iat
        {
            return Verdict::Invalid("iat_future");
        }

        match resolve_username(&claims, &self.cfg.username_claim) {
            Some(u) => Verdict::Valid(u.to_lowercase),
            None => Verdict::Invalid("no_username_claim"),
        }
    }
}

/// `aud` (string or array) contains `audience`, or — opt-in — `azp == audience`.
fn aud_ok(claims: &Value, audience: &str, accept_azp: bool) -> bool {
    let aud_matches = match claims.get("aud") {
        Some(Value::String(s)) => s == audience,
        Some(Value::Array(arr)) => arr.iter.any(|v| v.as_str == Some(audience)),
        _ => false,
    };
    if aud_matches {
        return true;
    }
    accept_azp && claims.get("azp").and_then(Value::as_str) == Some(audience)
}

/// `configured` claim, else `preferred_username` → `email` → `sub`, first
/// non-empty string wins.
fn resolve_username(claims: &Value, configured: &str) -> Option<String> {
    let mut chain = vec![
        configured.to_string,
        "preferred_username".to_string,
        "email".to_string,
        "sub".to_string,
    ];
    chain.dedup;
    for claim in chain {
        if let Some(s) = claims.get(&claim).and_then(Value::as_str) {
            let s = s.trim;
            if !s.is_empty {
                return Some(s.to_string);
            }
        }
    }
    None
}

/// Dispatch to RSA or EC verification by `alg`. The JWK's own `alg` (when
/// present) must agree with the header's `alg` too — a key minted for one
/// algorithm can't be replayed under another.
fn verify_sig(jwk: &Jwk, alg: &str, msg: &[u8], sig: &[u8]) -> bool {
    if let Some(jalg) = &jwk.alg
        && jalg != alg
    {
        return false;
    }
    match alg {
        "RS256" | "RS384" | "RS512" | "PS256" => verify_rsa(jwk, alg, msg, sig),
        "ES256" | "ES384" => verify_ec(jwk, alg, msg, sig),
        _ => false,
    }
}

fn verify_rsa(jwk: &Jwk, alg: &str, msg: &[u8], sig: &[u8]) -> bool {
    if jwk.kty != "RSA" {
        return false;
    }
    let Some(n) = jwk.n.as_deref.and_then(decode_b64url) else {
        return false;
    };
    let Some(e) = jwk.e.as_deref.and_then(decode_b64url) else {
        return false;
    };
    let params: &signature::RsaParameters = match alg {
        "RS256" => &signature::RSA_PKCS1_2048_8192_SHA256,
        "RS384" => &signature::RSA_PKCS1_2048_8192_SHA384,
        "RS512" => &signature::RSA_PKCS1_2048_8192_SHA512,
        "PS256" => &signature::RSA_PSS_2048_8192_SHA256,
        _ => return false,
    };
    signature::RsaPublicKeyComponents { n, e }
        .verify(params, msg, sig)
        .is_ok
}

fn verify_ec(jwk: &Jwk, alg: &str, msg: &[u8], sig: &[u8]) -> bool {
    if jwk.kty != "EC" {
        return false;
    }
    let (want_crv, params, coord_len): (
        &str,
        &'static signature::EcdsaVerificationAlgorithm,
        usize,
    ) = match alg {
        "ES256" => ("P-256", &signature::ECDSA_P256_SHA256_FIXED, 32),
        "ES384" => ("P-384", &signature::ECDSA_P384_SHA384_FIXED, 48),
        _ => return false,
    };
    if jwk.crv.as_deref != Some(want_crv) {
        return false;
    }
    let Some(x) = jwk.x.as_deref.and_then(decode_b64url) else {
        return false;
    };
    let Some(y) = jwk.y.as_deref.and_then(decode_b64url) else {
        return false;
    };
    if x.len != coord_len || y.len != coord_len {
        return false;
    }
    let mut point = Vec::with_capacity(1 + 2 * coord_len);
    point.push(0x04);
    point.extend_from_slice(&x);
    point.extend_from_slice(&y);
    signature::UnparsedPublicKey::new(params, &point)
        .verify(msg, sig)
        .is_ok
}

// ---------------------------------------------------------------------------
// Middleware.

/// Bearer middleware for `PALAZZO_AUTH=oidc` — the OIDC-mode sibling of
/// `crate::auth::require_auth`. Same [`crate::auth::AuthIdentity`] insertion
/// and `preferred_username` span stamping on success; on failure, `503
/// jwks_unavailable` if no keys have ever loaded, else a generic `401
/// unauthorized` problem+json (the precise reason is logged at debug, never
/// returned to the caller).
pub async fn require_auth_oidc(
    State(verifier): State<OidcVerifier>,
    mut req: Request,
    next: Next,
) -> Response {
    let token = req
        .headers
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str.ok)
        .and_then(|h| h.strip_prefix("Bearer "));
    let Some(token) = token else {
        return unauthorized_response(req.headers);
    };
    match verifier.verify(token).await {
        Verdict::Valid(username) => {
            tracing::Span::current.record("preferred_username", username.as_str);
            req.extensions_mut
                .insert(crate::auth::AuthIdentity(username));
            next.run(req).await
        }
        Verdict::JwksUnavailable => {
            tracing::error!("oidc: rejecting request, no JWKS keys loaded yet");
            crate::problem::problem(
                StatusCode::SERVICE_UNAVAILABLE,
                "jwks_unavailable",
                "authorization server keys are not available yet, retry shortly",
            )
        }
        Verdict::Invalid(reason) => {
            tracing::debug!(reason, "oidc: token rejected");
            unauthorized_response(req.headers)
        }
    }
}

fn unauthorized_response(headers: &HeaderMap) -> Response {
    let base = crate::auth::base_url(headers);
    let challenge = format!(
        "Bearer error=\"invalid_token\", resource_metadata=\"{base}/.well-known/oauth-protected-resource\""
    );
    let mut extra = HeaderMap::new;
    if let Ok(v) = HeaderValue::from_str(&challenge) {
        extra.insert(header::WWW_AUTHENTICATE, v);
    }
    crate::problem::problem_with_headers(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "unauthorized: provide a valid OIDC access token",
        extra,
    )
}

// ---------------------------------------------------------------------------
// RFC 9728 protected-resource metadata (points clients at the external IdP).

#[derive(Clone)]
pub struct ProtectedResourceState {
    pub auth: crate::auth::AuthConfig,
    pub issuer: String,
}

/// `GET /.well-known/oauth-protected-resource` for `PALAZZO_AUTH=oidc`. Same
/// path as the email mode's version (`src/oauth.rs::protected_resource`),
/// but `authorization_servers` points at the configured external issuer
/// instead of palazzo itself — palazzo mounts no AS routes in this mode.
pub async fn protected_resource(
    State(st): State<ProtectedResourceState>,
    headers: HeaderMap,
) -> Response {
    let base = st.auth.issuer_base(&headers);
    axum::Json(serde_json::json!({
        "resource": base,
        "authorization_servers": [st.issuer],
    }))
    .into_response
}

#[cfg(test)]
mod tests {
    use super::*;
    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::signature::{EcdsaKeyPair, KeyPair, RsaKeyPair};
    use base64::engine::general_purpose::STANDARD;

    // A fixed RSA-2048 PKCS#8 test key (generated offline with `cryptography`,
    // never used anywhere real) — aws-lc-rs/ring don't expose RSA keygen, only
    // signing from an existing private key, so a fixture key is the standard
    // way to test RSA here (consistent with svctoken.rs's documented options).
    const TEST_RSA_PKCS8_B64: &str = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQClk5Lr7QaD0sYDW7tskAzLWRV7gF6eBcc9l3rTJ7rkekoILmor5HL4B+eies5r46filSFtY9j734QBQ5xEeWOkfHbKBMeOSTUMZj8nCrYsNAK0lkJmbvvX5I9ybUDnNOidgJ2PAShh5kA1KdMdX0K+4rcdWIBrseqYJD6U5SzgBZOFtdWfS/QDjBxlpzFyn3u2m4Bw+z4zUcuw2uf3fDeTjn3gZksIeuBoA3qMtFJE2mQaki85Z6KLolw42JW21CZfVocC+Mork5aU3eSCleA4lJnxfKkuKq4ioodzWYACXqV9fTFDsjYZOMsl+MUFOahlghIFc6c142LsYFGtFZXhAgMBAAECggEACdOf0Ruwmss8ED/1+CP2dm0TjtBYDTXXlMq0Mer2NxAg66phh7hXsGu7rhNuw81vjc1+/eCCpLQnv/F0yUWRCdaPMD8nXsTufo1k6xrCJA50KKaQS0cD8FSyxL5CL1afBZX4A+A0Ntc08VLJokEgk3aeGoJBoOKewyfHhQuy5ZqmrTTc9eVEzDwGkcmYL1phmS0mbChAqs+wm8Zz0Fe6Mss9EwmViY1y0kt0cOshEJQBfpWnTYuL13sPFjC4YS4s3/W5U+J8pSDRWC6sdr7GDbk5x7fFtNy2LVE7ZzZ/bVoIOGAZoSEPIeTRdFNtt2DuvhzDgNmptU1C3VHu0jk2SQKBgQDRbMZjrpBqULjgFxcpWyDyL1B9lKLg7iNSbpwyZN94kZGqD6aaGgtfJyFP0Koc08V7T6UNkdvDUOqoWXj0Gj0DkyWYImU0Hm4+ONhqjsaV66ohDTGFxTdb2qNCRn5EXun/kFx7r2Xxcjs+PO4jkux88AOquPGKRXRKtwJCahDy1QKBgQDKZl4sWnzEeVgziE6tCSQ84R5Y1P6y1GlSCI0gNjNmvn7C4ckIS8y2OJrnNp8oESWfVWXqUjkUgegTGFoZFAv+GFYZ+yV4ZIWjlvXeKn0x+xXhDYZyDcwwnQHjcFOa9AUU3nZOOsXRNdG5uRnEHMs0JN2zYJJmMnwMwDD/bBYk3QKBgQCVvSvAnFEf4yW8/GWQKVtOLuxjTkKDh2H0D6hZE+0A3TyElvotVw/ocicMVYs8X2LlP1YpdK/oYFPYGVk1WAlmI/EObRFliZiTnruGvR1alo0nYrKVDiT95T80JQklQ6QWGhc2THwcfevEHXa8MtIqpsZIbEIv9mcnAOF5sTL7HQKBgEZmAr10n88K0dXixFLFSjhuqMqHEywKW7Ovy753e7tx6M9KD012Z/a9i4t+YS9jf22DG5a8EKSEZr81iikM4vr3ZgNVanwMorr6x/wFVVRsG/kSZkAHco06Hy0HpdzQoW/XzNh68tFI4fCyZDblOPyjEgXRQjqPtrwMoT5GTxF1AoGADawSRfiYs4LVtGOe/4HDOl+H8/epmZEA8XDuVMYTwRM63rwHUlFnxN8aW1i1Kp7PRGtLAHEl/K8QZrjtxNO5QTO197cL4AZkVOptK4XDYfTK8fjQnUb5N1c781q9VggTy4NSZ6z6YJV7BgxSomA0m3qeTW5NYlaw/JhBNr3J/Qw=";
    const TEST_RSA_N: &str = "pZOS6-0Gg9LGA1u7bJAMy1kVe4BengXHPZd60ye65HpKCC5qK-Ry-AfnonrOa-On4pUhbWPY-9-EAUOcRHljpHx2ygTHjkk1DGY_Jwq2LDQCtJZCZm771-SPcm1A5zTonYCdjwEoYeZANSnTHV9CvuK3HViAa7HqmCQ-lOUs4AWThbXVn0v0A4wcZacxcp97tpuAcPs-M1HLsNrn93w3k4594GZLCHrgaAN6jLRSRNpkGpIvOWeii6JcONiVttQmX1aHAvjKK5OWlN3kgpXgOJSZ8XypLiquIqKHc1mAAl6lfX0xQ7I2GTjLJfjFBTmoZYISBXOnNeNi7GBRrRWV4Q";
    const TEST_RSA_E: &str = "AQAB";
    // A second, unrelated RSA key — stands in for "a key the server never
    // trusted" (wrong-key / tampered-signature style tests).
    const TEST_RSA2_PKCS8_B64: &str = "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSkAgEAAoIBAQCUQfJXA2axwpfK1qpA9gkjeYGi13q0IpgySEB9NPdoho+yIcqhsc1L1NyrMEpsiSbfY2aMA6GdBtZoKDmXe59EbEbhaEGwNg409/kf3tgv8d38gODtI/hoKJE5++loqMOrjnPSnGCRler0m/1jUW6n4rBQXLuhFrf7lzVNmXR8h+InBWx415+zA6ST2lLmkcgPKZjJ+rgsUPmZDB2bSZbBA0F6xUCIVmK+Umd/fJuwNmgmIkN4SS/nXvi01Y/NsRwDXHbCFdYzFIQvOKtI0nuvaSkni66YqrKPsRlrlHfQoe68nwY/hdwEoB+3Ia+YKyvVAaMZHSatLucA3GGIbjcXAgMBAAECggEABpbjGgSf2QZrRQvYd62tHKNcZIFLm1uu7wvbYz/qP9OR6cVrDQJq5lQY1g+okdK2Dxdgae20Dld3n8aAlMqHpXy4g8aPUNvTiCgorZweeLcOekK80d1s6i2PaDKESRoNzv9fB30wJO2zCoSFCm0xTAtHxzKam593tZoet4sQAdmI8haCKn9P2y+mIPv0Acke29V2lN5+jewuAz/eyPiuiYP4/McpaFmUTsSiHS8QLdK64QWCCofrFzuzKbDkCWCpkOvDayj+oa8q6Xz9bqvD/Iq7zKwmu7lL5/k4pxLY4N/t2x7PI27yCZJm6O169GjfRTqgzmkJlFmMsWXfTeACiQKBgQDGX9KL0RB+VI0rBo/PA43K2wrDMRtquje3nTPHjuqJgXxNgzlYMpZucMBPq2GE1VVMFPcYmpPuBhmssUBZIxXdqSLmeADsaTxJ32JkErYQ0iWEkeNu1F3j4+9+YTQoMbPtavs2EmxKC1L3/x3/MZNv0lT/IOlskSVkVDdnqPVg3wKBgQC/Uy1oADGtRUDhSm5jcz3SFZwrJ7nPkdHmNOxbTmCWydw/PBmQoy3qk1usEODzENIT7hjWZz1xLdpvgChrNsECtr2oOwvG0rHmjnrPO0do3B30DqrOXBQBm2Ip+jR9K7KSxHbdlj/NuIT3B57OIX/fNwUcOYuKpVWhpP4XHhfYyQKBgFPzg3AGRvufnqqBuWR7dYtOzawzYQ32xtOe5KXkdp9AvDE1gpQvvHf6oXhV6AxGGDX9fWDdMhN+Y2kxDjFq5rsK9CkiyglCs+/zaHk/beuKc7Q55U0m9KEX+me6jU8hUar9JlkIzOk9B5zKS5CPE300PyJFdGOsvW1LMrNczpNzAoGBAIYALsQxpplx8MAaDnivBTR4GDoNh9F+kyGGHajRm0rhNNZBNLKd55HtBX7dD4COXmTBFTpNcrYrZFtFyolU/xf0f58tQ9FMTndpgVBVd21VBdGi2DTSPtzlRHqcGFk22sp6ubn2+tcODmqqNqquwc3Hzld3YmmH5RLi6WetlwwpAoGBAKlOWsq975su4ka0XalSQWYpLkVne4lbNg+rC2SDOKC4750Q3k0yS2yk/GmwZ8raOfMOzPTy39mk+7CkjtlIIOQ6WnvzLUfoV5B9D+xSxM4wGd0M/ho6l4hmIVteYy+1IijKMfJ534ETUXTIUb0t00UA16g+30F6ILjFQ8icqRSs";
    const TEST_RSA2_N: &str = "lEHyVwNmscKXytaqQPYJI3mBotd6tCKYMkhAfTT3aIaPsiHKobHNS9TcqzBKbIkm32NmjAOhnQbWaCg5l3ufRGxG4WhBsDYONPf5H97YL_Hd_IDg7SP4aCiROfvpaKjDq45z0pxgkZXq9Jv9Y1Fup-KwUFy7oRa3-5c1TZl0fIfiJwVseNefswOkk9pS5pHIDymYyfq4LFD5mQwdm0mWwQNBesVAiFZivlJnf3ybsDZoJiJDeEkv5174tNWPzbEcA1x2whXWMxSELzirSNJ7r2kpJ4uumKqyj7EZa5R30KHuvJ8GP4XcBKAftyGvmCsr1QGjGR0mrS7nANxhiG43Fw";
    const TEST_RSA2_E: &str = "AQAB";

    fn b64url(bytes: &[u8]) -> String {
        B64.encode(bytes)
    }

    fn mint_jwt(header_json: &str, claims: &Value, sign: impl Fn(&[u8]) -> Vec<u8>) -> String {
        let header_b64 = b64url(header_json.as_bytes);
        let payload_b64 = b64url(claims.to_string.as_bytes);
        let signing_input = format!("{header_b64}.{payload_b64}");
        let sig = sign(signing_input.as_bytes);
        format!("{signing_input}.{}", b64url(&sig))
    }

    fn base_claims(iss: &str, aud: &str) -> serde_json::Map<String, Value> {
        let n = now;
        let mut m = serde_json::Map::new;
        m.insert("iss".into, Value::String(iss.into));
        m.insert("aud".into, Value::String(aud.into));
        m.insert("sub".into, Value::String("svc-account-id".into));
        m.insert(
            "preferred_username".into,
            Value::String("Service-Account-palazzo-test".into),
        );
        m.insert("iat".into, Value::from(n));
        m.insert("exp".into, Value::from(n + 300));
        m
    }

    struct RsaFixture {
        keypair: RsaKeyPair,
        kid: &'static str,
        n: &'static str,
        e: &'static str,
    }

    fn rsa_fixture -> RsaFixture {
        let der = STANDARD.decode(TEST_RSA_PKCS8_B64).unwrap;
        RsaFixture {
            keypair: RsaKeyPair::from_pkcs8(&der).expect("valid RSA PKCS8"),
            kid: "rsa-test-kid",
            n: TEST_RSA_N,
            e: TEST_RSA_E,
        }
    }

    fn rsa2_fixture -> RsaFixture {
        let der = STANDARD.decode(TEST_RSA2_PKCS8_B64).unwrap;
        RsaFixture {
            keypair: RsaKeyPair::from_pkcs8(&der).expect("valid RSA PKCS8"),
            kid: "rsa-other-kid",
            n: TEST_RSA2_N,
            e: TEST_RSA2_E,
        }
    }

    fn rsa_jwk_json(f: &RsaFixture) -> Value {
        serde_json::json!({
            "kty": "RSA", "kid": f.kid, "alg": "RS256", "use": "sig",
            "n": f.n, "e": f.e,
        })
    }

    fn sign_rs256(f: &RsaFixture, msg: &[u8]) -> Vec<u8> {
        let rng = SystemRandom::new;
        let mut sig = vec![0u8; f.keypair.public_modulus_len];
        f.keypair
            .sign(&signature::RSA_PKCS1_SHA256, &rng, msg, &mut sig)
            .expect("rsa sign");
        sig
    }

    struct EcFixture {
        keypair: EcdsaKeyPair,
        kid: &'static str,
        x: String,
        y: String,
    }

    fn ec_fixture -> EcFixture {
        let rng = SystemRandom::new;
        let doc = EcdsaKeyPair::generate_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, &rng)
            .expect("ec keygen");
        let keypair =
            EcdsaKeyPair::from_pkcs8(&signature::ECDSA_P256_SHA256_FIXED_SIGNING, doc.as_ref)
                .expect("ec from_pkcs8");
        let point = keypair.public_key.as_ref.to_vec; // 0x04 || X(32) || Y(32)
        let x = b64url(&point[1..33]);
        let y = b64url(&point[33..65]);
        EcFixture {
            keypair,
            kid: "ec-test-kid",
            x,
            y,
        }
    }

    fn ec_jwk_json(f: &EcFixture) -> Value {
        serde_json::json!({
            "kty": "EC", "kid": f.kid, "alg": "ES256", "use": "sig",
            "crv": "P-256", "x": f.x, "y": f.y,
        })
    }

    fn sign_es256(f: &EcFixture, msg: &[u8]) -> Vec<u8> {
        let rng = SystemRandom::new;
        f.keypair
            .sign(&rng, msg)
            .expect("ec sign")
            .as_ref
            .to_vec
    }

    /// Verifier pre-loaded with a fixed key set (bypasses the HTTP fetch
    /// entirely) — the unit-test surface for `verify`'s validation rules.
    fn verifier_with_keys(cfg: OidcConfig, jwks: Vec<Value>) -> OidcVerifier {
        let v = OidcVerifier::new(cfg).unwrap;
        let mut map = HashMap::new;
        for j in jwks {
            let kid = j["kid"].as_str.unwrap.to_string;
            let jwk: Jwk = serde_json::from_value(j).unwrap;
            map.insert(kid, jwk);
        }
        *v.keys.write.unwrap = map;
        v
    }

    #[tokio::test]
    async fn valid_rs256_accepted_and_stamps_identity {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","typ":"JWT","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        claims.insert(
            "preferred_username".into,
            Value::String("Ada@Example.com".into),
        );
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        match v.verify(&token).await {
            Verdict::Valid(u) => assert_eq!(u, "ada@example.com", "identity is lowercased"),
            _ => panic!("expected Valid"),
        }
    }

    #[tokio::test]
    async fn valid_es256_accepted {
        let f = ec_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![ec_jwk_json(&f)]);
        let header = r#"{"alg":"ES256","typ":"JWT","kid":"ec-test-kid"}"#;
        let claims = Value::Object(base_claims("https://idp.example", "palazzo"));
        let token = mint_jwt(header, &claims, |m| sign_es256(&f, m));
        assert!(matches!(v.verify(&token).await, Verdict::Valid(_)));
    }

    #[tokio::test]
    async fn wrong_issuer_rejected {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let claims = Value::Object(base_claims("https://someone-else.example", "palazzo"));
        let token = mint_jwt(header, &claims, |m| sign_rs256(&f, m));
        assert!(matches!(v.verify(&token).await, Verdict::Invalid("iss")));
    }

    #[tokio::test]
    async fn wrong_audience_rejected {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let claims = Value::Object(base_claims("https://idp.example", "some-other-app"));
        let token = mint_jwt(header, &claims, |m| sign_rs256(&f, m));
        assert!(matches!(v.verify(&token).await, Verdict::Invalid("aud")));
    }

    #[tokio::test]
    async fn azp_opt_in {
        let f = rsa_fixture;
        let mut cfg = OidcConfig::test("https://idp.example", "palazzo");
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "account"); // aud != audience
        claims.insert("azp".into, Value::String("palazzo".into));
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));

        // Off by default: azp alone doesn't satisfy a strict aud check.
        let v_strict = verifier_with_keys(cfg.clone, vec![rsa_jwk_json(&f)]);
        assert!(matches!(
            v_strict.verify(&token).await,
            Verdict::Invalid("aud")
        ));

        // Opt in: azp == audience is accepted.
        cfg.accept_azp = true;
        let v_azp = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        assert!(matches!(v_azp.verify(&token).await, Verdict::Valid(_)));
    }

    #[tokio::test]
    async fn expired_token_rejected {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        let n = now;
        claims.insert("iat".into, Value::from(n.saturating_sub(600)));
        claims.insert("exp".into, Value::from(n.saturating_sub(60))); // expired well past leeway
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        assert!(matches!(
            v.verify(&token).await,
            Verdict::Invalid("expired")
        ));
    }

    #[tokio::test]
    async fn nbf_in_future_rejected {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        claims.insert("nbf".into, Value::from(now + 600)); // far beyond leeway
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        assert!(matches!(v.verify(&token).await, Verdict::Invalid("nbf")));
    }

    #[tokio::test]
    async fn leeway_absorbs_small_clock_skew {
        let f = rsa_fixture;
        let mut cfg = OidcConfig::test("https://idp.example", "palazzo");
        cfg.leeway_secs = 30;
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        let n = now;
        // exp 10s in the past and nbf 10s in the future: both within the 30s leeway.
        claims.insert("exp".into, Value::from(n.saturating_sub(10)));
        claims.insert("nbf".into, Value::from(n + 10));
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        assert!(matches!(v.verify(&token).await, Verdict::Valid(_)));
    }

    #[tokio::test]
    async fn alg_none_rejected {
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let f = rsa_fixture;
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"none"}"#;
        let claims = base_claims("https://idp.example", "palazzo");
        let header_b64 = b64url(header.as_bytes);
        let payload_b64 = b64url(Value::Object(claims).to_string.as_bytes);
        // alg=none classically ships with an EMPTY signature segment.
        let token = format!("{header_b64}.{payload_b64}.");
        assert!(matches!(v.verify(&token).await, Verdict::Invalid("alg")));
    }

    #[tokio::test]
    async fn hs256_confusion_rejected {
        // An attacker who knows (or guesses) the JWKS content tries to forge
        // an HS256 token "signed" with e.g. the RSA key's public modulus as
        // the HMAC secret. Rejected purely on the alg allowlist — HS* never
        // reaches signature verification at all.
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let f = rsa_fixture;
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"HS256","kid":"rsa-test-kid"}"#;
        let claims = base_claims("https://idp.example", "palazzo");
        use hmac::{Hmac, Mac};
        use sha2::Sha256;
        let header_b64 = b64url(header.as_bytes);
        let payload_b64 = b64url(Value::Object(claims).to_string.as_bytes);
        let signing_input = format!("{header_b64}.{payload_b64}");
        let mut mac = Hmac::<Sha256>::new_from_slice(TEST_RSA_N.as_bytes).unwrap;
        mac.update(signing_input.as_bytes);
        let sig = b64url(&mac.finalize.into_bytes);
        let token = format!("{signing_input}.{sig}");
        assert!(matches!(v.verify(&token).await, Verdict::Invalid("alg")));
    }

    #[tokio::test]
    async fn unknown_kid_triggers_one_refresh_then_rejects {
        // Serve a tiny mock JWKS endpoint (the kid the token claims is NOT in
        // it), confirm the verifier hits it exactly once within the test
        // window (the 60s rate-limit gate), and rejects.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let f = rsa_fixture;
        // The mock JWKS always answers with a key under a kid the token
        // never uses — so after the on-demand refresh, has_keys is still
        // true (the map isn't emptied) but the token's kid stays unresolved,
        // keeping the verdict Invalid("unknown_kid") instead of flipping to
        // JwksUnavailable on the second call.
        let mut irrelevant_jwk = rsa_jwk_json(&f);
        irrelevant_jwk["kid"] = Value::String("some-other-kid".into);
        let mock_body = serde_json::json!({ "keys": [irrelevant_jwk] });
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = hits.clone;
        let app = axum::Router::new.route(
            "/jwks",
            axum::routing::get(move || {
                let hits = hits_clone.clone;
                let body = mock_body.clone;
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    axum::Json(body)
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap;
        let addr = listener.local_addr.unwrap;
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap });

        let mut cfg = OidcConfig::test("https://idp.example", "palazzo");
        cfg.jwks_url = Some(format!("http://{addr}/jwks"));
        let v = OidcVerifier::new(cfg).unwrap;
        // Pre-load ONE key under a different kid so has_keys is true
        // (otherwise we'd get JwksUnavailable instead of exercising the
        // unknown-kid refresh path).
        let mut map = HashMap::new;
        map.insert(
            "some-other-kid".to_string,
            serde_json::from_value::<Jwk>(rsa_jwk_json(&f)).unwrap,
        );
        *v.keys.write.unwrap = map;

        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#; // not in the mock JWKS
        let claims = base_claims("https://idp.example", "palazzo");
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));

        assert!(matches!(
            v.verify(&token).await,
            Verdict::Invalid("unknown_kid")
        ));
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "exactly one refresh attempt"
        );
        // A second call within the 60s window must NOT refresh again.
        assert!(matches!(
            v.verify(&token).await,
            Verdict::Invalid("unknown_kid")
        ));
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "rate-limited to one per 60s"
        );
    }

    #[tokio::test]
    async fn tampered_signature_rejected {
        let f = rsa_fixture;
        let other = rsa2_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        // JWKS advertises f's key under f's kid, but the token is signed by
        // the OTHER (untrusted) key — same shape as a tampered signature.
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = format!(r#"{{"alg":"RS256","kid":"{}"}}"#, f.kid);
        let claims = base_claims("https://idp.example", "palazzo");
        let token = mint_jwt(&header, &Value::Object(claims), |m| sign_rs256(&other, m));
        assert!(matches!(
            v.verify(&token).await,
            Verdict::Invalid("bad_signature")
        ));
    }

    #[tokio::test]
    async fn missing_exp_rejected {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        claims.remove("exp");
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        assert!(matches!(
            v.verify(&token).await,
            Verdict::Invalid("missing_exp")
        ));
    }

    #[tokio::test]
    async fn username_claim_fallback_chain {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let mut claims = base_claims("https://idp.example", "palazzo");
        claims.remove("preferred_username"); // forces the fallback to email, then sub
        claims.insert("email".into, Value::String("Bob@Example.ORG".into));
        let token = mint_jwt(header, &Value::Object(claims.clone), |m| {
            sign_rs256(&f, m)
        });
        match v.verify(&token).await {
            Verdict::Valid(u) => assert_eq!(u, "bob@example.org"),
            _ => panic!("expected Valid via email fallback"),
        }

        claims.remove("email");
        let token2 = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        match v.verify(&token2).await {
            Verdict::Valid(u) => assert_eq!(u, "svc-account-id", "falls all the way back to sub"),
            _ => panic!("expected Valid via sub fallback"),
        }
    }

    #[tokio::test]
    async fn jwks_unavailable_before_any_fetch {
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = OidcVerifier::new(cfg).unwrap; // no keys loaded
        assert!(matches!(v.verify("a.b.c").await, Verdict::JwksUnavailable));
    }

    #[tokio::test]
    async fn middleware_401_shape_and_identity_stamping {
        let f = rsa_fixture;
        let cfg = OidcConfig::test("https://idp.example", "palazzo");
        let v = verifier_with_keys(cfg, vec![rsa_jwk_json(&f)]);

        let app = axum::Router::new
            .route(
                "/x",
                axum::routing::get(
                    |ext: Option<axum::Extension<crate::auth::AuthIdentity>>| async move {
                        match ext {
                            Some(axum::Extension(crate::auth::AuthIdentity(u))) => u,
                            None => "none".to_string,
                        }
                    },
                ),
            )
            .layer(axum::middleware::from_fn_with_state(v, require_auth_oidc));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap;
        let base = format!("http://{}", listener.local_addr.unwrap);
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap });
        let client = reqwest::Client::new;

        // No token: 401 problem+json with the OIDC-flavoured WWW-Authenticate.
        let r = client.get(format!("{base}/x")).send.await.unwrap;
        assert_eq!(r.status, 401);
        let www = r
            .headers
            .get("www-authenticate")
            .unwrap
            .to_str
            .unwrap
            .to_string;
        assert!(www.contains("invalid_token"), "{www}");
        assert!(www.contains("oauth-protected-resource"), "{www}");
        assert_eq!(
            r.headers.get("content-type").unwrap,
            "application/problem+json"
        );
        let v_body: serde_json::Value = r.json.await.unwrap;
        assert_eq!(v_body["status"], 401);
        assert_eq!(v_body["code"], "unauthorized");

        // Valid token: 200, body is the stamped identity.
        let header = r#"{"alg":"RS256","kid":"rsa-test-kid"}"#;
        let claims = base_claims("https://idp.example", "palazzo");
        let token = mint_jwt(header, &Value::Object(claims), |m| sign_rs256(&f, m));
        let r2 = client
            .get(format!("{base}/x"))
            .bearer_auth(&token)
            .send
            .await
            .unwrap;
        assert_eq!(r2.status, 200);
        assert_eq!(
            r2.text.await.unwrap,
            "service-account-palazzo-test",
            "identity is stamped and lowercased"
        );
    }

    #[test]
    fn ps256_rsa_pss_roundtrip {
        // Not in the required scenario list, but cheap insurance: RSA-PSS
        // verification (used by several IdPs for PS256) actually works end
        // to end against the same fixture key.
        let f = rsa_fixture;
        let rng = SystemRandom::new;
        let msg = b"header.payload";
        let mut sig = vec![0u8; f.keypair.public_modulus_len];
        f.keypair
            .sign(&signature::RSA_PSS_SHA256, &rng, msg, &mut sig)
            .expect("rsa-pss sign");
        let jwk = serde_json::from_value::<Jwk>(serde_json::json!({
            "kty": "RSA", "kid": f.kid, "n": f.n, "e": f.e,
        }))
        .unwrap;
        assert!(verify_sig(&jwk, "PS256", msg, &sig));
    }

    #[tokio::test]
    async fn protected_resource_points_at_configured_issuer {
        let auth = crate::auth::AuthConfig::test("some-signing-key-1234567890ab", &[]);
        let st = ProtectedResourceState {
            auth,
            issuer: "https://idp.example/realms/adp".to_string,
        };
        let resp = protected_resource(axum::extract::State(st), HeaderMap::new).await;
        let body = axum::body::to_bytes(resp.into_body, usize::MAX)
            .await
            .unwrap;
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap;
        assert_eq!(
            v["authorization_servers"][0],
            "https://idp.example/realms/adp"
        );
    }
}
