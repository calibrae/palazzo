use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context as _;
use mcp_gain::Tracker;
use rmcp::{
    ErrorData as McpError, ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::*,
    schemars, tool, tool_handler, tool_router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::baselines;
use crate::embed::Embedder;
use crate::qdrant::{FindFilter, PointUpsert, Qdrant};
use crate::schema::{Memory, Payload};
use crate::util::now_rfc3339;
use crate::wal::Wal;

const DUPLICATE_THRESHOLD: f32 = 0.95;
/// How many nearest neighbours a dedup check scans. Top-1 is not enough: a
/// *different* memory can outrank the exact duplicate on cosine, so we look a
/// few deep for an exact-text match above threshold.
const DUP_SEARCH_K: u32 = 5;
/// Upper bound on stored/searched text. nomic-embed-text has ~8k token ctx; 32KB is well above
/// what a sane memory should be, and keeps pathological inputs from flooding Ollama.
const MAX_TEXT_BYTES: usize = 32 * 1024;
/// Cap on a single palace_recall batch. Keeps one tool call from fetching the whole palace.
const MAX_RECALL_IDS: usize = 100;
/// Cap on how many points can be superseded in one tool call. Large batches are usually a
/// design smell — revisit the model or run multiple calls.
const MAX_SUPERSEDES: usize = 50;
/// Cap on how many points can be deleted in one tool call.
const MAX_DELETE_IDS: usize = 100;
/// Cap on how many points can match a filter-based delete in one call.
const MAX_FILTER_DELETE: usize = 1000;
/// Default `limit` for `palace_retag` when the caller omits it.
const DEFAULT_RETAG_LIMIT: u64 = 10_000;
/// Hard ceiling on `palace_retag`'s `limit` argument.
const MAX_RETAG_LIMIT: u64 = 50_000;
/// Page size for the scroll loop that enumerates retag matches, and the
/// batch size for WAL-logging + `set_payload_many` on the real run.
const RETAG_BATCH_SIZE: usize = 256;
/// Cap on items per `palace_store_batch` call. At 32 KB/text * 256 items the upper bound
/// is ~8 MB request payload — well under any sensible HTTP limit and tractable for the
/// embedder in one batch. Bigger bulk loads should issue multiple calls.
pub const MAX_STORE_BATCH: usize = 256;
/// Tools served only when the image palace is attached (PALAZZO_VISION=1).
/// Tools that change the palace: removed from read-only extra collections.
pub(crate) const WRITE_TOOLS: [&str; 6] = [
    "palace_store",
    "palace_store_batch",
    "palace_supersede",
    "palace_delete",
    "palace_delete_by_filter",
    "palace_retag",
];

/// `PALAZZO_DISABLED_TOOLS` (comma-separated tool names): tools removed from
/// this instance's MCP router, e.g. `palace_delete,palace_delete_by_filter` so
/// no MCP client can hard-delete. Unknown names are logged, not fatal.
pub(crate) fn disabled_tools_from(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|t| t.trim.to_string)
        .filter(|t| !t.is_empty)
        .collect
}

fn remove_disabled_tools(router: &mut ToolRouter<Palace>, names: &[String]) {
    for name in names {
        if router.has_route(name) {
            router.remove_route(name);
        } else if !IMAGE_TOOLS.contains(&name.as_str) {
            tracing::warn!(tool = %name, "PALAZZO_DISABLED_TOOLS: no such tool on this instance");
        }
    }
}

fn env_disabled_tools -> Vec<String> {
    std::env::var("PALAZZO_DISABLED_TOOLS")
        .map(|raw| disabled_tools_from(&raw))
        .unwrap_or_default
}

const IMAGE_TOOLS: [&str; 3] = [
    "palace_store_image",
    "palace_find_images",
    "palace_delete_images",
];
/// Max byte length of a free-text taxonomy tag (category / wing / room / hall).
/// Generous — these are short labels, not prose; 64 bytes stops accidental
/// essays-as-tags without constraining real use.
const MAX_TAG_BYTES: usize = 64;

#[derive(Clone)]
pub struct Palace {
    embedder: Arc<Embedder>,
    qdrant: Arc<Qdrant>,
    wal: Arc<Wal>,
    tracker: Arc<Tracker>,
    /// Image memories (separate collection). `None` unless PALAZZO_VISION is on;
    /// the image tools are then removed from the router, not just refused.
    #[cfg(feature = "fastembed")]
    images: Option<crate::images::ImagePalace>,
    /// Served by `#[tool_handler(router = self.tool_router)]`; image tools are
    /// removed from it unless the image palace is attached.
    tool_router: ToolRouter<Palace>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct StoreArgs {
    /// The memory to file. Store verbatim — do not summarise.
    pub text: String,
    /// Category — free-text. Conventionally one of: person, career, technical,
    /// infrastructure, project-memory, vibe, project — but any value is accepted.
    pub category: String,
    /// Wing — free-text. Conventionally one of: projects, infrastructure,
    /// personal, career, vibe — but any value is accepted.
    pub wing: String,
    /// Room — free-text topic or project (e.g. "palazzo", "hermytt", "family").
    pub room: String,
    /// Hall — free-text. Conventionally one of: facts, events, decisions,
    /// discoveries, preferences — but any value is accepted.
    pub hall: String,
    /// Optional session identifier — the conversation that produced this memory.
    #[serde(default)]
    pub session: Option<String>,
    /// Optional source path if the memory was imported from a markdown file.
    #[serde(default)]
    pub source_file: Option<String>,
    /// Optional RFC3339 second-precision UTC timestamp for when the underlying
    /// event actually happened — e.g. an email's Date header — as distinct from
    /// `timestamp` (always stamped at write time and never repurposed). Omit
    /// when there's no meaningful original time; it is simply left unset on the
    /// stored point, never backfilled.
    #[serde(default)]
    pub event_time: Option<String>,
}

/// One element of a `palace_store_batch` request. Same fields as `StoreArgs`
/// minus the wrapper — kept as its own type so the batch tool's schema is
/// inspectable independently of single-store.
#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct StoreBatchItem {
    pub text: String,
    /// Free-text — see `palace_store` for conventional category values.
    pub category: String,
    /// Free-text — see `palace_store` for conventional wing values.
    pub wing: String,
    pub room: String,
    /// Free-text — see `palace_store` for conventional hall values.
    pub hall: String,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub source_file: Option<String>,
    /// Optional RFC3339 second-precision UTC timestamp for when the underlying
    /// event actually happened — see `palace_store`'s `event_time` for details.
    #[serde(default)]
    pub event_time: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct StoreBatchArgs {
    /// Up to `MAX_STORE_BATCH` memories to ingest in one call. Each item is
    /// embedded, dedup-checked, and upserted; results are returned in input
    /// order with per-item status.
    pub items: Vec<StoreBatchItem>,
    /// When true, items that match an existing memory above the 0.95 cosine
    /// threshold (and are an exact text match) are reported as duplicates
    /// without writing anything new — `duplicate_of` carries the existing ID.
    /// When false (default), the same dedup logic runs but the response just
    /// surfaces it as informational. Either way, no new point is created for
    /// a true exact duplicate.
    #[serde(default)]
    pub skip_duplicates: Option<bool>,
}

#[derive(Debug, Serialize)]
struct StoreResult {
    id: u64,
    duplicate_of: Option<u64>,
    score: Option<f32>,
    text: String,
    wing: String,
    room: String,
    hall: String,
    timestamp: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct FindArgs {
    /// Natural-language query. Embedded with nomic-embed-text before search.
    pub query: String,
    /// Max results. Default 5, max 20.
    #[serde(default)]
    pub limit: Option<u32>,
    /// Exact-match wing filter (free-text).
    #[serde(default)]
    pub wing: Option<String>,
    /// Exact-match category filter (free-text).
    #[serde(default)]
    pub category: Option<String>,
    /// Exact-match room filter.
    #[serde(default)]
    pub room: Option<String>,
    /// Exact-match hall filter (free-text).
    #[serde(default)]
    pub hall: Option<String>,
    /// Exact-match author filter — the email stamped at write time when auth is
    /// enabled. Use this to pull everything a given user has stored. Matched
    /// case-insensitively (authors are stored lowercased).
    #[serde(default)]
    pub author: Option<String>,
    /// Exact-match filter on payload `meta.version` (the /docs API's string
    /// metadata map). Applied in both prefetches when hybrid search runs.
    #[serde(default)]
    pub version: Option<String>,
    /// Up to 8 exact tokens (error codes, table/batch names, …) additionally
    /// required via a full-text index on `text`, fused with the vector search
    /// by Qdrant's RRF. Each entry is trimmed and must be non-empty and
    /// ≤ 64 bytes. Presence of this field always enables hybrid search,
    /// regardless of `hybrid`. When set, `score` on returned hits is an RRF
    /// fusion score (rank-based, not cosine) — `min_score` and the cosine
    /// threshold inside `widen_on_miss` do not apply; `widen_on_miss` still
    /// widens on a genuinely empty result.
    #[serde(default, deserialize_with = "de_string_list")]
    pub keywords: Option<Vec<String>>,
    /// Match ANY of these wing values (OR). AND'd with `wing` when both are
    /// given. Up to 16 values, each validated like a tag (trimmed, non-empty,
    /// ≤ 64 bytes). "how does X work" → pair with `exclude_wing`/`category_any`
    /// to steer toward docs instead of tickets; `excluded` on the response
    /// tells you what got skipped.
    #[serde(default, deserialize_with = "de_string_list")]
    pub wing_any: Option<Vec<String>>,
    /// Match ANY of these category values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub category_any: Option<Vec<String>>,
    /// Match ANY of these room values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub room_any: Option<Vec<String>>,
    /// Match ANY of these hall values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub hall_any: Option<Vec<String>>,
    /// Exclude hits whose wing matches any of these values. Same validation
    /// as `wing_any`. An explicit wish: unlike the singular/`_any` includes,
    /// `widen_on_miss`'s unfiltered re-search still honors these excludes.
    /// In compact format, `excluded` reports how many hits each one removed.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_wing: Option<Vec<String>>,
    /// Exclude hits whose category matches any of these values. Same
    /// validation and `excluded`/`widen_on_miss` behavior as `exclude_wing`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_category: Option<Vec<String>>,
    /// Exclude hits whose room matches any of these values. Same validation
    /// and `excluded`/`widen_on_miss` behavior as `exclude_wing`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_room: Option<Vec<String>>,
    /// Exclude hits whose hall matches any of these values. Same validation
    /// and `excluded`/`widen_on_miss` behavior as `exclude_wing`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_hall: Option<Vec<String>>,
    /// Enable hybrid keyword+vector search without passing explicit
    /// `keywords`: tokens containing a digit or `_`, ALL-CAPS tokens of 4+
    /// letters, and "quoted phrases" are auto-extracted from `query` (max 8).
    /// Runs hybrid only if at least one keyword was extracted — an ordinary
    /// query with none falls back to plain vector search at no extra cost.
    /// Ignored when `keywords` is set. Same score-semantics note as
    /// `keywords` applies once hybrid actually runs.
    #[serde(default)]
    pub hybrid: Option<bool>,
    /// Inclusive lower bound on `time_field` (RFC3339 second-precision, e.g.
    /// "2026-04-01T00:00:00Z"). Memories older than this are excluded.
    #[serde(default)]
    pub since: Option<String>,
    /// Inclusive upper bound on `time_field` (RFC3339 second-precision).
    #[serde(default)]
    pub until: Option<String>,
    /// Which timestamp field `since`/`until` and `recency_half_life_days`
    /// operate on: "timestamp" (default — when the memory was written) or
    /// "event_time" (when the underlying event actually happened, e.g. an
    /// email's Date header). Omit for today's default behavior. Points with no
    /// `event_time` are naturally excluded by an `event_time` since/until range,
    /// and get no recency boost under `time_field="event_time"`. Any other
    /// value is rejected.
    #[serde(default)]
    pub time_field: Option<String>,
    /// Optional recency boost: after top-N cosine retrieval, re-rank by
    /// `score * exp(-age_days / half_life)`. Set to a positive number of days to
    /// enable (e.g. 365 = year-long half-life). Omit or 0 for pure cosine.
    #[serde(default)]
    pub recency_half_life_days: Option<f64>,
    /// Include memories that have been superseded by a newer entry. Default
    /// false — only current-truth memories are returned. Set to true for
    /// archaeology / auditing.
    #[serde(default)]
    pub include_superseded: Option<bool>,
    /// Widen on miss: when a wing/room/hall/category filter is set and the best
    /// hit scores below 0.5 cosine (or there are none), also search without
    /// those filters and append the extra hits marked `outside_filter: true`.
    /// Catches memories filed under another room. Default: the server's
    /// PALAZZO_FIND_WIDEN setting (off unless the operator enabled it).
    #[serde(default)]
    pub widen_on_miss: Option<bool>,
    /// Drop hits whose raw cosine is below this (judged before any recency
    /// decay). Compact output reports how many as `dropped`. Default: the
    /// server's PALAZZO_FIND_MIN_SCORE (unset = keep everything).
    #[serde(default)]
    pub min_score: Option<f32>,
    /// "compact" — {hits:[{id, score, room, hall, date, text}], dropped?}
    /// where text is a ~400-char snippet centred on the query (`truncated:
    /// true`; palace_recall gets the whole memory) — or "full" (every payload
    /// field, whole texts). Default: the server's PALAZZO_COMPACT setting.
    #[serde(default)]
    pub format: Option<String>,
}

/// Under PALAZZO_COMPACT, write tools don't echo the stored text back (the
/// caller just sent it): drops `text` from the result and from batch items.
fn no_echo<T: Serialize>(r: T) -> serde_json::Value {
    let mut v = serde_json::to_value(r).unwrap_or_default;
    if crate::compact::compact_default {
        if let Some(o) = v.as_object_mut {
            o.remove("text");
        }
        if let Some(items) = v.get_mut("items").and_then(|i| i.as_array_mut) {
            for it in items {
                if let Some(o) = it.as_object_mut {
                    o.remove("text");
                }
            }
        }
    }
    v
}

/// `PALAZZO_FIND_MIN_SCORE`: instance default for `min_score` (unset = none).
fn min_score_default -> Option<f32> {
    std::env::var("PALAZZO_FIND_MIN_SCORE")
        .ok
        .and_then(|v| v.trim.parse.ok)
}

/// `PALAZZO_FIND_WIDEN` (1/true/yes/on): instance default for `widen_on_miss`.
fn widen_default -> bool {
    std::env::var("PALAZZO_FIND_WIDEN")
        .map(|v| {
            matches!(
                v.trim.to_ascii_lowercase.as_str,
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// `PALAZZO_FIND_WIDEN_MIN_SCORE` (default 0.5): below this best raw cosine,
/// a filtered find counts as a miss and widens.
fn widen_min_score -> f32 {
    std::env::var("PALAZZO_FIND_WIDEN_MIN_SCORE")
        .ok
        .and_then(|v| v.trim.parse.ok)
        .unwrap_or(0.5)
}

/// Cap on `keywords` per `palace_find` / `GET /find` call (explicit or
/// auto-extracted).
const MAX_KEYWORDS: usize = 8;
/// Max byte length of one keyword.
const MAX_KEYWORD_BYTES: usize = 64;

/// `PALAZZO_HYBRID_AUTO` (1/true/yes/on): when set and the caller passed
/// neither `keywords` nor `hybrid`, auto-extract keywords from the query the
/// same way `hybrid: true` does, and run hybrid search only if at least one
/// was found. Off by default — existing deployments (e.g. NXP) keep today's
/// pure-vector behaviour until the operator opts in.
fn hybrid_auto_default -> bool {
    std::env::var("PALAZZO_HYBRID_AUTO")
        .map(|v| {
            matches!(
                v.trim.to_ascii_lowercase.as_str,
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Trim, reject empty/oversized entries, enforce the count cap. Does NOT
/// dedupe — an explicit caller-supplied list is trusted as-is beyond length
/// checks.
fn validate_keywords(raw: Vec<String>) -> anyhow::Result<Vec<String>> {
    if raw.len > MAX_KEYWORDS {
        anyhow::bail!(
            "keywords: at most {MAX_KEYWORDS} allowed, got {}",
            raw.len
        );
    }
    let mut out = Vec::with_capacity(raw.len);
    for kw in raw {
        let kw = kw.trim.to_string;
        if kw.is_empty {
            anyhow::bail!("keywords: entries must be non-empty");
        }
        if kw.len > MAX_KEYWORD_BYTES {
            anyhow::bail!(
                "keywords: entry too long ({} bytes, max {MAX_KEYWORD_BYTES}): {kw:?}",
                kw.len
            );
        }
        out.push(kw);
    }
    Ok(out)
}

/// Cap on values per `wing_any`/`category_any`/`room_any`/`hall_any` and per
/// `exclude_wing`/`exclude_category`/`exclude_room`/`exclude_hall` list.
const MAX_LIST_FILTER_VALUES: usize = 16;

/// Trim, reject empty/oversized entries (same rule as a taxonomy tag — see
/// `validate_tag`), and enforce the per-list count cap. Used for the eight
/// `palace_find` include-any / exclude list filters.
fn validate_filter_list(field: &str, raw: Vec<String>) -> anyhow::Result<Vec<String>> {
    if raw.len > MAX_LIST_FILTER_VALUES {
        anyhow::bail!(
            "{field}: at most {MAX_LIST_FILTER_VALUES} values allowed, got {}",
            raw.len
        );
    }
    raw.into_iter.map(|v| validate_tag(field, &v)).collect
}

/// Auto-extract candidate keywords from a free-text query for hybrid
/// search's full-text prefetch: quoted "phrases", tokens containing a digit
/// or `_` (error codes, table/batch names like ORA-01438, BZARC001,
/// INDI_INDIVI), and ALL-CAPS tokens of 4+ letters. Ordinary words are left
/// alone — this is a precision-biased heuristic, not a tokenizer. Capped at
/// `MAX_KEYWORDS`, deduped (first-seen order).
fn extract_keywords(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new;
    let push = |out: &mut Vec<String>, s: &str| {
        let s = s.trim;
        if s.is_empty || out.len >= MAX_KEYWORDS || out.iter.any(|x| x == s) {
            return;
        }
        out.push(s.to_string);
    };

    // Quoted phrases first: "..." (straight double quotes).
    let chars: Vec<char> = query.chars.collect;
    let mut i = 0;
    while i < chars.len {
        if chars[i] == '"'
            && let Some(end_rel) = chars[i + 1..].iter.position(|&c| c == '"')
        {
            let end = i + 1 + end_rel;
            let phrase: String = chars[i + 1..end].iter.collect;
            push(&mut out, &phrase);
            i = end + 1;
            continue;
        }
        i += 1;
    }

    // Tokens: maximal runs of alphanumeric / '_' / '-'.
    let is_token_char = |c: char| c.is_alphanumeric || c == '_' || c == '-';
    for token in query.split(|c: char| !is_token_char(c)) {
        if token.is_empty || out.len >= MAX_KEYWORDS {
            continue;
        }
        let has_digit = token.chars.any(|c| c.is_ascii_digit);
        let has_underscore = token.contains('_');
        let letters: Vec<char> = token.chars.filter(|c| c.is_alphabetic).collect;
        let is_allcaps = token.chars.count >= 4
            && !letters.is_empty
            && letters.iter.all(|c| c.is_uppercase);
        if has_digit || has_underscore || is_allcaps {
            push(&mut out, token);
        }
    }
    out
}

/// `#[serde(deserialize_with)]` for `FindArgs`'s list-valued fields
/// (`keywords`, `wing_any`/`category_any`/`room_any`/`hall_any`,
/// `exclude_wing`/`exclude_category`/`exclude_room`/`exclude_hall`): accepts
/// either a JSON array of strings (MCP tool-call args) or a single string
/// split on commas (REST `GET /find`, after `main.rs` folds each field's
/// repeated `key=` params into one comma-joined value — `serde_urlencoded`
/// errors on a duplicate struct field, so repeats never reach this
/// deserializer directly).
fn de_string_list<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StringListVisitor;

    impl<'de> serde::de::Visitor<'de> for StringListVisitor {
        type Value = Option<Vec<String>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a list of keywords, or a comma-separated string")
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(
                v.split(',')
                    .map(|s| s.trim.to_string)
                    .filter(|s| !s.is_empty)
                    .collect,
            ))
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            self.visit_str(&v)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut items = Vec::new;
            while let Some(s) = seq.next_element::<String>? {
                items.push(s);
            }
            Ok(Some(items))
        }
    }

    deserializer.deserialize_any(StringListVisitor)
}

/// `palace_browse` text preview length (characters) unless `full=true`.
const BROWSE_PREVIEW_CHARS: usize = 300;

#[derive(Debug, Default, Deserialize, schemars::JsonSchema)]
pub struct BrowseArgs {
    /// Exact-match wing filter.
    #[serde(default)]
    pub wing: Option<String>,
    /// Exact-match room filter.
    #[serde(default)]
    pub room: Option<String>,
    /// Exact-match hall filter.
    #[serde(default)]
    pub hall: Option<String>,
    /// Exact-match category filter.
    #[serde(default)]
    pub category: Option<String>,
    /// Exact-match author filter (case-insensitive).
    #[serde(default)]
    pub author: Option<String>,
    /// Match ANY of these wing values (OR). AND'd with `wing` when both are
    /// given. Same validation as `palace_find`'s `wing_any` (up to 16 values).
    #[serde(default, deserialize_with = "de_string_list")]
    pub wing_any: Option<Vec<String>>,
    /// Match ANY of these category values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub category_any: Option<Vec<String>>,
    /// Match ANY of these room values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub room_any: Option<Vec<String>>,
    /// Match ANY of these hall values (OR). Same validation as `wing_any`.
    #[serde(default, deserialize_with = "de_string_list")]
    pub hall_any: Option<Vec<String>>,
    /// Exclude results whose wing matches any of these values.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_wing: Option<Vec<String>>,
    /// Exclude results whose category matches any of these values.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_category: Option<Vec<String>>,
    /// Exclude results whose room matches any of these values.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_room: Option<Vec<String>>,
    /// Exclude results whose hall matches any of these values.
    #[serde(default, deserialize_with = "de_string_list")]
    pub exclude_hall: Option<Vec<String>>,
    /// Inclusive lower bound on `time_field` (RFC3339 second-precision UTC).
    #[serde(default)]
    pub since: Option<String>,
    /// Inclusive upper bound on `time_field` (RFC3339 second-precision UTC).
    #[serde(default)]
    pub until: Option<String>,
    /// Order and range on "timestamp" (default, write time) or "event_time"
    /// (points without event_time are skipped).
    #[serde(default)]
    pub time_field: Option<String>,
    /// "newest" (default) or "oldest".
    #[serde(default)]
    pub order: Option<String>,
    /// Max results. Default 20, max 100.
    #[serde(default)]
    pub limit: Option<u32>,
    /// Include superseded memories. Default false.
    #[serde(default)]
    pub include_superseded: Option<bool>,
    /// Return full texts. Default false: the first 300 characters plus
    /// `truncated: true` (fetch the rest with palace_recall).
    #[serde(default)]
    pub full: Option<bool>,
}

#[derive(Debug, Default, Deserialize, schemars::JsonSchema)]
pub struct TaxonomyArgs {
    /// Also return `rooms_last_write`: room → newest `timestamp` among its
    /// current memories. One extra Qdrant query per room. Default false.
    #[serde(default)]
    pub with_last_write: Option<bool>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SupersedeArgs {
    /// Point ID(s) that this new memory replaces. Each is marked with
    /// `valid_until = now`, `superseded_by = <new_id>`, `superseded_reason`.
    pub supersedes: Vec<u64>,
    /// The corrected / updated memory text (stored verbatim, embedded).
    pub text: String,
    /// Free-text — see `palace_store` for conventional category values.
    pub category: String,
    /// Free-text — see `palace_store` for conventional wing values.
    pub wing: String,
    pub room: String,
    /// Free-text — see `palace_store` for conventional hall values.
    pub hall: String,
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub source_file: Option<String>,
    /// Short human explanation recorded on each superseded point.
    pub reason: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct RecallArgs {
    /// Point IDs to fetch verbatim. No embedding needed.
    pub ids: Vec<u64>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct DeleteArgs {
    /// Point IDs to hard-delete from the palace. 1..=MAX_DELETE_IDS.
    pub ids: Vec<u64>,
    /// Short human explanation of why this delete is happening. Recorded
    /// to the WAL as the only audit trail; required (the tool refuses an
    /// empty reason). Examples: "PII scrub — citizen surnames",
    /// "test fixtures left over from smoke run", "duplicate of #12345".
    pub reason: String,
    /// Must be `true`. Asserts the human operator has explicitly approved
    /// this delete call. The tool refuses if absent or false. Not a
    /// formality — palace_delete is destructive and irreversible from
    /// the live palace; only the WAL preserves payloads (vectors are
    /// not recoverable).
    pub confirm: bool,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct DeleteByFilterArgs {
    /// Exact-match wing filter (free-text). At least one of wing/category/room/hall/author/since/until MUST be set — an empty filter is refused.
    #[serde(default)]
    pub wing: Option<String>,
    /// Exact-match category filter (free-text).
    #[serde(default)]
    pub category: Option<String>,
    /// Exact-match room filter.
    #[serde(default)]
    pub room: Option<String>,
    /// Exact-match hall filter (free-text).
    #[serde(default)]
    pub hall: Option<String>,
    /// Exact-match author filter (email stamped at write time). Enables "erase
    /// everything from user X" — e.g. a departed user or a GDPR request.
    #[serde(default)]
    pub author: Option<String>,
    /// Inclusive lower bound on memory timestamp (RFC3339 second-precision UTC).
    #[serde(default)]
    pub since: Option<String>,
    /// Inclusive upper bound on memory timestamp (RFC3339 second-precision UTC).
    #[serde(default)]
    pub until: Option<String>,
    /// Include memories with a past `valid_until` (i.e. superseded entries). Default false.
    #[serde(default)]
    pub include_superseded: bool,
    /// Required. Short human explanation — WAL-logged on every deleted point.
    pub reason: String,
    /// MUST be `true`. Asserts the human operator has explicitly approved this filter delete. Hard gate; the tool refuses if absent or false. No serde default (caller must pass it).
    pub confirm: bool,
    /// When true, returns the matched count + a 10-point sample + per-wing / per-hall breakdown WITHOUT deleting anything. Use this FIRST to learn the count.
    #[serde(default)]
    pub dry_run: bool,
    /// Required on real (non-dry-run) deletes. Must equal the actual matched count or the call is refused — guard against runaway filters. Omit or set to None on dry_run.
    #[serde(default)]
    pub expected_count: Option<u64>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct RetagArgs {
    /// Filter: exact-match wing. At least one of wing/room/hall/category/author MUST be
    /// set — an empty filter is refused (no whole-palace retags).
    #[serde(default)]
    pub wing: Option<String>,
    /// Filter: exact-match room.
    #[serde(default)]
    pub room: Option<String>,
    /// Filter: exact-match hall.
    #[serde(default)]
    pub hall: Option<String>,
    /// Filter: exact-match category.
    #[serde(default)]
    pub category: Option<String>,
    /// Filter: exact-match author (the email stamped at write time).
    #[serde(default)]
    pub author: Option<String>,
    /// New wing to set on every matched point. At least one of
    /// set_wing/set_room/set_hall/set_category MUST be set.
    #[serde(default)]
    pub set_wing: Option<String>,
    /// New room to set on every matched point.
    #[serde(default)]
    pub set_room: Option<String>,
    /// New hall to set on every matched point.
    #[serde(default)]
    pub set_hall: Option<String>,
    /// New category to set on every matched point.
    #[serde(default)]
    pub set_category: Option<String>,
    /// Required. Short human explanation of why this re-filing is happening —
    /// WAL-logged on every batch alongside the previous values.
    pub reason: String,
    /// Required — no default. true returns {matched, sample, would_set} and
    /// writes nothing. Always run dry_run first.
    pub dry_run: bool,
    /// Safety cap on how many points may match in one call. Default 10_000,
    /// max 50_000. Narrow the filter if the real count exceeds it.
    #[serde(default)]
    pub limit: Option<u64>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct CheckDuplicateArgs {
    /// Candidate text. Returns the closest existing memory and whether it's above the duplicate threshold (0.95).
    pub text: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct GainArgs {
    /// Optional inclusive lower bound (RFC3339 second-precision UTC). Aggregates only
    /// events at or after this time. Useful for "gain since deploy" / "gain today".
    #[serde(default)]
    pub since: Option<String>,
    /// If true, return the human-friendly text rendering as well as the structured JSON.
    /// Default false — agents almost always want structured.
    #[serde(default)]
    pub include_text: Option<bool>,
}

#[tool_router]
impl Palace {
    pub fn new(embedder: Embedder, qdrant: Qdrant, wal: Wal, tracker: Tracker) -> Self {
        let mut tool_router = Self::tool_router;
        for name in IMAGE_TOOLS {
            tool_router.remove_route(name);
        }
        remove_disabled_tools(&mut tool_router, &env_disabled_tools);
        Self {
            embedder: Arc::new(embedder),
            qdrant: Arc::new(qdrant),
            wal: Arc::new(wal),
            tracker: Arc::new(tracker),
            #[cfg(feature = "fastembed")]
            images: None,
            tool_router,
        }
    }

    /// A palace over another collection that shares this one's embedder (one
    /// model in memory), WAL and gain tracker. `read_only` removes the write
    /// tools from its router. Image tools are never served on a sibling.
    pub fn sibling(&self, qdrant: Qdrant, read_only: bool) -> Self {
        let mut tool_router = Self::tool_router;
        for name in IMAGE_TOOLS {
            tool_router.remove_route(name);
        }
        if read_only {
            for name in WRITE_TOOLS {
                tool_router.remove_route(name);
            }
        }
        remove_disabled_tools(&mut tool_router, &env_disabled_tools);
        Self {
            embedder: self.embedder.clone,
            qdrant: Arc::new(qdrant),
            wal: self.wal.clone,
            tracker: self.tracker.clone,
            #[cfg(feature = "fastembed")]
            images: None,
            tool_router,
        }
    }

    #[cfg(test)]
    pub(crate) fn serves_tool(&self, name: &str) -> bool {
        self.tool_router.has_route(name)
    }

    /// Attach the image palace and expose the image tools.
    #[cfg(feature = "fastembed")]
    pub fn with_images(mut self, images: crate::images::ImagePalace) -> Self {
        self.images = Some(images);
        self.tool_router = Self::tool_router;
        remove_disabled_tools(&mut self.tool_router, &env_disabled_tools);
        self
    }

    #[cfg(feature = "fastembed")]
    pub fn images(&self) -> Option<&crate::images::ImagePalace> {
        self.images.as_ref
    }

    /// Shared handles for building the image palace next to this one.
    pub fn embedder_arc(&self) -> Arc<Embedder> {
        self.embedder.clone
    }

    pub fn wal_arc(&self) -> Arc<Wal> {
        self.wal.clone
    }

    #[cfg(feature = "fastembed")]
    fn image_palace(&self) -> anyhow::Result<&crate::images::ImagePalace> {
        self.images
            .as_ref
            .ok_or_else(|| anyhow::anyhow!("image memories are disabled (set PALAZZO_VISION=1)"))
    }

    /// Bridge between an `anyhow::Result<T>` body and an MCP `CallToolResult`,
    /// recording one row in the gain log along the way. Pattern lifted from
    /// prompto's `finish_tool` so siblings stay consistent.
    fn finish_tool<T: Serialize>(
        &self,
        tool: &'static str,
        started: Instant,
        res: anyhow::Result<T>,
    ) -> Result<CallToolResult, McpError> {
        let elapsed = started.elapsed;
        let exec_ms = elapsed.as_millis as u64;
        let secs = elapsed.as_secs_f64;
        match res {
            Ok(v) => {
                let body = serde_json::to_value(&v).unwrap_or_default.to_string;
                self.tracker
                    .record(tool, None, true, exec_ms, body.len as u64);
                metrics::counter!("palazzo_tool_calls_total", "tool" => tool, "status" => "ok")
                    .increment(1);
                metrics::histogram!("palazzo_tool_duration_seconds", "tool" => tool).record(secs);
                Ok(CallToolResult::success(vec![ContentBlock::text(body)]))
            }
            Err(e) => {
                let msg = format!("{e:#}");
                self.tracker
                    .record(tool, None, false, exec_ms, msg.len as u64);
                metrics::counter!("palazzo_tool_calls_total", "tool" => tool, "status" => "error")
                    .increment(1);
                Err(McpError::internal_error(msg, None))
            }
        }
    }

    #[tool(
        description = "File a verbatim memory into the palace. Categorise by wing, room, hall. Returns the new point ID (or the existing one if a near-duplicate is found above 0.95 cosine)."
    )]
    async fn palace_store(
        &self,
        Parameters(args): Parameters<StoreArgs>,
        extensions: rmcp::model::Extensions,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self
            .do_store(args, author_from(&extensions))
            .await
            .map(no_echo);
        self.finish_tool("palace_store", started, res)
    }

    #[tool(
        description = "Bulk-store up to 256 memories in one call. Embeds all items in one ONNX/Ollama batch inference for ~3-5× speedup over single-item calls, then bulk-upserts to Qdrant in one HTTP roundtrip. Each item is dedup-checked against the existing palace using the same 0.95-cosine + exact-text-match rule as palace_store; duplicates short-circuit and return the existing ID. Best-effort per-item error reporting — if item N fails embedding, items 1..N-1 stay stored and item N+1.. continue. Designed for migrations and bulk imports where the per-call overhead of palace_store would dominate."
    )]
    async fn palace_store_batch(
        &self,
        Parameters(args): Parameters<StoreBatchArgs>,
        extensions: rmcp::model::Extensions,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self
            .do_store_batch(args, author_from(&extensions))
            .await
            .map(no_echo);
        self.finish_tool("palace_store_batch", started, res)
    }

    #[tool(
        description = "Semantic search over the palace. Optional typed filters narrow the search before vector comparison: wing/category/room/hall/author/version for faceted filtering (author = the email stamped at write time — use it to pull everything one user stored; version = exact match on meta.version), since/until (RFC3339) for time-range filtering, recency_half_life_days to bias scores toward recent memories. By default, points that have been superseded by a newer memory (via palace_supersede) are hidden; pass include_superseded=true to surface them for archaeology. If you filtered by room/wing and got nothing good, pass widen_on_miss=true: weak filtered results get extra unfiltered hits marked outside_filter=true. To list a room's latest memories without a query, use palace_browse. \
             Hybrid keyword+vector search: a query that quotes exact tokens (error strings like ORA-01438, batch/table names like BZARC001 or INDI_INDIVI, specific words like \"phonétique\") is reliably surfaced by also passing keywords (up to 8 exact tokens, fused with the vector search via Qdrant RRF), or hybrid=true to auto-extract them from the query (tokens with a digit or `_`, ALL-CAPS tokens of 4+ letters, \"quoted phrases\"). Auto-extraction only runs hybrid if it actually found a keyword — an ordinary query is unaffected. IMPORTANT: once hybrid runs (keywords set, or hybrid=true found something), each hit's `score` is a rank-based RRF fusion score, not cosine — do not compare it to a cosine threshold, and note that `min_score` and widen_on_miss's cosine-miss check are skipped in that case (widen_on_miss still widens on a truly empty result). \
             Precise per-call targeting without a standing exclusion: wing_any/category_any/room_any/hall_any (up to 16 values each, OR'd, AND'd with the singular filter if both given) steer TOWARD a scope — e.g. \"how does X work\" reads better with category_any=[\"domain-lore\",\"technical\"] to favor docs over tickets. exclude_wing/exclude_category/exclude_room/exclude_hall (same shape) steer AWAY from one — e.g. \"has this happened before\" with exclude_wing=[\"support\"] to skip the ticket noise once you already know it lives there. Excludes are an explicit wish: widen_on_miss's unfiltered re-search still honors them (only the includes are dropped). In compact format only, `excluded` on the response reports how many hits each exclude_* value actually removed from the top-`limit` — a non-zero count means narrowing was worth it; zero means the exclusion found nothing there anyway."
    )]
    async fn palace_find(
        &self,
        Parameters(args): Parameters<FindArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let query = args.query.clone;
        let res = async {
            let compact = crate::compact::is_compact(args.format.as_deref)?;
            let (hits, dropped, excluded) = self.do_find_counted(args).await?;
            anyhow::Ok(if compact {
                crate::compact::compact_find(&hits, &query, dropped, excluded.as_ref)
            } else {
                serde_json::to_value(hits)?
            })
        }
        .await;
        self.finish_tool("palace_find", started, res)
    }

    #[tool(
        description = "Fetch palace points by explicit IDs. No embedding — cheap lookup when you already know what you want."
    )]
    async fn palace_recall(
        &self,
        Parameters(args): Parameters<RecallArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_recall(args).await;
        self.finish_tool("palace_recall", started, res)
    }

    #[tool(
        description = "Palace status: total point count plus breakdown by wing and by hall. Useful for agents orienting themselves before searching."
    )]
    async fn palace_status(&self) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_status.await;
        self.finish_tool("palace_status", started, res)
    }

    #[tool(
        description = "Faceted taxonomy: value → count for wing, room, hall, category, and author. The author facet lists every contributor and how much each has stored. Pass with_last_write=true to also get each room's newest write date (pick the right room before searching). Same data as palace_status but flatter — good for dump-the-layout queries."
    )]
    async fn palace_taxonomy(
        &self,
        Parameters(args): Parameters<TaxonomyArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_taxonomy(args).await;
        self.finish_tool("palace_taxonomy", started, res)
    }

    #[tool(
        description = "List memories by filter only — no query, no embedding — newest first (order=\"oldest\" to reverse). Use it to get the current state of a room/wing/hall (e.g. resuming a host or project after compaction), where semantic ranking would bury the latest events. Returns id, timestamp, wing/room/hall/category and the first 300 characters (full=true for whole texts; palace_recall fetches by id). Superseded memories hidden unless include_superseded=true. Same wing_any/category_any/room_any/hall_any (OR, up to 16 values, AND'd with the singular filter) and exclude_wing/exclude_category/exclude_room/exclude_hall (must_not) filters as palace_find — no relevance scoring here, so there's no `excluded` count, just a smaller or bigger list."
    )]
    async fn palace_browse(
        &self,
        Parameters(args): Parameters<BrowseArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_browse(args).await;
        self.finish_tool("palace_browse", started, res)
    }

    #[tool(
        description = "Replace one or more existing memories with a corrected/updated version. Embeds and stores the new text, marks each old point with valid_until=now, superseded_by=<new_id>, and the given reason. Use this when a fact changed over time (e.g. infrastructure reshuffle, decision reversal) instead of deleting the old entry — the old point stays in the palace for archaeology but is hidden from default palace_find."
    )]
    async fn palace_supersede(
        &self,
        Parameters(args): Parameters<SupersedeArgs>,
        extensions: rmcp::model::Extensions,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self
            .do_supersede(args, author_from(&extensions))
            .await
            .map(no_echo);
        self.finish_tool("palace_supersede", started, res)
    }

    #[tool(
        description = "DESTRUCTIVE — hard-deletes points from the palace by ID. **You MUST get the human operator's explicit approval before EVERY palace_delete call, regardless of batch size.** Once called the live points are gone; only the WAL preserves payloads (vectors are NOT recoverable). For fact corrections always prefer palace_supersede (soft-delete with full audit trail). Use this only for true removal: PII scrubs, garbage / test data, accidental writes the operator explicitly wants gone. The `confirm` flag MUST be true and the `reason` field MUST name the approval and why — e.g. \"operator confirmed, PII scrub\". Missing IDs idempotent; cap 100 IDs/call."
    )]
    async fn palace_delete(
        &self,
        Parameters(args): Parameters<DeleteArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_delete(args).await;
        self.finish_tool("palace_delete", started, res)
    }

    #[tool(
        description = "MASS-DESTRUCTIVE — hard-deletes ALL points matching a filter. **You MUST get the human operator's explicit approval before EVERY call, naming the filter scope.** Use `dry_run: true` first to learn the matched count, the per-wing/per-hall breakdown, and a 10-point sample; then re-call with `dry_run: false`, the same filter, and `expected_count` set to the count from the dry run — the tool refuses on mismatch (your safety against the count changing between calls or a misjudged filter). `confirm: true` is required and `reason` MUST name the approval. WAL-logs every deleted point with its full payload BEFORE the Qdrant call; vectors are NOT recoverable. Cap: 1000 matching points per call — larger filters must be split, or use the Qdrant dashboard. Use palace_delete for known IDs; palace_supersede for fact corrections."
    )]
    async fn palace_delete_by_filter(
        &self,
        Parameters(args): Parameters<DeleteByFilterArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_delete_by_filter(args).await;
        self.finish_tool("palace_delete_by_filter", started, res)
    }

    #[tool(
        description = "Re-file memories by filter: change wing/room/hall/category WITHOUT touching the text or vector — payload-only, so search quality and ranking are unchanged. Reversible: every batch is WAL-logged with the previous wing/room/hall/category of every point BEFORE the write, so a botched move can be replayed backwards from the WAL. Applies to current AND superseded points — a move must take history along, or a correction's old (superseded) half would be left behind in the wrong room. Not destructive like palace_delete (nothing is removed, vectors are untouched), but get operator approval before a large move. Required: a filter (at least one of wing/room/hall/category/author), at least one set_wing/set_room/set_hall/set_category, and a reason. `dry_run` has no default — call it `true` first to see {matched, sample, would_set}, then `false` to execute. Cap: `limit` (default 10_000, max 50_000) matching points per call; a filter matching more is refused — narrow it instead."
    )]
    async fn palace_retag(
        &self,
        Parameters(args): Parameters<RetagArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_retag(args).await;
        self.finish_tool("palace_retag", started, res)
    }

    #[tool(
        description = "Check whether candidate text is already in the palace. Returns the closest match and a flag if cosine ≥ 0.95. Call this before palace_store to avoid duplicates."
    )]
    async fn palace_check_duplicate(
        &self,
        Parameters(args): Parameters<CheckDuplicateArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_check_duplicate(args).await;
        self.finish_tool("palace_check_duplicate", started, res)
    }

    #[tool(
        description = "File an IMAGE memory (only when PALAZZO_VISION=1). Embeds the image with nomic-embed-vision-v1.5 into a SEPARATE image collection, with the usual wing/room/hall/category plus a required `source` (URL/path/reference — palazzo stores the vector and metadata, never the bytes) and an optional caption/event_time. Exact same image bytes (SHA-256) return the existing ID. Base64 in tool args is expensive in context: for anything bigger than a small screenshot, POST NDJSON to the sibling /images endpoint with curl instead."
    )]
    async fn palace_store_image(
        &self,
        Parameters(args): Parameters<crate::image_args::StoreImageArgs>,
        extensions: rmcp::model::Extensions,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        #[cfg(feature = "fastembed")]
        let res = match self.image_palace {
            Ok(ip) => ip.store(args, author_from(&extensions)).await,
            Err(e) => Err(e),
        };
        #[cfg(not(feature = "fastembed"))]
        let res: anyhow::Result<> = {
            let _ = (args, extensions);
            Err(anyhow::anyhow!("image memories need the fastembed build"))
        };
        self.finish_tool("palace_store_image", started, res)
    }

    #[tool(
        description = "Search IMAGE memories with a text description (only when PALAZZO_VISION=1). Ranks only against the separate image collection — text memories are never mixed in, use palace_find for those. Scores are small in absolute terms (~0.03-0.10 is a real match); compare them only with each other. English queries match better than French. Filters: wing/category/room/hall/author, since/until with time_field timestamp|event_time. Returns id, score, source, caption, tags, format, size."
    )]
    async fn palace_find_images(
        &self,
        Parameters(args): Parameters<crate::image_args::FindImagesArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        #[cfg(feature = "fastembed")]
        let res = match self.image_palace {
            Ok(ip) => ip.find(args).await,
            Err(e) => Err(e),
        };
        #[cfg(not(feature = "fastembed"))]
        let res: anyhow::Result<> = {
            let _ = args;
            Err(anyhow::anyhow!("image memories need the fastembed build"))
        };
        self.finish_tool("palace_find_images", started, res)
    }

    #[tool(
        description = "DESTRUCTIVE — hard-deletes IMAGE memories by ID from the image collection. **You MUST get the human operator's explicit approval before EVERY call.** `confirm` must be true and `reason` must name the approval and why. Each point's full metadata is WAL-logged before deletion; vectors are not recoverable. Missing IDs are reported, not errors. Cap 100 IDs/call."
    )]
    async fn palace_delete_images(
        &self,
        Parameters(args): Parameters<crate::image_args::DeleteImagesArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        #[cfg(feature = "fastembed")]
        let res = match self.image_palace {
            Ok(ip) => ip.delete(args).await,
            Err(e) => Err(e),
        };
        #[cfg(not(feature = "fastembed"))]
        let res: anyhow::Result<> = {
            let _ = args;
            Err(anyhow::anyhow!("image memories need the fastembed build"))
        };
        self.finish_tool("palace_delete_images", started, res)
    }

    #[tool(
        description = "Token-savings report: how many tokens of agent context this palazzo has saved versus a hand-coded SSH+curl+jq equivalent. Aggregates the per-tool gain log; pass `since` (RFC3339) to scope to a recent window. Set include_text=true for a human-friendly text block alongside the structured numbers."
    )]
    async fn palace_gain(
        &self,
        Parameters(args): Parameters<GainArgs>,
    ) -> Result<CallToolResult, McpError> {
        let started = Instant::now;
        let res = self.do_gain(args).await;
        self.finish_tool("palace_gain", started, res)
    }
}

/// Filter for duplicate checks: only current-truth memories count. A superseded
/// point must NOT swallow a re-store of the same text — it is hidden from
/// default `palace_find`, so short-circuiting on it would make the "stored"
/// memory invisible.
fn dedup_filter -> FindFilter {
    FindFilter {
        exclude_superseded_before: Some(now_rfc3339),
        ..FindFilter::default
    }
}

/// First hit in `hits` that is an exact text match above the duplicate
/// threshold — the dedup rule (cosine ≥ 0.95 AND identical text). Scans the
/// whole slice, not just the top hit.
fn exact_dup<'a>(hits: &'a [Memory], text: &str) -> Option<&'a Memory> {
    hits.iter
        .find(|m| m.score.unwrap_or(0.0) >= DUPLICATE_THRESHOLD && m.text == text)
}

impl Palace {
    async fn do_store(
        &self,
        args: StoreArgs,
        author: Option<String>,
    ) -> anyhow::Result<StoreResult> {
        if args.text.len > MAX_TEXT_BYTES {
            anyhow::bail!(
                "text too large: {} bytes (max {})",
                args.text.len,
                MAX_TEXT_BYTES
            );
        }
        if args.text.trim.is_empty {
            anyhow::bail!("text is empty");
        }
        let category = validate_tag("category", &args.category)?;
        let wing = validate_tag("wing", &args.wing)?;
        let room = validate_tag("room", &args.room)?;
        let hall = validate_tag("hall", &args.hall)?;
        validate_event_time(&args.event_time)?;
        let vec = self.embedder.embed(&args.text).await?;

        // Duplicate check — scan the top-K (not just top-1): a *different*
        // near-duplicate can outrank the exact match, so top-1 would miss it and
        // store a second copy. Look for any exact-text hit above threshold.
        let existing = self
            .qdrant
            .search(vec.clone, DUP_SEARCH_K, &dedup_filter)
            .await?;
        if let Some(top) = exact_dup(&existing, &args.text) {
            tracing::info!(id = top.id, "skipping store — exact duplicate");
            return Ok(StoreResult {
                id: top.id,
                duplicate_of: Some(top.id),
                score: top.score,
                text: top.text.clone,
                wing: top.wing.clone,
                room: top.room.clone,
                hall: top.hall.clone,
                timestamp: top.timestamp.clone,
            });
        }

        let id = new_id;
        let timestamp = now_rfc3339;
        let payload = Payload {
            category,
            wing,
            room,
            hall,
            text: args.text.clone,
            timestamp: timestamp.clone,
            event_time: args.event_time.clone,
            session: args.session.clone,
            source_file: args.source_file.clone,
            author,
            valid_from: None,
            valid_until: None,
            supersedes: None,
            superseded_by: None,
            superseded_reason: None,
            external_id: None,
            meta: None,
            created_at: Some(timestamp.clone),
            updated_at: Some(timestamp.clone),
        };

        self.wal.log(
            "palace_store",
            &json!({
                "id": id,
                "wing": payload.wing,
                "room": payload.room,
                "hall": payload.hall,
                "category": payload.category,
                "text_preview": preview(&payload.text),
                "session": payload.session,
                "author": payload.author,
            }),
        );

        self.qdrant.upsert(id, vec, payload.clone).await?;

        Ok(StoreResult {
            id,
            duplicate_of: None,
            score: None,
            text: payload.text,
            wing: payload.wing,
            room: payload.room,
            hall: payload.hall,
            timestamp: payload.timestamp,
        })
    }

    pub(crate) async fn do_store_batch(
        &self,
        args: StoreBatchArgs,
        author: Option<String>,
    ) -> anyhow::Result<BatchStoreResult> {
        if args.items.is_empty {
            anyhow::bail!("items is empty — nothing to store");
        }
        if args.items.len > MAX_STORE_BATCH {
            anyhow::bail!(
                "too many items: {} (max {MAX_STORE_BATCH}). Split into multiple calls.",
                args.items.len
            );
        }

        // Validate inputs up-front so we don't spend embedder time on a doomed batch.
        let n = args.items.len;
        let mut item_errors: Vec<Option<String>> = vec![None; n];
        for (i, item) in args.items.iter.enumerate {
            if item.text.len > MAX_TEXT_BYTES {
                item_errors[i] = Some(format!(
                    "text too large: {} bytes (max {MAX_TEXT_BYTES})",
                    item.text.len
                ));
            } else if item.text.trim.is_empty {
                item_errors[i] = Some("text is empty".into);
            } else if let Err(e) = validate_item_tags(item) {
                item_errors[i] = Some(format!("{e:#}"));
            }
        }

        // Gather the texts that survived validation, embed them in one batch.
        let valid_indexes: Vec<usize> = (0..n).filter(|i| item_errors[*i].is_none).collect;
        let valid_texts: Vec<String> = valid_indexes
            .iter
            .map(|&i| args.items[i].text.clone)
            .collect;

        let vectors = match self.embedder.embed_batch(&valid_texts).await {
            Ok(v) => v,
            Err(e) => {
                // Embedder failure poisons the whole batch — every item gets the error.
                let msg = format!("{e:#}");
                for slot in &mut item_errors {
                    if slot.is_none {
                        *slot = Some(format!("embedder failed: {msg}"));
                    }
                }
                return Ok(self.assemble_batch_result(args, item_errors, vec![], vec![]));
            }
        };
        if vectors.len != valid_texts.len {
            anyhow::bail!(
                "embedder returned {} vectors for {} inputs",
                vectors.len,
                valid_texts.len
            );
        }

        // Per-item dedup check against the live collection. Scan top-K, not
        // top-1: a different near-duplicate can outrank the exact match. Cheap
        // (K-hit search per item) and correct; serializes but a 256-batch is
        // ~sub-second round-trip on localhost Qdrant — acceptable.
        let mut dedup_status: Vec<DedupStatus> = vec![DedupStatus::Fresh; n];
        let dedup = dedup_filter;
        for (slot, &idx) in valid_indexes.iter.enumerate {
            let vec_for_search = vectors[slot].clone;
            let hits = match self
                .qdrant
                .search(vec_for_search, DUP_SEARCH_K, &dedup)
                .await
            {
                Ok(h) => h,
                Err(e) => {
                    item_errors[idx] = Some(format!("dedup search: {e:#}"));
                    continue;
                }
            };
            if let Some(top) = exact_dup(&hits, &args.items[idx].text) {
                dedup_status[idx] = DedupStatus::Duplicate {
                    of: top.id,
                    score: top.score,
                    text: top.text.clone,
                    wing: top.wing.clone,
                    room: top.room.clone,
                    hall: top.hall.clone,
                    timestamp: top.timestamp.clone,
                };
            }
        }

        // Build the upsert batch from items that are still fresh and error-free.
        let now = now_rfc3339;
        let mut to_upsert: Vec<PointUpsert> = Vec::new;
        let mut new_ids: Vec<Option<u64>> = vec![None; n];
        // Intra-batch dedup: the live search above can't see items earlier in
        // *this* batch (they aren't upserted yet), so identical texts within one
        // call would each store a copy. Track texts we've assigned an ID to and
        // point later duplicates at the first one.
        let mut seen_text: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new;

        for (slot, &idx) in valid_indexes.iter.enumerate {
            if item_errors[idx].is_some {
                continue;
            }
            if matches!(dedup_status[idx], DedupStatus::Duplicate { .. }) {
                continue;
            }
            let item = &args.items[idx];
            if let Some(&first_id) = seen_text.get(&item.text) {
                dedup_status[idx] = DedupStatus::Duplicate {
                    of: first_id,
                    score: None,
                    text: item.text.clone,
                    wing: item.wing.trim.to_string,
                    room: item.room.trim.to_string,
                    hall: item.hall.trim.to_string,
                    timestamp: now.clone,
                };
                continue;
            }
            let id = new_id;
            seen_text.insert(item.text.clone, id);
            let payload = Payload {
                category: item.category.trim.to_string,
                wing: item.wing.trim.to_string,
                room: item.room.trim.to_string,
                hall: item.hall.trim.to_string,
                text: item.text.clone,
                timestamp: now.clone,
                event_time: item.event_time.clone,
                session: item.session.clone,
                source_file: item.source_file.clone,
                author: author.clone,
                valid_from: None,
                valid_until: None,
                supersedes: None,
                superseded_by: None,
                superseded_reason: None,
                external_id: None,
                meta: None,
                created_at: Some(now.clone),
                updated_at: Some(now.clone),
            };
            self.wal.log(
                "palace_store_batch:item",
                &json!({
                    "id": id,
                    "wing": payload.wing,
                    "room": payload.room,
                    "hall": payload.hall,
                    "category": payload.category,
                    "text_preview": preview(&payload.text),
                    "session": payload.session,
                    "author": payload.author,
                }),
            );
            new_ids[idx] = Some(id);
            to_upsert.push(PointUpsert {
                id,
                vector: vectors[slot].clone,
                payload,
            });
        }

        if let Err(e) = self.qdrant.upsert_batch(to_upsert).await {
            let msg = format!("qdrant upsert_batch: {e:#}");
            for (idx, id_slot) in new_ids.iter_mut.enumerate {
                if id_slot.is_some {
                    *id_slot = None;
                    item_errors[idx] = Some(msg.clone);
                }
            }
        }

        Ok(self.assemble_batch_result(args, item_errors, dedup_status, new_ids))
    }

    fn assemble_batch_result(
        &self,
        args: StoreBatchArgs,
        item_errors: Vec<Option<String>>,
        dedup_status: Vec<DedupStatus>,
        new_ids: Vec<Option<u64>>,
    ) -> BatchStoreResult {
        let skip_duplicates = args.skip_duplicates.unwrap_or(false);
        let n = args.items.len;
        let mut items = Vec::with_capacity(n);
        let mut counts = BatchCounts::default;
        let now = now_rfc3339;
        for (idx, item) in args.items.into_iter.enumerate {
            let entry_idx = idx as u32;
            if let Some(err) = item_errors.get(idx).and_then(|e| e.clone) {
                counts.failed += 1;
                items.push(BatchStoreEntry {
                    index: entry_idx,
                    ok: false,
                    error: Some(err),
                    id: None,
                    duplicate_of: None,
                    matched_score: None,
                    text: None,
                    wing: None,
                    room: None,
                    hall: None,
                    timestamp: None,
                });
                continue;
            }
            match dedup_status.get(idx).cloned.unwrap_or(DedupStatus::Fresh) {
                DedupStatus::Duplicate {
                    of,
                    score,
                    text,
                    wing,
                    room,
                    hall,
                    timestamp,
                } => {
                    if skip_duplicates {
                        counts.skipped_duplicates += 1;
                    } else {
                        counts.duplicates_returned += 1;
                    }
                    items.push(BatchStoreEntry {
                        index: entry_idx,
                        ok: true,
                        error: None,
                        id: Some(of),
                        duplicate_of: Some(of),
                        matched_score: score,
                        text: Some(text),
                        wing: Some(wing),
                        room: Some(room),
                        hall: Some(hall),
                        timestamp: Some(timestamp),
                    });
                }
                DedupStatus::Fresh => {
                    let new_id = new_ids.get(idx).copied.flatten;
                    if new_id.is_some {
                        counts.stored += 1;
                    }
                    items.push(BatchStoreEntry {
                        index: entry_idx,
                        ok: new_id.is_some,
                        error: None,
                        id: new_id,
                        duplicate_of: None,
                        matched_score: None,
                        text: Some(item.text),
                        wing: Some(item.wing.trim.to_string),
                        room: Some(item.room.trim.to_string),
                        hall: Some(item.hall.trim.to_string),
                        timestamp: Some(now.clone),
                    });
                }
            }
        }
        BatchStoreResult { items, counts }
    }

    #[cfg(test)]
    pub(crate) async fn do_find(&self, args: FindArgs) -> anyhow::Result<Vec<Memory>> {
        Ok(self.do_find_counted(args).await?.0)
    }

    /// `do_find` plus the number of hits dropped by `min_score`.
    pub(crate) async fn do_find_counted(
        &self,
        args: FindArgs,
    ) -> anyhow::Result<(
        Vec<Memory>,
        usize,
        Option<std::collections::BTreeMap<String, u64>>,
    )> {
        if args.query.len > MAX_TEXT_BYTES {
            anyhow::bail!(
                "query too large: {} bytes (max {})",
                args.query.len,
                MAX_TEXT_BYTES
            );
        }
        for (name, val) in [("since", &args.since), ("until", &args.until)] {
            if let Some(s) = val
                && crate::util::parse_rfc3339(s).is_none
            {
                anyhow::bail!(
                    "{name} must be RFC3339 second-precision UTC (e.g. 2026-04-20T00:00:00Z), got {s:?}"
                );
            }
        }
        // time_field selects which payload field since/until range against and
        // which field the recency re-rank reads. Default (None / "timestamp")
        // reproduces the pre-event_time behavior exactly.
        let time_field = match args.time_field.as_deref {
            None | Some("timestamp") => "timestamp",
            Some("event_time") => "event_time",
            Some(other) => {
                anyhow::bail!("time_field must be \"timestamp\" or \"event_time\", got {other:?}")
            }
        };
        let limit = args.limit.unwrap_or(5).clamp(1, 20);
        let exclude_superseded_before = if args.include_superseded.unwrap_or(false) {
            None
        } else {
            Some(now_rfc3339)
        };
        let filter = FindFilter {
            // Trim filter values so " facts" still matches a stored "facts" tag.
            wing: args.wing.map(|w| w.trim.to_string),
            category: args.category.map(|c| c.trim.to_string),
            room: args.room.map(|r| r.trim.to_string),
            hall: args.hall.map(|h| h.trim.to_string),
            // Authors are stored lowercased — match the same way.
            author: args.author.map(|a| a.trim.to_lowercase),
            version: args.version.map(|v| v.trim.to_string),
            since: args.since,
            until: args.until,
            exclude_superseded_before,
            time_field: time_field.to_string,
            wing_any: validate_filter_list("wing_any", args.wing_any.unwrap_or_default)?,
            category_any: validate_filter_list(
                "category_any",
                args.category_any.unwrap_or_default,
            )?,
            room_any: validate_filter_list("room_any", args.room_any.unwrap_or_default)?,
            hall_any: validate_filter_list("hall_any", args.hall_any.unwrap_or_default)?,
            exclude_wing: validate_filter_list(
                "exclude_wing",
                args.exclude_wing.unwrap_or_default,
            )?,
            exclude_category: validate_filter_list(
                "exclude_category",
                args.exclude_category.unwrap_or_default,
            )?,
            exclude_room: validate_filter_list(
                "exclude_room",
                args.exclude_room.unwrap_or_default,
            )?,
            exclude_hall: validate_filter_list(
                "exclude_hall",
                args.exclude_hall.unwrap_or_default,
            )?,
        };
        let widen = args.widen_on_miss.unwrap_or_else(widen_default)
            && (filter.wing.is_some
                || filter.room.is_some
                || filter.hall.is_some
                || filter.category.is_some
                || !filter.wing_any.is_empty
                || !filter.category_any.is_empty
                || !filter.room_any.is_empty
                || !filter.hall_any.is_empty);
        // Explicit `keywords` always wins and always triggers hybrid (even an
        // explicit empty list stays explicit — no auto-extraction fallback).
        // Otherwise, `hybrid: true` or the instance's PALAZZO_HYBRID_AUTO
        // auto-extracts from the query; hybrid search only actually runs if
        // that extraction found at least one keyword, so an ordinary query
        // costs nothing extra.
        let keywords: Vec<String> = match args.keywords {
            Some(kws) => validate_keywords(kws)?,
            None if args.hybrid.unwrap_or(false) || hybrid_auto_default => {
                extract_keywords(&args.query)
            }
            None => Vec::new,
        };
        let vec = self.embedder.embed(&args.query).await?;
        let min_score = args.min_score.or_else(min_score_default);
        let (mut hits, top_raw, mut dropped) = self
            .ranked_search(
                vec.clone,
                limit,
                &filter,
                args.recency_half_life_days,
                time_field,
                min_score,
                &keywords,
            )
            .await?;
        // Compact-only: an extra Qdrant query restricted to the excluded
        // scope, so the caller can see what the exclude_* filters actually
        // removed. Computed against the primary (pre-widen) filter and hits
        // — widen_on_miss's extra unfiltered pass doesn't change what was
        // excluded. Skipped entirely in full format (no field to put it in)
        // and when no exclude_* list was set (nothing to report).
        let compact = crate::compact::is_compact(args.format.as_deref)?;
        let excluded = if compact && !filter.excluded_values.is_empty {
            Some(
                self.excluded_counts(
                    vec.clone,
                    &filter,
                    limit,
                    &keywords,
                    args.recency_half_life_days,
                    time_field,
                    &hits,
                )
                .await?,
            )
        } else {
            None
        };
        // In hybrid mode `top_raw` is an RRF score, not cosine — it has no
        // relationship to `widen_min_score`'s cosine threshold, so only the
        // "no hits at all" signal is meaningful there.
        if widen && (hits.is_empty || (keywords.is_empty && top_raw < widen_min_score)) {
            // The facet filter may be hiding the memory (wrong room guess):
            // rerun without the wing/room/hall/category includes (singular and
            // `_any`) — but keep the excludes: an exclusion is an explicit
            // wish, not a narrowing guess, so widening must still honor it.
            let wide = FindFilter {
                wing: None,
                room: None,
                hall: None,
                category: None,
                wing_any: Vec::new,
                category_any: Vec::new,
                room_any: Vec::new,
                hall_any: Vec::new,
                ..filter.clone
            };
            let (extra, _, extra_dropped) = self
                .ranked_search(
                    vec,
                    limit,
                    &wide,
                    args.recency_half_life_days,
                    time_field,
                    min_score,
                    &keywords,
                )
                .await?;
            dropped += extra_dropped;
            let seen: std::collections::HashSet<u64> = hits.iter.map(|m| m.id).collect;
            hits.extend(
                extra
                    .into_iter
                    .filter(|m| !seen.contains(&m.id))
                    .map(|mut m| {
                        m.outside_filter = Some(true);
                        m
                    }),
            );
        }
        Ok((hits, dropped, excluded))
    }

    /// The `excluded` compact-output field: one extra Qdrant query restricted
    /// to the scope the caller's `exclude_*` filters hid (base filter, minus
    /// the excludes, AND at least one excluded field:value), then bucketed
    /// per excluded value from the returned payloads.
    ///
    /// Plain (non-hybrid) mode: compares each excluded-scope hit's score
    /// (after the same recency decay as the primary hits, so the two scales
    /// match) against the lowest score among `primary_hits` — i.e. "would
    /// this have made it into the top-`limit` of the unexcluded result?" If
    /// `primary_hits` didn't fill `limit`, nothing was crowded out, so every
    /// excluded-scope hit counts.
    ///
    /// Hybrid mode (non-empty `keywords`): RRF fusion scores aren't
    /// comparable across two separately-fused queries (same caveat as
    /// `min_score`/`widen_on_miss` elsewhere in this file), so the score
    /// threshold is skipped and every excluded-scope hit returned (capped at
    /// `limit`, same as the "didn't fill limit" plain-mode case) counts.
    #[allow(clippy::too_many_arguments)]
    async fn excluded_counts(
        &self,
        vec: Vec<f32>,
        filter: &FindFilter,
        limit: u32,
        keywords: &[String],
        recency_half_life_days: Option<f64>,
        time_field: &str,
        primary_hits: &[Memory],
    ) -> anyhow::Result<std::collections::BTreeMap<String, u64>> {
        let evs = filter.excluded_values;
        let mut counts: std::collections::BTreeMap<String, u64> = evs
            .iter
            .map(|(field, value)| (format!("{field}:{value}"), 0))
            .collect;
        let hits = if keywords.is_empty {
            let Some(excluded_filter) = filter.to_qdrant_filter_excluded_scope else {
                return Ok(counts);
            };
            let mut hits = self
                .qdrant
                .search_filter(vec, limit, excluded_filter)
                .await?;
            apply_recency_decay(
                &mut hits,
                recency_half_life_days.filter(|h| *h > 0.0),
                time_field,
            );
            let threshold = (primary_hits.len as u32 >= limit)
                .then(|| {
                    primary_hits
                        .iter
                        .filter_map(|m| m.score)
                        .fold(f32::INFINITY, f32::min)
                })
                .filter(|t| t.is_finite);
            match threshold {
                Some(t) => hits
                    .into_iter
                    .filter(|m| m.score.unwrap_or(f32::NEG_INFINITY) >= t)
                    .collect::<Vec<Memory>>,
                None => hits,
            }
        } else {
            let (Some(dense), Some(textual)) = (
                filter.to_qdrant_filter_excluded_scope,
                filter.to_qdrant_filter_excluded_scope_with_keywords(keywords),
            ) else {
                return Ok(counts);
            };
            self.qdrant
                .search_hybrid_filters(vec, limit, Some(dense), Some(textual), "search_excluded")
                .await?
        };
        for m in &hits {
            for (field, value) in &evs {
                let matches = match *field {
                    "wing" => m.wing.as_str == *value,
                    "category" => m.category.as_str == *value,
                    "room" => m.room.as_str == *value,
                    "hall" => m.hall.as_str == *value,
                    _ => false,
                };
                if matches {
                    *counts.entry(format!("{field}:{value}")).or_insert(0) += 1;
                }
            }
        }
        Ok(counts)
    }

    /// One search + optional recency re-rank, truncated to `limit`. Also
    /// returns the best raw score (before decay) — the widen-on-miss signal
    /// in pure-vector mode; meaningless (RRF, not cosine) when `keywords` is
    /// non-empty, so callers must not compare it against a cosine threshold
    /// in that case. `min_score` is a cosine threshold too, and is therefore
    /// only applied when `keywords` is empty.
    #[allow(clippy::too_many_arguments)]
    async fn ranked_search(
        &self,
        vec: Vec<f32>,
        limit: u32,
        filter: &FindFilter,
        recency_half_life_days: Option<f64>,
        time_field: &str,
        min_score: Option<f32>,
        keywords: &[String],
    ) -> anyhow::Result<(Vec<Memory>, f32, usize)> {
        let half_life = recency_half_life_days.filter(|h| *h > 0.0);
        let fetch_limit = match half_life {
            Some(_) => (limit.saturating_mul(10)).min(200),
            None => limit,
        };
        let mut hits = if keywords.is_empty {
            self.qdrant.search(vec, fetch_limit, filter).await?
        } else {
            self.qdrant
                .search_hybrid(vec, fetch_limit, filter, keywords)
                .await?
        };
        let top_raw = hits
            .iter
            .filter_map(|m| m.score)
            .fold(f32::NEG_INFINITY, f32::max);
        let before = hits.len;
        if keywords.is_empty
            && let Some(min) = min_score
        {
            hits.retain(|m| m.score.unwrap_or(0.0) >= min);
        }
        let dropped = before - hits.len;
        apply_recency_decay(&mut hits, half_life, time_field);

        // Over-fetched recency pools aren't "dropped" beyond what min_score cut.
        hits.truncate(limit as usize);
        Ok((hits, top_raw, dropped.min(limit as usize)))
    }

    async fn do_supersede(
        &self,
        args: SupersedeArgs,
        author: Option<String>,
    ) -> anyhow::Result<SupersedeResult> {
        if args.text.len > MAX_TEXT_BYTES {
            anyhow::bail!(
                "text too large: {} bytes (max {})",
                args.text.len,
                MAX_TEXT_BYTES
            );
        }
        if args.text.trim.is_empty {
            anyhow::bail!("text is empty");
        }
        if args.reason.trim.is_empty {
            anyhow::bail!("reason is empty — say why the supersession happened");
        }
        let category = validate_tag("category", &args.category)?;
        let wing = validate_tag("wing", &args.wing)?;
        let room = validate_tag("room", &args.room)?;
        let hall = validate_tag("hall", &args.hall)?;
        if args.supersedes.is_empty {
            anyhow::bail!("supersedes is empty — nothing to supersede");
        }
        if args.supersedes.len > MAX_SUPERSEDES {
            anyhow::bail!(
                "too many supersedes: {} (max {})",
                args.supersedes.len,
                MAX_SUPERSEDES
            );
        }

        let vec = self.embedder.embed(&args.text).await?;
        let id = new_id;
        let now = now_rfc3339;
        let payload = Payload {
            category,
            wing: wing.clone,
            room: room.clone,
            hall: hall.clone,
            text: args.text.clone,
            timestamp: now.clone,
            // `palace_supersede` doesn't take an `event_time` arg — the
            // replacement memory has no original event time of its own.
            event_time: None,
            session: args.session.clone,
            source_file: args.source_file.clone,
            author,
            valid_from: Some(now.clone),
            valid_until: None,
            supersedes: Some(args.supersedes.clone),
            superseded_by: None,
            superseded_reason: None,
            external_id: None,
            meta: None,
            created_at: Some(now.clone),
            updated_at: Some(now.clone),
        };

        self.wal.log(
            "palace_supersede",
            &json!({
                "id": id,
                "supersedes": args.supersedes,
                "reason": args.reason,
                "wing": payload.wing,
                "room": payload.room,
                "hall": payload.hall,
                "category": payload.category,
                "text_preview": preview(&payload.text),
                "session": payload.session,
                "author": payload.author,
            }),
        );

        self.qdrant.upsert(id, vec, payload).await?;

        // Retrieve first: Qdrant's set_payload silently succeeds on nonexistent
        // point IDs (transparent no-op). We must check existence ourselves before
        // calling set_payload or we'll report ok=true for IDs that were never
        // actually marked.
        let retrieved = self.qdrant.retrieve(args.supersedes.clone).await?;
        let retrieved_map: std::collections::HashMap<u64, Memory> =
            retrieved.into_iter.map(|m| (m.id, m)).collect;

        // Mark each old point. Non-atomic across points — if any patch fails,
        // we report it and leave the caller to retry with the same supersedes list.
        let mut marked = Vec::with_capacity(args.supersedes.len);
        for old_id in &args.supersedes {
            if !retrieved_map.contains_key(old_id) {
                tracing::warn!(id = *old_id, "supersede mark skipped — no such point");
                marked.push(SupersededEntry {
                    id: *old_id,
                    ok: false,
                    error: Some("no such point".into),
                });
                continue;
            }
            let fields = json!({
                "valid_until": now.clone,
                "updated_at": now.clone,
                "superseded_by": id,
                "superseded_reason": args.reason.clone,
            });
            let result = self.qdrant.set_payload(*old_id, fields).await;
            match result {
                Ok() => marked.push(SupersededEntry {
                    id: *old_id,
                    ok: true,
                    error: None,
                }),
                Err(e) => {
                    tracing::warn!(id = *old_id, "supersede mark failed: {e:#}");
                    marked.push(SupersededEntry {
                        id: *old_id,
                        ok: false,
                        error: Some(format!("{e:#}")),
                    });
                }
            }
        }

        Ok(SupersedeResult {
            id,
            text: args.text,
            wing,
            room,
            hall,
            timestamp: now,
            supersedes: args.supersedes,
            reason: args.reason,
            marked,
        })
    }

    async fn do_delete(&self, args: DeleteArgs) -> anyhow::Result<DeleteResult> {
        if !args.confirm {
            anyhow::bail!(
                "confirm must be true — palace_delete requires explicit operator approval; this is destructive and irreversible (live points are gone; only the WAL preserves payloads, not vectors)"
            );
        }
        if args.reason.trim.is_empty {
            anyhow::bail!("reason is empty — say why this delete is happening");
        }
        if args.ids.is_empty {
            anyhow::bail!("ids is empty — nothing to delete");
        }
        if args.ids.len > MAX_DELETE_IDS {
            anyhow::bail!("too many ids: {} (max {MAX_DELETE_IDS})", args.ids.len);
        }

        // Retrieve full payloads for all requested IDs so we can WAL-log them.
        let retrieved = self.qdrant.retrieve(args.ids.clone).await?;
        let mut retrieved_map: std::collections::HashMap<u64, Memory> =
            retrieved.into_iter.map(|m| (m.id, m)).collect;

        // Build per-ID entries and WAL-log each existing point before deletion.
        let mut deleted_entries = Vec::with_capacity(args.ids.len);
        let mut counts = DeleteCounts::default;

        for id in &args.ids {
            if let Some(mem) = retrieved_map.remove(id) {
                // WAL-log this deletion before we call Qdrant. Strict: the WAL
                // is the only audit trail, so an unloggable delete is refused.
                self.wal
                    .log_strict(
                        "palace_delete",
                        &json!({
                            "id": id,
                            "wing": mem.wing,
                            "room": mem.room,
                            "hall": mem.hall,
                            "category": mem.category,
                            "text_preview": preview(&mem.text),
                            "session": mem.session,
                            "reason": args.reason,
                        }),
                    )
                    .context("WAL append failed — refusing to delete without an audit trail")?;
                counts.deleted += 1;
                deleted_entries.push(DeleteEntry {
                    id: *id,
                    ok: true,
                    missing: false,
                    error: None,
                    text_preview: Some(preview(&mem.text)),
                });
            } else {
                // ID did not exist.
                counts.missing += 1;
                deleted_entries.push(DeleteEntry {
                    id: *id,
                    ok: true,
                    missing: true,
                    error: None,
                    text_preview: None,
                });
            }
        }

        // Now call Qdrant to delete all requested IDs (both existing and missing).
        // Missing IDs are silently ok from Qdrant's perspective.
        if let Err(e) = self.qdrant.delete(&args.ids).await {
            // Mark all entries as failed if the delete call fails.
            let error_msg = format!("{e:#}");
            for entry in &mut deleted_entries {
                entry.ok = false;
                entry.error = Some(error_msg.clone);
            }
            counts.failed = deleted_entries.len as u32;
            counts.deleted = 0;
            counts.missing = 0;
        }

        Ok(DeleteResult {
            deleted: deleted_entries,
            counts,
            reason: args.reason,
        })
    }

    async fn do_delete_by_filter(
        &self,
        args: DeleteByFilterArgs,
    ) -> anyhow::Result<DeleteByFilterResult> {
        if !args.confirm {
            anyhow::bail!(
                "confirm must be true — palace_delete_by_filter requires explicit operator approval; this is mass-destructive and irreversible (only the WAL preserves payloads, not vectors)"
            );
        }
        if args.reason.trim.is_empty {
            anyhow::bail!("reason is empty — say why this filter delete is happening");
        }

        // Validate filter is not empty: at least one constraint must be set
        if args.wing.is_none
            && args.category.is_none
            && args.room.is_none
            && args.hall.is_none
            && args.author.is_none
            && args.since.is_none
            && args.until.is_none
        {
            anyhow::bail!(
                "filter is empty — at least one of wing/category/room/hall/author/since/until must be set"
            );
        }

        // Validate and parse RFC3339 timestamps
        for (name, val) in [("since", &args.since), ("until", &args.until)] {
            if let Some(s) = val
                && crate::util::parse_rfc3339(s).is_none
            {
                anyhow::bail!(
                    "{name} must be RFC3339 second-precision UTC (e.g. 2026-04-20T00:00:00Z), got {s:?}"
                );
            }
        }

        // Build FindFilter with trimmed values
        let filter = FindFilter {
            wing: args.wing.map(|w| w.trim.to_string),
            category: args.category.map(|c| c.trim.to_string),
            room: args.room.map(|r| r.trim.to_string),
            hall: args.hall.map(|h| h.trim.to_string),
            author: args.author.map(|a| a.trim.to_lowercase),
            since: args.since,
            until: args.until,
            exclude_superseded_before: if args.include_superseded {
                None
            } else {
                Some(now_rfc3339)
            },
            ..FindFilter::default
        };

        // Enumerate matches via scroll, capped at MAX_FILTER_DELETE + 1
        const SCROLL_PAGE_SIZE: usize = 256;
        let mut all_matches = Vec::new;
        let mut offset = None;
        loop {
            let (page, next_offset) = self
                .qdrant
                .scroll(SCROLL_PAGE_SIZE, offset, &filter, false)
                .await?;
            for point in page {
                all_matches.push(point);
                if all_matches.len > MAX_FILTER_DELETE {
                    // Stop collecting once we're sure there are too many
                    break;
                }
            }
            if all_matches.len > MAX_FILTER_DELETE {
                break;
            }
            if let Some(next) = next_offset {
                offset = Some(next);
            } else {
                break;
            }
        }

        let matched_count = all_matches.len as u64;
        if matched_count > MAX_FILTER_DELETE as u64 {
            anyhow::bail!(
                "filter matches {matched_count}+ points (max {MAX_FILTER_DELETE} per call). Split the filter (e.g. add a `since`/`until` window) or use the Qdrant dashboard."
            );
        }

        // Compute per-wing and per-hall breakdowns
        let mut breakdown_by_wing: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new;
        let mut breakdown_by_hall: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new;
        for point in &all_matches {
            *breakdown_by_wing.entry(point.wing.clone).or_insert(0) += 1;
            *breakdown_by_hall.entry(point.hall.clone).or_insert(0) += 1;
        }

        // Sample: first 10 points
        let sample: Vec<DeleteByFilterSample> = all_matches
            .iter
            .take(10)
            .map(|point| DeleteByFilterSample {
                id: point.id,
                wing: point.wing.clone,
                room: point.room.clone,
                hall: point.hall.clone,
                text_preview: preview(&point.text),
            })
            .collect;

        if args.dry_run {
            // Dry run: no deletion, no WAL logging
            return Ok(DeleteByFilterResult {
                dry_run: true,
                matched_count,
                deleted_count: 0,
                sample,
                breakdown_by_wing,
                breakdown_by_hall,
                reason: args.reason,
            });
        }

        // Real delete: require expected_count and validate it matches
        let expected = args.expected_count.ok_or_else(|| {
            anyhow::anyhow!(
                "expected_count is required on a non-dry-run delete; first call with dry_run:true to learn the matched count, then pass that count here"
            )
        })?;

        if expected != matched_count {
            anyhow::bail!(
                "filter matches {matched_count} points, but expected_count was {expected}; refusing to delete. Re-run with dry_run:true to recount."
            );
        }

        // WAL-log each point before deleting. Strict: the WAL is the only
        // audit trail, so an unloggable delete is refused before any removal.
        for point in &all_matches {
            self.wal
                .log_strict(
                    "palace_delete_by_filter",
                    &json!({
                        "id": point.id,
                        "wing": point.wing,
                        "room": point.room,
                        "hall": point.hall,
                        "category": point.category,
                        "text_preview": preview(&point.text),
                        "session": point.session,
                        "reason": args.reason,
                    }),
                )
                .context("WAL append failed — refusing to delete without an audit trail")?;
        }

        // Delete the exact IDs we enumerated and WAL-logged — NOT a re-run of
        // the filter. Deleting by filter again would race against points
        // stored between the scroll above and the delete, destroying them
        // without a WAL entry.
        let ids: Vec<u64> = all_matches.iter.map(|p| p.id).collect;
        self.qdrant.delete(&ids).await?;

        Ok(DeleteByFilterResult {
            dry_run: false,
            matched_count,
            deleted_count: matched_count,
            sample: Vec::new,
            breakdown_by_wing,
            breakdown_by_hall,
            reason: args.reason,
        })
    }

    async fn do_retag(&self, args: RetagArgs) -> anyhow::Result<RetagResult> {
        if args.reason.trim.is_empty {
            anyhow::bail!("reason is empty — say why this re-filing is happening");
        }

        // Filter: at least one constraint, or this would retag the whole palace.
        if args.wing.is_none
            && args.room.is_none
            && args.hall.is_none
            && args.category.is_none
            && args.author.is_none
        {
            anyhow::bail!(
                "filter is empty — at least one of wing/room/hall/category/author must be set"
            );
        }

        // What to change: at least one set_* field, each tag-validated.
        let mut set: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new;
        if let Some(w) = &args.set_wing {
            set.insert("wing".to_string, validate_tag("set_wing", w)?);
        }
        if let Some(r) = &args.set_room {
            set.insert("room".to_string, validate_tag("set_room", r)?);
        }
        if let Some(h) = &args.set_hall {
            set.insert("hall".to_string, validate_tag("set_hall", h)?);
        }
        if let Some(c) = &args.set_category {
            set.insert("category".to_string, validate_tag("set_category", c)?);
        }
        if set.is_empty {
            anyhow::bail!(
                "nothing to set — at least one of set_wing/set_room/set_hall/set_category must be set"
            );
        }

        let limit = args.limit.unwrap_or(DEFAULT_RETAG_LIMIT);
        if limit > MAX_RETAG_LIMIT {
            anyhow::bail!("limit {limit} exceeds the max of {MAX_RETAG_LIMIT}");
        }

        // Build the filter. No `exclude_superseded_before`: a retag applies to
        // current AND superseded points, so history moves with the rest.
        let filter = FindFilter {
            wing: args.wing.as_ref.map(|w| w.trim.to_string),
            category: args.category.as_ref.map(|c| c.trim.to_string),
            room: args.room.as_ref.map(|r| r.trim.to_string),
            hall: args.hall.as_ref.map(|h| h.trim.to_string),
            author: args.author.as_ref.map(|a| a.trim.to_lowercase),
            ..FindFilter::default
        };

        // Enumerate matches via scroll, capped at `limit` + 1.
        let mut all_matches = Vec::new;
        let mut offset = None;
        loop {
            let (page, next_offset) = self
                .qdrant
                .scroll(RETAG_BATCH_SIZE, offset, &filter, false)
                .await?;
            for point in page {
                all_matches.push(point);
                if all_matches.len as u64 > limit {
                    break;
                }
            }
            if all_matches.len as u64 > limit {
                break;
            }
            if let Some(next) = next_offset {
                offset = Some(next);
            } else {
                break;
            }
        }

        let matched = all_matches.len as u64;
        if matched > limit {
            anyhow::bail!(
                "filter matches {matched}+ points (max {limit} per call). Narrow the filter (wing/room/hall/category/author), or raise `limit` (max {MAX_RETAG_LIMIT})."
            );
        }

        if args.dry_run {
            let sample: Vec<RetagSample> = all_matches
                .iter
                .take(10)
                .map(|p| RetagSample {
                    id: p.id,
                    wing: p.wing.clone,
                    room: p.room.clone,
                    hall: p.hall.clone,
                    category: p.category.clone,
                })
                .collect;
            return Ok(RetagResult {
                dry_run: true,
                matched,
                sample: Some(sample),
                would_set: Some(set),
                updated: None,
                batches: None,
                set: None,
                reason: args.reason,
            });
        }

        // Real run: WAL-log each batch (with the previous values of every
        // point in it) BEFORE touching Qdrant, then set_payload_many the new
        // fields. Strict WAL: no audit trail means no write, same rule as
        // palace_delete / palace_delete_by_filter.
        let now = now_rfc3339;
        let mut fields_map = serde_json::Map::new;
        for (k, v) in &set {
            fields_map.insert(k.clone, json!(v));
        }
        fields_map.insert("updated_at".to_string, json!(now));
        let fields = serde_json::Value::Object(fields_map);

        let filter_summary = json!({
            "wing": filter.wing,
            "category": filter.category,
            "room": filter.room,
            "hall": filter.hall,
            "author": filter.author,
        });

        let mut updated: u64 = 0;
        let mut batches: u32 = 0;
        for chunk in all_matches.chunks(RETAG_BATCH_SIZE) {
            let ids: Vec<u64> = chunk.iter.map(|p| p.id).collect;
            let previous: Vec<serde_json::Value> = chunk
                .iter
                .map(|p| {
                    json!({
                        "id": p.id,
                        "wing": p.wing,
                        "room": p.room,
                        "hall": p.hall,
                        "category": p.category,
                    })
                })
                .collect;

            self.wal
                .log_strict(
                    "palace_retag",
                    &json!({
                        "reason": args.reason,
                        "filter": filter_summary,
                        "set": set,
                        "ids": ids,
                        "previous": previous,
                    }),
                )
                .context("WAL append failed — refusing to retag without an audit trail")?;

            let items: Vec<(u64, serde_json::Value)> =
                ids.iter.map(|id| (*id, fields.clone)).collect;
            self.qdrant.set_payload_many(&items).await?;

            updated += chunk.len as u64;
            batches += 1;
        }

        Ok(RetagResult {
            dry_run: false,
            matched,
            sample: None,
            would_set: None,
            updated: Some(updated),
            batches: Some(batches),
            set: Some(set),
            reason: args.reason,
        })
    }

    async fn do_recall(&self, args: RecallArgs) -> anyhow::Result<Vec<Memory>> {
        if args.ids.len > MAX_RECALL_IDS {
            anyhow::bail!("too many ids: {} (max {MAX_RECALL_IDS})", args.ids.len);
        }
        self.qdrant.retrieve(args.ids).await
    }

    pub(crate) async fn do_status(&self) -> anyhow::Result<serde_json::Value> {
        let total = self.qdrant.count(&FindFilter::default).await?;
        let wings = self.qdrant.facet("wing").await?;
        let halls = self.qdrant.facet("hall").await?;
        let categories = self.qdrant.facet("category").await?;
        Ok(json!({
            "collection": self.qdrant.collection,
            "total": total,
            "wings": facet_map(&wings),
            "halls": facet_map(&halls),
            "categories": facet_map(&categories),
        }))
    }

    async fn do_taxonomy(&self, args: TaxonomyArgs) -> anyhow::Result<serde_json::Value> {
        let wings = self.qdrant.facet("wing").await?;
        let rooms = self.qdrant.facet("room").await?;
        let halls = self.qdrant.facet("hall").await?;
        let categories = self.qdrant.facet("category").await?;
        let authors = self.qdrant.facet("author").await?;
        let mut out = json!({
            "wings": facet_map(&wings),
            "rooms": facet_map(&rooms),
            "halls": facet_map(&halls),
            "categories": facet_map(&categories),
            "authors": facet_map(&authors),
        });
        if args.with_last_write.unwrap_or(false) {
            out["rooms_last_write"] = self.rooms_last_write(&rooms).await?;
        }
        Ok(out)
    }

    /// room → newest `timestamp` among current memories; 8 Qdrant scrolls in flight.
    async fn rooms_last_write(&self, rooms: &[(String, u64)]) -> anyhow::Result<serde_json::Value> {
        let now = now_rfc3339;
        let mut out = serde_json::Map::new;
        for chunk in rooms.chunks(8) {
            let mut set = tokio::task::JoinSet::new;
            for (room, _) in chunk {
                let q = self.qdrant.clone;
                let filter = FindFilter {
                    room: Some(room.clone),
                    exclude_superseded_before: Some(now.clone),
                    ..Default::default
                };
                let room = room.clone;
                set.spawn(async move {
                    let top = q.scroll_ordered(&filter, 1, "timestamp", true).await;
                    (room, top)
                });
            }
            while let Some(r) = set.join_next.await {
                let (room, top) = r?;
                if let Some(p) = top?.into_iter.next {
                    out.insert(room, p.timestamp.into);
                }
            }
        }
        Ok(serde_json::Value::Object(out))
    }

    pub(crate) async fn do_browse(
        &self,
        args: BrowseArgs,
    ) -> anyhow::Result<Vec<serde_json::Value>> {
        for (name, val) in [("since", &args.since), ("until", &args.until)] {
            if let Some(s) = val
                && crate::util::parse_rfc3339(s).is_none
            {
                anyhow::bail!(
                    "{name} must be RFC3339 second-precision UTC (e.g. 2026-04-20T00:00:00Z), got {s:?}"
                );
            }
        }
        let time_field = match args.time_field.as_deref {
            None | Some("timestamp") => "timestamp",
            Some("event_time") => "event_time",
            Some(other) => {
                anyhow::bail!("time_field must be \"timestamp\" or \"event_time\", got {other:?}")
            }
        };
        let desc = match args.order.as_deref {
            None | Some("newest") => true,
            Some("oldest") => false,
            Some(other) => anyhow::bail!("order must be \"newest\" or \"oldest\", got {other:?}"),
        };
        let limit = args.limit.unwrap_or(20).clamp(1, 100) as usize;
        let filter = FindFilter {
            wing: args.wing.map(|w| w.trim.to_string),
            category: args.category.map(|c| c.trim.to_string),
            room: args.room.map(|r| r.trim.to_string),
            hall: args.hall.map(|h| h.trim.to_string),
            author: args.author.map(|a| a.trim.to_lowercase),
            version: None,
            since: args.since,
            until: args.until,
            exclude_superseded_before: if args.include_superseded.unwrap_or(false) {
                None
            } else {
                Some(now_rfc3339)
            },
            time_field: time_field.to_string,
            wing_any: validate_filter_list("wing_any", args.wing_any.unwrap_or_default)?,
            category_any: validate_filter_list(
                "category_any",
                args.category_any.unwrap_or_default,
            )?,
            room_any: validate_filter_list("room_any", args.room_any.unwrap_or_default)?,
            hall_any: validate_filter_list("hall_any", args.hall_any.unwrap_or_default)?,
            exclude_wing: validate_filter_list(
                "exclude_wing",
                args.exclude_wing.unwrap_or_default,
            )?,
            exclude_category: validate_filter_list(
                "exclude_category",
                args.exclude_category.unwrap_or_default,
            )?,
            exclude_room: validate_filter_list(
                "exclude_room",
                args.exclude_room.unwrap_or_default,
            )?,
            exclude_hall: validate_filter_list(
                "exclude_hall",
                args.exclude_hall.unwrap_or_default,
            )?,
        };
        let full = args.full.unwrap_or(false);
        let points = self
            .qdrant
            .scroll_ordered(&filter, limit, time_field, desc)
            .await?;
        Ok(points
            .into_iter
            .map(|p| {
                let mut v = json!({
                    "id": p.id,
                    "timestamp": p.timestamp,
                    "wing": p.wing,
                    "room": p.room,
                    "hall": p.hall,
                    "category": p.category,
                });
                if let Some(e) = p.event_time {
                    v["event_time"] = e.into;
                }
                if let Some(by) = p.superseded_by {
                    v["superseded_by"] = by.into;
                }
                match p.text.char_indices.nth(BROWSE_PREVIEW_CHARS) {
                    Some((cut, _)) if !full => {
                        v["text"] = format!("{}…", &p.text[..cut]).into;
                        v["truncated"] = true.into;
                    }
                    _ => v["text"] = p.text.into,
                }
                v
            })
            .collect)
    }

    async fn do_check_duplicate(
        &self,
        args: CheckDuplicateArgs,
    ) -> anyhow::Result<serde_json::Value> {
        let vec = self.embedder.embed(&args.text).await?;
        let hits = self.qdrant.search(vec, 1, &dedup_filter).await?;
        let top = hits.into_iter.next;
        let is_duplicate = top
            .as_ref
            .and_then(|m| m.score)
            .map(|s| s >= DUPLICATE_THRESHOLD)
            .unwrap_or(false);
        Ok(json!({
            "is_duplicate": is_duplicate,
            "threshold": DUPLICATE_THRESHOLD,
            "closest": top,
        }))
    }

    async fn do_gain(&self, args: GainArgs) -> anyhow::Result<serde_json::Value> {
        let since = match args.since.as_deref {
            None => None,
            Some(s) => {
                let secs = crate::util::parse_rfc3339(s).ok_or_else(|| {
                    anyhow::anyhow!("since must be RFC3339 second-precision UTC, got {s:?}")
                })?;
                Some(
                    chrono::DateTime::<chrono::Utc>::from_timestamp(secs, 0)
                        .ok_or_else(|| anyhow::anyhow!("since out of range"))?,
                )
            }
        };
        let summary = self.tracker.summary(since)?;
        let mut value = serde_json::to_value(&summary)?;
        if args.include_text.unwrap_or(false)
            && let Some(obj) = value.as_object_mut
        {
            obj.insert(
                "text".into,
                serde_json::Value::String(mcp_gain::render_text(&summary, &baselines::header)),
            );
        }
        Ok(value)
    }
}

#[derive(Debug, Serialize)]
struct SupersedeResult {
    id: u64,
    text: String,
    wing: String,
    room: String,
    hall: String,
    timestamp: String,
    supersedes: Vec<u64>,
    reason: String,
    /// Per-old-point result of the payload patch. If any `ok: false` entries,
    /// the caller can retry `palace_supersede` with that smaller supersedes
    /// list — the new point is already created, so the retry is cheap.
    marked: Vec<SupersededEntry>,
}

#[derive(Debug, Serialize)]
struct SupersededEntry {
    id: u64,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct DeleteByFilterResult {
    dry_run: bool,
    matched_count: u64,
    deleted_count: u64,
    sample: Vec<DeleteByFilterSample>,
    breakdown_by_wing: std::collections::HashMap<String, u32>,
    breakdown_by_hall: std::collections::HashMap<String, u32>,
    reason: String,
}

#[derive(Debug, Serialize)]
struct DeleteByFilterSample {
    id: u64,
    wing: String,
    room: String,
    hall: String,
    text_preview: String,
}

#[derive(Debug, Serialize)]
struct RetagSample {
    id: u64,
    wing: String,
    room: String,
    hall: String,
    category: String,
}

#[derive(Debug, Serialize)]
struct RetagResult {
    dry_run: bool,
    matched: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample: Option<Vec<RetagSample>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    would_set: Option<std::collections::BTreeMap<String, String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    updated: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    batches: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    set: Option<std::collections::BTreeMap<String, String>>,
    reason: String,
}

#[derive(Debug, Serialize)]
struct DeleteResult {
    deleted: Vec<DeleteEntry>,
    counts: DeleteCounts,
    reason: String,
}

#[derive(Debug, Serialize, Default)]
struct DeleteCounts {
    deleted: u32,
    missing: u32,
    failed: u32,
}

#[derive(Debug, Serialize)]
struct DeleteEntry {
    id: u64,
    ok: bool,
    #[serde(skip_serializing_if = "is_false")]
    missing: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text_preview: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

// `router = self.tool_router`: the macro's default is `Self::tool_router`, a
// fresh FULL router per call, which would ignore the image tools that `new`
// removes when PALAZZO_VISION is off.
#[tool_handler(router = self.tool_router)]
impl ServerHandler for Palace {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder.enable_tools.build,
        )
        .with_server_info(Implementation::from_build_env)
        .with_protocol_version(ProtocolVersion::V_2025_11_25)
        .with_instructions(
            "palazzo — a memory palace over MCP. \
             Every memory is filed under four free-text labels — category, wing, room, hall — \
             organise them however suits you. Conventionally wing is one of projects/infrastructure/personal/career/vibe \
             and hall is one of facts/events/decisions/discoveries/preferences, but any value is accepted. \
             Tools: palace_store, palace_store_batch, palace_find, palace_browse, palace_recall, palace_status, palace_taxonomy, palace_check_duplicate, palace_supersede, palace_delete, palace_delete_by_filter, palace_retag, palace_gain. \
             Hard-delete via palace_delete is reserved for known IDs (PII scrubs / garbage / mistakes); for filter-based mass deletion use palace_delete_by_filter with dry_run:true first to learn the count. For fact corrections that should leave a visible audit trail, prefer palace_supersede. \
             To re-file memories into a different wing/room/hall/category without touching their text or vector, use palace_retag — payload-only and reversible from the WAL; dry_run:true first. \
             For bulk migrations of pre-existing data (>~10K tokens of payload), prefer the sibling REST endpoint POST /ingest on the same host:port \
             (Content-Type: application/x-ndjson, body = JSONL of palace_store items). Invoke via Bash(curl --data-binary @file) — the bytes flow through curl's body and never enter the MCP transcript, \
             unlike palace_store_batch tool args which do. Same backend (embed, dedup, WAL, upsert), zero context cost for the payload. \
             For exporting the palace (backups, migration, filtered slices), the sibling GET /export streams the collection as NDJSON — one point per line, optional 768-dim vector and the same filter knobs as palace_find (wing/category/room/hall/since/until/include_superseded). Curl the URL straight to a file; bytes never enter the MCP transcript. \
             When image memories are enabled (PALAZZO_VISION=1), palace_store_image / palace_find_images / palace_delete_images manage a SEPARATE image collection searched by text description; bulk image uploads go through POST /images (NDJSON, max 16 per request) with curl, not tool args. \
             Error handling: if any tool call returns 'Session not found', the MCP session was reset (server restarted). \
             Retry the exact same call once — the client will re-establish the session automatically and the retry will succeed.".to_string,
        )
    }
}

/// Highest ID handed out by this process. `new_id` advances it atomically so
/// concurrent calls (parallel MCP sessions, a store landing inside a batch)
/// can never mint the same ID — a collision would silently overwrite the
/// earlier point on upsert.
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pull the attributed author (if any) out of the request context. rmcp injects
/// the HTTP `Parts` into the request extensions; the auth middleware put an
/// `AuthIdentity` inside `Parts.extensions`. Absent (None) for stdio transport
/// and for unauthenticated requests — so this is always optional.
fn author_from(ext: &rmcp::model::Extensions) -> Option<String> {
    ext.get::<axum::http::request::Parts>
        .and_then(|p| p.extensions.get::<crate::auth::AuthIdentity>)
        .map(|a| a.0.clone)
}

pub(crate) fn new_id -> u64 {
    use std::sync::atomic::Ordering;
    // Unix millis, guaranteed above the 1_000_000_000 floor.
    let millis = SystemTime::now
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis)
        .unwrap_or(0) as u64;
    let floor = millis.max(1_000_000_000);
    let prev = NEXT_ID
        .try_update(Ordering::AcqRel, Ordering::Acquire, |p| {
            Some(p.saturating_add(1).max(floor))
        })
        .expect("try_update closure always returns Some");
    prev.saturating_add(1).max(floor)
}

#[derive(Debug, Clone)]
enum DedupStatus {
    Fresh,
    Duplicate {
        of: u64,
        score: Option<f32>,
        text: String,
        wing: String,
        room: String,
        hall: String,
        timestamp: String,
    },
}

#[derive(Debug, Default, Serialize)]
pub(crate) struct BatchCounts {
    /// Items newly written to Qdrant.
    pub stored: u32,
    /// Duplicate items returned with the existing point's ID.
    pub duplicates_returned: u32,
    /// Duplicate items that the caller asked to skip silently.
    pub skipped_duplicates: u32,
    /// Items that failed validation, embedding, or upsert.
    pub failed: u32,
}

#[derive(Debug, Serialize)]
pub(crate) struct BatchStoreEntry {
    pub index: u32,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_of: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wing: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub room: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hall: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct BatchStoreResult {
    pub items: Vec<BatchStoreEntry>,
    pub counts: BatchCounts,
}

fn facet_map(items: &[(String, u64)]) -> serde_json::Value {
    let mut m = serde_json::Map::with_capacity(items.len);
    for (k, v) in items {
        m.insert(k.clone, json!(v));
    }
    serde_json::Value::Object(m)
}

/// Validate a free-text taxonomy field (category / wing / room / hall). Trims
/// surrounding whitespace, rejects empty / whitespace-only values and tags over
/// `MAX_TAG_BYTES`. Returns the trimmed string to store, so " facts " and
/// "facts" never silently split into two distinct tags.
pub(crate) fn validate_tag(field: &str, value: &str) -> anyhow::Result<String> {
    let trimmed = value.trim;
    if trimmed.is_empty {
        anyhow::bail!("{field} is empty");
    }
    if trimmed.len > MAX_TAG_BYTES {
        anyhow::bail!(
            "{field} too long: {} bytes (max {MAX_TAG_BYTES})",
            trimmed.len
        );
    }
    Ok(trimmed.to_string)
}

/// Validate all four taxonomy tags of a batch item, plus its optional
/// `event_time`, up-front so a doomed item fails before the batch reaches
/// the embedder.
fn validate_item_tags(item: &StoreBatchItem) -> anyhow::Result<> {
    validate_tag("category", &item.category)?;
    validate_tag("wing", &item.wing)?;
    validate_tag("room", &item.room)?;
    validate_tag("hall", &item.hall)?;
    validate_event_time(&item.event_time)?;
    Ok()
}

/// Validate an optional `event_time` — RFC3339 second-precision UTC, same
/// shape and error style as `since`/`until`. `None` is always valid; there is
/// no backfill, so a caller with no meaningful original time just omits it.
fn validate_event_time(event_time: &Option<String>) -> anyhow::Result<> {
    if let Some(et) = event_time
        && crate::util::parse_rfc3339(et).is_none
    {
        anyhow::bail!(
            "event_time must be RFC3339 second-precision UTC (e.g. 2026-04-20T00:00:00Z), got {et:?}"
        );
    }
    Ok()
}

/// Re-rank `hits` in place by `score * exp(-age_days / half_life)` (clamping
/// score at 0 first so decay can't *boost* a negative cosine toward 0), then
/// sort descending by the resulting score. No-op when `half_life_days` is
/// `None`. Shared by `ranked_search`'s main pass and `excluded_counts`'
/// excluded-scope re-run, so the two scores are on the same scale when the
/// latter compares against the former's threshold.
fn apply_recency_decay(hits: &mut [Memory], half_life_days: Option<f64>, time_field: &str) {
    let Some(hl) = half_life_days else { return };
    let now_secs = std::time::SystemTime::now
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs as i64)
        .unwrap_or(0);
    let half_life_secs = hl * 86_400.0;
    for m in hits.iter_mut {
        // Pick the field the recency rerank should read. Under the default
        // "timestamp" this is always present (unchanged behavior); under
        // "event_time" a point with none set gets no recency boost — its raw
        // cosine score is left untouched.
        let ts_str: Option<&str> = if time_field == "event_time" {
            m.event_time.as_deref
        } else {
            Some(m.timestamp.as_str)
        };
        let Some(ts_str) = ts_str else {
            continue;
        };
        let ts = crate::util::parse_rfc3339(ts_str).unwrap_or(now_secs);
        let age = (now_secs - ts).max(0) as f64;
        let decay = (-age / half_life_secs).exp as f32;
        if let Some(s) = m.score.as_mut {
            *s = s.max(0.0) * decay;
        }
    }
    hits.sort_by(|a, b| {
        b.score
            .unwrap_or(0.0)
            .partial_cmp(&a.score.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

fn preview(s: &str) -> String {
    const MAX: usize = 120;
    if s.chars.count <= MAX {
        return s.to_string;
    }
    let truncated: String = s.chars.take(MAX).collect;
    format!("{truncated}…")
}

#[cfg(test)]
mod tests {
    /// Tool-contract snapshot: name → sha256 of each tool's full `tools/list`
    /// entry (description, input schema, annotations). Some MCP clients pin
    /// approved tools by that digest and refuse a tool whose contract changed
    /// until an admin re-runs discovery, so a change must never ship silently.
    /// On mismatch: regenerate with `PALAZZO_UPDATE_TOOL_CONTRACTS=1 cargo test
    /// tool_contracts` and add a "Tool contracts changed: …" line to CHANGELOG.
    #[test]
    fn tool_contracts_are_unchanged {
        use sha2::{Digest, Sha256};
        let tools = Palace::tool_router.list_all;
        let mut current = std::collections::BTreeMap::new;
        for t in tools {
            if IMAGE_TOOLS.contains(&t.name.as_ref) {
                continue; // only served with PALAZZO_VISION=1
            }
            let v = serde_json::to_value(&t).unwrap; // BTreeMap keys: canonical order
            let digest = Sha256::digest(serde_json::to_vec(&v).unwrap);
            let hex: String = digest.iter.map(|b| format!("{b:02x}")).collect;
            current.insert(t.name.to_string, hex);
        }
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/docs/tool-contracts.json");
        let rendered = serde_json::to_string_pretty(&current).unwrap + "\n";
        if std::env::var("PALAZZO_UPDATE_TOOL_CONTRACTS").is_ok {
            std::fs::write(path, &rendered).unwrap;
            return;
        }
        let stored = std::fs::read_to_string(path).unwrap_or_default;
        assert_eq!(
            stored, rendered,
            "tool contracts changed: regenerate docs/tool-contracts.json \
             (PALAZZO_UPDATE_TOOL_CONTRACTS=1 cargo test tool_contracts) and note \
             the changed tools in CHANGELOG (clients pinning tool digests must re-run discovery)"
        );
    }

    #[test]
    fn disabled_tools_are_removed {
        assert_eq!(
            disabled_tools_from(" palace_delete, ,palace_delete_by_filter "),
            vec![
                "palace_delete".to_string,
                "palace_delete_by_filter".to_string
            ]
        );
        let mut r = Palace::tool_router;
        remove_disabled_tools(
            &mut r,
            &disabled_tools_from("palace_delete,palace_delete_by_filter,not_a_tool"),
        );
        assert!(!r.has_route("palace_delete") && !r.has_route("palace_delete_by_filter"));
        assert!(r.has_route("palace_find") && r.has_route("palace_store"));
    }

    use super::*;
    use crate::testmock::MockQdrant;
    use std::path::PathBuf;

    // ---------- helpers ----------

    fn test_palace(url: &str, wal_path: Option<PathBuf>) -> Palace {
        let tracker = Tracker::new(
            // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
            std::env::temp_dir.join(format!("palazzo-test-usage-{}.jsonl", std::process::id)),
            false,
            crate::baselines::BASELINES,
        );
        Palace::new(
            Embedder::fake,
            Qdrant::new(url, "test"),
            Wal::with_path(wal_path),
            tracker,
        )
    }

    fn temp_wal(tag: &str) -> PathBuf {
        // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
        let p = std::env::temp_dir.join(format!(
            "palazzo-mcp-test-wal-{tag}-{}.jsonl",
            std::process::id
        ));
        let _ = std::fs::remove_file(&p);
        p
    }

    fn payload_json(text: &str) -> serde_json::Value {
        json!({
            "category": "technical", "wing": "projects", "room": "palazzo",
            "hall": "facts", "text": text, "timestamp": "2026-04-20T00:00:00Z",
        })
    }

    fn delete_args(ids: Vec<u64>) -> DeleteArgs {
        DeleteArgs {
            ids,
            reason: "test cleanup".into,
            confirm: true,
        }
    }

    fn dbf_args -> DeleteByFilterArgs {
        DeleteByFilterArgs {
            wing: None,
            category: None,
            room: Some("palazzo".into),
            hall: None,
            author: None,
            since: None,
            until: None,
            include_superseded: false,
            reason: "test cleanup".into,
            confirm: true,
            dry_run: false,
            expected_count: None,
        }
    }

    fn retag_args -> RetagArgs {
        RetagArgs {
            wing: None,
            room: Some("palazzo".into),
            hall: None,
            category: None,
            author: None,
            set_wing: None,
            set_room: None,
            set_hall: Some("archive".into),
            set_category: None,
            reason: "test retag".into,
            dry_run: false,
            limit: None,
        }
    }

    fn store_args(text: &str) -> StoreArgs {
        StoreArgs {
            text: text.into,
            category: "technical".into,
            wing: "projects".into,
            room: "palazzo".into,
            hall: "facts".into,
            session: None,
            source_file: None,
            event_time: None,
        }
    }

    fn find_args(query: &str) -> FindArgs {
        FindArgs {
            query: query.into,
            limit: None,
            wing: None,
            category: None,
            room: None,
            hall: None,
            author: None,
            version: None,
            keywords: None,
            wing_any: None,
            category_any: None,
            room_any: None,
            hall_any: None,
            exclude_wing: None,
            exclude_category: None,
            exclude_room: None,
            exclude_hall: None,
            hybrid: None,
            since: None,
            until: None,
            time_field: None,
            recency_half_life_days: None,
            include_superseded: None,
            widen_on_miss: None,
            min_score: None,
            format: None,
        }
    }

    // ---------- pure helpers ----------

    #[test]
    fn extract_keywords_picks_digit_underscore_and_allcaps_tokens {
        let kws = extract_keywords(
            "le traitement TraiRepoRess plante avec ORA-01438 sur la table INDI_INDIVI du batch BZARC001",
        );
        assert!(kws.contains(&"ORA-01438".to_string), "{kws:?}");
        assert!(kws.contains(&"INDI_INDIVI".to_string), "{kws:?}");
        assert!(kws.contains(&"BZARC001".to_string), "{kws:?}");
        // ordinary / mixed-case words are left alone.
        assert!(!kws.contains(&"traitement".to_string), "{kws:?}");
        assert!(!kws.contains(&"plante".to_string), "{kws:?}");
        assert!(!kws.contains(&"TraiRepoRess".to_string), "{kws:?}");
    }

    #[test]
    fn extract_keywords_picks_quoted_phrases_and_allcaps_words {
        let kws = extract_keywords("recherche \"phonétique\" et support NASA");
        assert!(kws.contains(&"phonétique".to_string), "{kws:?}");
        assert!(kws.contains(&"NASA".to_string), "{kws:?}");
    }

    #[test]
    fn extract_keywords_ignores_ordinary_query {
        assert_eq!(
            extract_keywords("comment ça marche aujourd'hui"),
            Vec::<String>::new
        );
    }

    #[test]
    fn extract_keywords_caps_at_eight_and_dedupes {
        let query = "AAAA BBBB CCCC DDDD EEEE FFFF GGGG HHHH IIII AAAA";
        let kws = extract_keywords(query);
        assert_eq!(kws.len, MAX_KEYWORDS);
        assert_eq!(kws.iter.filter(|k| *k == "AAAA").count, 1);
    }

    #[test]
    fn validate_keywords_trims_and_enforces_caps {
        assert_eq!(
            validate_keywords(vec![" ORA-01438 ".into]).unwrap,
            vec!["ORA-01438".to_string]
        );
        assert!(validate_keywords(vec!["".to_string]).is_err);
        assert!(validate_keywords(vec!["x".repeat(65)]).is_err);
        assert!(validate_keywords((0..9).map(|i| i.to_string).collect).is_err);
        assert!(validate_keywords(Vec::new).unwrap.is_empty);
    }

    #[test]
    fn image_tools_only_when_images_attached {
        let p = test_palace("http://127.0.0.1:9", None);
        for name in IMAGE_TOOLS {
            assert!(!p.tool_router.has_route(name), "{name} must be hidden");
        }
        assert!(p.tool_router.has_route("palace_find"));
        #[cfg(feature = "fastembed")]
        {
            let ip = crate::images::ImagePalace::new(
                crate::vision::VisionEmbedder::new,
                p.embedder_arc,
                Qdrant::new("http://127.0.0.1:9", "test-images"),
                p.wal_arc,
            );
            let p = p.with_images(ip);
            for name in IMAGE_TOOLS {
                assert!(p.tool_router.has_route(name), "{name} must be served");
            }
        }
    }

    #[test]
    fn new_id_strictly_increases {
        let mut prev = 0;
        for _ in 0..10_000 {
            let id = new_id;
            assert!(id > prev, "id {id} not above previous {prev}");
            assert!(id >= 1_000_000_000);
            prev = id;
        }
    }

    #[test]
    fn new_id_unique_across_threads {
        let handles: Vec<_> = (0..8)
            .map(|_| std::thread::spawn(|| (0..1_000).map(|_| new_id).collect::<Vec<u64>>))
            .collect;
        let mut all: Vec<u64> = handles
            .into_iter
            .flat_map(|h| h.join.unwrap)
            .collect;
        let n = all.len;
        all.sort_unstable;
        all.dedup;
        assert_eq!(all.len, n, "duplicate IDs minted under concurrency");
    }

    #[test]
    fn validate_tag_trims_and_bounds {
        assert_eq!(validate_tag("wing", "  facts  ").unwrap, "facts");
        assert!(validate_tag("wing", "   ").is_err);
        assert!(validate_tag("wing", "").is_err);
        assert!(validate_tag("wing", &"x".repeat(MAX_TAG_BYTES + 1)).is_err);
        assert_eq!(
            validate_tag("wing", &"x".repeat(MAX_TAG_BYTES)).unwrap,
            "x".repeat(MAX_TAG_BYTES)
        );
    }

    #[test]
    fn preview_truncates_on_char_boundary {
        assert_eq!(preview("short"), "short");
        let long = "é".repeat(200);
        let p = preview(&long);
        assert_eq!(p.chars.count, 121); // 120 + ellipsis
        assert!(p.ends_with('…'));
    }

    #[test]
    fn dedup_filter_excludes_superseded {
        let f = dedup_filter;
        assert!(f.exclude_superseded_before.is_some);
    }

    // ---------- palace_delete ----------

    #[tokio::test]
    async fn delete_requires_confirm_and_reason_and_ids {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_delete(DeleteArgs {
                confirm: false,
                ..delete_args(vec![1])
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("confirm"), "{err:#}");

        let err = p
            .do_delete(DeleteArgs {
                reason: "  ".into,
                ..delete_args(vec![1])
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("reason"), "{err:#}");

        let err = p.do_delete(delete_args(vec![])).await.unwrap_err;
        assert!(err.to_string.contains("nothing to delete"), "{err:#}");

        let err = p
            .do_delete(delete_args((0..=MAX_DELETE_IDS as u64).collect))
            .await
            .unwrap_err;
        assert!(err.to_string.contains("too many"), "{err:#}");
    }

    #[tokio::test]
    async fn delete_happy_path_wal_logs_then_deletes {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points",
            json!({"result": [
                {"id": 1, "payload": payload_json("one")},
                {"id": 2, "payload": payload_json("two")},
            ]}),
        );
        let wal_path = temp_wal("delete-happy");
        let p = test_palace(&mock.url, Some(wal_path.clone));

        let res = p.do_delete(delete_args(vec![1, 2, 3])).await.unwrap;
        assert_eq!(res.counts.deleted, 2);
        assert_eq!(res.counts.missing, 1);
        assert_eq!(res.counts.failed, 0);

        // Qdrant got one delete call with all three IDs.
        let deletes = mock.requests_for("POST /points/delete");
        assert_eq!(deletes.len, 1);
        assert_eq!(deletes[0]["points"], json!([1, 2, 3]));

        // WAL has exactly the two existing points, logged with the reason.
        let wal = std::fs::read_to_string(&wal_path).unwrap;
        let lines: Vec<serde_json::Value> = wal
            .lines
            .map(|l| serde_json::from_str(l).unwrap)
            .collect;
        assert_eq!(lines.len, 2);
        assert_eq!(lines[0]["operation"], "palace_delete");
        assert_eq!(lines[0]["params"]["reason"], "test cleanup");
        let _ = std::fs::remove_file(&wal_path);
    }

    #[tokio::test]
    async fn delete_aborts_before_qdrant_when_wal_unconfigured {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points",
            json!({"result": [{"id": 1, "payload": payload_json("one")}]}),
        );
        let p = test_palace(&mock.url, None); // no WAL → strict log must fail

        let err = p.do_delete(delete_args(vec![1])).await.unwrap_err;
        assert!(err.to_string.contains("audit trail"), "{err:#}");
        // The delete call never reached Qdrant.
        assert!(mock.requests_for("POST /points/delete").is_empty);
    }

    #[tokio::test]
    async fn delete_qdrant_failure_marks_all_failed {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points",
            json!({"result": [{"id": 1, "payload": payload_json("one")}]}),
        );
        mock.push(
            "POST /points/delete",
            json!({"__status": 500, "__body": {"status": {"error": "boom"}}}),
        );
        let wal_path = temp_wal("delete-fail");
        let p = test_palace(&mock.url, Some(wal_path.clone));

        let res = p.do_delete(delete_args(vec![1])).await.unwrap;
        assert_eq!(res.counts.failed, 1);
        assert_eq!(res.counts.deleted, 0);
        assert!(!res.deleted[0].ok);
        assert!(res.deleted[0].error.is_some);
        let _ = std::fs::remove_file(&wal_path);
    }

    #[tokio::test]
    async fn delete_all_missing_is_idempotent_without_wal {
        let mock = MockQdrant::start.await;
        // Default retrieve response is empty — nothing exists, nothing to WAL-log.
        let p = test_palace(&mock.url, None);
        let res = p.do_delete(delete_args(vec![98, 99])).await.unwrap;
        assert_eq!(res.counts.missing, 2);
        assert_eq!(res.counts.deleted, 0);
        assert!(res.deleted.iter.all(|e| e.ok && e.missing));
    }

    // ---------- palace_delete_by_filter ----------

    #[tokio::test]
    async fn delete_by_filter_rejects_empty_filter_and_bad_dates {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                room: None,
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("filter is empty"), "{err:#}");

        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                since: Some("yesterday".into),
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("RFC3339"), "{err:#}");

        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                confirm: false,
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("confirm"), "{err:#}");
    }

    #[tokio::test]
    async fn delete_by_filter_dry_run_counts_without_deleting {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 1, "payload": payload_json("a")},
                {"id": 2, "payload": payload_json("b")},
                {"id": 3, "payload": payload_json("c")},
            ], "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None); // dry run must not need a WAL

        let res = p
            .do_delete_by_filter(DeleteByFilterArgs {
                dry_run: true,
                ..dbf_args
            })
            .await
            .unwrap;
        assert!(res.dry_run);
        assert_eq!(res.matched_count, 3);
        assert_eq!(res.deleted_count, 0);
        assert_eq!(res.sample.len, 3);
        assert_eq!(res.breakdown_by_wing["projects"], 3);
        assert!(mock.requests_for("POST /points/delete").is_empty);
    }

    #[tokio::test]
    async fn delete_by_filter_follows_scroll_pagination {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 1, "payload": payload_json("a")},
                {"id": 2, "payload": payload_json("b")},
            ], "next_page_offset": 99}}),
        );
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 3, "payload": payload_json("c")},
            ], "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None);

        let res = p
            .do_delete_by_filter(DeleteByFilterArgs {
                dry_run: true,
                ..dbf_args
            })
            .await
            .unwrap;
        assert_eq!(res.matched_count, 3);
        let scrolls = mock.requests_for("POST /points/scroll");
        assert_eq!(scrolls.len, 2);
        assert_eq!(scrolls[1]["offset"], 99); // second page resumed at the offset
    }

    #[tokio::test]
    async fn delete_by_filter_requires_matching_expected_count {
        let mock = MockQdrant::start.await;
        let page = json!({"result": {"points": [
            {"id": 1, "payload": payload_json("a")},
            {"id": 2, "payload": payload_json("b")},
        ], "next_page_offset": null}});
        mock.push("POST /points/scroll", page.clone);
        mock.push("POST /points/scroll", page);
        let p = test_palace(&mock.url, None);

        // Missing expected_count on a real delete.
        let err = p.do_delete_by_filter(dbf_args).await.unwrap_err;
        assert!(err.to_string.contains("expected_count"), "{err:#}");

        // Mismatched expected_count.
        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                expected_count: Some(5),
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("refusing"), "{err:#}");
        assert!(mock.requests_for("POST /points/delete").is_empty);
    }

    #[tokio::test]
    async fn delete_by_filter_deletes_by_enumerated_ids_not_filter {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 10, "payload": payload_json("a")},
                {"id": 11, "payload": payload_json("b")},
            ], "next_page_offset": null}}),
        );
        let wal_path = temp_wal("dbf-happy");
        let p = test_palace(&mock.url, Some(wal_path.clone));

        let res = p
            .do_delete_by_filter(DeleteByFilterArgs {
                expected_count: Some(2),
                ..dbf_args
            })
            .await
            .unwrap;
        assert_eq!(res.deleted_count, 2);

        // The delete must target the exact WAL-logged IDs — never a filter,
        // which would race against points stored after the scroll.
        let deletes = mock.requests_for("POST /points/delete");
        assert_eq!(deletes.len, 1);
        assert_eq!(deletes[0]["points"], json!([10, 11]));
        assert!(deletes[0].get("filter").is_none);

        let wal = std::fs::read_to_string(&wal_path).unwrap;
        assert_eq!(wal.lines.count, 2);
        assert!(wal.contains("palace_delete_by_filter"));
        let _ = std::fs::remove_file(&wal_path);
    }

    #[tokio::test]
    async fn delete_by_filter_aborts_when_wal_unconfigured {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 10, "payload": payload_json("a")},
            ], "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None);

        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                expected_count: Some(1),
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("audit trail"), "{err:#}");
        assert!(mock.requests_for("POST /points/delete").is_empty);
    }

    #[tokio::test]
    async fn delete_by_filter_enforces_cap {
        let mock = MockQdrant::start.await;
        let points: Vec<serde_json::Value> = (0..=MAX_FILTER_DELETE as u64)
            .map(|i| json!({"id": i + 1, "payload": payload_json("x")}))
            .collect;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": points, "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None);

        let err = p
            .do_delete_by_filter(DeleteByFilterArgs {
                dry_run: true,
                ..dbf_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("matches"), "{err:#}");
        assert!(mock.requests_for("POST /points/delete").is_empty);
    }

    // ---------- palace_retag ----------

    #[tokio::test]
    async fn retag_rejects_empty_filter {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_retag(RetagArgs {
                room: None,
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("filter is empty"), "{err:#}");
    }

    #[tokio::test]
    async fn retag_rejects_no_set_fields {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_retag(RetagArgs {
                set_hall: None,
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("nothing to set"), "{err:#}");
    }

    #[tokio::test]
    async fn retag_rejects_invalid_tag {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_retag(RetagArgs {
                set_hall: Some("   ".into),
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("set_hall"), "{err:#}");

        let err = p
            .do_retag(RetagArgs {
                set_hall: Some("x".repeat(MAX_TAG_BYTES + 1)),
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("set_hall"), "{err:#}");
    }

    #[tokio::test]
    async fn retag_dry_run_writes_nothing {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 1, "payload": payload_json("a")},
                {"id": 2, "payload": payload_json("b")},
                {"id": 3, "payload": payload_json("c")},
            ], "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None); // dry run must not need a WAL

        let res = p
            .do_retag(RetagArgs {
                dry_run: true,
                ..retag_args
            })
            .await
            .unwrap;
        assert!(res.dry_run);
        assert_eq!(res.matched, 3);
        assert_eq!(res.updated, None);
        let sample = res.sample.unwrap;
        assert_eq!(sample.len, 3);
        assert_eq!(sample[0].wing, "projects"); // current values, not the new ones
        assert_eq!(res.would_set.unwrap["hall"], "archive");
        assert!(mock.requests_for("POST /points/batch").is_empty);
    }

    #[tokio::test]
    async fn retag_logs_wal_before_batch_write_with_previous_values {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 10, "payload": payload_json("a")},
                {"id": 11, "payload": payload_json("b")},
            ], "next_page_offset": null}}),
        );
        let wal_path = temp_wal("retag-happy");
        let p = test_palace(&mock.url, Some(wal_path.clone));

        let res = p.do_retag(retag_args).await.unwrap;
        assert!(!res.dry_run);
        assert_eq!(res.matched, 2);
        assert_eq!(res.updated, Some(2));
        assert_eq!(res.batches, Some(1));
        assert_eq!(res.set.unwrap["hall"], "archive");

        let batches = mock.requests_for("POST /points/batch");
        assert_eq!(batches.len, 1);
        let ops = batches[0]["operations"].as_array.unwrap;
        assert_eq!(ops.len, 2);
        for op in ops {
            let payload = &op["set_payload"]["payload"];
            assert_eq!(payload["hall"], "archive");
            assert!(payload["updated_at"].is_string);
            assert!(payload.get("wing").is_none); // only set_* fields + updated_at
        }

        let wal = std::fs::read_to_string(&wal_path).unwrap;
        let lines: Vec<&str> = wal.lines.collect;
        assert_eq!(lines.len, 1);
        let entry: serde_json::Value = serde_json::from_str(lines[0]).unwrap;
        assert_eq!(entry["operation"], "palace_retag");
        assert_eq!(entry["params"]["ids"], json!([10, 11]));
        let previous = entry["params"]["previous"].as_array.unwrap;
        assert_eq!(previous.len, 2);
        assert_eq!(previous[0]["id"], 10);
        assert_eq!(previous[0]["hall"], "facts"); // the OLD value, before the move
        assert_eq!(entry["params"]["set"]["hall"], "archive");
        let _ = std::fs::remove_file(&wal_path);
    }

    #[tokio::test]
    async fn retag_aborts_when_wal_unconfigured {
        let mock = MockQdrant::start.await;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": [
                {"id": 10, "payload": payload_json("a")},
            ], "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None);

        let err = p.do_retag(retag_args).await.unwrap_err;
        assert!(err.to_string.contains("audit trail"), "{err:#}");
        assert!(mock.requests_for("POST /points/batch").is_empty);
    }

    #[tokio::test]
    async fn retag_enforces_limit {
        let mock = MockQdrant::start.await;
        let points: Vec<serde_json::Value> = (0..=10u64)
            .map(|i| json!({"id": i + 1, "payload": payload_json("x")}))
            .collect;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": points, "next_page_offset": null}}),
        );
        let p = test_palace(&mock.url, None);

        let err = p
            .do_retag(RetagArgs {
                limit: Some(10),
                dry_run: true,
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("matches"), "{err:#}");
        assert!(mock.requests_for("POST /points/batch").is_empty);
    }

    #[tokio::test]
    async fn retag_rejects_limit_above_max {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_retag(RetagArgs {
                limit: Some(MAX_RETAG_LIMIT + 1),
                ..retag_args
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("exceeds"), "{err:#}");
    }

    #[tokio::test]
    async fn retag_paginates_and_batches_over_256_points {
        let mock = MockQdrant::start.await;
        // Two scroll pages (200 + 150 points = 350 total), which must then
        // split into two set_payload_many batches of 256 + 94.
        let page1: Vec<serde_json::Value> = (1..=200u64)
            .map(|i| json!({"id": i, "payload": payload_json("x")}))
            .collect;
        let page2: Vec<serde_json::Value> = (201..=350u64)
            .map(|i| json!({"id": i, "payload": payload_json("x")}))
            .collect;
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": page1, "next_page_offset": 200}}),
        );
        mock.push(
            "POST /points/scroll",
            json!({"result": {"points": page2, "next_page_offset": null}}),
        );
        let wal_path = temp_wal("retag-paginate");
        let p = test_palace(&mock.url, Some(wal_path.clone));

        let res = p
            .do_retag(RetagArgs {
                limit: Some(1000),
                ..retag_args
            })
            .await
            .unwrap;
        assert_eq!(res.matched, 350);
        assert_eq!(res.updated, Some(350));
        assert_eq!(res.batches, Some(2)); // 256 + 94

        let batches = mock.requests_for("POST /points/batch");
        assert_eq!(batches.len, 2);
        let first_ids = batches[0]["operations"].as_array.unwrap.len;
        let second_ids = batches[1]["operations"].as_array.unwrap.len;
        assert_eq!(first_ids, 256);
        assert_eq!(second_ids, 94);

        let wal = std::fs::read_to_string(&wal_path).unwrap;
        assert_eq!(wal.lines.count, 2); // one WAL entry per batch
        let _ = std::fs::remove_file(&wal_path);
    }

    #[tokio::test]
    async fn retag_disabled_on_read_only_sibling {
        let p = test_palace("http://127.0.0.1:9", None);
        assert!(p.serves_tool("palace_retag"));
        let sibling = p.sibling(Qdrant::new("http://127.0.0.1:9", "sibling"), true);
        assert!(!sibling.serves_tool("palace_retag"));
        assert!(sibling.serves_tool("palace_find")); // read-only tools stay
    }

    // ---------- validation that errors before any I/O ----------

    #[tokio::test]
    async fn store_rejects_empty_and_oversized_text {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p.do_store(store_args("   "), None).await.unwrap_err;
        assert!(err.to_string.contains("empty"), "{err:#}");

        let err = p
            .do_store(store_args(&"x".repeat(MAX_TEXT_BYTES + 1)), None)
            .await
            .unwrap_err;
        assert!(err.to_string.contains("too large"), "{err:#}");
    }

    #[tokio::test]
    async fn find_rejects_bad_since {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_find(FindArgs {
                since: Some("last tuesday".into),
                ..find_args("query")
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("RFC3339"), "{err:#}");
    }

    #[tokio::test]
    async fn store_rejects_bad_event_time {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_store(
                StoreArgs {
                    event_time: Some("not a date".into),
                    ..store_args("text")
                },
                None,
            )
            .await
            .unwrap_err;
        assert!(err.to_string.contains("event_time"), "{err:#}");
    }

    #[tokio::test]
    async fn store_accepts_missing_event_time {
        // None is always valid — no backfill, no error.
        assert!(validate_event_time(&None).is_ok);
    }

    #[tokio::test]
    async fn find_rejects_bad_time_field {
        let p = test_palace("http://127.0.0.1:9", None);
        let err = p
            .do_find(FindArgs {
                time_field: Some("bogus".into),
                ..find_args("query")
            })
            .await
            .unwrap_err;
        assert!(err.to_string.contains("time_field"), "{err:#}");
    }

    // ---------- store / dedup / find — need real (fake) embeddings ----------

    #[cfg(feature = "fastembed")]
    mod with_embedder {
        use super::*;

        fn batch_item(text: &str) -> StoreBatchItem {
            StoreBatchItem {
                text: text.into,
                category: "technical".into,
                wing: "projects".into,
                room: "palazzo".into,
                hall: "facts".into,
                session: None,
                source_file: None,
                event_time: None,
            }
        }

        #[tokio::test]
        async fn store_duplicate_short_circuits_and_excludes_superseded {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 42, "score": 0.99, "payload": payload_json("same text")},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let res = p.do_store(store_args("same text"), None).await.unwrap;
            assert_eq!(res.id, 42);
            assert_eq!(res.duplicate_of, Some(42));
            // No write happened.
            assert!(mock.requests_for("PUT /points").is_empty);

            // The dedup search must hide superseded points (a superseded match
            // would swallow the re-store and leave the memory invisible).
            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["filter"]["must_not"][0]["key"], "valid_until");
        }

        #[tokio::test]
        async fn store_high_score_different_text_still_stores {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 42, "score": 0.99, "payload": payload_json("other text")},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let res = p.do_store(store_args("same text"), None).await.unwrap;
            assert!(res.id >= 1_000_000_000);
            assert_eq!(res.duplicate_of, None);
            let upserts = mock.requests_for("PUT /points");
            assert_eq!(upserts.len, 1);
            assert_eq!(upserts[0]["points"][0]["payload"]["text"], "same text");
        }

        #[tokio::test]
        async fn store_batch_mixed_outcomes {
            let mock = MockQdrant::start.await;
            // Dedup searches run in item order over valid items: dup first, fresh second.
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 42, "score": 0.99, "payload": payload_json("dup text")},
                ]}),
            );
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);

            let res = p
                .do_store_batch(
                    StoreBatchArgs {
                        items: vec![
                            batch_item("   "), // invalid
                            batch_item("dup text"),
                            batch_item("fresh text"),
                        ],
                        skip_duplicates: None,
                    },
                    None,
                )
                .await
                .unwrap;

            assert_eq!(res.counts.failed, 1);
            assert_eq!(res.counts.duplicates_returned, 1);
            assert_eq!(res.counts.stored, 1);

            assert!(!res.items[0].ok);
            assert!(res.items[0].error.as_deref.unwrap.contains("empty"));
            assert_eq!(res.items[1].duplicate_of, Some(42));
            assert!(res.items[2].id.unwrap >= 1_000_000_000);

            // Exactly one upsert containing only the fresh item.
            let upserts = mock.requests_for("PUT /points");
            assert_eq!(upserts.len, 1);
            let points = upserts[0]["points"].as_array.unwrap;
            assert_eq!(points.len, 1);
            assert_eq!(points[0]["payload"]["text"], "fresh text");
        }

        #[tokio::test]
        async fn check_duplicate_reports_threshold_and_filters_superseded {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 7, "score": 0.97, "payload": payload_json("close")},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let res = p
                .do_check_duplicate(CheckDuplicateArgs {
                    text: "candidate".into,
                })
                .await
                .unwrap;
            assert_eq!(res["is_duplicate"], true);
            assert_eq!(res["closest"]["id"], 7);

            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["filter"]["must_not"][0]["key"], "valid_until");
        }

        #[tokio::test]
        async fn find_hides_superseded_by_default_and_clamps_limit {
            let mock = MockQdrant::start.await;
            let p = test_palace(&mock.url, None);

            p.do_find(FindArgs {
                limit: Some(50),
                ..find_args("query")
            })
            .await
            .unwrap;
            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["limit"], 20); // clamped
            assert_eq!(searches[0]["filter"]["must_not"][0]["key"], "valid_until");

            p.do_find(FindArgs {
                include_superseded: Some(true),
                ..find_args("query")
            })
            .await
            .unwrap;
            let searches = mock.requests_for("POST /points/query");
            assert!(searches[1].get("filter").is_none);
        }

        #[tokio::test]
        async fn find_recency_rerank_prefers_recent {
            let mock = MockQdrant::start.await;
            let mut old = payload_json("old but cosine-closer");
            old["timestamp"] = json!("2020-01-01T00:00:00Z");
            let mut new = payload_json("recent");
            new["timestamp"] = json!(now_rfc3339);
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.9, "payload": old},
                    {"id": 2, "score": 0.5, "payload": new},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let hits = p
                .do_find(FindArgs {
                    recency_half_life_days: Some(30.0),
                    ..find_args("query")
                })
                .await
                .unwrap;
            assert_eq!(hits[0].id, 2, "recent point should outrank decayed one");

            // With a half-life the fetch over-samples (limit*10, capped at 200).
            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["limit"], 50);
        }

        #[tokio::test]
        async fn find_widen_on_miss_appends_outside_filter_hits {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [{"id": 1, "score": 0.31, "payload": payload_json("weak")}]}),
            );
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.31, "payload": payload_json("weak")},
                    {"id": 9, "score": 0.74, "payload": payload_json("elsewhere")},
                ]}),
            );
            let p = test_palace(&mock.url, None);
            let hits = p
                .do_find(FindArgs {
                    room: Some("firewall".into),
                    widen_on_miss: Some(true),
                    ..find_args("gre rules")
                })
                .await
                .unwrap;
            assert_eq!(hits.iter.map(|m| m.id).collect::<Vec<_>>, vec![1, 9]);
            assert_eq!(hits[0].outside_filter, None);
            assert_eq!(hits[1].outside_filter, Some(true));
            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches.len, 2);
            let wide = searches[1]["filter"].to_string;
            assert!(!wide.contains("firewall"), "{wide}");
            // supersede filter kept on the widened search
            assert!(wide.contains("valid_until"), "{wide}");
        }

        #[tokio::test]
        async fn find_min_score_drops_and_counts {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.8, "payload": payload_json("good")},
                    {"id": 2, "score": 0.3, "payload": payload_json("junk")},
                ]}),
            );
            let p = test_palace(&mock.url, None);
            let (hits, dropped, _excluded) = p
                .do_find_counted(FindArgs {
                    min_score: Some(0.45),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(hits.iter.map(|m| m.id).collect::<Vec<_>>, vec![1]);
            assert_eq!(dropped, 1);
        }

        #[tokio::test]
        async fn find_min_score_is_skipped_once_keywords_make_it_hybrid {
            // Additive guarantee: the same two hits that min_score would trim
            // in pure-vector mode (see find_min_score_drops_and_counts above)
            // all survive once `keywords` puts the search in hybrid/RRF mode —
            // min_score is a cosine threshold and RRF scores aren't cosine.
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.8, "payload": payload_json("good")},
                    {"id": 2, "score": 0.3, "payload": payload_json("junk")},
                ]}),
            );
            let p = test_palace(&mock.url, None);
            let (hits, dropped, _excluded) = p
                .do_find_counted(FindArgs {
                    min_score: Some(0.45),
                    keywords: Some(vec!["anything".into]),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(
                hits.iter.map(|m| m.id).collect::<Vec<_>>,
                vec![1, 2],
                "hybrid mode must not drop hits min_score would have cut"
            );
            assert_eq!(dropped, 0);
            // And the request Qdrant actually saw was the fused hybrid shape.
            let reqs = mock.requests_for("POST /points/query");
            assert!(reqs[0]["prefetch"].is_array);
        }

        #[tokio::test]
        async fn find_keywords_build_prefetch_with_should_group_and_base_filter {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                room: Some("ttyfam".into),
                keywords: Some(vec!["ORA-01438".into, "BZARC001".into]),
                ..find_args("le traitement plante")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            assert_eq!(reqs.len, 1);
            let body = &reqs[0];
            assert_eq!(body["query"], json!({"fusion": "rrf"}));
            let prefetch = body["prefetch"].as_array.unwrap;
            assert_eq!(prefetch.len, 2);
            // dense prefetch keeps the room filter, no keyword clause.
            assert!(
                prefetch[0]["filter"]["must"]
                    .as_array
                    .unwrap
                    .iter
                    .all(|c| c.get("should").is_none)
            );
            // text prefetch: base filter AND the keyword should-group.
            let text_must = prefetch[1]["filter"]["must"].as_array.unwrap;
            assert!(text_must.contains(&json!({"key": "room", "match": {"value": "ttyfam"}})));
            let should = text_must
                .iter
                .find_map(|c| c.get("should"))
                .and_then(|s| s.as_array)
                .expect("should group present");
            assert!(should.contains(&json!({"key": "text", "match": {"text": "ORA-01438"}})));
            assert!(should.contains(&json!({"key": "text", "match": {"text": "BZARC001"}})));
        }

        #[tokio::test]
        async fn find_keywords_validation_limits {
            let mock = MockQdrant::start.await;
            let p = test_palace(&mock.url, None);
            let too_many: Vec<String> = (0..9).map(|i| format!("kw{i}")).collect;
            let err = p
                .do_find(FindArgs {
                    keywords: Some(too_many),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("at most 8"), "{err:#}");

            let err = p
                .do_find(FindArgs {
                    keywords: Some(vec!["   ".into]),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("non-empty"), "{err:#}");

            let err = p
                .do_find(FindArgs {
                    keywords: Some(vec!["x".repeat(65)]),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("too long"), "{err:#}");
        }

        #[tokio::test]
        async fn find_hybrid_true_auto_extracts_and_runs_hybrid {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                hybrid: Some(true),
                ..find_args("le traitement plante avec ORA-01438")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            assert!(reqs[0]["prefetch"].is_array, "{:?}", reqs[0]);
        }

        #[tokio::test]
        async fn find_hybrid_true_with_no_extractable_keyword_stays_plain {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                hybrid: Some(true),
                ..find_args("ordinary words only here")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            assert!(
                reqs[0].get("prefetch").is_none,
                "no keyword extracted: must stay plain dense, {:?}",
                reqs[0]
            );
        }

        // `PALAZZO_HYBRID_AUTO` itself isn't exercised end-to-end here: it's a
        // one-line env read (`hybrid_auto_default`, same shape as
        // `widen_default`/`compact_default`, deliberately untested via env
        // mutation elsewhere in this file) feeding the exact same `hybrid:
        // Some(true)` branch covered by `find_hybrid_true_auto_extracts_and_runs_hybrid`
        // and `find_hybrid_true_with_no_extractable_keyword_stays_plain` above —
        // mutating process-global env vars in a parallel `cargo test` run is a
        // real data race (std::env::set_var is `unsafe` for exactly this
        // reason), so this file follows the existing convention of testing
        // env-backed defaults by passing the equivalent explicit arg instead.

        #[tokio::test]
        async fn find_version_filter_applied_to_both_prefetches {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                version: Some("1.2.3".into),
                keywords: Some(vec!["kw".into]),
                ..find_args("q")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            let prefetch = reqs[0]["prefetch"].as_array.unwrap;
            for p in prefetch {
                let must = p["filter"]["must"].as_array.unwrap;
                assert!(
                    must.contains(&json!({"key": "meta.version", "match": {"value": "1.2.3"}})),
                    "{p}"
                );
            }
        }

        #[tokio::test]
        async fn find_widen_skipped_on_good_hit_or_when_off {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [{"id": 1, "score": 0.8, "payload": payload_json("good")}]}),
            );
            mock.push(
                "POST /points/query",
                json!({"result": [{"id": 1, "score": 0.1, "payload": payload_json("bad")}]}),
            );
            let p = test_palace(&mock.url, None);
            let good = p
                .do_find(FindArgs {
                    room: Some("r".into),
                    widen_on_miss: Some(true),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(good.len, 1);
            // Off (default): a bad filtered hit does not widen.
            let off = p
                .do_find(FindArgs {
                    room: Some("r".into),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(off.len, 1);
            assert_eq!(mock.requests_for("POST /points/query").len, 2);
        }

        #[tokio::test]
        async fn find_any_filters_build_match_any {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                wing: Some("projects".into),
                wing_any: Some(vec!["projects".into, "personal".into]),
                category_any: Some(vec!["docs".into]),
                ..find_args("q")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            let must = reqs[0]["filter"]["must"].as_array.unwrap;
            assert!(must.contains(&json!({"key": "wing", "match": {"value": "projects"}})));
            assert!(
                must.contains(&json!({"key": "wing", "match": {"any": ["projects", "personal"]}}))
            );
            assert!(must.contains(&json!({"key": "category", "match": {"any": ["docs"]}})));
        }

        #[tokio::test]
        async fn find_exclude_filters_build_must_not_any {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);
            p.do_find(FindArgs {
                exclude_wing: Some(vec!["support".into]),
                exclude_category: Some(vec!["spam".into, "test".into]),
                ..find_args("q")
            })
            .await
            .unwrap;
            let reqs = mock.requests_for("POST /points/query");
            let must_not = reqs[0]["filter"]["must_not"].as_array.unwrap;
            assert!(must_not.contains(&json!({"key": "wing", "match": {"any": ["support"]}})));
            assert!(
                must_not.contains(&json!({"key": "category", "match": {"any": ["spam", "test"]}}))
            );
        }

        #[tokio::test]
        async fn find_filter_list_validation_limits {
            let mock = MockQdrant::start.await;
            let p = test_palace(&mock.url, None);
            let too_many: Vec<String> = (0..17).map(|i| format!("v{i}")).collect;
            let err = p
                .do_find(FindArgs {
                    wing_any: Some(too_many),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("wing_any"), "{err:#}");

            let err = p
                .do_find(FindArgs {
                    exclude_wing: Some(vec!["   ".into]),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("exclude_wing"), "{err:#}");

            let too_long = "x".repeat(65);
            let err = p
                .do_find(FindArgs {
                    room_any: Some(vec![too_long]),
                    ..find_args("q")
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("room_any"), "{err:#}");
        }

        #[tokio::test]
        async fn find_widen_on_miss_drops_any_includes_but_keeps_excludes {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [{"id": 1, "score": 0.1, "payload": payload_json("weak")}]}),
            );
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.1, "payload": payload_json("weak")},
                    {"id": 9, "score": 0.74, "payload": payload_json("elsewhere")},
                ]}),
            );
            let p = test_palace(&mock.url, None);
            let hits = p
                .do_find(FindArgs {
                    wing_any: Some(vec!["projects".into]),
                    exclude_category: Some(vec!["spam".into]),
                    widen_on_miss: Some(true),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(hits.iter.map(|m| m.id).collect::<Vec<_>>, vec![1, 9]);
            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches.len, 2);
            let widened = searches[1]["filter"].to_string;
            // the _any include was dropped from the widened re-search...
            assert!(!widened.contains("projects"), "{widened}");
            // ...but the exclude is kept — it's an explicit wish, not a guess.
            assert!(widened.contains("spam"), "{widened}");
        }

        #[tokio::test]
        async fn find_excluded_counts_bucketed_from_second_query {
            let mock = MockQdrant::start.await;
            // primary search: fills the 2-item limit, so a threshold applies.
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.9, "payload": payload_json("doc hit")},
                    {"id": 2, "score": 0.5, "payload": payload_json("doc hit 2")},
                ]}),
            );
            // excluded-scope re-run: three hits in the excluded wing, only two
            // score at or above the primary's lowest (0.5).
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 10, "score": 0.8, "payload": {
                        "category": "support-incident", "wing": "support", "room": "tickets",
                        "hall": "facts", "text": "ticket a", "timestamp": "2026-04-20T00:00:00Z",
                    }},
                    {"id": 11, "score": 0.6, "payload": {
                        "category": "support-incident", "wing": "support", "room": "tickets",
                        "hall": "facts", "text": "ticket b", "timestamp": "2026-04-20T00:00:00Z",
                    }},
                    {"id": 12, "score": 0.2, "payload": {
                        "category": "support-incident", "wing": "support", "room": "tickets",
                        "hall": "facts", "text": "ticket c", "timestamp": "2026-04-20T00:00:00Z",
                    }},
                ]}),
            );
            let p = test_palace(&mock.url, None);
            let (hits, _dropped, excluded) = p
                .do_find_counted(FindArgs {
                    limit: Some(2),
                    exclude_wing: Some(vec!["support".into]),
                    format: Some("compact".into),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(hits.iter.map(|m| m.id).collect::<Vec<_>>, vec![1, 2]);
            let excluded = excluded.expect("excluded map present");
            assert_eq!(excluded.get("wing:support"), Some(&2));
            // the excluded-scope query restricts TO the excluded wing instead
            // of hiding it, and keeps the rest of the base filter mechanism
            // (no must_not for wing in that second request).
            let reqs = mock.requests_for("POST /points/query");
            assert_eq!(reqs.len, 2);
            let scope_filter = &reqs[1]["filter"];
            // the supersede-hiding must_not survives (unrelated to excludes),
            // but the wing exclude itself is no longer a must_not — it got
            // turned into the inclusion should-group below.
            if let Some(must_not) = scope_filter.get("must_not").and_then(|v| v.as_array) {
                assert!(
                    !must_not
                        .iter
                        .any(|c| c["key"] == "wing" && c["match"].get("any").is_some),
                    "{scope_filter}"
                );
            }
            let must = scope_filter["must"].as_array.unwrap;
            assert!(
                must.iter.any(|c| c.get("should").is_some
                    && c["should"]
                        .as_array
                        .unwrap
                        .contains(&json!({"key": "wing", "match": {"value": "support"}}))),
                "{scope_filter}"
            );
        }

        #[tokio::test]
        async fn find_excluded_omitted_in_full_format_and_skips_the_extra_query {
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [{"id": 1, "score": 0.9, "payload": payload_json("hit")}]}),
            );
            let p = test_palace(&mock.url, None);
            let (hits, _dropped, excluded) = p
                .do_find_counted(FindArgs {
                    exclude_wing: Some(vec!["support".into]),
                    format: Some("full".into),
                    ..find_args("q")
                })
                .await
                .unwrap;
            assert_eq!(hits.len, 1);
            assert!(excluded.is_none, "full format never computes excluded");
            // only the primary search ran — no extra cost in full format.
            assert_eq!(mock.requests_for("POST /points/query").len, 1);
        }

        #[tokio::test]
        async fn browse_scrolls_newest_first_and_truncates {
            let mock = MockQdrant::start.await;
            let long = "é".repeat(400);
            mock.push(
                "POST /points/scroll",
                json!({"result": {"points": [
                    {"id": 5, "payload": payload_json(&long)},
                    {"id": 4, "payload": payload_json("short")},
                ], "next_page_offset": null}}),
            );
            let p = test_palace(&mock.url, None);
            let rows = p
                .do_browse(BrowseArgs {
                    room: Some(" palazzo ".into),
                    ..Default::default
                })
                .await
                .unwrap;
            assert_eq!(rows.len, 2);
            assert_eq!(rows[0]["truncated"], true);
            assert_eq!(rows[0]["text"].as_str.unwrap.chars.count, 301);
            assert!(rows[1].get("truncated").is_none);
            let req = &mock.requests_for("POST /points/scroll")[0];
            assert_eq!(
                req["order_by"],
                json!({"key": "timestamp", "direction": "desc"})
            );
            assert_eq!(req["limit"], 20);
            assert_eq!(req["with_vector"], false);
            let f = req["filter"].to_string;
            assert!(
                f.contains("\"palazzo\"") && f.contains("valid_until"),
                "{f}"
            );
        }

        #[tokio::test]
        async fn browse_rejects_bad_order {
            let p = test_palace("http://127.0.0.1:9", None);
            let err = p
                .do_browse(BrowseArgs {
                    order: Some("random".into),
                    ..Default::default
                })
                .await
                .unwrap_err;
            assert!(err.to_string.contains("newest"), "{err:#}");
        }

        #[tokio::test]
        async fn taxonomy_last_write_per_room {
            let mock = MockQdrant::start.await;
            mock.push("POST /facet", json!({"result": {"hits": []}}));
            mock.push(
                "POST /facet",
                json!({"result": {"hits": [{"value": "palazzo", "count": 3}]}}),
            );
            for _ in 0..3 {
                mock.push("POST /facet", json!({"result": {"hits": []}}));
            }
            mock.push(
                "POST /points/scroll",
                json!({"result": {"points": [{"id": 5, "payload": payload_json("x")}]}}),
            );
            let p = test_palace(&mock.url, None);
            let v = p
                .do_taxonomy(TaxonomyArgs {
                    with_last_write: Some(true),
                })
                .await
                .unwrap;
            assert_eq!(v["rooms"]["palazzo"], 3);
            assert_eq!(v["rooms_last_write"]["palazzo"], "2026-04-20T00:00:00Z");
            // without the flag: no extra queries
            let v = p.do_taxonomy(TaxonomyArgs::default).await.unwrap;
            assert!(v.get("rooms_last_write").is_none);
            assert_eq!(mock.requests_for("POST /points/scroll").len, 1);
        }

        #[tokio::test]
        async fn find_event_time_reranks_by_event_time_and_skips_unset {
            let mock = MockQdrant::start.await;
            // Point 1 has a recent `timestamp` but an old `event_time` — under
            // time_field="event_time" it should decay, not stay fresh.
            let mut old_event = payload_json("old event, fresh write");
            old_event["timestamp"] = json!(now_rfc3339);
            old_event["event_time"] = json!("2020-01-01T00:00:00Z");
            // Point 2 has no event_time at all — must get NO recency boost
            // (its raw cosine score is left untouched).
            let no_event = payload_json("no event_time set");
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 1, "score": 0.9, "payload": old_event},
                    {"id": 2, "score": 0.5, "payload": no_event},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let hits = p
                .do_find(FindArgs {
                    time_field: Some("event_time".into),
                    recency_half_life_days: Some(30.0),
                    ..find_args("query")
                })
                .await
                .unwrap;

            // Point 1's old event_time decays its score well below its raw 0.9;
            // point 2's score is untouched at 0.5 — so it now outranks point 1.
            assert_eq!(hits[0].id, 2, "unset event_time keeps raw score, wins");
            assert_eq!(hits[0].score, Some(0.5));
            assert!(
                hits[1].score.unwrap < 0.5,
                "old event_time should decay below the untouched score"
            );

            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["limit"], 50);
        }

        #[tokio::test]
        async fn find_event_time_range_uses_event_time_key {
            let mock = MockQdrant::start.await;
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);

            p.do_find(FindArgs {
                since: Some("2026-01-01T00:00:00Z".into),
                time_field: Some("event_time".into),
                ..find_args("query")
            })
            .await
            .unwrap;

            let searches = mock.requests_for("POST /points/query");
            assert_eq!(searches[0]["filter"]["must"][0]["key"], "event_time");
        }

        #[tokio::test]
        async fn store_dedup_scans_top_k {
            // The top-ranked hit has a different text but still scores above threshold.
            // A top-1 check would wrongly report "no dup found" here. The code must
            // scan all K hits — the exact-text match lives at position 2 (id=20).
            let mock = MockQdrant::start.await;
            mock.push(
                "POST /points/query",
                json!({"result": [
                    {"id": 10, "score": 0.99, "payload": payload_json("different text")},
                    {"id": 20, "score": 0.96, "payload": payload_json("same text")},
                ]}),
            );
            let p = test_palace(&mock.url, None);

            let res = p.do_store(store_args("same text"), None).await.unwrap;
            assert_eq!(
                res.duplicate_of,
                Some(20),
                "must find exact dup at position 2, not top-1"
            );
            assert_eq!(res.id, 20);
            // No upsert must have happened.
            assert!(mock.requests_for("PUT /points").is_empty);
        }

        #[tokio::test]
        async fn store_batch_intra_batch_dedup {
            // Two items with identical text in the same batch. The live-search
            // dedup can't see the first item (it isn't upserted yet), so the
            // intra-batch seen_text map must catch the second one.
            let mock = MockQdrant::start.await;
            // One empty dedup-search response per item.
            mock.push("POST /points/query", json!({"result": []}));
            mock.push("POST /points/query", json!({"result": []}));
            let p = test_palace(&mock.url, None);

            let res = p
                .do_store_batch(
                    StoreBatchArgs {
                        items: vec![batch_item("hello"), batch_item("hello")],
                        skip_duplicates: None,
                    },
                    None,
                )
                .await
                .unwrap;

            assert_eq!(
                res.counts.stored, 1,
                "only one of the identical texts should be stored"
            );
            assert_eq!(
                res.counts.duplicates_returned, 1,
                "second item must be reported as a duplicate"
            );
            // Second item points back at the first item's new ID.
            assert!(res.items[1].duplicate_of.is_some);
            assert_eq!(
                res.items[0].id, res.items[1].duplicate_of,
                "second item's duplicate_of must equal first item's new ID"
            );
            // Only one upsert batch, containing only the first item.
            let upserts = mock.requests_for("PUT /points");
            assert_eq!(upserts.len, 1);
            assert_eq!(upserts[0]["points"].as_array.unwrap.len, 1);
        }

        #[tokio::test]
        async fn supersede_missing_id_reports_not_ok {
            // Qdrant's set_payload silently no-ops on a nonexistent point — the
            // fix retrieves first and reports ok=false without calling set_payload.
            let mock = MockQdrant::start.await;
            // No retrieve response pushed → MockQdrant default: empty result (id
            // 999999 not found). Upsert of the new point uses the catch-all
            // default success response.
            let p = test_palace(&mock.url, None);

            let res = p
                .do_supersede(
                    SupersedeArgs {
                        supersedes: vec![999999],
                        text: "corrected text".into,
                        category: "technical".into,
                        wing: "projects".into,
                        room: "palazzo".into,
                        hall: "facts".into,
                        session: None,
                        source_file: None,
                        reason: "test — point never existed".into,
                    },
                    None,
                )
                .await
                .unwrap;

            assert_eq!(res.marked.len, 1);
            assert!(!res.marked[0].ok, "missing point must report ok=false");
            assert_eq!(res.marked[0].error.as_deref, Some("no such point"));
            // set_payload must not have been called for the missing id.
            assert!(mock.requests_for("POST /points/payload").is_empty);
        }
    }
}
