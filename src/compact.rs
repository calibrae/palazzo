//! Compact search output: the fields an agent actually reads, and a
//! query-centred snippet instead of the whole memory text. Memory text was
//! ~90% of `palace_find` bytes, and `palace_find` ~94% of all tool output.

use serde_json::{Value, json};

use crate::schema::Memory;

/// Snippet budget in characters (texts up to `SNIPPET_CHARS + SLACK` are kept whole).
pub const SNIPPET_CHARS: usize = 400;
const SLACK: usize = 100;

/// `PALAZZO_COMPACT` (1/true/yes/on): compact `palace_find` / `GET /find`
/// output by default, and no text echo on store/supersede. Off = today's shapes.
pub fn compact_default() -> bool {
    std::env::var("PALAZZO_COMPACT")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// `format` argument → compact? (`None` = instance default).
pub fn is_compact(format: Option<&str>) -> anyhow::Result<bool> {
    match format {
        None => Ok(compact_default()),
        Some("compact") => Ok(true),
        Some("full") => Ok(false),
        Some(other) => anyhow::bail!("format must be \"compact\" or \"full\", got {other:?}"),
    }
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "with", "how", "what", "did", "does", "about", "from", "that", "this",
    "into", "are", "was", "were", "who", "why", "when", "where", "which", "have", "has", "our",
    "you", "your", "not", "but", "can", "its", "les", "des", "une", "est", "pour", "dans", "sur",
    "que", "qui", "avec",
];

/// Lowercased query terms worth matching: ≥ 3 chars (≥ 2 with a digit), no stopwords.
fn terms(query: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in query
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_' || c == '.'))
        .map(|t| {
            t.trim_matches(|c: char| c == '.' || c == '-')
                .to_lowercase()
        })
    {
        let n = t.chars().count();
        let ok = n >= 3 || (n >= 2 && t.chars().any(|c| c.is_ascii_digit()));
        if ok && !STOPWORDS.contains(&t.as_str()) && !out.contains(&t) {
            out.push(t);
        }
    }
    out
}

/// Sentence byte ranges: breaks after newlines and after `.!?;` + whitespace.
fn sentences(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = text.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let next_ws = it.peek().map(|(_, n)| n.is_whitespace()).unwrap_or(true);
        if c == '\n' || (matches!(c, '.' | '!' | '?' | ';') && next_ws) {
            let end = i + c.len_utf8();
            if !text[start..end].trim().is_empty() {
                out.push((start, end));
            }
            start = end;
        }
    }
    if !text[start..].trim().is_empty() {
        out.push((start, text.len()));
    }
    out
}

/// Byte index of the `n`th char boundary at or after `from` (clamped to len).
fn advance_chars(text: &str, from: usize, n: usize) -> usize {
    text[from..]
        .char_indices()
        .nth(n)
        .map(|(i, _)| from + i)
        .unwrap_or(text.len())
}

/// Best window of consecutive sentences (≤ `max` chars) covering the most
/// distinct query terms. Returns (snippet, truncated). Texts that fit are whole;
/// no term match → the head of the text.
pub fn snippet(text: &str, query: &str, max: usize) -> (String, bool) {
    let total = text.chars().count();
    if total <= max + SLACK {
        return (text.to_string(), false);
    }
    let lower = text.to_lowercase();
    // to_lowercase can change byte lengths for some scripts; fall back to head then.
    let same_len = lower.len() == text.len();
    let qt = terms(query);
    let sents = sentences(text);
    let chars = |a: usize, b: usize| text[a..b].chars().count();

    let mut best: Option<(usize, usize, usize)> = None; // (score, start, end) bytes
    if same_len && !qt.is_empty() {
        for (si, &(s0, _)) in sents.iter().enumerate() {
            let mut end = s0;
            for &(_, e) in &sents[si..] {
                if chars(s0, e) > max && end > s0 {
                    break;
                }
                end = e;
                if chars(s0, e) > max {
                    break;
                }
            }
            let window = &lower[s0..end];
            let score = qt.iter().filter(|t| window.contains(t.as_str())).count();
            if score > 0 && best.is_none_or(|(b, _, _)| score > b) {
                best = Some((score, s0, end));
            }
        }
    }
    let (start, end) = match best {
        Some((_, s, e)) if chars(s, e) <= max => (s, e),
        Some((_, s, e)) => {
            // One long sentence: centre `max` chars on the first matching term.
            let hit = qt
                .iter()
                .filter_map(|t| lower[s..e].find(t.as_str()).map(|p| s + p))
                .min()
                .unwrap_or(s);
            let back = text[s..hit].chars().count().min(max / 3);
            let from = text[..hit]
                .char_indices()
                .rev()
                .nth(back.saturating_sub(1))
                .map(|(i, _)| i)
                .unwrap_or(s)
                .max(s);
            (from, advance_chars(text, from, max).min(e))
        }
        None => (0, advance_chars(text, 0, max)),
    };
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.push_str(text[start..end].trim());
    if end < text.len() {
        out.push('…');
    }
    (out, true)
}

/// One compact hit: id, score (2 dp), room, hall, date, flags, snippet.
pub fn compact_hit(m: &Memory, query: &str, now: &str) -> Value {
    let mut v = json!({
        "id": m.id,
        "room": m.room,
        "hall": m.hall,
        "date": m.timestamp.get(..10).unwrap_or(&m.timestamp),
    });
    if let Some(s) = m.score {
        v["score"] = json!((f64::from(s) * 100.0).round() / 100.0);
    }
    if let Some(e) = &m.event_time {
        v["event_date"] = e.get(..10).unwrap_or(e).into();
    }
    let superseded =
        m.superseded_by.is_some() || m.valid_until.as_deref().is_some_and(|u| u <= now);
    if superseded {
        v["superseded"] = true.into();
    }
    if m.outside_filter == Some(true) {
        v["wing"] = m.wing.clone().into();
        v["outside_filter"] = true.into();
    }
    let (text, truncated) = snippet(&m.text, query, SNIPPET_CHARS);
    v["text"] = text.into();
    if truncated {
        v["truncated"] = true.into();
    }
    v
}

/// The compact `palace_find` body: `{"hits": [...], "dropped": n?, "excluded": {..}?}`.
/// `excluded` (compact-only — full format stays a bare array) maps
/// "<field>:<value>" to how many excluded-scope hits that value's exclusion
/// removed from the top-`limit` — see `Palace::excluded_counts` in `mcp.rs`.
/// Omitted when the call set no `exclude_*` filter.
pub fn compact_find(
    hits: &[Memory],
    query: &str,
    dropped: usize,
    excluded: Option<&std::collections::BTreeMap<String, u64>>,
) -> Value {
    let now = crate::util::now_rfc3339();
    let mut v =
        json!({ "hits": hits.iter().map(|m| compact_hit(m, query, &now)).collect::<Vec<_>>() });
    if dropped > 0 {
        v["dropped"] = dropped.into();
    }
    if let Some(excluded) = excluded {
        v["excluded"] = json!(excluded);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_whole() {
        let (s, t) = snippet("a short memory", "memory", SNIPPET_CHARS);
        assert_eq!((s.as_str(), t), ("a short memory", false));
    }

    #[test]
    fn picks_the_sentence_with_the_query_terms() {
        let filler = "Unrelated filler sentence about nothing in particular. ".repeat(12);
        let text =
            format!("{filler}The gre2 rules on the firewall forward host-a to host-b. {filler}");
        let (s, t) = snippet(&text, "firewall gre2 rules", SNIPPET_CHARS);
        assert!(t);
        assert!(s.contains("gre2 rules on the firewall"), "{s}");
        assert!(s.starts_with('…') && s.ends_with('…'), "{s}");
        assert!(s.chars().count() <= SNIPPET_CHARS + 2);
    }

    #[test]
    fn no_match_gives_head() {
        let text = "word ".repeat(200);
        let (s, t) = snippet(&text, "zebra", SNIPPET_CHARS);
        assert!(t && !s.starts_with('…') && s.ends_with('…'));
    }

    #[test]
    fn one_long_sentence_centres_on_the_term() {
        let text = format!("{} needle here {}", "x ".repeat(400), "y ".repeat(400));
        let (s, _) = snippet(&text, "needle", SNIPPET_CHARS);
        assert!(s.contains("needle"), "{s}");
        assert!(s.chars().count() <= SNIPPET_CHARS + 2);
    }

    #[test]
    fn multibyte_safe() {
        let text = "é".repeat(300) + ". Le traitement de nuit échoue. " + &"ü".repeat(300);
        let (s, _) = snippet(&text, "traitement nuit", SNIPPET_CHARS);
        assert!(s.contains("traitement de nuit"), "{s}");
    }

    #[test]
    fn terms_skip_stopwords_and_keep_digit_tokens() {
        assert_eq!(
            terms("how did the GRE2 v1 tunnel fail?"),
            vec!["gre2", "v1", "tunnel", "fail"]
        );
    }

    #[test]
    fn compact_hit_shape() {
        let m: Memory = serde_json::from_value(json!({
            "id": 7, "score": 0.73456, "text": "short", "category": "c", "wing": "w",
            "room": "r", "hall": "h", "timestamp": "2026-11-24T17:33:08Z",
            "session": "s", "author": "a@b", "superseded_by": 9,
        }))
        .unwrap();
        let v = compact_hit(&m, "q", "2026-11-30T00:00:00Z");
        assert_eq!(
            v,
            json!({"id": 7, "score": 0.73, "room": "r", "hall": "h", "date": "2026-11-24",
                   "superseded": true, "text": "short"})
        );
        let body = compact_find(&[m], "q", 2, None);
        assert_eq!(body["dropped"], 2);
        assert_eq!(body["hits"].as_array().unwrap().len(), 1);
        assert!(body.get("excluded").is_none());

        let excluded = std::collections::BTreeMap::from([("wing:support".to_string(), 7u64)]);
        let body = compact_find(&[], "q", 0, Some(&excluded));
        assert_eq!(body["excluded"], json!({"wing:support": 7}));
        assert!(body.get("dropped").is_none());
    }

    #[test]
    fn format_parse() {
        assert!(is_compact(Some("compact")).unwrap());
        assert!(!is_compact(Some("full")).unwrap());
        assert!(is_compact(Some("tiny")).is_err());
    }
}
