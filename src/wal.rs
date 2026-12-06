use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Serialize;

use crate::util::now_rfc3339;

#[derive(Clone)]
pub struct Wal {
    path: Option<PathBuf>,
    /// `PALAZZO_WAL_REDACT=1`: memory content (`text`, `text_preview`, `query`,
    /// `caption`, `meta` values)
    /// is written as `{"sha256","chars"}` instead of clear text, so the audit
    /// trail keeps who/what/when/why without personal data at rest.
    redact: bool,
}

#[derive(Serialize)]
struct Entry<'a, T: Serialize> {
    timestamp: String,
    operation: &'a str,
    params: T,
}

impl Wal {
    pub fn from_env -> Self {
        let path = std::env::var("PALAZZO_WAL")
            .ok
            .map(PathBuf::from)
            .or_else(|| dirs_home.map(|h| h.join(".palazzo").join("wal.jsonl")));
        if let Some(p) = &path
            && let Some(parent) = p.parent
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let redact = std::env::var("PALAZZO_WAL_REDACT")
            .map(|v| {
                matches!(
                    v.trim.to_ascii_lowercase.as_str,
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        Self { path, redact }
    }

    #[cfg(test)]
    pub(crate) fn redacting(mut self) -> Self {
        self.redact = true;
        self
    }

    /// Test-only constructor with an explicit path (or `None` for the
    /// unconfigured case) — avoids env-var pollution between parallel tests.
    #[cfg(test)]
    pub(crate) fn with_path(path: Option<PathBuf>) -> Self {
        Self {
            path,
            redact: false,
        }
    }

    /// Best-effort logging for non-destructive operations. No WAL path
    /// configured is a deliberate no-op; write failures only warn.
    pub fn log<T: Serialize>(&self, operation: &str, params: &T) {
        let Some(path) = &self.path else {
            return;
        };
        if let Err(e) = write_entry(path, operation, params, self.redact) {
            tracing::warn!("wal: {e:#}");
        }
    }

    /// Like `log`, but errors when the entry cannot be durably appended —
    /// including when no WAL path is configured at all. Destructive operations
    /// (palace_delete, palace_delete_by_filter) call this and abort before
    /// touching Qdrant: the WAL is their only audit trail, so a delete that
    /// can't be logged must not happen.
    pub fn log_strict<T: Serialize>(&self, operation: &str, params: &T) -> anyhow::Result<> {
        let path = self
            .path
            .as_ref
            .ok_or_else(|| anyhow::anyhow!("WAL path not configured (set PALAZZO_WAL or HOME)"))?;
        write_entry(path, operation, params, self.redact)
    }
}

/// Keys whose string values are memory content, hashed under redaction:
/// full text (deletes log the whole payload), store previews, search queries
/// and image captions.
const CONTENT_KEYS: [&str; 4] = ["text", "text_preview", "query", "caption"];

fn digest(s: &str) -> serde_json::Value {
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(s.as_bytes);
    let hex: String = hash.iter.map(|b| format!("{b:02x}")).collect;
    serde_json::json!({ "sha256": hex, "chars": s.chars.count })
}

/// Replace content in place: string values under `text`/`query`, and every
/// value of a `meta` object. Ids, taxonomy, author, reason stay readable.
fn redact(v: &mut serde_json::Value) {
    match v {
        serde_json::Value::Object(map) => {
            for (k, val) in map.iter_mut {
                match (k.as_str, &*val) {
                    (k, serde_json::Value::String(s)) if CONTENT_KEYS.contains(&k) => {
                        *val = digest(s)
                    }
                    ("meta", serde_json::Value::Object(_)) => {
                        if let serde_json::Value::Object(m) = val {
                            for mv in m.values_mut {
                                if let serde_json::Value::String(s) = mv {
                                    *mv = digest(s);
                                }
                            }
                        }
                    }
                    _ => redact(val),
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut.for_each(redact),
        _ => {}
    }
}

fn write_entry<T: Serialize>(
    path: &Path,
    operation: &str,
    params: &T,
    redact_content: bool,
) -> anyhow::Result<> {
    let mut params = serde_json::to_value(params).context("wal serialize")?;
    if redact_content {
        redact(&mut params);
    }
    let entry = Entry {
        timestamp: now_rfc3339,
        operation,
        params,
    };
    let line = serde_json::to_string(&entry).context("wal serialize")?;
    append(path, &line).with_context(|| format!("wal append {}", path.display))?;
    Ok()
}

fn append(path: &Path, line: &str) -> std::io::Result<> {
    let mut f = OpenOptions::new.create(true).append(true).open(path)?;
    writeln!(f, "{line}")
}

fn dirs_home -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    #[test]
    fn redaction_hashes_content_keeps_audit_fields {
        // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
        let p = std::env::temp_dir.join(format!("palazzo-wal-redact-{}", std::process::id));
        let _ = std::fs::remove_file(&p);
        let w = Wal::with_path(Some(p.clone)).redacting;
        w.log_strict(
            "palace_delete",
            &serde_json::json!({
                "reason": "PII scrub", "ids": [7],
                "deleted": [{"id": 7, "text": "Jean Dupont, 12 rue X", "room": "r", "author": "a@b"}],
                "text_preview": "Jean Dupont, 12…", "image": {"caption": "photo de Jean Dupont"},
                "query": "jean dupont", "meta": {"title": "Dossier Dupont"},
            }),
        )
        .unwrap;
        let line = std::fs::read_to_string(&p).unwrap;
        assert!(
            !line.contains("Dupont") && !line.contains("dupont"),
            "{line}"
        );
        let v: serde_json::Value = serde_json::from_str(line.trim).unwrap;
        let d = &v["params"]["deleted"][0];
        assert_eq!(d["text"]["chars"], 21);
        assert_eq!(d["text"]["sha256"].as_str.unwrap.len, 64);
        assert_eq!(
            (d["room"].as_str, d["author"].as_str),
            (Some("r"), Some("a@b"))
        );
        assert_eq!(v["params"]["reason"], "PII scrub");
        assert_eq!(v["params"]["meta"]["title"]["chars"], 14);
        let _ = std::fs::remove_file(&p);
    }

    use super::Wal;
    use serde_json::json;

    fn temp_wal_path(tag: &str) -> std::path::PathBuf {
        // nosemgrep: rust.lang.security.temp-dir.temp-dir -- test-only scratch file under the OS temp dir
        std::env::temp_dir.join(format!(
            "palazzo-wal-test-{tag}-{}.jsonl",
            std::process::id
        ))
    }

    #[test]
    fn log_strict_errors_without_path {
        let wal = Wal::with_path(None);
        let err = wal.log_strict("op", &json!({"k": "v"})).unwrap_err;
        assert!(err.to_string.contains("not configured"), "{err:#}");
    }

    #[test]
    fn log_strict_appends_jsonl {
        let path = temp_wal_path("strict");
        let _ = std::fs::remove_file(&path);
        let wal = Wal::with_path(Some(path.clone));
        wal.log_strict("palace_delete", &json!({"id": 42})).unwrap;
        wal.log_strict("palace_delete", &json!({"id": 43})).unwrap;
        let content = std::fs::read_to_string(&path).unwrap;
        let lines: Vec<&str> = content.lines.collect;
        assert_eq!(lines.len, 2);
        let first: serde_json::Value = serde_json::from_str(lines[0]).unwrap;
        assert_eq!(first["operation"], "palace_delete");
        assert_eq!(first["params"]["id"], 42);
        assert!(first["timestamp"].as_str.unwrap.ends_with('Z'));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn log_without_path_is_silent_noop {
        let wal = Wal::with_path(None);
        wal.log("op", &json!({"k": "v"})); // must not panic
    }
}
