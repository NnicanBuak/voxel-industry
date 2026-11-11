//! Where recordings live and how the F6 menu lists and deletes them.
//!
//! Files sit in `<user data>/recordings/`, next to the `saves/` folder and outside the repository:
//! `<name>.jsonl` (the recording), `<name>.summary.json` (what the list shows) and, for a world
//! that was not new, `<name>.start/world.sav` (the starting snapshot).

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::format::Mode;

pub const DIR_NAME: &str = "recordings";
pub const RECORDING_EXT: &str = "jsonl";
pub const SUMMARY_SUFFIX: &str = ".summary.json";
pub const SNAPSHOT_SUFFIX: &str = ".start";

/// `<user data>/recordings`; `VI_DATA` moves it together with the saves.
pub fn recordings_dir() -> Result<PathBuf> {
    Ok(vi_core::assets::user_data_dir()?.join(DIR_NAME))
}

/// UTC date and time of a Unix timestamp, without a calendar dependency.
pub fn civil(unix: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (unix / 86_400) as i64;
    let secs = (unix % 86_400) as u32;
    // Howard Hinnant's days-to-civil conversion.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day, secs / 3600, secs % 3600 / 60, secs % 60)
}

/// `2026-11-09_14-03-22_render` (UTC); sorts by time and is a safe file name.
pub fn new_name(unix: u64, mode: Mode) -> String {
    let (y, mo, d, h, mi, s) = civil(unix);
    let kind = match mode { Mode::Render => "render", Mode::World => "world" };
    format!("{y:04}-{mo:02}-{d:02}_{h:02}-{mi:02}-{s:02}_{kind}")
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct FrameStats {
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
}

/// Small sidecar for the list; the recording itself is only read by replays.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    pub name: String,
    pub mode: Mode,
    pub created_unix: u64,
    pub duration_s: f64,
    pub ticks: u64,
    pub frames: u64,
    pub hashes: u64,
    pub new_world: bool,
    pub rules_version: u32,
    pub git_commit: String,
    pub frame_ms: FrameStats,
    /// A recording that ended with Stop; `false` after a crash.
    pub complete: bool,
}

/// One row of the F6 list.
#[derive(Clone, Debug)]
pub struct Entry {
    pub summary: Summary,
    pub path: PathBuf,
    /// Recording plus snapshot, bytes.
    pub bytes: u64,
}

pub fn summary_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{SUMMARY_SUFFIX}"))
}

pub fn recording_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.{RECORDING_EXT}"))
}

pub fn snapshot_dir(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{SNAPSHOT_SUFFIX}"))
}

fn dir_bytes(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else { return 0 };
    entries.flatten().map(|e| e.metadata().map_or(0, |m| if m.is_dir() { dir_bytes(&e.path()) } else { m.len() })).sum()
}

/// Recordings newest first. Files without a readable summary are listed from what is known.
pub fn list(dir: &Path) -> Vec<Entry> {
    let Ok(read) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut entries: Vec<Entry> = read.flatten().filter_map(|item| {
        let path = item.path();
        if path.extension().and_then(|e| e.to_str()) != Some(RECORDING_EXT) { return None; }
        let name = path.file_stem()?.to_str()?.to_owned();
        let bytes = item.metadata().map_or(0, |m| m.len()) + dir_bytes(&snapshot_dir(dir, &name));
        let summary = std::fs::read_to_string(summary_path(dir, &name)).ok()
            .and_then(|text| serde_json::from_str::<Summary>(&text).ok())
            .unwrap_or_else(|| Summary {
                name: name.clone(), mode: if name.ends_with("world") { Mode::World } else { Mode::Render },
                created_unix: 0, duration_s: 0.0, ticks: 0, frames: 0, hashes: 0, new_world: true,
                rules_version: 0, git_commit: String::new(), frame_ms: FrameStats::default(), complete: false,
            });
        Some(Entry { summary, path, bytes })
    }).collect();
    entries.sort_by(|a, b| b.summary.name.cmp(&a.summary.name));
    entries
}

/// Removes a recording with its summary and snapshot. `name` must be a bare file stem, so a
/// crafted value can never reach outside `dir`.
pub fn delete(dir: &Path, name: &str) -> Result<()> {
    if name.is_empty() || name.contains(['/', '\\', ':']) || name.contains("..") {
        bail!("not a recording name: {name:?}");
    }
    let recording = recording_path(dir, name);
    anyhow::ensure!(recording.is_file(), "{} does not exist", recording.display());
    std::fs::remove_file(&recording).with_context(|| format!("deleting {}", recording.display()))?;
    let _ = std::fs::remove_file(summary_path(dir, name));
    let snapshot = snapshot_dir(dir, name);
    if snapshot.is_dir() {
        std::fs::remove_dir_all(&snapshot).with_context(|| format!("deleting {}", snapshot.display()))?;
    }
    Ok(())
}

/// Longest full recording name (including the `_render`/`_world` suffix), characters.
pub const MAX_NAME_CHARS: usize = 80;

/// The `_render`/`_world` suffix of a recording of `mode`; `list` falls back to it when the
/// summary is missing, so a rename keeps it.
pub fn kind_suffix(mode: Mode) -> &'static str {
    match mode { Mode::Render => "_render", Mode::World => "_world" }
}

/// Splits `name` into the user-editable part and the fixed type suffix of `mode`.
pub fn split_name(name: &str, mode: Mode) -> (&str, &'static str) {
    let suffix = kind_suffix(mode);
    (name.strip_suffix(suffix).unwrap_or(name), suffix)
}

/// Checks the user-editable part `base` of a new name and returns the full name
/// (`<base><suffix>`). Messages are shown in the F6 window as they are.
pub fn validate_new_name(dir: &Path, old: &str, base: &str, mode: Mode) -> std::result::Result<String, String> {
    let base = base.trim();
    if base.is_empty() { return Err("Имя не может быть пустым".into()); }
    if let Some(bad) = base.chars().find(|c| matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control()) {
        return Err(format!("Недопустимый символ в имени: {bad:?}"));
    }
    if base.ends_with('.') || base.contains("..") { return Err("Имя не может содержать «..» или заканчиваться точкой".into()); }
    let full = format!("{base}{}", kind_suffix(mode));
    if full.chars().count() > MAX_NAME_CHARS {
        return Err(format!("Имя слишком длинное: не больше {MAX_NAME_CHARS} символов вместе с «{}»", kind_suffix(mode)));
    }
    if full != old && (recording_path(dir, &full).exists() || summary_path(dir, &full).exists() || snapshot_dir(dir, &full).exists()) {
        return Err(format!("Запись с именем {full} уже существует"));
    }
    Ok(full)
}

/// Renames a recording with its summary and snapshot; returns the new full name. The type suffix is
/// kept, `new_base` replaces the rest. The header line inside the recording (name and snapshot
/// path) is rewritten, so the copy is written first and swapped in; on failure nothing changes.
pub fn rename(dir: &Path, old: &str, new_base: &str) -> Result<String> {
    if old.is_empty() || old.contains(['/', '\\', ':']) || old.contains("..") {
        bail!("not a recording name: {old:?}");
    }
    let old_recording = recording_path(dir, old);
    anyhow::ensure!(old_recording.is_file(), "{} does not exist", old_recording.display());
    let old_summary: Option<Summary> = std::fs::read_to_string(summary_path(dir, old)).ok()
        .and_then(|text| serde_json::from_str(&text).ok());
    let mode = old_summary.as_ref().map_or(if old.ends_with("world") { Mode::World } else { Mode::Render }, |s| s.mode);
    let new = validate_new_name(dir, old, new_base, mode).map_err(|e| anyhow::anyhow!(e))?;
    if new == old { return Ok(new); }

    let new_recording = recording_path(dir, &new);
    let temp = dir.join(format!("{new}.{RECORDING_EXT}.tmp"));
    let result = (|| -> Result<()> {
        use std::io::{BufRead, BufReader, BufWriter, Write};
        let mut reader = BufReader::new(std::fs::File::open(&old_recording)?);
        let mut first = String::new();
        reader.read_line(&mut first)?;
        let mut header: serde_json::Value = serde_json::from_str(first.trim()).context("header line")?;
        anyhow::ensure!(header["t"] == "header", "first line is not a header");
        header["name"] = serde_json::Value::String(new.clone());
        if header["start"]["kind"] == "snapshot" {
            header["start"]["file"] = serde_json::Value::String(format!("{new}{SNAPSHOT_SUFFIX}/world.sav"));
        }
        let mut out = BufWriter::new(std::fs::File::create(&temp)?);
        writeln!(out, "{}", serde_json::to_string(&header)?)?;
        std::io::copy(&mut reader, &mut out)?;
        out.flush()?;
        Ok(())
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temp);
        return Err(error).context("rewriting the recording");
    }

    let (old_snapshot, new_snapshot) = (snapshot_dir(dir, old), snapshot_dir(dir, &new));
    let has_snapshot = old_snapshot.is_dir();
    if has_snapshot {
        if let Err(error) = std::fs::rename(&old_snapshot, &new_snapshot) {
            let _ = std::fs::remove_file(&temp);
            return Err(error).with_context(|| format!("renaming {}", old_snapshot.display()));
        }
    }
    if let Err(error) = std::fs::rename(&temp, &new_recording) {
        let _ = std::fs::remove_file(&temp);
        if has_snapshot { let _ = std::fs::rename(&new_snapshot, &old_snapshot); }
        return Err(error).with_context(|| format!("creating {}", new_recording.display()));
    }
    if let Some(mut summary) = old_summary {
        summary.name = new.clone();
        std::fs::write(summary_path(dir, &new), serde_json::to_vec_pretty(&summary)?)
            .with_context(|| "writing the new summary")?;
    }
    // The new recording is complete; leftovers of the old name are best-effort.
    let _ = std::fs::remove_file(&old_recording);
    let _ = std::fs::remove_file(summary_path(dir, old));
    Ok(new)
}

/// `1.5 MiB` style size.
pub fn size_text(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB { format!("{:.1} MiB", b / KIB / KIB) } else { format!("{:.0} KiB", b / KIB) }
}

/// `1:05` style duration.
pub fn duration_text(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_time_matches_known_dates() {
        assert_eq!(civil(0), (1970, 1, 1, 0, 0, 0));
        // 2026-11-09 14:03:22 UTC.
        assert_eq!(civil(1_794_233_002), (2026, 11, 9, 14, 3, 22));
        assert_eq!(civil(951_782_400 + 86_399), (2000, 2, 29, 23, 59, 59));
        assert_eq!(new_name(1_794_233_002, Mode::Render), "2026-11-09_14-03-22_render");
    }

    fn rename_fixture(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vi-rec-rename-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(snapshot_dir(&dir, "a_render")).unwrap();
        let header = r#"{"t":"header","name":"a_render","start":{"kind":"snapshot","file":"a_render.start/world.sav"}}"#;
        std::fs::write(recording_path(&dir, "a_render"), format!("{header}\n{{\"t\":\"end\"}}\n")).unwrap();
        std::fs::write(snapshot_dir(&dir, "a_render").join("world.sav"), "x").unwrap();
        let summary = Summary {
            name: "a_render".into(), mode: Mode::Render, created_unix: 1, duration_s: 2.0, ticks: 3, frames: 4, hashes: 5,
            new_world: false, rules_version: 1, git_commit: String::new(), frame_ms: FrameStats::default(), complete: true,
        };
        std::fs::write(summary_path(&dir, "a_render"), serde_json::to_vec(&summary).unwrap()).unwrap();
        dir
    }

    #[test]
    fn name_validation_rejects_bad_names() {
        let dir = std::env::temp_dir().join("vi-rec-validate-none");
        let ok = |base: &str| validate_new_name(&dir, "x", base, Mode::World);
        assert_eq!(ok(" my run ").unwrap(), "my run_world");
        for bad in ["", "  ", "a/b", "a\\b", "a:b", "a*b", "a?b", "a\"b", "a<b", "a>b", "a|b", "a.", "a..b", "a\nb"] {
            assert!(ok(bad).is_err(), "{bad:?} must be rejected");
        }
        assert!(ok(&"x".repeat(MAX_NAME_CHARS)).is_err());
        assert!(ok(&"x".repeat(MAX_NAME_CHARS - "_world".len())).is_ok());
    }

    #[test]
    fn rename_moves_files_and_keeps_the_recording_listed() {
        let dir = rename_fixture("ok");
        let new = rename(&dir, "a_render", " Тест 1 ").unwrap();
        assert_eq!(new, "Тест 1_render");
        assert!(!recording_path(&dir, "a_render").exists() && !summary_path(&dir, "a_render").exists() && !snapshot_dir(&dir, "a_render").exists());
        let entries = list(&dir);
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].summary.name.as_str(), entries[0].summary.mode, entries[0].summary.ticks), ("Тест 1_render", Mode::Render, 3));
        let text = std::fs::read_to_string(recording_path(&dir, &new)).unwrap();
        let header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(header["name"], "Тест 1_render");
        assert_eq!(header["start"]["file"], "Тест 1_render.start/world.sav");
        assert!(text.lines().nth(1).unwrap().contains("end"));
        assert!(snapshot_dir(&dir, &new).join("world.sav").is_file());
        assert!(!dir.join(format!("{new}.jsonl.tmp")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_refuses_collision_and_leaves_files_untouched() {
        let dir = rename_fixture("collision");
        std::fs::write(recording_path(&dir, "b_render"), "{}").unwrap();
        let error = rename(&dir, "a_render", "b").unwrap_err().to_string();
        assert!(error.contains("уже существует"), "{error}");
        assert!(rename(&dir, "a_render", "bad/name").is_err());
        assert!(rename(&dir, "../a_render", "c").is_err());
        assert!(recording_path(&dir, "a_render").is_file() && snapshot_dir(&dir, "a_render").is_dir() && summary_path(&dir, "a_render").is_file());
        assert_eq!(rename(&dir, "a_render", "a").unwrap(), "a_render");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delete_refuses_paths_and_removes_all_files() {
        let dir = std::env::temp_dir().join(format!("vi-rec-store-{}", std::process::id()));
        std::fs::create_dir_all(snapshot_dir(&dir, "a")).unwrap();
        std::fs::write(recording_path(&dir, "a"), "{}").unwrap();
        std::fs::write(summary_path(&dir, "a"), "{}").unwrap();
        std::fs::write(snapshot_dir(&dir, "a").join("world.sav"), "x").unwrap();
        assert!(delete(&dir, "../a").is_err());
        assert!(delete(&dir, "a/b").is_err());
        assert_eq!(list(&dir).len(), 1);
        delete(&dir, "a").unwrap();
        assert!(list(&dir).is_empty() && !snapshot_dir(&dir, "a").exists() && !summary_path(&dir, "a").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
