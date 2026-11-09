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
