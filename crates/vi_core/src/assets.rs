use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;

/// Locates the `assets` directory: `VI_ASSETS` env var, then the working directory,
/// then up to five parents of the executable (covers `target/<profile>/` layouts).
pub fn find_assets_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("VI_ASSETS") {
        let path = PathBuf::from(dir);
        if path.is_dir() {
            return Ok(path);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let candidate = cwd.join("assets");
        if candidate.is_dir() {
            return Ok(candidate);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            let Some(current) = dir else { break };
            let candidate = current.join("assets");
            if candidate.is_dir() {
                return Ok(candidate);
            }
            dir = current.parent().map(Path::to_path_buf);
        }
    }
    bail!("assets directory not found (set VI_ASSETS or run from the project root)")
}

/// Reads and deserializes a RON file.
pub fn load_ron<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ron::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}
