use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;

/// Files kept beside the executable so the player can edit them. Everything else that shapes
/// the game (world generation, effects) lives in code.
const DEFAULT_ASSETS: [(&str, &[u8]); 1] = [(
    "materials.ron",
    include_bytes!("../../../assets/materials.ron"),
)];

/// Directory for saves and player preferences: `VI_DATA` when set, otherwise the per-user
/// application data folder (`%LOCALAPPDATA%`, `$XDG_DATA_HOME` or `~/.local/share`,
/// `~/Library/Application Support`), falling back to `userdata` beside the executable.
pub fn user_data_dir() -> Result<PathBuf> {
    let path = user_data_path(std::env::current_exe().ok().as_deref());
    std::fs::create_dir_all(&path)
        .with_context(|| format!("creating user data directory {}", path.display()))?;
    Ok(path)
}

fn user_data_path(exe: Option<&Path>) -> PathBuf {
    let env = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    if let Some(path) = env("VI_DATA") {
        return path;
    }
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|home| home.join("Library/Application Support"))
    } else {
        env("XDG_DATA_HOME").or_else(|| env("HOME").map(|home| home.join(".local/share")))
    };
    match base {
        Some(base) => base.join("voxel-industry"),
        None => exe.and_then(Path::parent).unwrap_or(Path::new(".")).join("userdata"),
    }
}

/// Prepares assets beside the executable, or in the explicit `VI_ASSETS` directory.
/// A new build restores embedded defaults; edits survive subsequent launches of that build.
/// The `.build-id` marker lives in the selected assets folder, including a `VI_ASSETS` override.
/// An unmarked folder is treated as the first launch of a new build.
/// Loading an older materials list may subsequently append missing compression entries.
pub fn find_assets_dir(build_id: &str) -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating executable for assets")?;
    let override_dir = std::env::var_os("VI_ASSETS").filter(|path| !path.is_empty());
    prepare_assets_dir_for_build(&exe, override_dir.as_deref(), build_id)
}

fn prepare_assets_dir_for_build(exe: &Path, override_dir: Option<&OsStr>, build_id: &str) -> Result<PathBuf> {
    let path = match override_dir {
        Some(path) => PathBuf::from(path),
        None => exe
            .parent()
            .context("executable has no parent directory")?
            .join("assets"),
    };
    std::fs::create_dir_all(&path)
        .with_context(|| format!("creating assets directory {}", path.display()))?;
    let marker = path.join(".build-id");
    let previous = match std::fs::read_to_string(&marker) {
        Ok(value) => Some(value),
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(error) => return Err(error).context("reading assets build identifier"),
    };
    let reset = previous.as_deref() != Some(build_id);
    for (name, data) in DEFAULT_ASSETS {
        let destination = path.join(name);
        if reset {
            std::fs::write(&destination, data)
                .with_context(|| format!("restoring build default {}", destination.display()))?;
            continue;
        }
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&destination)
        {
            Ok(mut file) => {
                file.write_all(data).with_context(|| {
                    format!("extracting embedded asset {}", destination.display())
                })?;
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists && destination.is_file() => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("creating asset {}", destination.display()))
            }
        }
    }
    if reset {
        std::fs::write(&marker, build_id).context("writing assets build identifier")?;
    }
    Ok(path)
}

/// Reads and deserializes a RON file.
pub fn load_ron<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ron::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepare_assets_dir(exe: &Path, override_dir: Option<&OsStr>) -> Result<PathBuf> {
        prepare_assets_dir_for_build(exe, override_dir, "build-a")
    }

    #[test]
    fn edits_survive_relaunch_but_new_build_restores_defaults() {
        let directory = TestDir::new();
        let assets = prepare_assets_dir(&directory.exe(), None).unwrap();
        let materials = assets.join("materials.ron");
        std::fs::write(&materials, "custom materials").unwrap();
        prepare_assets_dir(&directory.exe(), None).unwrap();
        assert_eq!(std::fs::read_to_string(&materials).unwrap(), "custom materials");
        prepare_assets_dir_for_build(&directory.exe(), None, "build-b").unwrap();
        assert_eq!(std::fs::read(&materials).unwrap(), DEFAULT_ASSETS[0].1);
        assert_eq!(std::fs::read_to_string(assets.join(".build-id")).unwrap(), "build-b");
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path =
                std::env::temp_dir().join(format!("vi-assets-{}-{stamp}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn exe(&self) -> PathBuf {
            self.0.join("game.exe")
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn empty_install_extracts_loadable_defaults_next_to_executable() {
        let directory = TestDir::new();
        let assets = prepare_assets_dir(&directory.exe(), None).unwrap();
        assert_eq!(assets, directory.0.join("assets"));
        for (name, data) in DEFAULT_ASSETS {
            assert_eq!(std::fs::read(assets.join(name)).unwrap(), data);
        }
        let materials = crate::MaterialRegistry::load(&assets.join("materials.ron")).unwrap();
        assert!(materials.require("regolith").is_ok());
    }

    #[test]
    fn missing_default_is_restored_without_changing_existing_or_user_files() {
        let directory = TestDir::new();
        let assets = prepare_assets_dir(&directory.exe(), None).unwrap();
        let preserved = [
            ("notes.txt", b"player notes".as_slice()),
        ];
        for (name, data) in preserved {
            std::fs::write(assets.join(name), data).unwrap();
        }
        std::fs::remove_file(assets.join("materials.ron")).unwrap();
        prepare_assets_dir(&directory.exe(), None).unwrap();
        assert_eq!(
            std::fs::read(assets.join("materials.ron")).unwrap(),
            DEFAULT_ASSETS[0].1
        );
        for (name, data) in preserved {
            assert_eq!(std::fs::read(assets.join(name)).unwrap(), data);
        }
    }

    #[test]
    fn explicit_override_is_initialized_instead_of_executable_directory() {
        let directory = TestDir::new();
        let override_dir = directory.0.join("custom-data");
        assert_eq!(
            prepare_assets_dir(&directory.exe(), Some(override_dir.as_os_str())).unwrap(),
            override_dir
        );
        assert!(override_dir.join("materials.ron").is_file());
        assert!(!directory.0.join("assets").exists());
    }

    #[test]
    fn conflicting_directory_is_reported_without_replacing_it() {
        let directory = TestDir::new();
        let conflict = directory.0.join("assets/materials.ron");
        std::fs::create_dir_all(&conflict).unwrap();
        let error = prepare_assets_dir(&directory.exe(), None).unwrap_err();
        assert!(error.to_string().contains("materials.ron"));
        assert!(conflict.is_dir());
    }
}
