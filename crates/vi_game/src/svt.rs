//! Streaming virtual textures of imported models: where packs live and the process-wide switch.
//!
//! Packs are baked offline (`cargo run -p vi_render --bin vt-bake`) into `<assets>/vt/<name>.vtmeta`
//! + `.vtpack`. A model without a matching pack, or with SVT off, keeps regular textures; the
//! choice is made at load time because virtualized UDIM meshes are merged back into one draw.
use std::{
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};
use vi_render::{ModelAsset, SvtSettings, VirtualTextureSet};

struct Config {
    /// `None`: SVT disabled.
    packs: Option<PathBuf>,
    settings: SvtSettings,
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Called once at startup. Without it (tests) models load with regular textures.
pub fn init(packs: Option<PathBuf>, settings: SvtSettings) {
    if let Some(dir) = &packs {
        log::info!("streaming virtual textures: packs in {}, budget {} MiB", dir.display(), settings.budget_mib);
    } else {
        log::info!("streaming virtual textures disabled");
    }
    let _ = CONFIG.set(Config { packs, settings });
}

/// Renderer settings chosen at startup.
pub fn settings() -> SvtSettings {
    CONFIG.get().map(|c| c.settings).unwrap_or_default()
}

/// Attaches `<packs>/<name>.vtmeta` to an embedded model, before roots or clips are changed.
pub fn attach(asset: &mut ModelAsset, name: &str) {
    if let Some(dir) = CONFIG.get().and_then(|c| c.packs.as_deref()) {
        attach_meta(asset, &dir.join(format!("{name}.vtmeta")));
    }
}

/// Model loaded from a file: a pack beside it wins over one in the assets folder.
pub fn attach_file(asset: &mut ModelAsset, model: &Path) {
    let Some(dir) = CONFIG.get().and_then(|c| c.packs.as_deref()) else { return };
    let beside = model.with_extension("vtmeta");
    let named = model.file_stem().map(|stem| dir.join(stem).with_extension("vtmeta"));
    if let Some(meta) = std::iter::once(beside).chain(named).find(|p| p.is_file()) {
        attach_meta(asset, &meta);
    }
}

fn attach_meta(asset: &mut ModelAsset, meta: &Path) {
    if !meta.is_file() {
        return;
    }
    match VirtualTextureSet::open(meta).and_then(|set| asset.attach_virtual_textures(Arc::new(set))) {
        Ok(()) => log::info!("virtual textures attached from {}", meta.display()),
        Err(error) => log::warn!("{}: keeping regular textures: {error:#}", meta.display()),
    }
}
