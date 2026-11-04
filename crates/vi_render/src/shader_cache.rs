//! Driver pipeline cache reused across launches. The cache is specific to a GPU/driver;
//! wgpu rejects incompatible data and starts a fresh cache.
//!
//! One file per shader-source version, shared by debug and release builds. A changed shader
//! starts a new file instead of growing the old one with entries no build will ask for again.
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Cache files kept per adapter, newest first; other worktrees may run other shader versions.
const KEPT_VERSIONS: usize = 4;

const SHADER_SOURCES: [&str; 17] = [
    include_str!("shaders/voxel_normal_update.wgsl"),
    include_str!("shaders/hvic.wgsl"),
    include_str!("shaders/rt_gbuffer.wgsl"),
    include_str!("shaders/rt_trace.wgsl"),
    include_str!("shaders/rt_light.wgsl"),
    include_str!("shaders/rt_gi.wgsl"),
    include_str!("shaders/clipmaps.wgsl"),
    include_str!("shaders/cached.wgsl"),
    include_str!("shaders/cached_gi.wgsl"),
    crate::shader_src::COMMON,
    include_str!("shaders/composite.wgsl"),
    include_str!("shaders/history_seed.wgsl"),
    include_str!("shaders/objects.wgsl"),
    include_str!("shaders/particles.wgsl"),
    include_str!("shaders/sample_lighting.wgsl"),
    include_str!("shaders/startup_preview.wgsl"),
    include_str!("shaders/world.wgsl"),
];

pub struct ShaderCache {
    pub(crate) pipeline: wgpu::PipelineCache,
    path: PathBuf,
    save_lock: Mutex<()>,
}

/// FNV-1a: stable across Rust releases, unlike `DefaultHasher`.
fn source_hash() -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for source in SHADER_SOURCES {
        for byte in source.bytes().chain([0]) {
            hash = (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

fn cache_dir() -> Option<PathBuf> {
    match std::env::var_os("LOCALAPPDATA") {
        Some(base) => Some(PathBuf::from(base).join("voxel-industry").join("gpu-cache")),
        None => Some(std::env::current_exe().ok()?.parent()?.join("gpu-cache")),
    }
}

/// Removes all but the newest [`KEPT_VERSIONS`] cache files of this adapter.
fn prune(dir: &Path, adapter: &str, current: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<_> = entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(adapter))
        .filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path())))
        .filter(|(_, path)| path != current)
        .collect();
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in files.into_iter().skip(KEPT_VERSIONS - 1) {
        let _ = std::fs::remove_file(path);
    }
}

impl ShaderCache {
    pub(crate) fn load(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let key = wgpu::util::pipeline_cache_key(info)?;
        let dir = cache_dir()?;
        let path = dir.join(format!("{key}-{:016x}", source_hash()));
        prune(&dir, &key, &path);
        let data = std::fs::read(&path).ok();
        // SAFETY: this private cache file is written exclusively from get_data below.
        // The adapter key and wgpu's header validation reject other devices/drivers.
        let pipeline = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("persistent renderer shaders"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        log::info!(
            "shader cache: {} {}",
            if data.is_some() { "loaded" } else { "new" },
            path.display()
        );
        Some(Arc::new(Self {
            pipeline,
            path,
            save_lock: Mutex::new(()),
        }))
    }

    /// Called by compilation workers, never by the frame loop.
    pub(crate) fn save(&self) {
        let Ok(_guard) = self.save_lock.lock() else {
            return;
        };
        let Some(data) = self.pipeline.get_data() else {
            return;
        };
        let result = (|| -> std::io::Result<()> {
            std::fs::create_dir_all(self.path.parent().expect("cache parent"))?;
            // Per process: a debug and a release build may save the same version at once.
            let temp = self.path.with_extension(format!("{}.temp", std::process::id()));
            std::fs::write(&temp, &data)?;
            std::fs::rename(temp, &self.path)
        })();
        if let Err(error) = result {
            log::warn!("could not save shader cache: {error}");
        }
    }

    /// Times one background compilation stage and saves the cache when the stage ends, so a
    /// game closed during a long cold compile keeps the stages that already finished.
    pub(crate) fn stage<'a>(cache: &'a Option<Arc<Self>>, name: &'static str) -> CompileStage<'a> {
        CompileStage { cache: cache.as_deref(), name, started: Instant::now() }
    }
}

pub(crate) struct CompileStage<'a> {
    cache: Option<&'a ShaderCache>,
    name: &'static str,
    started: Instant,
}

impl Drop for CompileStage<'_> {
    fn drop(&mut self) {
        let compiled = self.started.elapsed().as_secs_f32();
        if let Some(cache) = self.cache {
            cache.save();
        }
        log::info!("render pipelines: {} compiled in {compiled:.2}s", self.name);
    }
}
