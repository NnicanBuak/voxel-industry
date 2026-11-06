//! Device-level pipeline registry and persistent driver cache.
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use crate::renderer::{BasePipelines, VoxelRenderer};

pub struct ShaderCache {
    pub(crate) pipeline: Option<wgpu::PipelineCache>,
    path: Option<PathBuf>,
    save_lock: Mutex<()>,
    write_denied: AtomicBool,
    base: Mutex<HashMap<wgpu::TextureFormat, BasePipelines>>,
    previews: Mutex<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
    rt: OnceLock<crate::rt::RtPipelines>,
    rt_started: AtomicBool,
    pub(crate) rt_self_test: OnceLock<Result<crate::rt::caps::SelfTest, String>>,
    rt_gi: OnceLock<crate::rt::GiPipelines>,
    cached: OnceLock<crate::cached::CachedPipelines>,
    cached_started: AtomicBool,
    pub(crate) hvic: OnceLock<crate::hvic::HvicPipelines>,
    pub(crate) cached_gi: OnceLock<wgpu::RenderPipeline>,
    pub(crate) models: OnceLock<crate::model_gpu::ModelPipelines>,
    pub(crate) impostors: [OnceLock<wgpu::RenderPipeline>; 9],
    pub(crate) wireframe: OnceLock<crate::renderer::WireframePipelines>,
    pub(crate) vortex: OnceLock<wgpu::RenderPipeline>,
    modes: Mutex<HashMap<u8, Arc<OnceLock<crate::renderer::PreparedModePipelines>>>>,
    pub(crate) shadowed_scene: OnceLock<crate::renderer::ScenePipelines>,
}

fn cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let base = PathBuf::from(std::env::var_os("LOCALAPPDATA")?);
    #[cfg(target_os = "macos")]
    let base = PathBuf::from(std::env::var_os("HOME")?).join("Library").join("Caches");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".cache")))?;
    base.is_absolute().then(|| base.join("VoxelIndustry").join("Cache").join("Shaders"))
}

impl ShaderCache {
    pub(crate) fn load(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        let supported = device.features().contains(wgpu::Features::PIPELINE_CACHE);
        let key = wgpu::util::pipeline_cache_key(info);
        let path = if let (true, Some(key), Some(dir)) = (supported, key, cache_dir()) {
            match std::fs::create_dir_all(&dir) {
                Ok(()) => Some(dir.join(format!("{key}-wgpu30-v1.bin"))),
                Err(error) => {
                    log::warn!("shader cache disabled at {}: {error}", dir.display());
                    None
                }
            }
        } else {
            log::info!("persistent shader cache unavailable on {:?} or cache directory unset", info.backend);
            None
        };
        let data = path.as_ref().and_then(|path| match std::fs::read(path) {
            Ok(data) => {
                log::info!("shader cache read {} bytes from {}", data.len(), path.display());
                Some(data)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                log::info!("shader cache cold at {}", path.display());
                None
            }
            Err(error) => {
                log::warn!("shader cache read failed at {}: {error}", path.display());
                None
            }
        });
        // The driver keys individual descriptors. wgpu checks binary compatibility and
        // falls back to an empty cache. Only get_data() blobs are written to this file.
        let pipeline = path.as_ref().map(|_| unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("persistent renderer shaders"),
                data: data.as_deref(),
                fallback: true,
            })
        });
        Some(Arc::new(Self {
            pipeline,
            path,
            save_lock: Mutex::new(()),
            write_denied: AtomicBool::new(false),
            base: Mutex::new(HashMap::new()),
            previews: Mutex::new(HashMap::new()),
            rt: OnceLock::new(),
            rt_started: AtomicBool::new(false),
            rt_self_test: OnceLock::new(),
            rt_gi: OnceLock::new(),
            cached: OnceLock::new(),
            cached_started: AtomicBool::new(false),
            hvic: OnceLock::new(),
            cached_gi: OnceLock::new(),
            models: OnceLock::new(),
            impostors: Default::default(),
            wireframe: OnceLock::new(),
            vortex: OnceLock::new(),
            modes: Mutex::new(HashMap::new()),
            shadowed_scene: OnceLock::new(),
        }))
    }

    pub(crate) fn base_pipelines(&self, device: &wgpu::Device, format: wgpu::TextureFormat) -> BasePipelines {
        self.base_pipelines_with_progress(device, format, |_| {})
    }

    fn base_pipelines_with_progress(
        &self, device: &wgpu::Device, format: wgpu::TextureFormat, stage_done: impl Fn(u8),
    ) -> BasePipelines {
        let mut base = self.base.lock().unwrap();
        base.entry(format).or_insert_with(|| {
            let pipelines = VoxelRenderer::compile_base_pipelines(device, format, self.pipeline.as_ref(), stage_done);
            self.save();
            pipelines
        }).clone()
    }

    /// Reports completed startup stages as a percentage. The driver may serve a pipeline
    /// from its disk cache, so this is progress through preparation, not elapsed compile time.
    pub fn warm_up(
        self: &Arc<Self>, device: &wgpu::Device, format: wgpu::TextureFormat, rt: bool, cached: bool,
    ) -> Option<std::sync::mpsc::Receiver<u8>> {
        let (progress, receiver) = std::sync::mpsc::channel();
        let cache = self.clone();
        let device = device.clone();
        let cached = !rt && cached && crate::cached::CachedRenderer::supported(&device, (1, 1));
        if let Err(error) = crate::spawn_pipeline("menu-pipelines", move || {
            const BASE_STAGES: u8 = 5;
            let total = u16::from(BASE_STAGES) + u16::from(rt || cached);
            let report = |completed: u8| {
                let _ = progress.send((u16::from(completed) * 100 / total) as u8);
            };
            let base = cache.base_pipelines_with_progress(&device, format, report);
            report(BASE_STAGES);
            if rt {
                cache.rt_started.store(true, Ordering::Release);
                cache.compile_rt_once(&device, &base.layout);
            } else if cached {
                cache.cached_started.store(true, Ordering::Release);
                cache.compile_cached_once(&device, &base.layout);
            }
            if rt || cached { report(BASE_STAGES + 1); }
            log::info!("menu shader warm-up complete");
        }) {
            log::warn!("could not start menu pipeline compilation: {error}");
            return None;
        }
        Some(receiver)
    }

    fn compile_rt_once(&self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> &crate::rt::RtPipelines {
        self.rt.get_or_init(|| {
            let pipelines = VoxelRenderer::compile_rt_pipelines(device, layout, self.pipeline.as_ref());
            self.save();
            pipelines
        })
    }

    fn compile_cached_once(
        self: &Arc<Self>, device: &wgpu::Device, layout: &wgpu::BindGroupLayout,
    ) -> &crate::cached::CachedPipelines {
        self.cached.get_or_init(|| {
            let persistent = Some(self.clone());
            let _stage = Self::stage(&persistent, "cached geometry");
            crate::cached::CachedRenderer::compile(device, layout, self.pipeline.as_ref())
        })
    }

    pub(crate) fn request_rt(
        self: &Arc<Self>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<crate::rt::RtPipelines> {
        if let Some(pipelines) = self.rt.get() { return Some(pipelines.clone()); }
        if !self.rt_started.swap(true, Ordering::AcqRel) {
            let cache = self.clone();
            let worker_device = device.clone();
            let worker_layout = layout.clone();
            if let Err(error) = crate::spawn_pipeline("rt-pipelines", move || {
                cache.compile_rt_once(&worker_device, &worker_layout);
            }) {
                log::warn!("could not start RT pipeline compilation: {error}");
                return Some(self.compile_rt_once(device, layout).clone());
            }
        }
        None
    }

    pub(crate) fn preview_pipeline(
        &self,
        format: wgpu::TextureFormat,
        compile: impl FnOnce() -> wgpu::RenderPipeline,
    ) -> wgpu::RenderPipeline {
        self.previews.lock().unwrap().entry(format).or_insert_with(compile).clone()
    }

    pub(crate) fn mode_pipelines(
        &self,
        variant: u8,
        compile: impl FnOnce() -> crate::renderer::PreparedModePipelines,
    ) -> crate::renderer::PreparedModePipelines {
        let entry = self.modes.lock().unwrap().entry(variant).or_default().clone();
        entry.get_or_init(compile).clone()
    }

    pub(crate) fn rt_gi_pipelines(
        &self,
        device: &wgpu::Device,
        scene: &wgpu::BindGroupLayout,
        trace: &wgpu::BindGroupLayout,
    ) -> crate::rt::GiPipelines {
        self.rt_gi.get_or_init(|| crate::rt::RtGi::compile(device, scene, trace, self.pipeline.as_ref())).clone()
    }

    pub(crate) fn request_cached(
        self: &Arc<Self>,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> Option<crate::cached::CachedPipelines> {
        if let Some(pipelines) = self.cached.get() { return Some(pipelines.clone()); }
        if !self.cached_started.swap(true, Ordering::AcqRel) {
            let cache = self.clone();
            let worker_device = device.clone();
            let worker_layout = layout.clone();
            if let Err(error) = crate::spawn_pipeline("cached-geometry-pipelines", move || {
                cache.compile_cached_once(&worker_device, &worker_layout);
            }) {
                log::warn!("could not start cached pipeline compilation: {error}");
                return Some(self.compile_cached_once(device, layout).clone());
            }
        }
        None
    }

    pub(crate) fn cached_pending(&self) -> bool {
        self.cached_started.load(Ordering::Acquire) && self.cached.get().is_none()
    }

    pub(crate) fn save_background(self: &Arc<Self>) {
        if self.path.is_none() || self.write_denied.load(Ordering::Relaxed) { return; }
        let cache = self.clone();
        if let Err(error) = crate::spawn_pipeline("save-pipeline-cache", move || cache.save()) {
            log::warn!("could not start shader cache save: {error}");
        }
    }

    /// Called by compilation workers; keep the previous file on a failed write.
    pub(crate) fn save(&self) {
        let (Some(path), Some(pipeline)) = (&self.path, &self.pipeline) else { return };
        let Ok(_guard) = self.save_lock.lock() else { return };
        if self.write_denied.load(Ordering::Relaxed) { return; }
        let Some(data) = pipeline.get_data() else { return };
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let temp = path.with_extension(format!("{}.{}.{}.tmp", std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()));
        let result = (|| -> io::Result<()> {
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
            file.write_all(&data)?;
            file.sync_all()?;
            drop(file);
            // std::fs::rename replaces an existing file on Windows as well as Unix.
            std::fs::rename(&temp, path)
        })();
        match result {
            Ok(()) => log::info!("shader cache saved {} bytes to {}", data.len(), path.display()),
            Err(error) => {
                let _ = std::fs::remove_file(&temp);
                if error.kind() == io::ErrorKind::PermissionDenied {
                    self.write_denied.store(true, Ordering::Relaxed);
                }
                log::warn!("shader cache write failed at {}: {error}", path.display());
            }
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

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "requires Vulkan ray query; verifies the menu warm-up worker"]
    fn menu_warmup_finishes_after_selected_pipelines_are_ready() {
        let gpu = pollster::block_on(crate::Gpu::with_ray_tracing(
            crate::GraphicsBackend::Vulkan.instance(), None,
        )).unwrap();
        assert!(gpu.ray_tracing);
        let cache = gpu.pipeline_cache.unwrap();
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        for rt in [false, true] {
            let updates = cache.warm_up(&gpu.device, format, rt, true).unwrap();
            let mut previous = 0;
            loop {
                let percent = updates.recv_timeout(std::time::Duration::from_secs(90)).unwrap();
                assert!((previous..=100).contains(&percent));
                previous = percent;
                if percent == 100 { break; }
            }
            assert!(if rt { cache.rt.get().is_some() } else { cache.cached.get().is_some() });
            assert!(cache.rt_self_test.get().is_none());
        }
    }
}
