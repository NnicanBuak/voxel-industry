//! Driver pipeline cache reused across launches. The cache is specific to a GPU/driver;
//! wgpu rejects incompatible data and starts a fresh cache.
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub struct ShaderCache {
    pub(crate) pipeline: wgpu::PipelineCache,
    path: PathBuf,
    save_lock: Mutex<()>,
}

impl ShaderCache {
    pub(crate) fn load(device: &wgpu::Device, info: &wgpu::AdapterInfo) -> Option<Arc<Self>> {
        if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
            return None;
        }
        let key = wgpu::util::pipeline_cache_key(info)?;
        let path = std::env::current_exe()
            .ok()?
            .parent()?
            .join("gpu-cache")
            .join(key);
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
            "shader cache: {}",
            if data.is_some() { "loaded" } else { "new" }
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
            let temp = self.path.with_extension("temp");
            std::fs::write(&temp, &data)?;
            std::fs::rename(temp, &self.path)
        })();
        if let Err(error) = result {
            log::debug!("could not save shader cache: {error}");
        }
    }
}
