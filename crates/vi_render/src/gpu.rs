use anyhow::{Context, Result};

/// Explicit native API choice. Only Vulkan (hardware ray tracing through Vulkan ray query) and,
/// later, Metal are supported; DirectX 12 is not. `Auto` picks the platform default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsBackend {
    // NOTE: "dx12" stays readable so settings saved by older builds still load.
    #[default]
    #[serde(alias = "dx12")]
    Auto,
    Vulkan,
    Metal,
}

impl std::str::FromStr for GraphicsBackend {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "vulkan" => Ok(Self::Vulkan),
            "metal" => Ok(Self::Metal),
            "dx12" | "directx12" => anyhow::bail!("DirectX 12 is not supported (auto, vulkan, metal)"),
            // NOTE: naga's GLSL output cannot read depth textures, which the render passes need.
            "gl" | "opengl" => anyhow::bail!("the OpenGL backend is not supported (auto, vulkan, metal)"),
            _ => anyhow::bail!("unknown graphics backend '{value}' (auto, vulkan, metal)"),
        }
    }
}

impl GraphicsBackend {
    /// APIs worth offering in a menu on this platform, `Auto` first.
    pub fn selectable() -> &'static [Self] {
        if cfg!(target_os = "windows") {
            &[Self::Auto, Self::Vulkan]
        } else if cfg!(target_os = "macos") {
            &[Self::Auto, Self::Metal]
        } else {
            &[Self::Auto, Self::Vulkan]
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (platform default)",
            Self::Vulkan => "Vulkan",
            Self::Metal => "Metal",
        }
    }

    /// Backends requested by `Auto`.
    fn platform_default() -> wgpu::Backends {
        if cfg!(target_os = "windows") {
            wgpu::Backends::VULKAN
        } else if cfg!(target_os = "macos") {
            // NOTE: wgpu builds its Vulkan backend on macOS only with `vulkan-portability`
            // (plus MoltenVK installed); without it Metal is the only adapter that exists.
            wgpu::Backends::VULKAN | wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN
        }
    }

    pub fn instance(self) -> wgpu::Instance {
        let backends = match self {
            Self::Auto => Self::platform_default(),
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Metal => wgpu::Backends::METAL,
        };
        let descriptor = wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle_from_env()
        };
        log::info!("graphics API request: {self:?}; validation flags: {:?}", descriptor.flags);
        wgpu::Instance::new(descriptor)
    }
}

/// High-performance adapter by default; `VI_GPU_POWER=low` picks the integrated one, which lets
/// benchmarks compare both GPUs of a machine.
fn power_preference() -> wgpu::PowerPreference {
    match std::env::var("VI_GPU_POWER").as_deref() {
        Ok("low") => wgpu::PowerPreference::LowPower,
        _ => wgpu::PowerPreference::HighPerformance,
    }
}

/// Device and queue shared by the voxel renderer and the UI.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
    /// The device was created with ray query and acceleration structures; see [`Gpu::with_ray_tracing`].
    pub ray_tracing: bool,
    lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Gpu {
    /// Picks a high-performance adapter. Requests the adapter's own limits because the
    /// brick pool needs storage bindings far above the WebGPU defaults (128 MiB).
    pub async fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self> {
        Self::create(instance, surface, |_| false, true).await
    }

    /// Like [`Gpu::new`], and also enables ray query when the adapter offers it (`ray_tracing` tells
    /// whether it did). The feature is experimental in wgpu and stays off for the regular device.
    pub async fn with_ray_tracing(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self> {
        Self::create(instance, surface, |_| true, true).await
    }

    /// Like [`Gpu::with_ray_tracing`], but asks `wanted` about the chosen adapter first, so the
    /// caller can enable ray query only on hardware worth it.
    pub async fn with_ray_tracing_where(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        wanted: impl FnOnce(&wgpu::AdapterInfo) -> bool,
    ) -> Result<Self> {
        Self::create(instance, surface, wanted, true).await
    }

    /// Create a menu-only device without opening or writing the world pipeline cache.
    pub async fn menu_device(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>,
        wanted: impl FnOnce(&wgpu::AdapterInfo) -> bool) -> Result<Self> {
        Self::create(instance, surface, wanted, false).await
    }

    async fn create(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
        wanted: impl FnOnce(&wgpu::AdapterInfo) -> bool,
        load_cache: bool,
    ) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: power_preference(),
                force_fallback_adapter: false,
                compatible_surface: surface,
                apply_limit_buckets: false,
            })
            .await
            .context("no compatible GPU adapter")?;
        let info = adapter.get_info();
        log::info!("GPU: {} ({:?})", info.name, info.backend);
        log::info!("GPU details: type={:?}; vendor=0x{:04x}; device=0x{:04x}; driver={:?}; driver_info={:?}",
            info.device_type, info.vendor, info.device, info.driver, info.driver_info);
        crate::configure_pipeline_gate(info.vendor);
        log::info!("GPU features: {:?}; limits: {:?}; downlevel: {:?}",
            adapter.features(), adapter.limits(), adapter.get_downlevel_capabilities());

        // Per-pass GPU timers when the hardware has them; rendering works without. Timestamps
        // between passes measure the whole frame, gaps and untimed work included.
        let optional = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::PIPELINE_CACHE | wgpu::Features::TEXTURE_COMPRESSION_BC;
        let mut required_features = adapter.features() & optional;
        let want_ray_tracing = wanted(&info);
        let ray_tracing = want_ray_tracing && adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        if want_ray_tracing && !ray_tracing {
            log::warn!("ray query is not available on {}", info.name);
        }
        if ray_tracing {
            required_features |= wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vi device"),
                required_features,
                required_limits: adapter.limits(),
                // SAFETY: the experimental ray query feature is only requested for the RT renderer,
                // which validates acceleration structures with a startup self-test.
                experimental_features: if ray_tracing {
                    unsafe { wgpu::ExperimentalFeatures::enabled() }
                } else {
                    wgpu::ExperimentalFeatures::disabled()
                },
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("request_device failed")?;

        let lost = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_lost = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            if reason == wgpu::DeviceLostReason::Destroyed {
                log::info!("GPU device destroyed: {message}");
            } else {
                callback_lost.store(true, std::sync::atomic::Ordering::Release);
                log::error!("GPU device lost: {reason:?}: {message}");
            }
        });

        let pipeline_cache = if load_cache { crate::ShaderCache::load(&device, &info) } else { None };
        if pipeline_cache.as_ref().is_some_and(|cache| cache.recovery_exhausted()) {
            anyhow::bail!("Shader compilation repeatedly crashed in every recovery mode. See the diagnostic log; changing the GPU driver or shaders resets recovery. VI_SHADER_RECOVERY_RESET=1 retries the original mode.");
        }
        Ok(Self { instance, adapter, device, queue, pipeline_cache, ray_tracing, lost })
    }

    /// An actual device loss, not an ordinary surface/swapchain interruption.
    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Instance with the platform's preferred backends.
    pub fn default_instance() -> wgpu::Instance {
        GraphicsBackend::Auto.instance()
    }
}

/// Reads an `Rgba8*` texture back to tightly packed RGBA bytes. Blocks until the copy is done.
pub fn read_texture_rgba8(gpu: &Gpu, texture: &wgpu::Texture) -> Result<Vec<u8>> {
    read_texture_rgba8_on(&gpu.device, &gpu.queue, texture)
}

/// [`read_texture_rgba8`] for a device that is not owned by a [`Gpu`] (Bevy's render device).
pub fn read_texture_rgba8_on(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Result<Vec<u8>> {
    let width = texture.width();
    let height = texture.height();
    let unpadded = width * 4;
    let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(height) },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    queue.submit([encoder.finish()]);

    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).context("device poll")?;
    rx.recv().context("map callback dropped")?.context("buffer map failed")?;

    let data = slice.get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((unpadded * height) as usize);
    for row in 0..height {
        let start = (row * padded) as usize;
        out.extend_from_slice(&data[start..start + unpadded as usize]);
    }
    drop(data);
    buffer.unmap();
    Ok(out)
}
