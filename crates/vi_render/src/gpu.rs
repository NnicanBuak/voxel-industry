use anyhow::{Context, Result};

/// DLLs of the DXC shader compiler. The DX12 backend needs them beside the executable.
const DXC_DLLS: [&str; 2] = ["dxcompiler.dll", "dxil.dll"];

fn dxc_beside_exe() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| DXC_DLLS.iter().all(|name| dir.join(name).is_file())))
        .unwrap_or(false)
}

/// Explicit native API choice. Automatic mode picks the platform default: DX12 on Windows
/// (Vulkan if the DXC DLLs are missing), Vulkan elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GraphicsBackend {
    #[default]
    Auto,
    Vulkan,
    Metal,
    Dx12,
}

impl std::str::FromStr for GraphicsBackend {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "vulkan" => Ok(Self::Vulkan),
            "metal" => Ok(Self::Metal),
            "dx12" => Ok(Self::Dx12),
            // NOTE: naga's GLSL output cannot read depth textures, which the render passes need.
            "gl" | "opengl" => anyhow::bail!("the OpenGL backend is not supported (auto, vulkan, metal, dx12)"),
            _ => anyhow::bail!("unknown graphics backend '{value}' (auto, vulkan, metal, dx12)"),
        }
    }
}

impl GraphicsBackend {
    /// APIs worth offering in a menu on this platform, `Auto` first.
    pub fn selectable() -> &'static [Self] {
        if cfg!(target_arch = "wasm32") {
            &[Self::Auto]
        } else if cfg!(target_os = "windows") {
            &[Self::Auto, Self::Dx12, Self::Vulkan]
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
            Self::Dx12 => "DirectX 12",
        }
    }

    /// Backends requested by `Auto`.
    fn platform_default() -> wgpu::Backends {
        if cfg!(target_arch = "wasm32") {
            wgpu::Backends::BROWSER_WEBGPU
        } else if cfg!(target_os = "windows") {
            if dxc_beside_exe() {
                wgpu::Backends::DX12
            } else {
                // NOTE: FXC, the DX12 fallback compiler, rejects the render shaders.
                log::warn!("{} not found beside the executable; Auto uses Vulkan instead of DX12",
                    DXC_DLLS.join(" and "));
                wgpu::Backends::VULKAN
            }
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
            Self::Dx12 => wgpu::Backends::DX12,
        };
        let mut descriptor = wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::from_env_or_default()
        };
        if dxc_beside_exe() {
            // WGPU_DX12_COMPILER still overrides this.
            descriptor.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::default_dynamic_dxc().with_env();
        }
        log::info!("graphics API request: {self:?}; validation flags: {:?}; DX12 compiler: {:?}",
            descriptor.flags, descriptor.backend_options.dx12.shader_compiler);
        wgpu::Instance::new(&descriptor)
    }
}

/// Device and queue shared by the voxel renderer and the UI.
pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipeline_cache: Option<std::sync::Arc<crate::ShaderCache>>,
}

impl Gpu {
    /// Picks a high-performance adapter. Requests the adapter's own limits because the
    /// brick pool needs storage bindings far above the WebGPU defaults (128 MiB).
    pub async fn new(instance: wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
            })
            .await
            .context("no compatible GPU adapter")?;
        let info = adapter.get_info();
        log::info!("GPU: {} ({:?})", info.name, info.backend);
        log::info!("GPU details: type={:?}; vendor=0x{:04x}; device=0x{:04x}; driver={:?}; driver_info={:?}",
            info.device_type, info.vendor, info.device, info.driver, info.driver_info);
        log::info!("GPU features: {:?}; limits: {:?}; downlevel: {:?}",
            adapter.features(), adapter.limits(), adapter.get_downlevel_capabilities());

        // Per-pass GPU timers when the hardware has them; rendering works without.
        let optional = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::PIPELINE_CACHE;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("vi device"),
                required_features: adapter.features() & optional,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("request_device failed")?;

        device.set_device_lost_callback(|reason, message| {
            if reason == wgpu::DeviceLostReason::Destroyed {
                log::info!("GPU device destroyed: {message}");
            } else {
                log::error!("GPU device lost: {reason:?}: {message}");
            }
        });

        let pipeline_cache = crate::ShaderCache::load(&device, &info);
        Ok(Self { instance, adapter, device, queue, pipeline_cache })
    }

    /// Instance with the platform's preferred backends.
    pub fn default_instance() -> wgpu::Instance {
        GraphicsBackend::Auto.instance()
    }
}

/// Reads an `Rgba8*` texture back to tightly packed RGBA bytes. Blocks until the copy is done.
pub fn read_texture_rgba8(gpu: &Gpu, texture: &wgpu::Texture) -> Result<Vec<u8>> {
    let width = texture.width();
    let height = texture.height();
    let unpadded = width * 4;
    let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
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
    gpu.queue.submit([encoder.finish()]);

    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::PollType::Wait).context("device poll")?;
    rx.recv().context("map callback dropped")?.context("buffer map failed")?;

    let data = slice.get_mapped_range();
    let mut out = Vec::with_capacity((unpadded * height) as usize);
    for row in 0..height {
        let start = (row * padded) as usize;
        out.extend_from_slice(&data[start..start + unpadded as usize]);
    }
    drop(data);
    buffer.unmap();
    Ok(out)
}
