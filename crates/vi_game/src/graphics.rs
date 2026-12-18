//! Graphics preferences shared by the Esc menu and command-line overrides.

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use vi_render::{wgpu::PresentMode, GraphicsBackend, LightingQuality, ShadowMode, MIN_RENDER_SCALE};
use winit::keyboard::KeyCode;

use crate::args::Args;
use crate::quality::{Preset, Quality, QualityOptions};

pub const USER_GRAPHICS_FILE: &str = "graphics.user.ron";

const POTATO_RENDER_HEIGHT: f32 = 480.0;
const POTATO_STREAM_RADIUS_M: f32 = 38.4;

/// Accepted range of [`GraphicsSettings::voxel_distance_chunks`], 8³ chunks. Matches the former
/// ×0.25..×4 multiplier at 1080p and 75° FOV, where ×1 reached [`DEFAULT_VOXEL_DISTANCE_CHUNKS`].
pub const VOXEL_DISTANCE_RANGE: std::ops::RangeInclusive<u32> = 44..=704;
pub const DEFAULT_VOXEL_DISTANCE_CHUNKS: u32 = 176;
/// Voxels per chunk edge for [`GraphicsSettings::voxel_distance_chunks`].
const DISTANCE_CHUNK_VOXELS: f32 = 8.0;

/// Absolute draw ranges in metres from the camera. `None` keeps the value that `voxel_detail`,
/// `voxel_distance` (Voxel Distance in chunks) and `object_draw_radius_m` give, so old files behave as before.
/// An exact/near/far radius given here replaces Voxel Distance and the detail setting for the LOD ladder.
///
/// The voxel LOD ladder has one scale: `exact_voxel_radius_m`, `near_lod_radius_m` and
/// `far_lod_radius_m` all set it, and the first one given (in that order) wins; the others are
/// then derived from it and shown in the F3 overlay. Values the planet size cannot show are
/// clamped by the renderer; the overlay prints what is really in force.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DrawRanges {
    /// Exact (1-voxel) detail ends at this distance.
    pub exact_voxel_radius_m: Option<f32>,
    /// Cells under 8 voxels (0.8 m) end at this distance.
    pub near_lod_radius_m: Option<f32>,
    /// Graded detail ends here; beyond it cells are region-sized.
    pub far_lod_radius_m: Option<f32>,
    /// Caps the distance of object (model and building) shadows.
    pub shadow_radius_m: Option<f32>,
    /// Granular simulation (sand) runs within this distance of the player; default 50 m.
    pub simulation_radius_m: Option<f32>,
    /// Caps how far exact regions are streamed to the GPU (adaptive range shrinks below it).
    pub streaming_radius_m: Option<f32>,
}

/// Default radius of the granular simulation around the player, metres.
pub const DEFAULT_SIMULATION_RADIUS_M: f32 = 50.0;

impl DrawRanges {
    fn positive(value: Option<f32>) -> Option<f32> {
        value.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Renderer overrides in voxels.
    pub fn renderer_overrides(&self) -> vi_render::RangeOverrides {
        let voxels = |m: Option<f32>| Self::positive(m).map(|m| m * vi_core::units::VOXELS_PER_METRE);
        vi_render::RangeOverrides {
            exact: voxels(self.exact_voxel_radius_m),
            near_lod: voxels(self.near_lod_radius_m),
            far_lod: voxels(self.far_lod_radius_m),
            shadow: voxels(self.shadow_radius_m),
            streaming: voxels(self.streaming_radius_m),
        }
    }

    /// Simulation radius in metres.
    pub fn simulation_radius(&self) -> f32 {
        Self::positive(self.simulation_radius_m).unwrap_or(DEFAULT_SIMULATION_RADIUS_M)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    /// Absolute draw, shadow, simulation and streaming ranges, metres.
    pub ranges: DrawRanges,
    /// Smoothing of the lighting normal of voxel surfaces (voxels always have face normals); one
    /// choice instead of separate filter switches. Saved as `normals` by earlier versions.
    pub smoothness: SmoothnessQuality,
    /// Largest voxel LOD cell on screen. Changes how sparse the far world is, never its geometry.
    pub voxel_detail: VoxelDetail,
    /// Range of exact voxels at High detail, 8³ chunks; every coarser LOD level reaches twice as
    /// far as the previous one. `voxel_detail` scales it (Low ¼, Medium ½, Ultra 2×). Independent
    /// of resolution and FOV. The renderer still caps it by planet size.
    /// Not a quality option: presets and auto calibration leave it alone.
    pub voxel_distance_chunks: u32,
    /// GPU memory for exact voxel detail, MiB; `None` lets the renderer take its default share.
    /// Not a quality option: presets and auto calibration leave it alone.
    pub voxel_budget_mib: Option<u32>,
    /// RAM cache for generated exact regions, MiB; cold regions are dropped only above it.
    /// Not a quality option: presets and auto calibration leave it alone.
    /// Used only while `world_ram_auto` is off.
    pub world_ram_mib: u32,
    /// Take the RAM cache size from the system memory ([`auto_world_ram_mib`]); files saved before
    /// this option existed get it too.
    pub world_ram_auto: bool,
    /// Diagnostic backend selection (`--svo`); the engine picks the backend, so it is never saved.
    #[serde(skip)]
    pub svo: bool,
    /// Diagnostic backend selection; excluded from persisted preferences and presets.
    #[serde(skip)]
    pub hashdag: bool,
    /// Diagnostic: `false` uses the screen-space GI reference instead of HVIC.
    #[serde(skip, default = "enabled")]
    pub hvic: bool,
    /// Temporal anti-aliasing and upscaling of the standard world pass (`--taa`); prototype, off by default.
    pub taa: bool,
    /// Diagnostic override of the LOD cell size in pixels (`--voxel-lod-pixels`); never saved.
    #[serde(skip)]
    pub voxel_lod_pixels_override: Option<f32>,
    /// Native graphics API. Unlike the other options it is read at start-up only, so
    /// changing it in the menu restarts the game.
    pub backend: GraphicsBackend,
    /// How the quality options (resolution, shadows, GI, object radius, dust) were chosen. A file
    /// saved before presets existed keeps its hand-picked options.
    #[serde(default = "legacy_quality")]
    pub quality: Quality,
    /// Adapter the automatic preset was measured on (`quality::adapter_key`), and the preset it chose.
    pub auto_adapter: u64,
    pub auto_preset: Option<Preset>,
    pub vsync: bool,
    /// Software frame limit while VSync is disabled. Zero means uncapped.
    pub fps_limit: u32,
    pub fullscreen: bool,
    /// Monitor the window opens on: zero leaves the choice to the system, `n` is the n-th monitor
    /// of the system's list. Applies live (the window moves, or the fullscreen switches monitors).
    pub monitor: u32,
    /// Internal render height in pixels, chosen from `RESOLUTIONS`; zero renders at the window size.
    /// The width follows the window's aspect ratio. Never above the window: there is no upscaling.
    pub render_height: u32,
    /// Allow a lower internal resolution on Low when the GPU misses its budget.
    pub adaptive_low: bool,
    /// Fraction of the window rendered when `render_height` is zero. Set by `--render-scale` and
    /// by files saved before the resolution list existed; the menu replaces it.
    pub render_scale: f32,
    /// Scale applied to the last frame, for the HUD; recomputed every frame, never saved.
    #[serde(skip)]
    pub scale_in_use: f32,
    /// Diagnostic render mode (`--render-mode`): one traces every frame, two reuses geometry
    /// through Cached Progressive. Not a user option; older files that saved it are ignored.
    #[serde(skip)]
    pub progressive: u32,
    pub gi: bool,
    pub indirect_quality: LightingQuality,
    /// Sun shadows of the world, models and buildings: Off, Hard (voxel faces) or Smooth (half-voxel
    /// cells). Older files with `object_shadow_resolution` are migrated by [`LegacyFields`].
    pub shadows: ShadowMode,
    /// Profiling switch (`--no-model-shadows`): skips the model depth-map pass, so only traced
    /// voxel shadows remain. Not a user option; never saved.
    #[serde(skip, default = "default_true")]
    pub model_shadow_pass: bool,
    /// Diagnostic ray-cost view (`--ray-cost`, F3); never saved.
    #[serde(skip)]
    pub ray_cost: bool,
    /// Offscreen debug view (`--debug-view`): 0 none, 1 normals, 2 cost, 3 tree, 4 residency,
    /// 5 HVIC; never saved.
    #[serde(skip)]
    pub debug_view: u8,
    /// Command-line only, never saved: see `--exact-voxels`.
    #[serde(skip)]
    pub exact_voxels: bool,
    /// Hardware ray tracing: automatic when ray query is supported, or forced on or off.
    pub ray_tracing: RayTracing,
    /// Command-line only, never saved: `--render-mode rt|dda|standard` overrides `ray_tracing`.
    /// Hardware rays trace resident voxels; the hybrid terrain path supplies the far field.
    #[serde(skip)]
    pub tracer: vi_render::RenderMode,
    /// Multiplier of the mouse look speed, within `MOUSE_SENSITIVITY_RANGE`.
    pub mouse_sensitivity: f32,
    /// Command-line only: `--rt-split`, blocks per region axis in the RT acceleration structure.
    #[serde(skip)]
    pub rt_split: u32,
    /// Radius for separate scene objects, in metres.
    pub object_draw_radius_m: u32,
    /// Optional glTF surface texel splatting at the world voxel scale (0.1 m).
    /// A player-selected art option: presets and auto calibration leave it alone.
    pub model_texel_splatting: bool,
    /// Light dust accompanying moving voxels.
    pub dust: bool,
    /// Specular reflections of the voxel world in glTF models, and the voxel material model.
    pub reflections: bool,
    pub reflection_quality: LightingQuality,
    /// Extinction per metre; zero disables fog.
    pub fog_density: f32,
    /// Linear RGB scattering tint, edited with egui's linear RGB picker.
    pub fog_color: [f32; 3],
    pub space_haze: f32,
    pub lunar_tint: f32,
    /// Version of the art palette the fog colour and density were last reset for. Files saved
    /// before the field existed read as 0 and get the current fog defaults once.
    #[serde(default = "legacy_art_version")]
    pub art_version: u32,
    /// Light columns in the fog where sky light enters caves.
    #[serde(default = "enabled")]
    pub light_shafts: bool,
    /// Sunlit dust motes floating near the camera.
    #[serde(default = "enabled")]
    pub dust_motes: bool,
    /// Cave Light slider, 0..=3; 1.0 = `vi_render::CAVE_AMBIENT_UNIT` ambient floor in caves.
    /// Replaces the old `cave_ambient` key, which old files carry and is ignored (resets to 1.0).
    pub cave_light: f32,
    /// Strength of the bloom glow, 0..=1; 0 skips the bloom passes. Old files get the default.
    pub bloom: f32,
    /// Darkening of the image corners, 0..=1.
    pub vignette: f32,
    /// Colour saturation of the final image, 0.5..=1.5; 1 is neutral.
    pub saturation: f32,
    /// Moving light: the player's glow and the flashlight. Old files lack it and get Low.
    pub dynamic_light: vi_render::DynamicLight,
    /// Advance the lunar orbit, lunar spin and Earth rotation.
    pub day_night_cycle: bool,
    pub player_model_visible: bool,
    /// Master gain for all game sounds, from silence to the original level.
    pub sound_volume: f32,
    pub voice: VoiceSettings,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceSettings {
    pub enabled: bool,
    pub microphone: bool,
    pub push_to_talk: bool,
    pub key: VoiceKey,
    pub volume: f32,
    pub muted: bool,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            microphone: false,
            push_to_talk: true,
            key: VoiceKey::V,
            volume: 1.0,
            muted: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoiceKey {
    #[default]
    V,
    T,
    M,
}

impl VoiceKey {
    const ALL: [Self; 3] = [Self::V, Self::T, Self::M];

    fn label(self) -> &'static str {
        match self {
            Self::V => "V",
            Self::T => "T",
            Self::M => "M",
        }
    }

    pub fn code(self) -> KeyCode {
        match self {
            Self::V => KeyCode::KeyV,
            Self::T => KeyCode::KeyT,
            Self::M => KeyCode::KeyM,
        }
    }
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            smoothness: SmoothnessQuality::Standard,
            voxel_detail: VoxelDetail::High,
            voxel_distance_chunks: DEFAULT_VOXEL_DISTANCE_CHUNKS,
            voxel_budget_mib: None,
            world_ram_mib: DEFAULT_WORLD_RAM_MIB,
            world_ram_auto: true,
            svo: false,
            hashdag: false,
            hvic: true,
            taa: false,
            voxel_lod_pixels_override: None,
            backend: GraphicsBackend::Auto,
            quality: Quality::Auto,
            auto_adapter: 0,
            auto_preset: None,
            vsync: false,
            fps_limit: 60,
            fullscreen: true,
            monitor: 0,
            render_height: 0,
            adaptive_low: true,
            render_scale: 1.0,
            scale_in_use: 1.0,
            progressive: 2,
            gi: false,
            indirect_quality: LightingQuality::default(),
            shadows: ShadowMode::Hard,
            model_shadow_pass: true,
            ray_cost: false,
            debug_view: 0,
            exact_voxels: false,
            ray_tracing: RayTracing::Auto,
            tracer: vi_render::RenderMode::Standard,
            mouse_sensitivity: 1.0,
            rt_split: 1,
            object_draw_radius_m: 64,
            model_texel_splatting: false,
            ranges: DrawRanges::default(),
            dust: true,
            reflections: true,
            reflection_quality: LightingQuality::default(),
            fog_density: vi_render::DEFAULT_FOG_DENSITY,
            cave_light: 1.0,
            bloom: vi_render::DEFAULT_BLOOM_STRENGTH,
            vignette: vi_render::DEFAULT_VIGNETTE,
            saturation: vi_render::DEFAULT_SATURATION,
            dynamic_light: vi_render::DynamicLight::Low,
            fog_color: vi_render::DEFAULT_FOG_COLOR,
            space_haze: 1.0,
            lunar_tint: 0.85,
            art_version: ART_VERSION,
            light_shafts: true,
            dust_motes: true,
            day_night_cycle: true,
            player_model_visible: true,
            sound_volume: 1.0,
            voice: VoiceSettings::default(),
        }
    }
}

impl GraphicsSettings {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_ron(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Reads a settings file of any age. Options that no longer exist are ignored or converted into
    /// their replacement, so resolution, VSync and the other independent preferences survive.
    pub fn from_ron(text: &str) -> Result<Self> {
        let mut settings: Self = ron::from_str(text).context("graphics settings")?;
        let legacy: LegacyFields = ron::from_str(text).context("graphics settings")?;
        legacy.migrate(&mut settings);
        settings.migrate_art();
        if !(MIN_RENDER_SCALE..=1.0).contains(&settings.render_scale) {
            bail!("render scale must be in {MIN_RENDER_SCALE}..1");
        }
        if settings.render_height != 0 && !(120..=4320).contains(&settings.render_height) {
            bail!("render height must be 0 (window size) or 120..4320 pixels");
        }
        if settings.voxel_budget_mib.is_some_and(|mib| !VOXEL_BUDGET_MIB_RANGE.contains(&mib)) {
            bail!("VRAM budget must be {}..{} MiB", VOXEL_BUDGET_MIB_RANGE.start(), VOXEL_BUDGET_MIB_RANGE.end());
        }
        if !WORLD_RAM_MIB_RANGE.contains(&settings.world_ram_mib) {
            bail!("world RAM cache must be {}..{} MiB", WORLD_RAM_MIB_RANGE.start(), WORLD_RAM_MIB_RANGE.end());
        }
        if !settings.fog_density.is_finite() || !(0.0..=1.0).contains(&settings.fog_density)
            || settings.fog_color.iter().any(|c| !c.is_finite() || !(0.0..=1.0).contains(c)) {
            bail!("fog density and RGB channels must be in 0..1");
        }
        if !settings.cave_light.is_finite() || !(0.0..=3.0).contains(&settings.cave_light) {
            bail!("cave light must be in 0..3");
        }
        // Post-process look: a bad value falls back to the default instead of rejecting the file.
        let fix = |value: &mut f32, range: std::ops::RangeInclusive<f32>, default: f32| {
            if !value.is_finite() || !range.contains(value) { *value = default; }
        };
        fix(&mut settings.bloom, 0.0..=1.0, vi_render::DEFAULT_BLOOM_STRENGTH);
        fix(&mut settings.space_haze, 0.0..=2.0, 1.0);
        fix(&mut settings.lunar_tint, 0.0..=1.0, 0.85);
        fix(&mut settings.vignette, 0.0..=1.0, vi_render::DEFAULT_VIGNETTE);
        fix(&mut settings.saturation, 0.5..=1.5, vi_render::DEFAULT_SATURATION);
        fix(&mut settings.voice.volume, 0.0..=1.0, VoiceSettings::default().volume);
        if !settings.mouse_sensitivity.is_finite() || !MOUSE_SENSITIVITY_RANGE.contains(&settings.mouse_sensitivity) {
            bail!("mouse sensitivity must be in {}..{}", MOUSE_SENSITIVITY_RANGE.start(), MOUSE_SENSITIVITY_RANGE.end());
        }
        if !settings.sound_volume.is_finite() || !(0.0..=1.0).contains(&settings.sound_volume) {
            bail!("sound volume must be in 0..1");
        }
        // A preset stands for fixed options; re-applying it also converts files saved by an older
        // preset table. Auto re-resolves from the adapter key, Custom keeps the converted values.
        if let Quality::Preset(preset) = settings.quality {
            preset.options().apply(&mut settings);
        }
        Ok(settings)
    }

    /// Resets the fog look once when the art palette changed since the file was saved.
    fn migrate_art(&mut self) {
        if self.art_version < ART_VERSION {
            self.fog_color = vi_render::DEFAULT_FOG_COLOR;
            self.fog_density = vi_render::DEFAULT_FOG_DENSITY;
            self.art_version = ART_VERSION;
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let pretty = ron::ser::PrettyConfig::new().struct_names(false);
        let text =
            ron::ser::to_string_pretty(self, pretty).context("serializing graphics settings")?;
        std::fs::write(
            path,
            format!("// Saved by the Esc graphics menu.\n{text}\n"),
        )
        .with_context(|| format!("writing {}", path.display()))
    }

    pub fn apply_args(&mut self, args: &Args) {
        // First, so that explicit options below refine the preset.
        match args.quality {
            Some(Quality::Preset(preset)) => self.choose_preset(preset),
            Some(Quality::Auto) => self.choose_auto_quality(),
            Some(Quality::Custom) | None => {}
        }
        if let Some(backend) = args.backend {
            self.backend = backend;
        }
        if let Some(vsync) = args.vsync {
            self.vsync = vsync;
        }
        if let Some(limit) = args.fps_limit {
            self.fps_limit = limit;
        }
        if let Some(scale) = args.render_scale {
            self.render_scale = scale;
            self.render_height = 0;
        }
        if let Some(height) = args.render_height {
            self.render_height = height;
        }
        if let Some(block) = args.progressive {
            self.progressive = if block==1 {1} else {2};
        }
        if let Some(gi) = args.gi { self.gi = gi; }
        if let Some(hvic) = args.hvic { self.hvic = hvic; }
        if let Some(taa) = args.taa { self.taa = taa; }
        self.debug_view = match args.debug_view.as_deref() {
            Some("normals") => 1, Some("cost") => 2, Some("tree") => 3, Some("residency") => 4, Some("hvic") => 5,
            Some("light-sun") => 6, Some("light-sky") => 7, Some("light-shadow") => 8, Some("light-ao") => 9, Some("light-ambient") => 10,
            _ => 0,
        };
        if let Some(svo) = args.svo { self.svo = svo; }
        self.hashdag = args.hashdag;
        if let Some(mib) = args.voxel_budget_mib {
            self.voxel_budget_mib = Some(mib);
        }
        if let Some(reflections) = args.reflections { self.reflections = reflections; }
        if let Some(shadows) = args.shadows {
            self.shadows = shadows;
        }
        if args.ray_cost {
            self.ray_cost = true;
        }
        if args.exact_voxels {
            self.exact_voxels = true;
        }
        if let Some(tracer) = args.tracer {
            self.tracer = tracer;
            match tracer {
                vi_render::RenderMode::Standard => self.ray_tracing = RayTracing::Off,
                vi_render::RenderMode::Rt => self.ray_tracing = RayTracing::On,
                vi_render::RenderMode::Dda => {}
            }
        }
        if let Some(split) = args.rt_split {
            self.rt_split = split;
        }
        if let Some(enabled) = args.model_shadows {
            self.model_shadow_pass = enabled;
        }
        if let Some(mode) = args.dynamic_light {
            self.dynamic_light = mode;
        }
        if let Some(dust) = args.dust {
            self.dust = dust;
        }
        if let Some(density) = args.fog_density { self.fog_density = density; }
        if let Some(detail) = args.voxel_detail { self.voxel_detail = detail; }
        if let Some(normals) = args.smoothness { self.smoothness = normals; }
        self.voxel_lod_pixels_override = args.voxel_lod_pixels;
    }

    fn potato(&self) -> bool {
        self.quality == Quality::Preset(Preset::Potato)
    }

    /// Fraction of a window `window_height` pixels tall that is rendered, within the supported range.
    pub fn effective_scale(&self, window_height: u32) -> f32 {
        let scale = if self.render_height == 0 {
            self.render_scale
        } else {
            self.render_height as f32 / window_height.max(1) as f32
        };
        let ceiling = if self.potato() { POTATO_RENDER_HEIGHT / window_height.max(1) as f32 } else { 1.0 };
        scale.min(ceiling).clamp(MIN_RENDER_SCALE, 1.0)
    }

    /// LOD cell size the renderer enforces: absolute pixels with the `--voxel-lod-pixels` override,
    /// otherwise the detail factor relative to [`Self::voxel_distance_voxels`].
    pub fn voxel_lod_pixels(&self) -> f32 {
        self.voxel_lod_pixels_override.unwrap_or_else(|| self.voxel_detail.lod_pixels())
    }

    /// Exact-voxel range at High detail, voxels; `None` while the pixel override is active.
    pub fn voxel_distance_voxels(&self) -> Option<f32> {
        let chunks = self.voxel_distance_chunks.clamp(*VOXEL_DISTANCE_RANGE.start(), *VOXEL_DISTANCE_RANGE.end());
        self.voxel_lod_pixels_override.is_none().then(|| chunks as f32 * DISTANCE_CHUNK_VOXELS)
    }

    /// Exact-detail memory budget in bytes; `None` is the renderer's default share of the buffer limit.
    pub fn voxel_budget_bytes(&self) -> Option<u64> {
        self.voxel_budget_mib.map(|mib| u64::from(mib) * 1024 * 1024)
    }

    /// RAM cache of exact world regions, bytes (see [`vi_world::VoxelWorld::set_cache_budget_bytes`]).
    pub fn world_ram_bytes(&self) -> usize {
        self.world_ram_bytes_with(system_memory_cached())
    }

    /// [`Self::world_ram_bytes`] with the system memory given, so Auto is testable.
    pub fn world_ram_bytes_with(&self, memory: Option<crate::hardware::SystemMemory>) -> usize {
        let mib = if self.world_ram_auto {
            memory.map_or(DEFAULT_WORLD_RAM_MIB, |m| auto_world_ram_mib(m.total_bytes >> 20, m.available_bytes >> 20))
        } else {
            self.world_ram_mib
        };
        mib as usize * 1024 * 1024
    }

    pub fn model_quality(&self) -> ModelQuality {
        ModelQuality::of(self)
    }

    /// Copies the options that every renderer instance needs, from the window, the handover thread
    /// and offscreen tools alike. Per-frame state (resolution, tracer, debug views) stays with the caller.
    pub fn apply_to_renderer(&self, renderer: &mut vi_render::VoxelRenderer) {
        renderer.progressive = self.progressive;
        renderer.gi = self.gi;
        renderer.hvic = self.hvic;
        renderer.taa = !self.potato() && self.taa;
        renderer.shadows = self.shadows;
        renderer.svo = self.svo;
        renderer.hashdag = self.hashdag;
        renderer.set_voxel_detail_budget(self.voxel_budget_bytes());
        renderer.voxel_lod_pixels = self.voxel_lod_pixels();
        renderer.voxel_distance_voxels = self.voxel_distance_voxels();
        let mut ranges = self.ranges.renderer_overrides();
        if self.potato() {
            // Keep detailed residency close to the camera. The adaptive stream planner can
            // still shrink below this cap and smaller configured radii take precedence.
            let cap = POTATO_STREAM_RADIUS_M * vi_core::units::VOXELS_PER_METRE;
            ranges.streaming = Some(ranges.streaming.map_or(cap, |radius| radius.min(cap)));
        }
        renderer.set_range_overrides(ranges);
        crate::sim_worker::set_simulation_radius_m(self.ranges.simulation_radius());
        renderer.normals.set_settings(vi_render::NormalSettings {
            strength: self.smoothness.strength(),
            filter_radius: self.smoothness.filter_radius(),
            interpolation: self.smoothness.interpolation(),
        });
        renderer.object_draw_radius = self.object_draw_radius_m as f32 * vi_core::units::VOXELS_PER_METRE;
        renderer.model_texel_splatting = self.model_texel_splatting;
        renderer.dust = self.dust;
        // Material detail rides on the smoothness choice: flat faces (Off) have none.
        renderer.material_detail = self.smoothness != SmoothnessQuality::Off;
        renderer.screen_smoothing = self.smoothness.screen_space();
        renderer.model_shadows = !self.potato() && self.model_shadow_pass;
        renderer.reflections = self.reflections;
        renderer.reflection_quality = self.reflection_quality;
        renderer.indirect_quality = self.indirect_quality;
        renderer.fog_density = self.fog_density;
        renderer.fog_color = self.fog_color;
        renderer.space_haze = self.space_haze;
        renderer.lunar_tint = self.lunar_tint;
        renderer.light_shafts = !self.potato() && self.light_shafts;
        renderer.dust_motes = !self.potato() && self.dust_motes;
        renderer.cave_ambient = self.cave_light.clamp(0.0, 3.0) * vi_render::CAVE_AMBIENT_UNIT;
        renderer.dynamic_light = self.dynamic_light;
        renderer.bloom_strength = if self.potato() { 0.0 } else { self.bloom.clamp(0.0, 1.0) };
        renderer.vignette = self.vignette.clamp(0.0, 1.0);
        renderer.saturation = self.saturation.clamp(0.5, 1.5);
    }

    /// The tracer to draw with. The diagnostic DDA mode and the command-line choice win; otherwise
    /// the setting decides, and `device_has_ray_query` says whether the GPU was opened for RT.
    pub fn resolve_tracer(&self, device_has_ray_query: bool) -> vi_render::RenderMode {
        use vi_render::RenderMode;
        if self.tracer == RenderMode::Dda {
            return RenderMode::Dda;
        }
        match self.ray_tracing {
            RayTracing::Off => RenderMode::Standard,
            RayTracing::On => RenderMode::Rt,
            RayTracing::Auto if device_has_ray_query => RenderMode::Rt,
            RayTracing::Auto => RenderMode::Standard,
        }
    }

    /// Applies a preset by hand: the choice stays fixed until another one is made.
    pub fn choose_preset(&mut self, preset: Preset) {
        preset.options().apply(self);
        self.quality = Quality::Preset(preset);
    }

    /// Switches a preset to Custom when its options were edited by hand. A change of the quality
    /// choice itself (a preset picked from the list) is not an edit.
    pub fn note_manual_edit(&mut self, before: QualityOptions, quality_before: Quality) {
        if self.quality == quality_before && self.quality != Quality::Custom && QualityOptions::of(self) != before {
            self.quality = Quality::Custom;
        }
    }

    /// The art option is independent of quality presets, but changing its cost requires a fresh
    /// measurement when automatic quality is active.
    fn set_model_texel_splatting(&mut self, enabled: bool) {
        if self.model_texel_splatting != enabled {
            self.model_texel_splatting = enabled;
            if self.quality == Quality::Auto {
                self.choose_auto_quality();
            }
        }
    }

    /// Returns to automatic quality; the next frames measure the adapter again.
    pub fn choose_auto_quality(&mut self) {
        self.quality = Quality::Auto;
        self.auto_adapter = 0;
        self.auto_preset = None;
    }

    pub fn frame_interval(&self) -> Option<Duration> {
        (!self.vsync && self.fps_limit > 0)
            .then(|| Duration::from_secs_f64(1.0 / self.fps_limit as f64))
    }

    pub fn present_mode(&self, supported: &[PresentMode]) -> PresentMode {
        if !self.vsync {
            for mode in [PresentMode::Immediate, PresentMode::Mailbox] {
                if supported.contains(&mode) {
                    return mode;
                }
            }
        }
        // Fifo is guaranteed by wgpu and never tears, unlike adaptive AutoVsync.
        PresentMode::Fifo
    }
}

/// What the menu needs to know about the machine and the window.
pub struct MenuEnv<'a> {
    pub calibration_status: Option<&'a str>,
    /// Window size in pixels; the render resolution list is built from it.
    pub window: (u32, u32),
    /// Labels of the connected monitors, in the system's order.
    pub monitors: &'a [String],
    pub can_disable_vsync: bool,
    /// Confirmed API support, or None when the adapter could not be identified.
    pub ray_tracing_support: Option<bool>,
    /// Graphics API the device was opened with, for the label of an automatic choice.
    pub backend: &'a str,
    /// Label of the monitor the window is on, in the same form as `monitors`.
    pub current_monitor: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    Display,
    Graphics,
    Game,
    Controls,
    Sound,
    Voice,
}

impl Tab {
    const ALL: [Tab; 6] = [Tab::Display, Tab::Graphics, Tab::Game, Tab::Controls, Tab::Sound, Tab::Voice];

    fn label(self) -> &'static str {
        match self {
            Self::Display => "Display",
            Self::Graphics => "Graphics",
            Self::Game => "Game",
            Self::Controls => "Controls",
            Self::Sound => "Sound",
            Self::Voice => "Голосовой чат",
        }
    }
}

/// Changes apply live. The caller saves them when this returns true (Resume).
pub fn draw(ctx: &egui::Context, settings: &mut GraphicsSettings, env: &MenuEnv) -> bool {
    let mut resume = false;
    egui::Modal::new(egui::Id::new("graphics settings")).show(ctx, |ui| {
        ui.set_width(440.0_f32.min((ctx.content_rect().width() - 40.0).max(100.0)));
        ui.heading("Settings");
        ui.label("Changes apply immediately. Resume to save them.");
        let tab_id = egui::Id::new("settings tab");
        let mut tab = ctx.data_mut(|data| data.get_temp::<Tab>(tab_id)).unwrap_or(Tab::Display);
        ui.horizontal_wrapped(|ui| {
            for candidate in Tab::ALL {
                ui.selectable_value(&mut tab, candidate, candidate.label());
            }
        });
        ctx.data_mut(|data| data.insert_temp(tab_id, tab));
        ui.separator();
        let before = QualityOptions::of(settings);
        let quality_before = settings.quality;
        egui::ScrollArea::vertical()
            .max_height((ctx.content_rect().height() - 160.0).max(80.0))
            .show(ui, |ui| {
                let grid = egui::Grid::new(("settings grid", tab.label())).num_columns(2).spacing([20.0, 12.0]);
                match tab {
                    Tab::Display => display_tab(ui, grid, settings, env),
                    Tab::Graphics => graphics_tab(ui, grid, settings, env),
                    Tab::Game => game_tab(ui, grid, settings),
                    Tab::Controls => controls_tab(ui, grid, settings),
                    Tab::Sound => sound_tab(ui, grid, settings),
                    Tab::Voice => voice_tab(ui, grid, &mut settings.voice),
                }
            });
        settings.note_manual_edit(before, quality_before);
        ui.add_space(8.0);
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Defaults").clicked() {
                // The API is not a live option: resetting it would restart the game.
                *settings = GraphicsSettings { backend: settings.backend, ..GraphicsSettings::default() };
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                resume = ui.button("Resume [Esc]").clicked();
            });
        });
    });
    resume
}

fn display_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings, env: &MenuEnv) {
    grid.show(ui, |ui| {
        ui.label("Graphics API");
        egui::ComboBox::from_id_salt("graphics api")
            .selected_text(match settings.backend {
                GraphicsBackend::Auto => format!("Auto ({})", env.backend),
                chosen => chosen.label().to_owned(),
            })
            .show_ui(ui, |ui| {
                for backend in GraphicsBackend::selectable() {
                    ui.selectable_value(&mut settings.backend, *backend, backend.label());
                }
            })
            .response
            .on_hover_text("Changing the API saves the settings and restarts the game at once; the current moon is not kept.");
        ui.end_row();

        ui.label("Monitor");
        egui::ComboBox::from_id_salt("monitor")
            .selected_text(match (settings.monitor, env.current_monitor) {
                (0, Some(current)) => format!("Automatic ({current})"),
                (index, _) => monitor_name(index, env.monitors).to_owned(),
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut settings.monitor, 0, "Automatic");
                for (index, name) in env.monitors.iter().enumerate() {
                    ui.selectable_value(&mut settings.monitor, index as u32 + 1, name);
                }
            });
        ui.end_row();

        ui.label("Fullscreen");
        ui.checkbox(&mut settings.fullscreen, "Borderless");
        ui.end_row();

        ui.label("VSync");
        ui.checkbox(&mut settings.vsync, "Synchronize with the display");
        ui.end_row();

        ui.label("Frame limit without VSync");
        ui.add_enabled(
            !settings.vsync,
            egui::DragValue::new(&mut settings.fps_limit).range(0..=1000).suffix(" FPS"),
        );
        ui.end_row();

        render_resolution_row(ui, settings, env);
        ui.label("Adaptive resolution (Low)");
        ui.checkbox(&mut settings.adaptive_low, "Target 60 FPS")
            .on_hover_text("On Low or Auto → Low, reduce internal resolution under GPU load. The selected resolution remains the maximum.");
        ui.end_row();
    });
    ui.add_space(8.0);
    ui.small("0 FPS removes the software limit. VSync follows the display refresh rate.");
    if !settings.vsync && !env.can_disable_vsync {
        ui.colored_label(egui::Color32::YELLOW, "This graphics backend requires VSync.");
    }
}

/// Shared by Display and Graphics so every preset option can be adjusted from Graphics.
fn render_resolution_row(ui: &mut egui::Ui, settings: &mut GraphicsSettings, env: &MenuEnv) {
    ui.label("Render resolution");
    egui::ComboBox::from_id_salt("render resolution")
        .selected_text(resolution_name(settings, env.window))
        .show_ui(ui, |ui| {
            // The window's own size comes first and follows the window when it is resized.
            let native = settings.render_height == 0 && settings.render_scale >= 1.0;
            if ui.selectable_label(native, format!("{}×{}", env.window.0, env.window.1)).clicked() {
                settings.render_height = 0;
                settings.render_scale = 1.0;
            }
            // Heights above the window would be upscaled, which the renderer does not do.
            for height in RESOLUTIONS.into_iter().rev().filter(|height| *height < env.window.1) {
                let label = format!("{}×{height}", resolution_width(height, env.window));
                if ui.selectable_label(settings.render_height == height, label).clicked() {
                    settings.render_height = height;
                    settings.render_scale = 1.0;
                }
            }
        })
        .response
        .on_hover_text("Internal resolution of the voxel world. It is stretched to the window, so lower values trade sharpness for speed.");
    ui.end_row();
}

fn graphics_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings, env: &MenuEnv) {
    if settings.quality == Quality::Auto && settings.auto_preset.is_none() {
        if let Some(status) = env.calibration_status {
            ui.small(status);
        }
    }
    grid.show(ui, |ui| {
        ui.label("Quality");
        egui::ComboBox::from_id_salt("quality preset")
            .selected_text(quality_name(settings))
            .show_ui(ui, |ui| {
                if ui.selectable_label(settings.quality == Quality::Auto, "Auto").clicked() {
                    settings.choose_auto_quality();
                }
                for preset in [Preset::Potato].into_iter().chain(Preset::ALL) {
                    if ui.selectable_label(settings.quality == Quality::Preset(preset), preset.label()).clicked() {
                        settings.choose_preset(preset);
                    }
                }
            })
            .response
            .on_hover_text("Auto measures this GPU while you play and settles on the highest preset that keeps the GPU frame within 14 ms (about 60 FPS). Potato also limits internal resolution and detailed terrain streaming. Editing preset options switches to Custom.");
        ui.end_row();

        render_resolution_row(ui, settings, env);

        ui.label("Voxel detail");
        egui::ComboBox::from_id_salt("voxel detail")
            .selected_text(voxel_detail_name(settings.voxel_detail))
            .show_ui(ui, |ui| {
                for detail in VoxelDetail::ALL {
                    ui.selectable_value(&mut settings.voxel_detail, detail, voxel_detail_name(detail));
                }
            })
            .response
            .on_hover_text("Largest voxel LOD cell allowed on screen. Lower levels make the distant world sparser; the terrain itself and its physics do not change, and no holes appear. Measured today: Low is not faster than High (up to 1.5x slower), Ultra costs about the same as High.");
        ui.end_row();

        ui.label("Voxel distance");
        ui.add(egui::Slider::new(&mut settings.voxel_distance_chunks, VOXEL_DISTANCE_RANGE)
            .logarithmic(true)
            .suffix(" chunks"))
            .on_hover_text("How far exact voxels reach, in 8³ chunks (at High detail; Low ¼, Medium ½, Ultra 2×). Every coarser LOD level reaches twice as far as the previous one. Lower is cheaper. The renderer also cuts exact detail beyond a fixed range for the planet size, so values above that range change nothing.");
        ui.end_row();

        ui.label("VRAM Usage");
        ui.horizontal(|ui| {
            let mut auto = settings.voxel_budget_mib.is_none();
            if ui.checkbox(&mut auto, "Auto").changed() {
                settings.voxel_budget_mib = if auto { None } else { Some(DEFAULT_MANUAL_BUDGET_MIB) };
            }
            if let Some(mib) = settings.voxel_budget_mib.as_mut() {
                ui.add(egui::DragValue::new(mib).range(VOXEL_BUDGET_MIB_RANGE).speed(16.0).suffix(" MiB"));
            }
        })
        .response
        .on_hover_text("GPU memory for exact voxels. Over the budget, distant regions keep only their coarse LOD; the world data is not lost. Auto takes a share of the GPU's buffer limit.");
        ui.end_row();

        ui.label("RAM Usage");
        ui.horizontal(|ui| {
            ui.checkbox(&mut settings.world_ram_auto, "Auto");
            if !settings.world_ram_auto {
                ui.add(egui::DragValue::new(&mut settings.world_ram_mib).range(WORLD_RAM_MIB_RANGE).speed(32.0).suffix(" MiB"));
            }
        })
        .response
        .on_hover_text("Budget of the cache of generated world regions. Rust has no garbage collector, so this is not protection from one: without a limit the cache would grow forever as you explore. Regions the camera left stay cached until the budget fills; then the longest unseen leave first and are generated again when seen. Larger values avoid regeneration hitches when turning around. Auto takes a quarter of the system RAM (1-16 GiB, at most half of the free RAM). Changes apply at once.");
        ui.end_row();

        ui.label("Indirect light quality");
        lighting_quality_row(ui, "indirect light", &mut settings.gi, &mut settings.indirect_quality)
            .on_hover_text("Higher levels trace more indirect light samples.");
        ui.end_row();

        ui.label("Cave light");
        ui.add(egui::Slider::new(&mut settings.cave_light, 0.0..=3.0)
            .custom_formatter(|value, _| format!("ambient {value:.2}")))
            .on_hover_text("Sky and lamp light spread brick by brick: caves without an opening are dark, lamps and the flashlight light a radius. The slider lifts the darkest areas around the camera (a separate layer, not part of the light field): higher values brighten shadows and widen the zone (about 28 m at 1.00, up to 44 m); beyond it caves stay fully dark. Lamps stay visible from afar. 1.00 is the default.");
        ui.end_row();

        ui.label("Bloom");
        ui.add(egui::Slider::new(&mut settings.bloom, 0.0..=1.0)
            .custom_formatter(|value, _| if value <= 0.0 { "off".to_owned() } else { format!("{value:.2}") }))
            .on_hover_text("Glow around bright light: the sun, lamps and glowing ore. Off skips the bloom passes.");
        ui.end_row();

        ui.label("Vignette");
        ui.add(egui::Slider::new(&mut settings.vignette, 0.0..=1.0)
            .custom_formatter(|value, _| format!("{value:.2}")))
            .on_hover_text("Darkens the corners of the image.");
        ui.end_row();

        ui.label("Saturation");
        ui.add(egui::Slider::new(&mut settings.saturation, 0.5..=1.5)
            .custom_formatter(|value, _| format!("{value:.2}")))
            .on_hover_text("Colour strength of the final image. 1.00 leaves colours as rendered.");
        ui.end_row();

        ui.label("Dynamic light");
        egui::ComboBox::from_id_salt("dynamic light")
            .selected_text(settings.dynamic_light.label())
            .show_ui(ui, |ui| {
                for mode in vi_render::DynamicLight::ALL {
                    ui.selectable_value(&mut settings.dynamic_light, mode, mode.label());
                }
            })
            .response
            .on_hover_text("Light that moves with you: a faint glow around the player (always on) and the flashlight. Off: none of it. Low: snaps to the brick grid and lights it brick by brick. High: keeps the exact position, so the light glides smoothly while you move (falls back to Low if the renderer cannot do it). Lamps in the world and cave light are not affected.");
        ui.end_row();

        ui.label("Shadows");
        egui::ComboBox::from_id_salt("shadows")
            .selected_text(shadow_name(settings.shadows))
            .show_ui(ui, |ui| {
                for mode in [ShadowMode::Off, ShadowMode::Hard, ShadowMode::Smooth] {
                    ui.selectable_value(&mut settings.shadows, mode, shadow_name(mode));
                }
            })
            .response
            .on_hover_text("Sun shadows of the world, models, buildings and tools, all built from voxels. Hard: edges follow the voxel faces and jump by whole voxels when the sun moves. Smooth: voxels are split into half-voxel cells and blended, so edges are soft and move continuously; a little more costly. Off: every surface facing the sun is lit.");
        ui.end_row();

        ui.label("Reflection quality");
        lighting_quality_row(ui, "reflections", &mut settings.reflections, &mut settings.reflection_quality)
            .on_hover_text("Higher levels trace more surfaces and reach farther.");
        ui.end_row();

        ui.label("Model quality");
        egui::ComboBox::from_id_salt("model quality")
            .selected_text(settings.model_quality().label())
            .show_ui(ui, |ui| {
                for quality in ModelQuality::ALL {
                    if ui.selectable_label(settings.model_quality() == quality, quality.label()).clicked() {
                        quality.apply(settings);
                    }
                }
            })
            .response
            .on_hover_text("How far buildings and models are drawn.");
        ui.end_row();

        ui.label("Texel Splatting");
        let mut splatting = settings.model_texel_splatting;
        if ui.checkbox(&mut splatting, "On")
            .on_hover_text("Экспериментальный режим: квады glTF-моделей размером 0,1 м, привязанные к мировой сетке. Исходные модели, коллизии и воксельный мир не меняются. Прозрачные, дальние (более 20 м) и слишком сложные модели рисуются обычным способом.")
            .changed()
        {
            settings.set_model_texel_splatting(splatting);
        }
        ui.end_row();

        ui.label("Smoothness Quality");
        egui::ComboBox::from_id_salt("smoothness quality")
            .selected_text(settings.smoothness.label())
            .show_ui(ui, |ui| {
                for quality in SmoothnessQuality::ALL {
                    ui.selectable_value(&mut settings.smoothness, quality, quality.label());
                }
            })
            .response
            .on_hover_text("How smooth voxel surfaces are lit. Voxels always have flat face normals; this only smooths the normal used for lighting. Off keeps flat faces. Screen blurs normals in screen space (about 0.4 ms at 1080p). Standard smooths natural ground from the voxel field (about 1 ms at 1080p). High is very expensive (about 70 ms at 1080p) and no preset uses it.");
        ui.end_row();

        ui.label("Hardware Ray Tracing");
        ui.add_enabled_ui(env.ray_tracing_support != Some(false), |ui| {
            egui::ComboBox::from_id_salt("ray tracing")
                .selected_text(ray_tracing_name(settings, env))
                .show_ui(ui, |ui| {
                    for choice in RayTracing::ALL {
                        ui.selectable_value(&mut settings.ray_tracing, choice, choice.label());
                    }
                })
                .response
                .on_hover_text("Auto uses hardware rays when the GPU supports them. Hardware and software tracing draw the same geometry; only the traversal differs.");
        });
        ui.end_row();

        ui.label("Dust");
        ui.checkbox(&mut settings.dust, "Enable")
            .on_hover_text("Light rising dust accompanies moving voxel particles.");
        ui.end_row();

        ui.label("Light shafts");
        ui.checkbox(&mut settings.light_shafts, "Enable")
            .on_hover_text("Columns of light in the fog where sky light enters caves.");
        ui.end_row();

        ui.label("Dust motes");
        ui.checkbox(&mut settings.dust_motes, "Enable")
            .on_hover_text("Sunlit specks of dust floating near the camera.");
        ui.end_row();

        ui.label("Fog color");
        ui.color_edit_button_rgb(&mut settings.fog_color)
            .on_hover_text("Scattering color of the fog. Applies immediately and is saved with the graphics settings.");
        ui.end_row();

        ui.label("Space haze");
        ui.add(egui::Slider::new(&mut settings.space_haze, 0.0..=2.0));
        ui.end_row();

        ui.label("Lunar tint");
        ui.add(egui::Slider::new(&mut settings.lunar_tint, 0.0..=1.0));
        ui.end_row();
    });
    if env.ray_tracing_support == Some(false) {
        ui.add_space(8.0);
        ui.small("This GPU has no hardware ray tracing; the software tracer is used.");
    }
}

fn game_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Day / night cycle");
        ui.checkbox(&mut settings.day_night_cycle, "Enable")
            .on_hover_text("Pause or resume the Moon and Earth at their current positions.");
        ui.end_row();

        ui.label("Helmet");
        ui.checkbox(&mut settings.player_model_visible, "Show");
        ui.end_row();
    });
}

fn controls_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Mouse sensitivity");
        ui.add(egui::Slider::new(&mut settings.mouse_sensitivity, MOUSE_SENSITIVITY_RANGE)
            .custom_formatter(|value, _| format!("{value:.2}×")));
        ui.end_row();
    });
}

fn sound_tab(ui: &mut egui::Ui, grid: egui::Grid, settings: &mut GraphicsSettings) {
    grid.show(ui, |ui| {
        ui.label("Sound volume");
        ui.add(egui::Slider::new(&mut settings.sound_volume, 0.0..=1.0)
            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0))
            .custom_parser(|text| text.trim_end_matches('%').trim().parse::<f64>().ok().map(|value| value / 100.0)));
        ui.end_row();
    });
}

fn voice_tab(ui: &mut egui::Ui, grid: egui::Grid, voice: &mut VoiceSettings) {
    ui.label("Голос передаётся всем участникам игры. Чем дальше игрок, тем тише его слышно.");
    grid.show(ui, |ui| {
        ui.label("Голосовой чат");
        ui.checkbox(&mut voice.enabled, "Включить");
        ui.end_row();

        ui.label("Микрофон");
        ui.checkbox(&mut voice.microphone, "Разрешить передачу голоса");
        ui.end_row();

        ui.label("Передача голоса");
        egui::ComboBox::from_id_salt("voice transmit mode")
            .selected_text(if voice.push_to_talk { "По удержанию" } else { "Открытый микрофон" })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut voice.push_to_talk, true, "По удержанию");
                ui.selectable_value(&mut voice.push_to_talk, false, "Открытый микрофон");
            })
            .response
            .on_hover_text("Открытый микрофон передаёт голос непрерывно во время сетевой игры.");
        ui.end_row();

        ui.label("Клавиша разговора");
        ui.add_enabled_ui(voice.push_to_talk, |ui| {
            egui::ComboBox::from_id_salt("voice key")
                .selected_text(voice.key.label())
                .show_ui(ui, |ui| {
                    for key in VoiceKey::ALL {
                        ui.selectable_value(&mut voice.key, key, key.label());
                    }
                });
        });
        ui.end_row();

        ui.label("Громкость голосов");
        ui.add(egui::Slider::new(&mut voice.volume, 0.0..=1.0)
            .custom_formatter(|value, _| format!("{:.0}%", value * 100.0))
            .custom_parser(|text| text.trim_end_matches('%').trim().parse::<f64>().ok().map(|value| value / 100.0)));
        ui.end_row();

        ui.label("Входящие голоса");
        ui.checkbox(&mut voice.muted, "Без звука");
        ui.end_row();
    });
}

/// How the voxel world is traced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RayTracing {
    /// Hardware ray tracing whenever the active graphics device supports ray query.
    #[default]
    Auto,
    Off,
    On,
}

impl RayTracing {
    pub const ALL: [RayTracing; 3] = [RayTracing::Auto, RayTracing::Off, RayTracing::On];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Off => "Off",
            Self::On => "On",
        }
    }
}

/// Accepted range of a manual voxel memory budget, MiB. The renderer still caps it at its share of
/// the device's buffer limit.
pub const VOXEL_BUDGET_MIB_RANGE: std::ops::RangeInclusive<u32> = 64..=65536;

/// Accepted range and default of [`GraphicsSettings::world_ram_mib`], MiB.
pub const WORLD_RAM_MIB_RANGE: std::ops::RangeInclusive<u32> = 256..=65536;
pub const DEFAULT_WORLD_RAM_MIB: u32 = (vi_world::DEFAULT_CACHE_BUDGET_BYTES >> 20) as u32;
/// Bounds of the automatic RAM cache, MiB.
const AUTO_WORLD_RAM_MIB_MIN: u64 = 1024;
const AUTO_WORLD_RAM_MIB_MAX: u64 = 16384;

/// Automatic RAM cache of generated regions: a quarter of the system RAM within
/// `AUTO_WORLD_RAM_MIB_MIN..=AUTO_WORLD_RAM_MIB_MAX`, but never more than half of what is free now
/// (and never below the manual range's minimum).
pub fn auto_world_ram_mib(total_mib: u64, available_mib: u64) -> u32 {
    let share = (total_mib / 4).clamp(AUTO_WORLD_RAM_MIB_MIN, AUTO_WORLD_RAM_MIB_MAX);
    share.min(available_mib / 2).max(u64::from(*WORLD_RAM_MIB_RANGE.start())) as u32
}

/// System memory re-read at most every few seconds: Auto follows free RAM without a syscall per frame.
fn system_memory_cached() -> Option<crate::hardware::SystemMemory> {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    static CACHE: Mutex<Option<(Instant, Option<crate::hardware::SystemMemory>)>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match *cache {
        Some((at, memory)) if at.elapsed() < Duration::from_secs(5) => memory,
        _ => {
            let memory = crate::hardware::system_memory();
            *cache = Some((Instant::now(), memory));
            memory
        }
    }
}

/// Largest voxel LOD cell the renderer may show, in screen pixels. Lower is finer and costs more
/// GPU time and memory; the physical world is the same at every level.
///
/// NOTE: the pixel values are starting points for tests, not tuned optima; see `quality::reference`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoxelDetail {
    Low,
    Medium,
    #[default]
    High,
    Ultra,
}

impl VoxelDetail {
    pub const ALL: [VoxelDetail; 4] = [VoxelDetail::Low, VoxelDetail::Medium, VoxelDetail::High, VoxelDetail::Ultra];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    /// Largest LOD cell on screen, pixels.
    pub fn lod_pixels(self) -> f32 {
        match self {
            Self::Low => 4.0,
            Self::Medium => 2.0,
            Self::High => 1.0,
            Self::Ultra => 0.5,
        }
    }

    /// The level closest to a cell size saved by the old pixel slider.
    pub fn from_pixels(pixels: f32) -> Self {
        match pixels {
            p if !p.is_finite() || p <= 0.75 => Self::Ultra,
            p if p <= 1.5 => Self::High,
            p if p <= 3.0 => Self::Medium,
            _ => Self::Low,
        }
    }
}

/// Smoothing of the lighting normal; the geometry stays flat voxel faces. The filter size and
/// interpolation are implementation details of each level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmoothnessQuality {
    /// Flat voxel faces.
    Off,
    /// Screen-space blur of normals by depth and normal discontinuity, no voxel field lookups.
    Screen,
    /// 3×3×3 filter.
    #[default]
    Standard,
    /// 5×5×5 filter with an interpolated field.
    High,
}

impl SmoothnessQuality {
    pub const ALL: [SmoothnessQuality; 4] =
        [SmoothnessQuality::Off, SmoothnessQuality::Screen, SmoothnessQuality::Standard, SmoothnessQuality::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Screen => "Screen",
            Self::Standard => "Standard",
            Self::High => "High",
        }
    }

    /// Strength of the voxel-field normal; the screen-space level has none.
    pub fn strength(self) -> f32 {
        if matches!(self, Self::Off | Self::Screen) { 0.0 } else { 0.5 }
    }

    /// Filter radius for the renderer: 1 = 3 cubed, 2 = 5 cubed.
    pub fn filter_radius(self) -> u32 {
        if self == Self::High { 2 } else { 1 }
    }

    pub fn interpolation(self) -> bool {
        self == Self::High
    }

    /// Whether the screen-space normal pass runs. Standard and High already smooth in the field.
    pub fn screen_space(self) -> bool {
        self == Self::Screen
    }
}

/// `normals` of earlier settings files. Its `Off` meant "no smoothing at all" before the
/// screen-space level existed, and now maps to [`SmoothnessQuality::Screen`].
#[derive(Clone, Copy, Default, Deserialize)]
enum LegacyNormals {
    /// The key is missing (RON has no implicit `Some`).
    #[default]
    Absent,
    Off,
    Standard,
    High,
}

impl From<LegacyNormals> for SmoothnessQuality {
    fn from(old: LegacyNormals) -> Self {
        match old {
            LegacyNormals::Absent => unreachable!("absent key is skipped before conversion"),
            LegacyNormals::Off => Self::Screen,
            LegacyNormals::Standard => Self::Standard,
            LegacyNormals::High => Self::High,
        }
    }
}

/// Distance of separate models and buildings: how far they are drawn. Derived from
/// `object_draw_radius_m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelQuality {
    Low,
    Medium,
    High,
}

impl ModelQuality {
    pub const ALL: [ModelQuality; 3] = [ModelQuality::Low, ModelQuality::Medium, ModelQuality::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    pub fn of(settings: &GraphicsSettings) -> Self {
        // Nearest preset by draw radius; the default 64 m is Medium.
        match settings.object_draw_radius_m {
            ..56 => Self::Low,
            56..144 => Self::Medium,
            _ => Self::High,
        }
    }

    /// Draw radius of separate objects, metres.
    fn draw_radius_m(self) -> u32 {
        match self {
            Self::Low => 48,
            Self::Medium => 96,
            Self::High => 192,
        }
    }

    pub fn apply(self, settings: &mut GraphicsSettings) {
        settings.object_draw_radius_m = self.draw_radius_m();
    }
}

/// Keys of earlier settings files that were replaced; see [`GraphicsSettings::from_ron`]. A missing
/// key leaves the default (NaN marks "absent" for the numbers).
#[derive(Deserialize)]
#[serde(default)]
struct LegacyFields {
    voxel_lod_pixels: f32,
    /// Former LOD distance multiplier, ×1 = [`DEFAULT_VOXEL_DISTANCE_CHUNKS`].
    voxel_distance: f32,
    normal_strength: f32,
    normal_filter_radius: u32,
    normal_interpolation: bool,
    normals: LegacyNormals,
    /// Side of the object depth map before shadows became one Off / Hard / Smooth choice.
    object_shadow_resolution: u32,
}

impl Default for LegacyFields {
    fn default() -> Self {
        Self { voxel_lod_pixels: f32::NAN, voxel_distance: f32::NAN, normal_strength: f32::NAN, normal_filter_radius: 1, normal_interpolation: false, normals: LegacyNormals::Absent, object_shadow_resolution: 0 }
    }
}

impl LegacyFields {
    fn migrate(&self, settings: &mut GraphicsSettings) {
        if self.voxel_lod_pixels.is_finite() {
            settings.voxel_detail = VoxelDetail::from_pixels(self.voxel_lod_pixels);
        }
        if self.voxel_distance.is_finite() {
            let chunks = (self.voxel_distance * DEFAULT_VOXEL_DISTANCE_CHUNKS as f32).round() as u32;
            settings.voxel_distance_chunks = chunks.clamp(*VOXEL_DISTANCE_RANGE.start(), *VOXEL_DISTANCE_RANGE.end());
        }
        let strength_saved = self.normal_strength.is_finite();
        if strength_saved || self.normal_filter_radius != 1 || self.normal_interpolation {
            let strength = if strength_saved { self.normal_strength } else { 0.5 };
            settings.smoothness = if strength <= 0.0 {
                SmoothnessQuality::Screen
            } else if self.normal_filter_radius >= 2 || self.normal_interpolation {
                SmoothnessQuality::High
            } else {
                SmoothnessQuality::Standard
            };
        }
        // The former High shadow quality (4096-texel map) becomes Smooth, Low and Medium become Hard.
        if self.object_shadow_resolution >= 4096 && settings.shadows == ShadowMode::Hard {
            settings.shadows = ShadowMode::Smooth;
        }
        if !matches!(self.normals, LegacyNormals::Absent) {
            settings.smoothness = self.normals.into();
        }
    }
}

/// Multiplier of the mouse look speed.
pub const MOUSE_SENSITIVITY_RANGE: std::ops::RangeInclusive<f32> = 0.2..=3.0;

/// Unknown adapters remain selectable; a confirmed ray-query feature always takes precedence.
pub fn hardware_ray_tracing_support(kind: vi_render::wgpu::DeviceType, ray_query: bool) -> Option<bool> {
    if ray_query {
        Some(true)
    } else if kind == vi_render::wgpu::DeviceType::Other {
        None
    } else {
        Some(false)
    }
}

/// Ask every GPU adapter for ray query when available, including integrated and unknown GPUs.
pub fn gpu_may_support_ray_tracing(kind: vi_render::wgpu::DeviceType) -> bool {
    kind != vi_render::wgpu::DeviceType::Cpu
}

/// Popular internal resolutions by height. The width follows the window's aspect ratio.
pub const RESOLUTIONS: [u32; 8] = [360, 480, 540, 720, 900, 1080, 1440, 2160];

/// Width of a `height`-tall render of a `window`-sized view, rounded to an even number.
fn resolution_width(height: u32, window: (u32, u32)) -> u32 {
    let width = height as f32 * window.0.max(1) as f32 / window.1.max(1) as f32;
    (width / 2.0).round() as u32 * 2
}

/// The size that is rendered, as `width×height`.
fn resolution_name(settings: &GraphicsSettings, window: (u32, u32)) -> String {
    let height = if settings.potato() {
        (window.1 as f32 * settings.effective_scale(window.1)).round() as u32
    } else if settings.render_height != 0 {
        settings.render_height.min(window.1)
    } else {
        (window.1 as f32 * settings.render_scale).round() as u32
    };
    if height >= window.1 {
        return format!("{}×{}", window.0, window.1);
    }
    format!("{}×{height}", resolution_width(height, window))
}

fn monitor_name(index: u32, monitors: &[String]) -> &str {
    match index {
        0 => "Automatic",
        n => monitors.get(n as usize - 1).map_or("Not connected", String::as_str),
    }
}

/// The ray tracing choice, with what Auto settled on.
fn ray_tracing_name(settings: &GraphicsSettings, env: &MenuEnv) -> String {
    if settings.ray_tracing != RayTracing::Auto {
        return settings.ray_tracing.label().to_owned();
    }
    match env.ray_tracing_support {
        Some(true) => "Auto (On)".to_owned(),
        Some(false) => "Auto (Off)".to_owned(),
        None => "Auto".to_owned(),
    }
}

fn legacy_quality() -> Quality {
    Quality::Custom
}

/// Default size when the voxel memory switches from Auto to a manual value, MiB.
const DEFAULT_MANUAL_BUDGET_MIB: u32 = 1024;

fn voxel_detail_name(detail: VoxelDetail) -> String {
    format!("{} ({} px)", detail.label(), detail.lod_pixels())
}

fn quality_name(settings: &GraphicsSettings) -> String {
    match (settings.quality, settings.auto_preset) {
        (Quality::Auto, Some(preset)) => format!("Auto ({})", preset.label()),
        (Quality::Auto, None) => "Auto (measuring)".to_owned(),
        (Quality::Preset(preset), _) => preset.label().to_owned(),
        (Quality::Custom, _) => "Custom".to_owned(),
    }
}

fn default_true() -> bool { true }

pub fn shadow_name(mode: ShadowMode) -> &'static str {
    match mode {
        ShadowMode::Hard => "Hard",
        ShadowMode::Smooth => "Smooth",
        ShadowMode::Off => "Off",
    }
}


fn lighting_quality_row(
    ui: &mut egui::Ui, id: &str, enabled: &mut bool, quality: &mut LightingQuality,
) -> egui::Response {
    let label = |choice| match choice {
        None => "Off",
        Some(LightingQuality::Low) => "Low",
        Some(LightingQuality::Medium) => "Medium",
        Some(LightingQuality::High) => "High",
    };
    let current = enabled.then_some(*quality);
    egui::ComboBox::from_id_salt(id).selected_text(label(current)).show_ui(ui, |ui| {
        for choice in [None, Some(LightingQuality::Low), Some(LightingQuality::Medium), Some(LightingQuality::High)] {
            if ui.selectable_label(current == choice, label(choice)).clicked() {
                *enabled = choice.is_some();
                if let Some(choice) = choice { *quality = choice; }
            }
        }
    }).response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lighting_quality_preserves_legacy_switches_and_round_trips() {
        let mut settings: GraphicsSettings = ron::from_str("(gi:true,reflections:false)").unwrap();
        assert!(settings.gi && !settings.reflections);
        assert_eq!(settings.indirect_quality, LightingQuality::Medium);
        assert_eq!(settings.reflection_quality, LightingQuality::Medium);
        settings.indirect_quality = LightingQuality::Low;
        settings.reflection_quality = LightingQuality::High;
        let restored: GraphicsSettings = ron::from_str(&ron::to_string(&settings).unwrap()).unwrap();
        assert_eq!(restored, settings);
    }

    #[test]
    fn art_version_resets_fog_once_and_then_keeps_user_values() {
        let old = "(fog_density: 0.011, fog_color: (0.1, 0.2, 0.3), light_shafts: false)";
        let first = GraphicsSettings::from_ron(old).unwrap();
        assert_eq!((first.fog_density, first.fog_color), (vi_render::DEFAULT_FOG_DENSITY, vi_render::DEFAULT_FOG_COLOR));
        assert_eq!(first.art_version, ART_VERSION);
        assert!(!first.light_shafts && first.dust_motes);
        assert_eq!((first.space_haze, first.lunar_tint), (1.0, 0.85));
        let mut edited = first;
        edited.space_haze = 0.6;
        edited.lunar_tint = 0.3;
        edited.fog_density = 0.005;
        edited.fog_color = [0.9, 0.5, 0.2];
        let text = ron::to_string(&edited).unwrap();
        let second = GraphicsSettings::from_ron(&text).unwrap();
        assert_eq!((second.fog_density, second.fog_color), (0.005, [0.9, 0.5, 0.2]));
        assert_eq!(second.art_version, ART_VERSION);
        assert_eq!((second.space_haze, second.lunar_tint), (0.6, 0.3));
    }

    #[test]
    fn old_settings_file_without_post_process_fields_keeps_the_default_look() {
        let old = GraphicsSettings::from_ron("(vsync: true, fog_density: 0.01, cave_light: 1.0)").unwrap();
        assert!(old.vsync);
        assert_eq!(old.bloom, vi_render::DEFAULT_BLOOM_STRENGTH);
        assert_eq!(old.vignette, vi_render::DEFAULT_VIGNETTE);
        assert_eq!(old.art_version, ART_VERSION);
        assert_eq!((old.fog_density, old.fog_color), (vi_render::DEFAULT_FOG_DENSITY, vi_render::DEFAULT_FOG_COLOR));
        assert_eq!(old.saturation, vi_render::DEFAULT_SATURATION);
        let saved = GraphicsSettings { bloom: 0.0, vignette: 0.7, saturation: 0.8, ..Default::default() };
        let restored = GraphicsSettings::from_ron(&ron::to_string(&saved).unwrap()).unwrap();
        assert_eq!((restored.bloom, restored.vignette, restored.saturation), (0.0, 0.7, 0.8));
        let broken = GraphicsSettings::from_ron("(bloom: 9.0, saturation: -2.0)").unwrap();
        assert_eq!(broken.bloom, vi_render::DEFAULT_BLOOM_STRENGTH);
        assert_eq!(broken.saturation, vi_render::DEFAULT_SATURATION);
    }

    #[test]
    fn sound_volume_defaults_and_round_trips() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.sound_volume, 1.0);
        for volume in [0.0, 0.35, 1.0] {
            let settings = GraphicsSettings { sound_volume: volume, ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().sound_volume, volume);
        }
    }

    #[test]
    fn voice_preferences_default_to_receive_and_transmit_off() {
        let old = GraphicsSettings::from_ron("(vsync: false)").unwrap();
        assert_eq!(old.voice, VoiceSettings::default());
        assert!(!old.voice.enabled);
        assert!(!old.voice.microphone);
        assert!(old.voice.push_to_talk);
        assert_eq!(old.voice.key.code(), KeyCode::KeyV);

        let partial = GraphicsSettings::from_ron("(voice: (enabled: true, volume: -1.0))").unwrap();
        assert!(partial.voice.enabled);
        assert!(!partial.voice.microphone);
        assert_eq!(partial.voice.volume, 1.0);
    }

    #[test]
    fn voice_preferences_round_trip() {
        let voice = VoiceSettings {
            enabled: true,
            microphone: true,
            push_to_talk: false,
            key: VoiceKey::M,
            volume: 0.3,
            muted: true,
        };
        let settings = GraphicsSettings { voice, ..Default::default() };
        let saved = ron::to_string(&settings).unwrap();
        let restored = GraphicsSettings::from_ron(&saved).unwrap();
        assert_eq!(restored.voice, voice);
        assert_eq!(restored.voice.key.code(), KeyCode::KeyM);
    }

    #[test]
    fn draw_ranges_are_optional_metres_and_convert_to_voxels() {
        let defaults = GraphicsSettings::from_ron("()").unwrap();
        assert_eq!(defaults.ranges, DrawRanges::default());
        assert_eq!(defaults.ranges.simulation_radius(), DEFAULT_SIMULATION_RADIUS_M);
        let set = GraphicsSettings::from_ron(
            "(ranges: (exact_voxel_radius_m: Some(80.0), streaming_radius_m: Some(200.0), simulation_radius_m: Some(30.0), shadow_radius_m: Some(-1.0)))",
        ).unwrap();
        let o = set.ranges.renderer_overrides();
        assert_eq!((o.exact, o.streaming, o.shadow, o.near_lod), (Some(800.0), Some(2000.0), None, None));
        assert_eq!(set.ranges.simulation_radius(), 30.0);
    }

    #[test]
    fn legacy_fog_distance_is_ignored_and_not_saved() {
        let settings: GraphicsSettings = ron::from_str("(fog_distance_m: 999.0)").unwrap();
        assert_eq!(settings, GraphicsSettings { quality: Quality::Custom, art_version: 0, ..GraphicsSettings::default() });
        assert!(!ron::to_string(&settings).unwrap().contains("fog_distance"));
    }

    #[test]
    fn removed_impostor_and_svt_fields_are_ignored() {
        let text = "(vsync: false, impostor_lod: (quality: High, hysteresis: 0.2), svt: (budget_mib: 512))";
        let settings = GraphicsSettings::from_ron(text).expect("old file with impostor/SVT fields must load");
        assert!(!settings.vsync, "other preferences survive");
        let saved = ron::to_string(&settings).unwrap();
        assert!(!saved.contains("impostor") && !saved.contains("svt"), "{saved}");
    }

    #[test]
    fn model_quality_follows_object_draw_radius() {
        let mut settings = GraphicsSettings::default();
        assert_eq!(settings.model_quality(), ModelQuality::Medium, "default 64 m");
        for quality in ModelQuality::ALL {
            quality.apply(&mut settings);
            assert_eq!(settings.model_quality(), quality);
        }
    }

    #[test]
    fn graphics_api_choice_is_saved_and_defaults_to_auto() {
        assert_eq!(ron::from_str::<GraphicsSettings>("(vsync: false)").unwrap().backend, GraphicsBackend::Auto);
        assert_eq!(ron::from_str::<GraphicsSettings>("(backend: dx12)").unwrap().backend, GraphicsBackend::Auto);
        for backend in [GraphicsBackend::Auto, GraphicsBackend::Vulkan, GraphicsBackend::Metal] {
            let text = ron::to_string(&GraphicsSettings { backend, ..Default::default() }).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&text).unwrap().backend, backend);
        }
    }

    #[test]
    fn settings_saved_before_shadow_modes_still_load() {
        let old: GraphicsSettings = ron::from_str("(vsync: false, hard_shadows: true)").unwrap();
        assert!(!old.vsync);
        assert_eq!(old.shadows, ShadowMode::Hard);
        let text = ron::to_string(&GraphicsSettings { shadows: ShadowMode::Off, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&text).unwrap().shadows, ShadowMode::Off);
        let soft: GraphicsSettings = ron::from_str("(shadows: Soft)").unwrap();
        assert_eq!(soft.shadows, ShadowMode::Hard);
        let saved = ron::to_string(&soft).unwrap();
        assert!(!saved.contains("Soft"));
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), soft);
    }

    #[test]
    fn celestial_cycle_defaults_on_and_is_saved() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert!(old.day_night_cycle);
        let settings = GraphicsSettings { day_night_cycle: false, ..Default::default() };
        let saved = ron::to_string(&settings).unwrap();
        assert!(!ron::from_str::<GraphicsSettings>(&saved).unwrap().day_night_cycle);
    }

    #[test]
    fn model_texel_splatting_defaults_off_and_survives_presets() {
        assert!(!GraphicsSettings::default().model_texel_splatting);
        assert!(!GraphicsSettings::from_ron("(vsync: false)").unwrap().model_texel_splatting);
        for enabled in [false, true] {
            let mut settings = GraphicsSettings { model_texel_splatting: enabled, ..Default::default() };
            for preset in [Preset::Potato].into_iter().chain(Preset::ALL) {
                settings.choose_preset(preset);
                assert_eq!(settings.model_texel_splatting, enabled);
                let saved = ron::to_string(&settings).unwrap();
                assert_eq!(GraphicsSettings::from_ron(&saved).unwrap().model_texel_splatting, enabled);
                preset.options().apply(&mut settings);
                assert_eq!(settings.model_texel_splatting, enabled);
            }
            settings.choose_auto_quality();
            assert_eq!(settings.model_texel_splatting, enabled);
        }
    }

    #[test]
    fn editing_model_texel_splatting_preserves_presets_but_restarts_auto_measurement() {
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::High);
        let before = QualityOptions::of(&settings);
        let quality = settings.quality;
        settings.set_model_texel_splatting(true);
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Preset(Preset::High));
        assert_eq!(QualityOptions::of(&settings), before);
        settings.choose_auto_quality();
        settings.auto_adapter = 42;
        settings.auto_preset = Some(Preset::Medium);
        settings.set_model_texel_splatting(true); // Same value: do not invalidate a measurement.
        assert_eq!((settings.auto_adapter, settings.auto_preset), (42, Some(Preset::Medium)));
        settings.set_model_texel_splatting(false);
        assert_eq!((settings.quality, settings.auto_adapter, settings.auto_preset), (Quality::Auto, 0, None));
    }

    #[test]
    fn svo_is_a_diagnostic_choice_that_is_never_saved_and_presets_preserve_it() {
        assert!(!GraphicsSettings::default().svo);
        assert!(!GraphicsSettings::from_ron("(vsync: false, svo: true)").unwrap().svo, "files cannot opt in");
        for enabled in [false, true] {
            let mut settings = GraphicsSettings { svo: enabled, ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert!(!saved.contains("svo"));
            for preset in Preset::ALL {
                settings.choose_preset(preset);
                assert_eq!(settings.svo, enabled);
            }
            settings.choose_auto_quality();
            assert_eq!(settings.svo, enabled);
            for preset in Preset::ALL {
                preset.options().apply(&mut settings);
                assert_eq!(settings.svo, enabled, "auto calibration also applies these options");
            }
        }
    }

    #[test]
    fn potato_round_trips_and_limits_render_height_only_when_selected() {
        let mut settings = GraphicsSettings { render_height: 720, ..Default::default() };
        settings.choose_preset(Preset::Potato);
        let saved = ron::to_string(&settings).unwrap();
        let mut loaded = GraphicsSettings::from_ron(&saved).unwrap();
        assert_eq!(loaded.quality, Quality::Preset(Preset::Potato));
        assert_eq!(loaded.voxel_detail, VoxelDetail::High);
        assert_eq!(loaded.effective_scale(1080), 480.0 / 1080.0);
        loaded.choose_preset(Preset::Low);
        assert_eq!(loaded.effective_scale(1080), 720.0 / 1080.0);
    }

    #[test]
    fn render_height_picks_the_scale_from_the_window_and_never_upscales() {
        let mut settings = GraphicsSettings { render_height: 720, ..Default::default() };
        assert_eq!(settings.effective_scale(1080), 720.0 / 1080.0);
        assert_eq!(settings.effective_scale(720), 1.0);
        // A window smaller than the chosen height renders natively.
        assert_eq!(settings.effective_scale(540), 1.0);
        // Very low heights stop at the renderer's minimum scale.
        settings.render_height = 120;
        assert_eq!(settings.effective_scale(2160), MIN_RENDER_SCALE);
        // Without a height the fraction applies (command line, old files).
        let legacy = GraphicsSettings { render_scale: 0.5, ..Default::default() };
        assert_eq!(legacy.effective_scale(1080), 0.5);
    }

    #[test]
    fn render_height_is_saved_and_old_files_keep_their_scale_and_options() {
        let settings = GraphicsSettings { render_height: 1440, ..Default::default() };
        let saved = ron::to_string(&settings).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().render_height, 1440);
        let old: GraphicsSettings = ron::from_str("(render_scale: 0.5, shadows: Off)").unwrap();
        assert_eq!((old.render_height, old.render_scale, old.quality), (0, 0.5, Quality::Custom));
    }

    #[test]
    fn render_mode_is_diagnostic_and_old_files_cannot_select_it() {
        assert_eq!(GraphicsSettings::default().progressive, 2);
        for text in ["(vsync: false)", "(progressive: 1)", "(progressive: 4)", "(progressive: 0)"] {
            assert_eq!(GraphicsSettings::from_ron(text).unwrap().progressive, 2, "{text}");
        }
        let saved = ron::to_string(&GraphicsSettings::default()).unwrap();
        assert!(!saved.contains("progressive") && !saved.contains("ray_cost"));
    }

    #[test]
    fn ray_tracing_is_automatic_unless_chosen_or_forced_on_the_command_line() {
        use vi_render::RenderMode;
        let mut settings = GraphicsSettings::default();
        assert_eq!(settings.ray_tracing, RayTracing::Auto);
        assert_eq!(settings.resolve_tracer(true), RenderMode::Rt);
        settings.gi = true;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Rt, "GI needs the G-buffer path");
        assert_eq!(settings.resolve_tracer(false), RenderMode::Standard);
        settings.gi = false;
        assert_eq!(settings.resolve_tracer(false), RenderMode::Standard);
        settings.ray_tracing = RayTracing::Off;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Standard);
        settings.ray_tracing = RayTracing::On;
        assert_eq!(settings.resolve_tracer(false), RenderMode::Rt);
        // The diagnostic DDA mode wins over the setting.
        settings.tracer = RenderMode::Dda;
        assert_eq!(settings.resolve_tracer(true), RenderMode::Dda);
        // Files saved before the setting existed are automatic too.
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.ray_tracing, RayTracing::Auto);
    }

    #[test]
    fn hardware_rt_uses_features_and_keeps_unknown_adapters_selectable() {
        use vi_render::wgpu::DeviceType;
        for kind in [DeviceType::DiscreteGpu, DeviceType::IntegratedGpu, DeviceType::VirtualGpu, DeviceType::Other] {
            assert!(gpu_may_support_ray_tracing(kind));
            assert_eq!(hardware_ray_tracing_support(kind, true), Some(true));
        }
        assert!(!gpu_may_support_ray_tracing(DeviceType::Cpu));
        assert_eq!(hardware_ray_tracing_support(DeviceType::DiscreteGpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::IntegratedGpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::Cpu, false), Some(false));
        assert_eq!(hardware_ray_tracing_support(DeviceType::Other, false), None);
    }

    #[test]
    fn dynamic_light_defaults_to_low_for_old_files_and_roundtrips() {
        use vi_render::DynamicLight;
        assert_eq!(GraphicsSettings::from_ron("(vsync: true)").unwrap().dynamic_light, DynamicLight::Low);
        for mode in DynamicLight::ALL {
            let saved = ron::to_string(&GraphicsSettings { dynamic_light: mode, ..Default::default() }).unwrap();
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().dynamic_light, mode);
        }
    }

    #[test]
    fn shadows_are_hard_by_default_and_roundtrip() {
        assert_eq!(GraphicsSettings::from_ron("(vsync: false)").unwrap().shadows, ShadowMode::Hard);
        for mode in [ShadowMode::Off, ShadowMode::Hard, ShadowMode::Smooth] {
            let saved = ron::to_string(&GraphicsSettings { shadows: mode, ..Default::default() }).unwrap();
            assert_eq!(GraphicsSettings::from_ron(&saved).unwrap().shadows, mode);
        }
    }

    #[test]
    fn automatic_ray_tracing_names_what_it_chose() {
        let env = |ray_tracing_support| MenuEnv { calibration_status: None, window: (1920, 1080), monitors: &[], can_disable_vsync: true, ray_tracing_support, backend: "Vulkan", current_monitor: None };
        let mut settings = GraphicsSettings { ray_tracing: RayTracing::Auto, gi: false, ..Default::default() };
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Auto (On)");
        settings.gi = true;
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Auto (On)");
        assert_eq!(ray_tracing_name(&settings, &env(Some(false))), "Auto (Off)");
        assert_eq!(ray_tracing_name(&settings, &env(None)), "Auto");
        settings.ray_tracing = RayTracing::Off;
        assert_eq!(ray_tracing_name(&settings, &env(Some(true))), "Off");
    }

    #[test]
    fn mouse_sensitivity_defaults_to_one_and_round_trips() {
        let old: GraphicsSettings = ron::from_str("(vsync: false)").unwrap();
        assert_eq!(old.mouse_sensitivity, 1.0);
        let saved = ron::to_string(&GraphicsSettings { mouse_sensitivity: 2.5, ..Default::default() }).unwrap();
        assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap().mouse_sensitivity, 2.5);
    }

    #[test]
    fn a_fresh_install_is_automatic_and_presets_round_trip() {
        assert_eq!(GraphicsSettings::default().quality, Quality::Auto);
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::Medium);
        let saved = ron::to_string(&settings).unwrap();
        let loaded = ron::from_str::<GraphicsSettings>(&saved).unwrap();
        assert_eq!(loaded.quality, Quality::Preset(Preset::Medium));
        assert_eq!(QualityOptions::of(&loaded), Preset::Medium.options());
        settings.auto_preset = Some(Preset::High);
        settings.choose_auto_quality();
        assert_eq!((settings.quality, settings.auto_preset, settings.auto_adapter), (Quality::Auto, None, 0));
    }

    #[test]
    fn resolution_list_widths_follow_the_window() {
        assert_eq!(resolution_width(1080, (1920, 1080)), 1920);
        assert_eq!(resolution_width(720, (1920, 1080)), 1280);
        assert_eq!(resolution_width(1080, (3440, 1440)), 2580);
        let settings = GraphicsSettings { render_height: 720, ..Default::default() };
        assert_eq!(resolution_name(&settings, (1920, 1080)), "1280×720");
        assert_eq!(resolution_name(&GraphicsSettings::default(), (1600, 900)), "1600×900");
        // A height above the window is shown as the window's size, which is what is rendered.
        assert_eq!(resolution_name(&GraphicsSettings { render_height: 1440, ..Default::default() }, (1600, 900)), "1600×900");
        assert!(RESOLUTIONS.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(monitor_name(0, &[]), "Automatic");
        assert_eq!(monitor_name(2, &["a".to_owned(), "b".to_owned()]), "b");
        assert_eq!(monitor_name(3, &["a".to_owned()]), "Not connected");
    }

    #[test]
    fn disabling_normals_is_custom_and_survives_save() {
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::High);
        let before = QualityOptions::of(&settings);
        let quality = settings.quality;
        settings.smoothness = SmoothnessQuality::Off;
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Custom);
        let saved = ron::to_string(&settings).unwrap();
        let loaded: GraphicsSettings = ron::from_str(&saved).unwrap();
        assert_eq!(loaded.smoothness, SmoothnessQuality::Off);
        assert_eq!(loaded.quality, Quality::Custom);
    }

    #[test]
    fn editing_an_option_switches_a_preset_to_custom() {
        let mut settings = GraphicsSettings::default();
        settings.choose_preset(Preset::High);
        let (before, quality) = (QualityOptions::of(&settings), settings.quality);
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Preset(Preset::High));
        settings.gi = true;
        settings.note_manual_edit(before, quality);
        assert_eq!(settings.quality, Quality::Custom);
        // Auto behaves the same, but picking a preset in the same frame is not an edit.
        let mut auto = GraphicsSettings::default();
        let (before, quality) = (QualityOptions::of(&auto), auto.quality);
        auto.choose_preset(Preset::Low);
        auto.note_manual_edit(before, quality);
        assert_eq!(auto.quality, Quality::Preset(Preset::Low));
        auto.choose_auto_quality();
        auto.reflections = !auto.reflections;
        auto.note_manual_edit(QualityOptions::of(&GraphicsSettings::default()), Quality::Auto);
        assert_eq!(auto.quality, Quality::Custom);
    }

    #[test]
    fn old_files_are_converted_without_resetting_independent_preferences() {
        let old = GraphicsSettings::from_ron(
            "(vsync: false, render_height: 720, fps_limit: 144, quality: Custom, svo: true, progressive: 1, ray_cost: true, \
              voxel_lod_pixels: 3.0, normal_strength: 0.5, normal_filter_radius: 2, normal_interpolation: true)",
        ).unwrap();
        assert_eq!((old.vsync, old.render_height, old.fps_limit), (false, 720, 144));
        assert_eq!((old.voxel_detail, old.smoothness), (VoxelDetail::Medium, SmoothnessQuality::High));
        assert_eq!((old.svo, old.progressive, old.ray_cost), (false, 2, false));
        let saved = old.clone();
        let text = ron::to_string(&saved).unwrap();
        for gone in ["voxel_lod_pixels", "normal_strength", "normal_filter_radius", "normal_interpolation"] {
            assert!(!text.contains(gone), "{gone}");
        }
        assert_eq!(GraphicsSettings::from_ron(&text).unwrap(), saved);
        // Disabled normals and the old default cell size map to their levels.
        let flat = GraphicsSettings::from_ron("(voxel_lod_pixels: 1.0, normal_strength: 0.0)").unwrap();
        assert_eq!((flat.voxel_detail, flat.smoothness), (VoxelDetail::High, SmoothnessQuality::Screen));
        let plain = GraphicsSettings::from_ron("(normal_strength: 0.5, normal_filter_radius: 1)").unwrap();
        assert_eq!(plain.smoothness, SmoothnessQuality::Standard);
    }

    #[test]
    fn old_normals_field_is_read_as_smoothness_and_old_off_becomes_screen() {
        for (text, expected) in [
            ("(normals: Off, quality: Custom)", SmoothnessQuality::Screen),
            ("(normals: Standard, quality: Custom)", SmoothnessQuality::Standard),
            ("(normals: High, quality: Custom)", SmoothnessQuality::High),
            ("(smoothness: Off, quality: Custom)", SmoothnessQuality::Off),
            ("(smoothness: Screen, quality: Custom)", SmoothnessQuality::Screen),
        ] {
            assert_eq!(GraphicsSettings::from_ron(text).unwrap().smoothness, expected, "{text}");
        }
        let saved = ron::to_string(&GraphicsSettings::default()).unwrap();
        assert!(saved.contains("smoothness") && !saved.contains("normals"), "{saved}");
    }

    #[test]
    fn screen_pass_runs_only_for_screen_smoothness() {
        for quality in SmoothnessQuality::ALL {
            assert_eq!(quality.screen_space(), quality == SmoothnessQuality::Screen, "{quality:?}");
        }
        // The screen level has no voxel-field normal of its own, so Standard/High stay unchanged.
        assert_eq!(SmoothnessQuality::Screen.strength(), 0.0);
        assert_eq!(SmoothnessQuality::Standard.strength(), 0.5);
        assert_eq!((SmoothnessQuality::High.filter_radius(), SmoothnessQuality::High.interpolation()), (2, true));
    }

    #[test]
    fn vsync_is_off_by_default_and_saved_choice_is_kept() {
        assert!(!GraphicsSettings::default().vsync);
        assert!(GraphicsSettings::from_ron("(vsync: true)").unwrap().vsync);
        assert!(!GraphicsSettings::from_ron("()").unwrap().vsync);
    }

    #[test]
    fn a_saved_preset_is_reapplied_so_old_preset_tables_do_not_linger() {
        let high = GraphicsSettings::from_ron("(quality: Preset(High), voxel_lod_pixels: 8.0, normal_strength: 0.0)").unwrap();
        assert_eq!(QualityOptions::of(&high), Preset::High.options());
    }

    #[test]
    fn auto_world_ram_follows_system_memory_within_bounds() {
        assert_eq!(auto_world_ram_mib(4096, 3000), 1024, "small machine: lower bound");
        assert_eq!(auto_world_ram_mib(16384, 12000), 4096, "a quarter of total");
        assert_eq!(auto_world_ram_mib(262144, 200000), 16384, "large machine: upper bound");
        assert_eq!(auto_world_ram_mib(16384, 1200), 600, "never above half of the free RAM");
        assert_eq!(auto_world_ram_mib(16384, 10), *WORLD_RAM_MIB_RANGE.start(), "floor of the manual range");
    }

    #[test]
    fn world_ram_mode_applies_without_restart_and_old_files_load() {
        use crate::hardware::SystemMemory;
        let mem = Some(SystemMemory { total_bytes: 16384 << 20, available_bytes: 12000 << 20 });
        let mut settings = GraphicsSettings::default();
        assert!(settings.world_ram_auto);
        assert_eq!(settings.world_ram_bytes_with(mem), 4096 << 20);
        assert_eq!(settings.world_ram_bytes_with(None), DEFAULT_WORLD_RAM_MIB as usize * 1024 * 1024);
        settings.world_ram_auto = false;
        settings.world_ram_mib = 2048;
        assert_eq!(settings.world_ram_bytes_with(mem), 2048 << 20);
        settings.world_ram_mib = 512;
        assert_eq!(settings.world_ram_bytes_with(mem), 512 << 20);
        let old = GraphicsSettings::from_ron("(world_ram_mib: 3000)").unwrap();
        assert!(old.world_ram_auto && old.world_ram_mib == 3000);
        let saved = GraphicsSettings { world_ram_auto: false, world_ram_mib: 1500, ..Default::default() };
        let loaded = GraphicsSettings::from_ron(&ron::to_string(&saved).unwrap()).unwrap();
        assert!(!loaded.world_ram_auto && loaded.world_ram_mib == 1500);
    }

    #[test]
    fn voxel_detail_levels_map_to_lod_cell_sizes_and_budget_is_saved() {
        let pixels: Vec<f32> = VoxelDetail::ALL.iter().map(|d| d.lod_pixels()).collect();
        assert_eq!(pixels, [4.0, 2.0, 1.0, 0.5]);
        for detail in VoxelDetail::ALL {
            assert_eq!(VoxelDetail::from_pixels(detail.lod_pixels()), detail);
        }
        let mut settings = GraphicsSettings::default();
        assert_eq!((settings.voxel_lod_pixels(), settings.voxel_budget_bytes()), (1.0, None));
        settings.voxel_lod_pixels_override = Some(6.0);
        assert_eq!(settings.voxel_lod_pixels(), 6.0);
        assert_eq!(settings.voxel_distance_voxels(), None, "the pixel override is absolute");
        settings.voxel_lod_pixels_override = None;
        assert_eq!(settings.voxel_distance_voxels(), Some(DEFAULT_VOXEL_DISTANCE_CHUNKS as f32 * 8.0));
        // The former multiplier converts to chunks.
        let migrated = GraphicsSettings::from_ron("(voxel_distance: 2.0)").unwrap();
        assert_eq!(migrated.voxel_distance_chunks, 2 * DEFAULT_VOXEL_DISTANCE_CHUNKS);
        let capped = GraphicsSettings::from_ron("(voxel_distance: 9.0)").unwrap();
        assert_eq!(capped.voxel_distance_chunks, *VOXEL_DISTANCE_RANGE.end());
        let settings = GraphicsSettings { voxel_budget_mib: Some(512), voxel_detail: VoxelDetail::Ultra, ..Default::default() };
        let loaded = GraphicsSettings::from_ron(&ron::to_string(&settings).unwrap()).unwrap();
        assert_eq!((loaded.voxel_budget_mib, loaded.voxel_detail), (Some(512), VoxelDetail::Ultra));
        assert_eq!(loaded.voxel_budget_bytes(), Some(512 * 1024 * 1024));
        assert!(GraphicsSettings::from_ron("(voxel_budget_mib: Some(1))").is_err());
        // Detail and memory are not quality options: presets leave the manual budget alone.
        let mut kept = settings;
        kept.choose_preset(Preset::Low);
        assert_eq!(kept.voxel_budget_mib, Some(512));
    }

    #[test]
    fn old_shadow_files_migrate_by_depth_map_size() {
        // High (4096) becomes Smooth; Low and Medium (or no size) become Hard; Off stays Off.
        for old in ["Hard", "Soft", "Voxel"] {
            let text = |size: u32| format!("(shadows: {old}, object_shadow_resolution: {size})");
            assert_eq!(GraphicsSettings::from_ron(&text(1024)).unwrap().shadows, ShadowMode::Hard, "{old} low");
            assert_eq!(GraphicsSettings::from_ron(&text(2048)).unwrap().shadows, ShadowMode::Hard, "{old} medium");
            assert_eq!(GraphicsSettings::from_ron(&text(4096)).unwrap().shadows, ShadowMode::Smooth, "{old} high");
            assert_eq!(GraphicsSettings::from_ron(&format!("(shadows: {old})")).unwrap().shadows, ShadowMode::Hard, "{old}");
        }
        assert_eq!(GraphicsSettings::from_ron("(shadows: Off, object_shadow_resolution: 4096)").unwrap().shadows, ShadowMode::Off);
        assert_eq!(GraphicsSettings::from_ron("(object_shadows: Pixelated, object_shadow_resolution: 8192)").unwrap().shadows, ShadowMode::Smooth);
    }

    #[test]
    fn model_quality_is_a_view_of_the_stored_options() {
        let mut settings = GraphicsSettings::default();
        for quality in ModelQuality::ALL {
            quality.apply(&mut settings);
            assert_eq!(settings.model_quality(), quality);
        }
    }

    #[test]
    fn dust_preserves_legacy_settings() {
        for legacy in ["Voxels", "Spheres", "Smoke"] {
            let old: GraphicsSettings = ron::from_str(&format!("(smooth_voxels: true, particles: {legacy})")).unwrap();
            assert!(old.dust);
        }
        for dust in [false, true] {
            let settings = GraphicsSettings { dust,
                fog_density: 0.010, fog_color: [0.1, 0.4, 0.9], ..Default::default() };
            let saved = ron::to_string(&settings).unwrap();
            assert!(!saved.contains("particles:"));
            assert!(!saved.contains("smooth_voxels:"));
            assert_eq!(ron::from_str::<GraphicsSettings>(&saved).unwrap(), settings);
            egui::Context::default().run_ui(Default::default(), |ui| { draw(ui.ctx(), &mut settings.clone(), &MenuEnv { calibration_status: None, window: (1920, 1080), monitors: &["one".to_owned()], can_disable_vsync: true, ray_tracing_support: Some(true), backend: "Vulkan", current_monitor: Some("one") }); }).drop_without_applying_deltas();
        }
    }
}

/// Art palette generation of the saved fog look; bump to reset fog colour and density once.
pub const ART_VERSION: u32 = 1;

fn legacy_art_version() -> u32 {
    0
}

fn enabled() -> bool {
    true
}
