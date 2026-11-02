//! Game-to-renderer adapter. Vortex ribbons are rendered in 3D, never through egui.
pub use vi_render::VacuumVortex as Funnel;

pub fn settings() -> vi_render::VortexSettings {
    static SETTINGS: std::sync::OnceLock<vi_render::VortexSettings> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| vi_render::VortexSettings::default().validated())
}

#[cfg(test)]
mod tests {
    #[test]
    fn default_settings_keep_the_documented_values() {
        let settings = vi_render::VortexSettings::default();
        assert_eq!(settings.ribbons, 16);
        assert_eq!(settings.segments, 32);
        assert!((settings.smoothing - 0.18).abs() < 1e-6);
        assert_eq!(settings.validated().ribbons, settings.ribbons);
    }
}
