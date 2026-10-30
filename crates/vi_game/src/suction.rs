//! Game-to-renderer adapter. Vortex ribbons are rendered in 3D, never through egui.
pub use vi_render::VacuumVortex as Funnel;

pub fn settings() -> vi_render::VortexSettings {
    static SETTINGS: std::sync::OnceLock<vi_render::VortexSettings> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let loaded = vi_core::assets::find_assets_dir().and_then(|assets| {
            vi_core::assets::load_ron::<vi_render::VortexSettings>(
                &assets.join("vacuum_vortex.ron"),
            )
        });
        match loaded {
            Ok(settings) => settings.validated(),
            Err(error) => {
                log::warn!("vacuum_vortex.ron: {error:#}; using defaults");
                vi_render::VortexSettings::default()
            }
        }
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn editable_settings_parse_and_keep_the_documented_defaults() {
        let settings: vi_render::VortexSettings =
            ron::from_str(include_str!("../../../assets/vacuum_vortex.ron")).unwrap();
        assert_eq!(settings.ribbons, 16);
        assert_eq!(settings.segments, 32);
        assert!((settings.smoothing - 0.18).abs() < 1e-6);
        assert_eq!(settings.validated().ribbons, settings.ribbons);
    }
}
