//! Game version and generation version: single source for the main menu, save headers and the
//! world-compatibility rule.
//!
//! A world opens when the generation it was made with equals [`GENERATION_VERSION`]. The game
//! version (major.minor.patch) is informational: releases that do not touch the generator keep
//! old worlds working.

/// Current game version, `major.minor.patch` from the workspace `Cargo.toml`.
pub const GAME_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Game version in which terrain generation last changed (full semver, may be a patch).
///
/// MUST be set to the current game version in the same commit that changes generator output.
/// The guard test `generation_guard` in `vi_world` fails until [`GENERATION_FINGERPRINT`] is
/// refreshed too; see `docs/determinism.md`.
pub const GENERATION_VERSION: &str = "0.6.8";

/// Hash of the generator output on the reference seed (computed by `generation_guard`).
/// Update only together with [`GENERATION_VERSION`].
pub const GENERATION_FINGERPRINT: u64 = 0x0f30f527d65a81da;

/// `(major, minor, patch)` of a `major.minor[.patch]` string (missing patch = 0); `None` when invalid.
pub fn parse_version(version: &str) -> Option<(u32, u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = match parts.next() {
        Some(p) => p.parse().ok()?,
        None => 0,
    };
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Generation a world was made with. Uses the recorded generation version; saves from before it
/// was recorded fall back to their game `major.minor` as `x.y.0`. `None` when neither is known.
pub fn world_generation(generation: Option<&str>, game: Option<&str>) -> Option<String> {
    if let Some((a, b, c)) = generation.and_then(parse_version) {
        return Some(format!("{a}.{b}.{c}"));
    }
    let (a, b, _) = game.and_then(parse_version)?;
    Some(format!("{a}.{b}.0"))
}

/// Whether a world may be opened by a build whose generation is `current`.
pub fn world_compatible(generation: Option<&str>, game: Option<&str>, current: &str) -> bool {
    match (world_generation(generation, game).as_deref().and_then(parse_version), parse_version(current)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Short label for menus: `v0.2.0`, or `неизвестная` when the version was not recorded.
pub fn version_label(version: Option<&str>) -> String {
    match version.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => format!("v{v}"),
        None => "неизвестная".into(),
    }
}

/// Why a world cannot be opened by a build with generation `current`, or `None` when it can.
pub fn incompatibility_reason(generation: Option<&str>, game: Option<&str>, current: &str) -> Option<String> {
    if world_compatible(generation, game, current) {
        return None;
    }
    Some(match world_generation(generation, game) {
        Some(g) => format!("создан с генерацией v{g}, текущая v{current} — не открывается"),
        None => format!("создан с неизвестной генерацией, текущая v{current} — не открывается"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CUR: &str = "0.5.0";

    #[test]
    fn current_versions_parse_and_generation_is_not_newer() {
        let game = parse_version(GAME_VERSION).unwrap();
        let generation = parse_version(GENERATION_VERSION).unwrap();
        assert!(generation <= game, "GENERATION_VERSION {GENERATION_VERSION} is newer than the game {GAME_VERSION}");
    }

    #[test]
    fn generation_decides_not_the_game_version() {
        assert!(world_compatible(Some("0.5.0"), Some("0.5.0"), CUR));
        // A later game patch that did not touch generation still opens the world.
        assert!(world_compatible(Some("0.5.0"), Some("0.5.7"), CUR));
        assert!(!world_compatible(Some("0.5.1"), Some("0.5.1"), CUR));
        assert!(!world_compatible(Some("0.4.0"), Some("0.4.0"), CUR));
        assert!(world_compatible(Some("0.5.1"), Some("0.5.1"), "0.5.1"));
        assert!(!world_compatible(Some("0.5.0"), Some("0.5.0"), "0.5.1"));
    }

    #[test]
    fn old_saves_fall_back_to_game_major_minor() {
        assert_eq!(world_generation(None, Some("0.5.3")).as_deref(), Some("0.5.0"));
        assert!(world_compatible(None, Some("0.5.3"), CUR));
        assert!(!world_compatible(None, Some("0.4.9"), CUR));
        assert!(!world_compatible(None, None, CUR));
        assert!(!world_compatible(Some("abc"), Some("zzz"), CUR));
        assert!(!world_compatible(Some(""), None, CUR));
    }

    #[test]
    fn labels_and_reasons_for_the_menu() {
        assert_eq!(version_label(Some("0.2.0")), "v0.2.0");
        assert_eq!(version_label(None), "неизвестная");
        assert_eq!(incompatibility_reason(Some("0.5.0"), None, CUR), None);
        assert_eq!(
            incompatibility_reason(Some("0.4.0"), None, CUR).unwrap(),
            "создан с генерацией v0.4.0, текущая v0.5.0 — не открывается"
        );
        assert!(incompatibility_reason(None, None, CUR).unwrap().contains("неизвестной"));
    }
}
