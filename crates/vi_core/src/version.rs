//! Game version: single source for the main menu, save headers and the world-compatibility rule.

/// Current game version, `major.minor.patch` from the workspace `Cargo.toml`.
pub const GAME_VERSION: &str = env!("CARGO_PKG_VERSION");

/// `(major, minor)` of a `major.minor[.patch]` string; `None` when it is not a version.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    Some((major, minor))
}

/// Whether a world created in `saved` may be opened by `current`.
///
/// Only `major.minor` is compared: patch builds of one minor version share world content.
/// A world without a recorded version (older saves) or with an unparsable one is never compatible.
pub fn world_compatible(saved: Option<&str>, current: &str) -> bool {
    match (saved.and_then(major_minor), major_minor(current)) {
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

/// Why a world cannot be opened by `current`, or `None` when it can.
pub fn incompatibility_reason(saved: Option<&str>, current: &str) -> Option<String> {
    if world_compatible(saved, current) {
        return None;
    }
    Some(match saved {
        Some(v) if major_minor(v).is_some() => format!("создан в версии {}, открывается только в ней", version_label(Some(v))),
        _ => "создан в неизвестной старой версии, открывается только в ней".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_version_parses() {
        assert!(major_minor(GAME_VERSION).is_some());
    }

    #[test]
    fn same_minor_is_compatible_regardless_of_patch() {
        assert!(world_compatible(Some("0.2.0"), "0.2.0"));
        assert!(world_compatible(Some("0.2.0"), "0.2.7"));
        assert!(world_compatible(Some(" 0.2.9 "), "0.2.1"));
    }

    #[test]
    fn other_minor_or_major_is_not_compatible() {
        assert!(!world_compatible(Some("0.1.3"), "0.2.0"));
        assert!(!world_compatible(Some("0.3.0"), "0.2.0"));
        assert!(!world_compatible(Some("1.2.0"), "0.2.0"));
    }

    #[test]
    fn missing_or_garbage_version_is_not_compatible() {
        assert!(!world_compatible(None, "0.2.0"));
        assert!(!world_compatible(Some(""), "0.2.0"));
        assert!(!world_compatible(Some("abc"), "0.2.0"));
        assert!(!world_compatible(Some("0"), "0.2.0"));
    }

    #[test]
    fn labels_and_reasons_for_the_menu() {
        assert_eq!(version_label(Some("0.2.0")), "v0.2.0");
        assert_eq!(version_label(None), "неизвестная");
        assert_eq!(incompatibility_reason(Some("0.2.1"), "0.2.0"), None);
        assert_eq!(
            incompatibility_reason(Some("0.1.3"), "0.2.0").unwrap(),
            "создан в версии v0.1.3, открывается только в ней"
        );
        assert!(incompatibility_reason(None, "0.2.0").unwrap().contains("неизвестной"));
    }
}
