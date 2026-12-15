//! Diagnostic provenance for an opaque driver cache; never infers individual cache hits.
use std::collections::BTreeMap;
use std::path::Path;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub(super) struct Provenance {
    version: u32,
    cache_digest: String,
    adapter: String,
    profile: String,
    sources: BTreeMap<String, String>,
}

fn digest_hex(digest: &[u8; 32]) -> String { digest.iter().map(|byte| format!("{byte:02x}")).collect() }

impl Provenance {
    pub(super) fn current(digest: &[u8; 32], adapter: String, profile: String) -> Self {
        let files: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/shader_sources.rs"));
        Self { version: 1, cache_digest: digest_hex(digest), adapter, profile,
            sources: files.iter().map(|(name, data)| ((*name).into(), (*data).into())).collect() }
    }

    fn differences(&self, current: &Self) -> Vec<String> {
        if self.version != 1 { return vec![format!("неизвестная версия метаданных {}", self.version)]; }
        if self.cache_digest != current.cache_digest { return vec!["контрольная сумма кэша не совпадает; происхождение неизвестно".into()]; }
        let mut reasons = Vec::new();
        if self.adapter != current.adapter { reasons.push(format!("возможная причина — изменился адаптер или драйвер: {} → {}", self.adapter, current.adapter)); }
        if self.profile != current.profile { reasons.push("изменился профиль кэша".into()); }
        for (name, value) in &current.sources {
            match self.sources.get(name) {
                None => reasons.push(format!("возможная причина — добавлен файл: {name}")),
                Some(old) if old != value => reasons.push(format!("возможная причина — изменён файл: {name}")),
                _ => {}
            }
        }
        for name in self.sources.keys() {
            if !current.sources.contains_key(name) { reasons.push(format!("возможная причина — удалён файл: {name}")); }
        }
        reasons
    }
}

pub(super) fn compare(path: &Path, current: &Provenance) -> Vec<String> {
    match std::fs::read(path) {
        Ok(data) => match serde_json::from_slice::<Provenance>(&data) {
            Ok(old) => old.differences(current),
            Err(error) => vec![format!("некорректные метаданные: {error}")],
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => vec!["метаданные отсутствуют".into()],
        Err(error) => vec![format!("не удалось прочитать метаданные: {error}")],
    }
}

pub(super) fn serialize(value: &Provenance) -> std::io::Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(std::io::Error::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Provenance { Provenance { version: 1, cache_digest: "a".into(), adapter: "gpu".into(), profile: "test".into(), sources: BTreeMap::from([("src/a.wgsl".into(), "1".into())]) } }
    #[test]
    fn identifies_changes_and_refuses_unmatched_metadata() {
        let old = fixture();
        let mut current = fixture();
        assert!(old.differences(&current).is_empty());
        current.sources.insert("src/a.wgsl".into(), "2".into());
        assert_eq!(old.differences(&current), ["возможная причина — изменён файл: src/a.wgsl"]);
        current.cache_digest = "b".into();
        assert_eq!(old.differences(&current), ["контрольная сумма кэша не совпадает; происхождение неизвестно"]);
        current.version = 2;
        let mut unknown = fixture(); unknown.version = 2;
        assert_eq!(unknown.differences(&current), ["неизвестная версия метаданных 2"]);
    }
    #[test]
    fn generated_sources_roundtrip_and_identify_environment_changes() {
        let current = Provenance::current(&[42; 32], "adapter A".into(), "profile A".into());
        assert!(current.sources.contains_key("src/shaders/common.wgsl"));
        let serialized = serialize(&current).unwrap();
        let old: Provenance = serde_json::from_slice(&serialized).unwrap();
        assert!(old.differences(&current).is_empty());
        let changed = Provenance::current(&[42; 32], "adapter B".into(), "profile B".into());
        let reasons = old.differences(&changed);
        assert!(reasons.iter().any(|reason| reason.contains("adapter A") && reason.contains("adapter B")));
        assert!(reasons.iter().any(|reason| reason.contains("профиль")));
    }
    #[test]
    fn missing_metadata_is_explicit() {
        let path = std::env::temp_dir().join(format!("vi-missing-provenance-{}", std::process::id()));
        assert_eq!(compare(&path, &fixture()), ["метаданные отсутствуют"]);
    }
}
