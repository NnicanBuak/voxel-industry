//! Model-based preview for refused rail sections.
use glam::Vec3;
use crate::{rail_build::RailBlocked, rail_models::RailModels};
use vi_machines::rail_geometry::{RailMode, RailPath};
use vi_render::{BuildFx, ModelInstance};

pub fn path_instances(blocked: &RailBlocked, models: &RailModels) -> Vec<ModelInstance> {
    let Some(failure) = &blocked.failure else { return Vec::new() };
    let fallback = || {
        let (mut a, mut b) = failure.anchors;
        let direction = (b.position - a.position).try_normalize()?;
        let up = (a.up - direction * a.up.dot(direction)).try_normalize()
            .or_else(|| (Vec3::Y - direction * direction.y).try_normalize())
            .unwrap_or(Vec3::X);
        a.outward = direction; b.outward = -direction;
        a.up = up; b.up = up;
        RailPath::diagnose(a, b, RailMode::Straight, vi_core::units::WORLD_VOXEL_SIZE_M).path
    };
    let Some(path) = failure.diagnosis.path.clone().or_else(fallback) else { return Vec::new() };
    models.path_instances(&path).into_iter().map(|mut model| {
        model.build = Some(BuildFx::invalid_preview());
        model
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_machines::rail::{RailBuildError, RailFailure};
    use vi_machines::rail_geometry::RailAnchor;

    #[test]
    fn invalid_route_returns_tinted_models() {
        let a = RailAnchor { position: Vec3::ZERO, outward: Vec3::Z, up: Vec3::Y };
        let b = RailAnchor { position: Vec3::Z * 300.0, outward: -Vec3::Z, up: Vec3::Y };
        let diagnosis = RailPath::diagnose(a, b, RailMode::Straight, vi_core::units::WORLD_VOXEL_SIZE_M);
        let blocked = RailBlocked { error: RailBuildError::InvalidGeometry, failure: Some(RailFailure { anchors: (a, b), diagnosis, blocked_at: None }) };
        let instances = path_instances(&blocked, &RailModels::new().unwrap());
        assert!(!instances.is_empty());
        assert!(instances.iter().all(|m| m.build.is_some_and(|b| b.uniform()[0][3] < 0.0)));
    }
}
