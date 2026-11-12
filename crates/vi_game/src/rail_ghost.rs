//! Boxes that show a refused rail: red ghost route, highlighted offence, exit arrows and
//! minimum-radius arcs at both ends. Pure geometry, drawn by the regular object pass.
use glam::{Quat, Vec3};
use vi_render::ObjectInstance;

use crate::rail_build::RailBlocked;
use vi_machines::rail_geometry::{RailAnchor, RailFault};

/// Material ids for each role; all are emissive so the hints read in shadow.
#[derive(Clone, Copy, Debug)]
pub struct GhostMaterials {
    /// The route as it would lie (red).
    pub ghost: u32,
    /// The offending stretch and blocked cell.
    pub hot: u32,
    /// Exit direction arrows.
    pub arrow: u32,
    /// Minimum-radius turn arcs.
    pub arc: u32,
}

const GHOST_STEP_M: f32 = 0.12;
const ARROW_LENGTH_M: f32 = 0.5;
const ARC_STEPS: usize = 12;
/// Half length, metres, of the stretch marked around a point-like offence.
const HOT_REACH_M: f32 = 0.4;

fn segment(out: &mut Vec<ObjectInstance>, from: Vec3, to: Vec3, half_m: f32, voxel_m: f32, material: u32) {
    let delta = to - from;
    let Some(direction) = delta.try_normalize() else { return };
    out.push(ObjectInstance {
        center: ((from + to) * 0.5).to_array(),
        block: 0.0,
        half_extents: Vec3::new(half_m / voxel_m, half_m / voxel_m, delta.length() * 0.5).to_array(),
        material,
        rotation: Quat::from_rotation_arc(Vec3::Z, direction).to_array(),
    });
}

fn cube(out: &mut Vec<ObjectInstance>, center: Vec3, half_voxels: f32, material: u32) {
    out.push(ObjectInstance {
        center: center.to_array(),
        block: 0.0,
        half_extents: Vec3::splat(half_voxels).to_array(),
        material,
        rotation: Quat::IDENTITY.to_array(),
    });
}

fn exit_arrow(out: &mut Vec<ObjectInstance>, anchor: RailAnchor, voxel_m: f32, material: u32) {
    let Some(forward) = anchor.outward.try_normalize() else { return };
    let up = anchor.up.try_normalize().unwrap_or(Vec3::Y);
    let side = up.cross(forward).try_normalize().unwrap_or(Vec3::X);
    let length = ARROW_LENGTH_M / voxel_m;
    let tip = anchor.position + forward * length;
    segment(out, anchor.position, tip, 0.012, voxel_m, material);
    for wing in [side, -side, up, -up] {
        segment(out, tip, tip - forward * (0.12 / voxel_m) + wing * (0.07 / voxel_m), 0.012, voxel_m, material);
    }
}

/// Boxes for a refused section; empty when nothing can be shown.
pub fn ghost_boxes(blocked: &RailBlocked, voxel_m: f32, materials: GhostMaterials) -> Vec<ObjectInstance> {
    let mut out = Vec::new();
    let Some(failure) = &blocked.failure else { return out };
    let violation = failure.diagnosis.violation;
    if let Some(path) = &failure.diagnosis.path {
        let steps = (path.len_m() / GHOST_STEP_M).ceil().max(1.0) as usize;
        let mut previous = path.sample(0.0).position;
        for i in 1..=steps {
            let d = path.len_m() * i as f32 / steps as f32;
            let position = path.sample(d).position;
            let hot = violation.is_some_and(|v| match v.fault {
                RailFault::Length { .. } => d >= v.distance_m,
                RailFault::Shape => false,
                _ => (d - v.distance_m).abs() <= HOT_REACH_M,
            });
            segment(&mut out, previous, position, if hot { 0.035 } else { 0.02 }, voxel_m, if hot { materials.hot } else { materials.ghost });
            previous = position;
        }
    }
    if let Some(v) = violation {
        cube(&mut out, v.position, 0.06 / voxel_m, materials.hot);
    }
    if let Some(cell) = failure.blocked_at {
        cube(&mut out, cell, 0.6, materials.hot);
    }
    for anchor in [failure.anchors.0, failure.anchors.1] {
        exit_arrow(&mut out, anchor, voxel_m, materials.arrow);
        for side in [1.0, -1.0] {
            let arc = anchor.turn_arc(voxel_m, side, ARC_STEPS);
            for pair in arc.windows(2) {
                segment(&mut out, pair[0], pair[1], 0.008, voxel_m, materials.arc);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_machines::rail::{RailBuildError, RailFailure};
    use vi_machines::rail_geometry::{RailMode, RailPath};

    const MATERIALS: GhostMaterials = GhostMaterials { ghost: 1, hot: 2, arrow: 3, arc: 4 };

    fn blocked(a: RailAnchor, b: RailAnchor, mode: RailMode, blocked_at: Option<Vec3>) -> RailBlocked {
        let diagnosis = RailPath::diagnose(a, b, mode, 0.1);
        RailBlocked { error: RailBuildError::InvalidGeometry, failure: Some(RailFailure { anchors: (a, b), diagnosis, blocked_at }) }
    }

    fn anchor(position: Vec3, outward: Vec3) -> RailAnchor {
        RailAnchor { position, outward, up: Vec3::Y }
    }

    #[test]
    fn refused_route_draws_ghost_offence_arrows_and_arcs() {
        let dir = Vec3::new(0.0, 0.5, 1.0).normalize();
        let b = blocked(anchor(Vec3::ZERO, dir), anchor(dir * 50.0, -dir), RailMode::Straight, None);
        let boxes = ghost_boxes(&b, 0.1, MATERIALS);
        let count = |m: u32| boxes.iter().filter(|o| o.material == m).count();
        assert!(count(1) > 0 || count(2) > 0, "route ghost");
        assert!(count(2) > 0, "offending stretch");
        assert!(count(3) >= 10, "two arrows");
        assert_eq!(count(4), 2 * 2 * ARC_STEPS, "two arcs per end");
        assert!(boxes.iter().all(|o| o.center.iter().chain(&o.half_extents).all(|v| v.is_finite())));
    }

    #[test]
    fn blocked_cell_is_marked_and_missing_failure_draws_nothing() {
        let a = anchor(Vec3::ZERO, Vec3::Z);
        let b = anchor(Vec3::Z * 30.0, -Vec3::Z);
        let marked = ghost_boxes(&blocked(a, b, RailMode::Auto, Some(Vec3::new(0.5, 0.5, 15.5))), 0.1, MATERIALS);
        assert!(marked.iter().any(|o| o.material == 2 && o.center == [0.5, 0.5, 15.5]));
        let none = RailBlocked { error: RailBuildError::Occupied, failure: None };
        assert!(ghost_boxes(&none, 0.1, MATERIALS).is_empty());
    }
}
