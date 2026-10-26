//! Where the build tool puts a block, and rows of blocks dragged out from it.
//!
//! Every building is one block. A press picks the first block, the drag follows the crosshair
//! along one of that block's axes, and the release builds the whole row. Blocks stand up along
//! local gravity unless they snap onto an existing building, and can be placed in the air.

use glam::{IVec3, Quat, Vec3};
use vi_machines::{gravity_rotation, LineSpec, MachineKind, MachineSystem, BLOCK_M, MAX_LINE_BLOCKS};
use vi_world::{RayHit, World};

/// Distance in front of the eye a block goes when nothing is under the crosshair, metres.
pub const AIR_BUILD_M: f32 = 3.0;
/// A block aimed this close to a building (centre to its nearest block, metres) joins that
/// building's grid; farther away it goes exactly where aimed.
const SNAP_NEAR_M: f32 = 0.6;
/// Heading step of the gravity-aligned default orientation, degrees.
const YAW_STEP_DEG: f32 = 15.0;

/// First block of the row being dragged.
#[derive(Clone, Copy, Debug)]
pub struct LineStart {
    pub kind: MachineKind,
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Origin and rotation of the block under the crosshair. Aiming at a building puts the block
/// against the aimed face on that building's grid, and aiming next to one puts it on the
/// nearest free place of that grid. Otherwise the block stands along local
/// gravity, turned towards the view and then by the player's `adjust`: on the aimed ground,
/// out from an aimed wall or ceiling, or [`AIR_BUILD_M`] ahead in the air.
pub fn aim_block(world: &World, machines: &MachineSystem, hit: Option<&RayHit>, eye: Vec3, look: Vec3, adjust: Quat) -> (Vec3, Quat) {
    let voxel_m = vi_core::units::WORLD_VOXEL_SIZE_M;
    let half = BLOCK_M * 0.5 / voxel_m;
    let upright = |at: Vec3| {
        let up = world.up_at(at);
        (up, gravity_rotation(up, look, YAW_STEP_DEG.to_radians()) * adjust)
    };
    if let Some(hit) = hit {
        if let Some(snapped) = machines.snap_to_building(hit.cell, hit.point, hit.normal) {
            return snapped;
        }
        let (up, rotation) = upright(hit.point);
        let normal = hit.normal.as_vec3();
        let origin = if normal.dot(up) > 0.7 { hit.point } else { hit.point + normal * half - up * half };
        if let Some(snapped) = machines.snap_near(origin + up * half, SNAP_NEAR_M / voxel_m) {
            return snapped;
        }
        return (origin, rotation);
    }
    let center = eye + look.normalize_or_zero() * (AIR_BUILD_M / voxel_m);
    if let Some(snapped) = machines.snap_near(center, SNAP_NEAR_M / voxel_m) {
        return snapped;
    }
    let (up, rotation) = upright(center);
    (center - up * half, rotation)
}

/// Row from `start` towards the crosshair: along whichever axis of the first block the view
/// ray passes closest to, as far as the ray's closest point on that axis.
pub fn line_to(start: LineStart, height_m: f32, eye: Vec3, look: Vec3) -> LineSpec {
    let block = BLOCK_M / vi_core::units::WORLD_VOXEL_SIZE_M;
    let center = start.origin + start.rotation * Vec3::Y * (block * 0.5);
    let look = look.normalize_or_zero();
    let reach = (MAX_LINE_BLOCKS - 1) as f32;
    let mut best = (f32::MAX, IVec3::Z, 0.0f32);
    for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
        let dir = start.rotation * axis.as_vec3();
        let w = eye - center;
        let along = look.dot(dir);
        let denom = 1.0 - along * along;
        if denom < 1e-4 {
            continue;
        }
        let (dw, lw) = (dir.dot(w), look.dot(w));
        let (mut t, mut s) = ((along * dw - lw) / denom, (dw - along * lw) / denom);
        if t < 0.0 {
            t = 0.0;
            s = dw;
        }
        let distance = (eye + look * t).distance(center + dir * s);
        if distance < best.0 {
            best = (distance, axis, (s / block).round().clamp(-reach, reach));
        }
    }
    let (_, axis, blocks) = best;
    let (step, count) = if blocks == 0.0 { (IVec3::ZERO, 1) } else { (axis * blocks.signum() as i32, blocks.abs() as usize + 1) };
    LineSpec { kind: start.kind, origin: start.origin, rotation: start.rotation, step, count, height_m }
}
