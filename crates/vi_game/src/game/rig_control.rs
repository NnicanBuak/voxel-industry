use super::*;
use crate::tools::InventoryAction;
use vi_machines::{MachineKind, RigPose};

pub(super) struct Operator {
    id: u32,
    orbit: f32,
    elevation: f32,
}

impl Game {
    pub fn controlled_rig(&self) -> Option<RigPose> {
        self.machines.rig_pose(self.operator.as_ref()?.id)
    }

    pub fn aimed_rig(&self) -> Option<u32> {
        if self.operator.is_some() || self.menu_open() || self.tutorial.descent_height().is_some()
            || matches!(self.tools.tool, Tool::Build(_) | Tool::Rail(_)) { return None; }
        let camera = self.camera();
        let limit = self.target.map_or(6.0 * VPM, |hit| (hit.distance + 0.5).min(6.0 * VPM));
        self.machines.rig_at_ray(camera.position, camera.forward, limit)
    }

    pub fn toggle_rig(&mut self) -> bool {
        if let Some(pose) = self.controlled_rig() {
            self.operator = None;
            self.refresh_player_colliders();
            let up = pose.rotation * Vec3::Y;
            let size = pose.kind.size_m(pose.kind.default_length_m());
            // Keep the entry point as a safe fallback in a blocked tunnel.
            for side in [Vec3::X, -Vec3::X, Vec3::Z, -Vec3::Z] {
                let offset = (side.abs().dot(size) * 0.5) + 1.0;
                let start = pose.origin + (pose.rotation * side * offset + up * 2.0) * VPM;
                if let Some(hit) = raycast(&self.world, start, -up, 5.0 * VPM) {
                    let feet = hit.point + up * 0.15;
                    if self.player.can_stand_at(&self.world, feet) {
                        self.player.feet = feet;
                        break;
                    }
                }
            }
        } else {
            let Some(id) = self.aimed_rig() else { return false };
            self.operator = Some(Operator { id, orbit: 0.0, elevation: 0.45 });
            self.cancel_remove();
            self.remove_latched = None;
            self.target = None;
        }
        self.primary_latched = false;
        self.secondary_latched = false;
        true
    }

    pub(super) fn rig_input(&mut self, input: &FrameInput) -> Option<InventoryAction> {
        let op = self.operator.as_mut()?;
        let Some(pose) = self.machines.rig_pose(op.id) else {
            self.operator = None;
            return None;
        };
        op.orbit -= input.movement.look.x;
        op.elevation = (op.elevation + input.movement.look.y).clamp(-0.15, 1.35);
        let turn = -input.movement.right.round() as i8;
        let drive = input.movement.forward.round() as i8;
        Some(if pose.kind.is_excavator() {
            let vertical = input.movement.jump as i8 - input.movement.crouch as i8;
            InventoryAction::ControlExcavator { id: op.id, turn, drive, vertical }
        } else {
            InventoryAction::ControlRig { id: op.id, turn, drive, dig: input.primary }
        })
    }

    pub(super) fn rig_camera(&self) -> Option<Camera> {
        let pose = self.controlled_rig()?;
        let op = self.operator.as_ref()?;
        let yaw = pose.rotation * glam::Quat::from_rotation_y(pose.yaw);
        let up = yaw * Vec3::Y;
        let drill = pose.kind == MachineKind::TunnelDrill;
        let size = pose.kind.size_m(pose.kind.default_length_m());
        let focus = pose.origin + up * (if drill { size.y * 0.58 } else { size.y * 0.38 } * VPM);
        let forward = yaw * glam::Quat::from_rotation_y(op.orbit)
            * glam::Quat::from_rotation_x(-op.elevation) * -Vec3::Z;
        let distance = if drill { size.z * 0.9 } else { size.y * 1.92 } * VPM;
        let mut position = focus - forward * distance;
        if let Some(hit) = raycast(&self.world, focus, -forward, distance) {
            position = focus - forward * (hit.distance - 0.3 * VPM).max(0.0);
            if drill && hit.distance < (size.z * 0.5 + 0.8) * VPM {
                // In a narrow bore the roof blocks the chase camera. Look out from the nose.
                position = focus - yaw * Vec3::Z * ((size.z * 0.5 + 0.05) * VPM);
                return Some(Camera { position, forward: yaw * -Vec3::Z, up, fov_y: 85f32.to_radians() });
            }
        }
        Some(Camera { position, forward, up, fov_y: 70f32.to_radians() })
    }

    pub(crate) fn park_transporter(&mut self) {
        self.transporter = self.machines.rocket_placement().and_then(|(origin, rotation)| {
            let center = self.world.center();
            let up = (origin + rotation * Vec3::X * (13.0 * VPM) - center).try_normalize()?;
            let radius = top_solid_radius(&self.world, up);
            (radius > 0.0).then(|| (center + up * radius, basis_rotation(up, rotation * -Vec3::Z)))
        });
    }
}
