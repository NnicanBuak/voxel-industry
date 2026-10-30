//! Procedural, camera-facing ribbon streams around active suction intakes.
use egui::{Color32, Mesh, Pos2, Shape};
use glam::Vec3;

const AXIS_SAMPLES: usize = 17;
const RIBBONS: usize = 24;
const RIBBON_SEGMENTS: usize = 48;

/// Tunable visual settings. Distances use world voxels (0.1 m per voxel).
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub ribbons: usize,
    pub segments: usize,
    pub influence_radius: f32,
    pub bend_strength: f32,
    pub swirl_strength: f32,
    pub speed: f32,
    pub far_radius: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { ribbons: RIBBONS, segments: RIBBON_SEGMENTS, influence_radius: 5.0,
            bend_strength: 0.45, swirl_strength: 1.65, speed: 3.0, far_radius: 4.5 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Influence {
    pub position: Vec3,
    pub velocity: Vec3,
}

#[derive(Clone, Debug)]
pub struct Funnel {
    pub mouth: Vec3,
    pub axis: Vec3,
    pub near_radius: f32,
    pub length: f32,
    pub settings: Settings,
    pub influences: Vec<Influence>,
    axis_curve: [Vec3; AXIS_SAMPLES],
    frame_right: Vec3,
}

#[derive(Clone)]
struct AxisSnapshot {
    mouth: Vec3,
    axis: Vec3,
    length: f32,
    frame_right: Vec3,
    curve: [Vec3; AXIS_SAMPLES],
}

#[derive(Clone, Default)]
struct VisualState {
    funnels: Vec<AxisSnapshot>,
    last_time: Option<f64>,
}

/// Segment/box intersection in tool-local coordinates; avoids oversized screen-space masks.
fn tool_occludes(object: &vi_render::ObjectInstance, eye: Vec3, point: Vec3) -> bool {
    let inverse = glam::Quat::from_array(object.rotation).conjugate();
    let origin = inverse * (eye - Vec3::from_array(object.center));
    let delta = inverse * (point - eye);
    let half = Vec3::from_array(object.half_extents) + Vec3::splat(0.03);
    let (mut enter, mut exit) = (0.0f32, 1.0f32);
    for axis in 0..3 {
        if delta[axis].abs() < 1e-6 {
            if origin[axis].abs() > half[axis] { return false; }
        } else {
            let a = (-half[axis] - origin[axis]) / delta[axis];
            let b = (half[axis] - origin[axis]) / delta[axis];
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
            if enter > exit { return false; }
        }
    }
    true
}

fn terrain_visible(world: &vi_world::World, eye: Vec3, point: Vec3) -> bool {
    let delta = point - eye;
    let distance = delta.length();
    distance < 0.01 || vi_world::raycast(world, eye, delta / distance, distance).is_none()
}

impl Funnel {
    pub fn new(mouth: Vec3, axis: Vec3, near_radius: f32, length: f32, far_radius: f32) -> Self {
        let mut settings = Settings::default();
        settings.far_radius = far_radius.max(near_radius);
        let axis = axis.normalize_or(Vec3::Z);
        Self { mouth, axis, near_radius,
            length: length.max(1.0), settings,
            influences: Vec::with_capacity(96), axis_curve: [Vec3::ZERO; AXIS_SAMPLES],
            frame_right: axis.any_orthonormal_vector() }
    }

    pub fn add_influence(&mut self, position: Vec3, velocity: Vec3) {
        self.length = self.length.max((position - self.mouth).dot(self.axis).max(0.0) + 1.0);
        self.influences.push(Influence { position, velocity });
    }

    fn base_radius(&self, s: f32) -> f32 {
        self.near_radius + (self.settings.far_radius - self.near_radius) * (s / self.length.max(1.0)).clamp(0.0, 1.0)
    }

    fn raw_center(&self, s: f32) -> Vec3 {
        let baseline = self.mouth + self.axis * s;
        let sigma = self.settings.influence_radius.max(0.1);
        let mut offset = Vec3::ZERO;
        let mut weight_sum = 0.0;
        for item in &self.influences {
            let relative = item.position - self.mouth;
            let along = relative.dot(self.axis);
            let predicted_along = along - (item.velocity.dot(-self.axis) * 0.12).clamp(0.0, 1.5);
            let transverse = relative - self.axis * along;
            let longitudinal = (s - predicted_along) / sigma;
            let weight = (-0.5 * longitudinal * longitudinal).exp();
            // Recent trajectory leads the local influence slightly along the incoming path.
            offset += (transverse + item.velocity.reject_from(self.axis) * 0.06) * weight;
            weight_sum += weight;
        }
        let fade = (s / 3.0).clamp(0.0, 1.0);
        if weight_sum > 0.001 {
            let confidence = weight_sum / (weight_sum + 0.8);
            baseline + offset / weight_sum * confidence * fade * self.settings.bend_strength
        } else { baseline }
    }

    fn prepare_axis(&mut self) {
        for i in 0..AXIS_SAMPLES {
            let s = self.length * i as f32 / (AXIS_SAMPLES - 1) as f32;
            self.axis_curve[i] = self.raw_center(s);
        }
    }

    fn center(&self, s: f32) -> Vec3 {
        let t = (s / self.length.max(1.0)).clamp(0.0, 1.0) * (AXIS_SAMPLES - 1) as f32;
        let i = (t.floor() as usize).min(AXIS_SAMPLES - 2);
        self.axis_curve[i].lerp(self.axis_curve[i + 1], t - i as f32)
    }

    fn tangent(&self, s: f32) -> Vec3 {
        (self.center((s + 0.2).min(self.length)) - self.center((s - 0.2).max(0.0)))
            .normalize_or(self.axis)
    }

    fn radius(&self, s: f32) -> f32 {
        let base = self.base_radius(s);
        let mut local = 0.0;
        for item in &self.influences {
            let along = (item.position - self.mouth).dot(self.axis);
            let d = ((s - along) / self.settings.influence_radius.max(0.1)).abs();
            local += (-0.5 * d * d).exp();
        }
        base * (1.0 + (local * 0.08).min(0.22))
    }
}

fn alpha_byte(value: f32) -> u8 { (value.clamp(0.0, 1.0) * 255.0) as u8 }
fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Draws every intake ribbon as one translucent mesh. The three cross-ribbon samples provide
/// feathered edges; the longitudinal profile fades both ends and varies smoothly per strand.
pub fn draw(ctx: &egui::Context, game: &crate::game::Game) {
    let mut funnels = game.suction_funnels();
    if funnels.is_empty() { return; }
    let state_id = egui::Id::new("suction_ribbon_axis_state");
    let mut state = ctx.data_mut(|data| data.get_temp::<VisualState>(state_id)).unwrap_or_default();
    let now = ctx.input(|input| input.time);
    let dt = state.last_time.map_or(1.0 / 60.0, |previous| (now - previous) as f32)
        .clamp(1.0 / 240.0, 0.1);
    let blend = 1.0 - (-dt / 0.24).exp();
    let mut snapshots = Vec::with_capacity(funnels.len());
    for funnel in &mut funnels {
        let previous = state.funnels.iter()
            .filter(|old| old.axis.dot(funnel.axis) > 0.5)
            .min_by(|a, b| a.mouth.distance_squared(funnel.mouth)
                .total_cmp(&b.mouth.distance_squared(funnel.mouth)))
            .filter(|old| old.mouth.distance_squared(funnel.mouth) < 100.0);
        if let Some(previous) = previous {
            funnel.length = previous.length + (funnel.length - previous.length) * blend;
            // Transport the frame with the nozzle instead of choosing a new perpendicular
            // every frame, which can flip as the nozzle crosses a world axis.
            funnel.frame_right = glam::Quat::from_rotation_arc(previous.axis, funnel.axis)
                * previous.frame_right;
        }
        funnel.prepare_axis();
        if let Some(previous) = previous {
            let mouth_delta = funnel.mouth - previous.mouth;
            for (i, point) in funnel.axis_curve.iter_mut().enumerate() {
                *point = (previous.curve[i] + mouth_delta).lerp(*point, blend);
            }
            funnel.axis_curve[0] = funnel.mouth;
        }
        snapshots.push(AxisSnapshot { mouth: funnel.mouth, axis: funnel.axis,
            length: funnel.length, frame_right: funnel.frame_right, curve: funnel.axis_curve });
    }
    state.funnels = snapshots;
    state.last_time = Some(now);
    ctx.data_mut(|data| data.insert_temp(state_id, state));
    let camera = game.camera();
    let view = camera.forward.normalize_or(Vec3::Z);
    let screen = ctx.screen_rect();
    let occluders = game.suction_occluders();
    let mut mesh = Mesh::default();
    for (funnel_index, funnel) in funnels.iter().enumerate() {
        // A world-space frame keeps the helix from spinning when the camera turns.
        let frame_right = funnel.frame_right;
        let count = funnel.settings.ribbons.min(96);
        let segments = funnel.settings.segments.clamp(8, 48);
        for strand in 0..count {
            let seed = (strand as f32 + funnel_index as f32 * 31.0) * 12.9898;
            let phase = (seed.sin() * 43_758.547).fract().abs() * std::f32::consts::TAU;
            // Fixed period: a changing intake reach must not jump the animation phase.
            let cycle = (game.time * funnel.settings.speed / 12.0
                + phase / std::f32::consts::TAU).rem_euclid(1.0);
            // Overlapping long strands retain the funnel silhouette throughout each cycle.
            let start = funnel.length * (1.0 - cycle * 0.28);
            let life_fade = smoothstep(0.0, 0.16, cycle) * (1.0 - smoothstep(0.78, 1.0, cycle));
            let strand_len = start * (0.82 + (seed * 0.91).sin().abs() * 0.14);
            let base_width = 0.10 + (seed * 1.37).cos().abs() * 0.10;
            let swirl = funnel.settings.swirl_strength * (0.94 + (seed * 0.73).sin() * 0.06);
            let first = mesh.vertices.len() as u32;
            let mut protected_samples = [false; 49];
            for segment in 0..=segments {
                let u = segment as f32 / segments as f32;
                let s = (start - strand_len * u).max(0.04).min(funnel.length);
                let tangent = funnel.tangent(s);
                let right = frame_right.reject_from(tangent).normalize_or(tangent.any_orthonormal_vector());
                let up = tangent.cross(right).normalize_or(Vec3::Y);
                let angle = phase + swirl * (1.0 - s / funnel.length) * std::f32::consts::TAU
                    + game.time * 0.45;
                let radial = right * angle.cos() + up * angle.sin();
                let radius = funnel.radius(s);
                let mut center = funnel.center(s) + radial * radius;
                // Nearby incoming voxels pull only local portions of strands toward their path.
                let mut attraction = Vec3::ZERO;
                let mut attraction_weight = 0.0;
                for target in &funnel.influences {
                    let delta = target.position - center;
                    let d = delta.length();
                    let w = (-d * d / (2.0 * funnel.settings.influence_radius.powi(2).max(0.1))).exp();
                    attraction += (delta * 0.20 + target.velocity * 0.008) * w;
                    attraction_weight += w;
                }
                if attraction_weight > 0.0 {
                    center += attraction / attraction_weight * (attraction_weight / (attraction_weight + 0.6)).min(0.30);
                }
                let wobble = (u * 6.0 + game.time * 0.65 + phase).sin() * 0.16
                    + (u * 11.0 - game.time * 0.45 + phase * 0.7).sin() * 0.07;
                center += (right * (angle + wobble).cos() + up * (angle + wobble).sin())
                    * radius * 0.08 * swirl;
                let taper = (std::f32::consts::PI * u).sin().max(0.0).powf(0.7);
                let opacity = taper * life_fade * (0.42 + (seed * 0.61).sin().abs() * 0.38)
                    * (0.82 + 0.18 * (u * 8.0 + phase).sin());
                let width = base_width * taper * (1.0 + wobble * 0.18);
                // Camera-facing ribbon cross section, with transparent feathered edges.
                let spiral_tangent = (tangent - (up * angle.cos() - right * angle.sin())
                    * radius * swirl * std::f32::consts::TAU / funnel.length).normalize_or(tangent);
                let right = spiral_tangent.cross((center - camera.position).normalize_or(view)).normalize_or(right);
                let projected_center = crate::hud::project(ctx, &camera, center);
                let projected_left = crate::hud::project(ctx, &camera, center - right * width);
                let projected_right = crate::hud::project(ctx, &camera, center + right * width);
                let middle = projected_center.map_or(Pos2::ZERO, |v| v.0);
                let left = projected_left.map_or(middle, |v| v.0);
                let right = projected_right.map_or(middle, |v| v.0);
                let tint = (200.0 + (seed * 0.41).sin().abs() * 55.0) as u8;
                let sample_covered = projected_center.is_none()
                    || occluders.iter().any(|object| tool_occludes(object, camera.position, center))
                    || !terrain_visible(&game.world, camera.position, center);
                for (point, edge) in [(left, 0.0), (middle, 1.0), (right, 0.0)] {
                    let visible = !sample_covered && point.x >= screen.left() - 4.0
                        && point.x <= screen.right() + 4.0 && point.y >= screen.top() - 4.0
                        && point.y <= screen.bottom() + 4.0;
                    mesh.vertices.push(egui::epaint::Vertex {
                        pos: point,
                        uv: Pos2::ZERO,
                        color: Color32::from_rgba_unmultiplied(tint, 239, 255,
                            alpha_byte(if visible { opacity * edge } else { 0.0 })),
                    });
                }
                protected_samples[segment] = sample_covered;
            }
            for segment in 0..segments as u32 {
                if protected_samples[segment as usize] || protected_samples[segment as usize + 1] { continue; }
                let a = first + segment * 3;
                let b = a + 3;
                mesh.add_triangle(a, a + 1, b + 1);
                mesh.add_triangle(a, b + 1, b);
                mesh.add_triangle(a + 1, a + 2, b + 2);
                mesh.add_triangle(a + 1, b + 2, b + 1);
            }
        }
    }
    if !mesh.indices.is_empty() { ctx.layer_painter(egui::LayerId::new(egui::Order::Background,
        egui::Id::new("suction ribbons"))).add(Shape::mesh(mesh)); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_mask_matches_the_rotated_box_instead_of_its_bounding_sphere() {
        let object = vi_render::ObjectInstance {
            center: [0.0, 0.0, 5.0], half_extents: [2.0, 0.1, 0.1],
            rotation: glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array(),
            block: 0.0, material: 0,
        };
        assert!(tool_occludes(&object, Vec3::ZERO, Vec3::new(0.0, 2.0, 10.0)));
        assert!(!tool_occludes(&object, Vec3::ZERO, Vec3::new(2.0, 0.0, 10.0)));
        assert!(!tool_occludes(&object, Vec3::ZERO, Vec3::Z * 4.0));
        assert!(!tool_occludes(&object, Vec3::ZERO, -Vec3::Z * 10.0));
    }

    #[test]
    fn terrain_mask_keeps_air_in_front_of_sand_and_hides_embedded_strands() {
        let mut world = vi_world::test_util::small_world(64);
        let eye = world.center() + Vec3::Y * 100.0 + Vec3::splat(0.5);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        world.set((eye + Vec3::Z * 4.0).floor().as_ivec3(), sand);
        assert!(terrain_visible(&world, eye, eye + Vec3::Z * 3.4));
        assert!(!terrain_visible(&world, eye, eye + Vec3::Z * 4.0));
        assert!(!terrain_visible(&world, eye, eye + Vec3::Z * 8.0));
        assert!(terrain_visible(&world, eye, eye + Vec3::X * 4.0));
    }

    #[test]
    fn centerline_returns_to_the_mouth_and_bends_toward_a_side_flight() {
        let mut funnel = Funnel::new(Vec3::ZERO, Vec3::Z, 1.8, 12.0, 4.5);
        funnel.add_influence(Vec3::new(6.0, 0.0, 9.0), Vec3::new(-1.0, 0.0, -8.0));
        funnel.prepare_axis();
        assert!(funnel.center(0.0).length() < 1e-5);
        assert!(funnel.center(9.0).x > 1.0);
        assert!(funnel.radius(10.0) > funnel.radius(1.0));
    }

    #[test]
    fn no_influences_keep_the_axis_straight() {
        let mut funnel = Funnel::new(Vec3::new(1.0, 2.0, 3.0), Vec3::Z, 1.8, 12.0, 4.5);
        funnel.prepare_axis();
        assert!(funnel.center(6.0).distance(Vec3::new(1.0, 2.0, 9.0)) < 1e-5);
    }
}
