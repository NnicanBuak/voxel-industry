//! A single transparent, textured funnel per intake. No 3D particle instances.
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Funnel {
    pub mouth: Vec3,
    pub axis: Vec3,
    pub near_radius: f32,
    pub length: f32,
    slope: f32,
}

impl Funnel {
    pub fn new(mouth: Vec3, axis: Vec3, near_radius: f32, length: f32, far_radius: f32) -> Self {
        Self { mouth, axis: axis.normalize_or(Vec3::Z), near_radius, length,
            slope: ((far_radius - near_radius) / length).max(0.0) }
    }
    pub fn radius(&self, along: f32) -> f32 { self.near_radius + self.slope * along.max(0.0) }
    pub fn enclose(&mut self, point: Vec3) {
        let delta = point - self.mouth;
        let along = delta.dot(self.axis);
        if along < 1.0 { return; }
        let perpendicular = (delta - self.axis * along).length() + 0.8;
        self.slope = self.slope.max((perpendicular - self.near_radius) / along);
        self.length = self.length.max(along);
    }
}

/// White streak sprite; transparent texels carry no coloured glow.
fn stripe_sprite() -> egui::ColorImage {
    let size = 128;
    let mut rgba = vec![255u8; size * size * 4];
    for y in 0..size { for x in 0..size {
        let band = x / 16;
        let cross = (x % 16) as f32 - 7.5;
        let phase = ((y + band * 37) % size) as f32 / size as f32;
        let edge = (1.0 - cross.abs() / 3.0).max(0.0);
        let tail = (phase / 0.04).min((0.35 - phase) / 0.08).clamp(0.0, 1.0);
        rgba[(y * size + x) * 4 + 3] = (edge * tail * 255.0) as u8;
    } }
    egui::ColorImage::from_rgba_unmultiplied([size, size], &rgba)
}

fn stripe_texture(ctx: &egui::Context) -> egui::TextureHandle {
    let id = egui::Id::new("suction_stripe_sprite");
    let existing = ctx.data_mut(|data| data.get_temp::<egui::TextureHandle>(id));
    if let Some(texture) = existing { return texture; }
    // Texture allocation takes context locks; never call it inside data_mut.
    let texture = ctx.load_texture("white suction stripes", stripe_sprite(), egui::TextureOptions {
        wrap_mode: egui::TextureWrapMode::Repeat, ..egui::TextureOptions::LINEAR
    });
    ctx.data_mut(|data| data.insert_temp(id, texture.clone()));
    texture
}

pub fn draw(ctx: &egui::Context, game: &crate::game::Game) {
    let funnels = game.suction_funnels();
    if funnels.is_empty() { return; }
    let texture = stripe_texture(ctx);
    let camera = game.camera();
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Background, egui::Id::new("suction surfaces")));
    const RINGS: usize = 8;
    const SIDES: usize = 32;
    for funnel in funnels {
        let right = funnel.axis.any_orthonormal_vector();
        let up = funnel.axis.cross(right);
        let mut mesh = egui::Mesh::with_texture(texture.id());
        let mut points = Vec::new();
        let mut visible = Vec::new();
        for ring in 0..=RINGS {
            let t = ring as f32 / RINGS as f32;
            let along = 0.15 + t * funnel.length;
            let center = funnel.mouth + funnel.axis * along;
            let delta = center - camera.position;
            let distance = delta.length();
            let open = vi_world::raycast(&game.world, camera.position, delta.normalize_or(Vec3::Z), (distance - 1.0).max(0.0))
                .is_none_or(|hit| hit.distance >= distance - 2.0);
            visible.push(open);
            for side in 0..=SIDES {
                let u = side as f32 / SIDES as f32;
                let angle = u * std::f32::consts::TAU;
                let radial = right * angle.cos() + up * angle.sin();
                let point = center + radial * funnel.radius(along);
                points.push((point, (radial - funnel.axis * funnel.slope).normalize()));
                let projected = crate::hud::project(ctx, &camera, point);
                let fade = ((1.0 - t) * 4.0).min(1.0) * (t * 8.0).min(1.0);
                mesh.vertices.push(egui::epaint::Vertex {
                    pos: projected.map_or(egui::Pos2::ZERO, |(p, _)| p),
                    uv: egui::pos2(u, t * 1.5 + game.time * 1.8),
                    color: egui::Color32::from_white_alpha(if projected.is_some() { (fade * 255.0) as u8 } else { 0 }),
                });
            }
        }
        for ring in 0..RINGS { for side in 0..SIDES {
            let a = ring * (SIDES + 1) + side;
            let b = a + SIDES + 1;
            // Only the camera-facing sheet: no double intensity through both cone walls.
            let (point, normal) = points[a];
            if !visible[ring] || !visible[ring + 1] || normal.dot(camera.position - point) <= 0.0 { continue; }
            if [a, a + 1, b, b + 1].iter().any(|&i| mesh.vertices[i].color.a() == 0 && crate::hud::project(ctx, &camera, points[i].0).is_none()) { continue; }
            mesh.add_triangle(a as u32, b as u32, (a + 1) as u32);
            mesh.add_triangle((a + 1) as u32, b as u32, (b + 1) as u32);
        } }
        painter.add(egui::Shape::mesh(mesh));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn funnel_encloses_the_stream_and_only_widens_away_from_the_mouth() {
        let mut funnel = Funnel::new(Vec3::ZERO, Vec3::Z, 2.0, 8.0, 4.0);
        funnel.enclose(Vec3::new(8.0, 0.0, 20.0));
        assert!(funnel.length >= 20.0);
        assert!(funnel.radius(20.0) >= 8.8 - 1e-5);
        assert!(funnel.radius(20.0) > funnel.radius(10.0));
        assert!(funnel.radius(10.0) > funnel.radius(0.0));
    }
    #[test]
    fn sprite_initialization_and_reuse_do_not_hold_context_locks() {
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            let first = stripe_texture(ctx);
            assert_eq!(stripe_texture(ctx).id(), first.id());
        });
    }
    #[test]
    fn sprite_contains_only_white_streaks_and_transparent_space() {
        let image = stripe_sprite();
        assert!(image.pixels.iter().any(|p| p.a() == 0));
        assert!(image.pixels.iter().any(|p| p.a() > 0));
        assert!(image.pixels.iter().all(|p| p.r() == p.g() && p.g() == p.b()));
    }
}
