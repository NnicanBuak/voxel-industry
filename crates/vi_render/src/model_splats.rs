//! Surface texels for the experimental model-only splat view. Each opaque triangle is
//! sampled on its dominant world-axis projection at voxel-cell centres. Sample
//! depth on the triangle and emit a lattice-aligned quad at that fixed depth
//! with a constant material sample, like texels reprojected from a fixed probe.
//! Quads are emitted in node-local coordinates to reuse the ordinary glTF PBR pass.
use crate::model::Vertex;
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::collections::HashSet;

pub(crate) const MAX_SPLATS_PER_DRAW: usize = 4096;
pub(crate) const MAX_SPLATS_PER_FRAME: usize = 16_384;
pub(crate) const MAX_TRIANGLES_PER_FRAME: usize = 100_000;
pub(crate) const MAX_CANDIDATES_PER_FRAME: usize = 250_000;
pub(crate) const MAX_DISTANCE: f32 = 200.0; // 20 m, world voxels
pub(crate) const MAX_DRAW_RADIUS: f32 = 64.0;

#[derive(Default)]
pub(crate) struct SplatBudget {
    pub triangles: usize,
    pub cells: usize,
}
pub(crate) enum Capture {
    Vertices(Vec<Vertex>),
    Unsupported,
    Deferred,
}

fn normal_tangent(vertices: &[Vertex; 3], uv_set: u32, n: Vec3) -> Vec4 {
    let pick = |v: &Vertex| Vec2::from(if uv_set == 1 { v.uv1 } else { v.uv0 });
    let uv1 = pick(&vertices[1]) - pick(&vertices[0]);
    let uv2 = pick(&vertices[2]) - pick(&vertices[0]);
    let p1 = Vec3::from(vertices[1].position) - Vec3::from(vertices[0].position);
    let p2 = Vec3::from(vertices[2].position) - Vec3::from(vertices[0].position);
    let det = uv1.perp_dot(uv2);
    if det.abs() <= 1e-10 { return Vec4::ZERO; }
    let raw_t = (p1 * uv2.y - p2 * uv1.y) / det;
    let raw_b = (-p1 * uv2.x + p2 * uv1.x) / det;
    let t = (raw_t - n * n.dot(raw_t)).normalize_or_zero();
    if t == Vec3::ZERO || !t.is_finite() { return Vec4::ZERO; }
    t.extend(if n.cross(t).dot(raw_b) >= 0.0 { 1.0 } else { -1.0 })
}

pub(crate) fn capture(
    vertices: &[Vertex], indices: &[u32], world: Mat4, normal_uv: u32,
    budget: &mut SplatBudget, max_splats: usize,
) -> Capture {
    if max_splats == 0 { return Capture::Deferred; }
    if !world.is_finite() || world.determinant().abs() <= 1e-12 { return Capture::Unsupported; }
    let count = indices.len() / 3;
    if count > MAX_TRIANGLES_PER_FRAME { return Capture::Unsupported; }
    if count > MAX_TRIANGLES_PER_FRAME.saturating_sub(budget.triangles) { return Capture::Deferred; }
    budget.triangles += count;
    let inverse = world.inverse();
    let mut result = Vec::new();
    let mut occupied = HashSet::new();
    for triangle in indices.chunks_exact(3) {
        let v = [vertices[triangle[0] as usize], vertices[triangle[1] as usize], vertices[triangle[2] as usize]];
        let p = v.map(|v| world.transform_point3(v.position.into()));
        if p.iter().any(|v| !v.is_finite() || v.abs().max_element() > 1e7) { return Capture::Unsupported; }
        let face = (p[1] - p[0]).cross(p[2] - p[0]);
        let abs = face.abs();
        let k = if abs.x >= abs.y && abs.x >= abs.z { 0 } else if abs.y >= abs.z { 1 } else { 2 };
        if abs[k] <= 1e-10 { continue; }
        let a = (k + 1) % 3; let b = (k + 2) % 3;
        let q = p.map(|x| Vec2::new(x[a], x[b]));
        let d1 = q[1] - q[0]; let d2 = q[2] - q[0];
        let denom = d1.perp_dot(d2);
        let lo = q[0].min(q[1]).min(q[2]); let hi = q[0].max(q[1]).max(q[2]);
        let min_x = (lo.x - 0.5).ceil() as i32; let max_x = (hi.x - 0.5).floor() as i32;
        let min_y = (lo.y - 0.5).ceil() as i32; let max_y = (hi.y - 0.5).floor() as i32;
        if max_x < min_x || max_y < min_y { continue; }
        let candidates = (max_x as i64 - min_x as i64 + 1) * (max_y as i64 - min_y as i64 + 1);
        if candidates > MAX_CANDIDATES_PER_FRAME as i64 { return Capture::Unsupported; }
        if candidates as usize > MAX_CANDIDATES_PER_FRAME.saturating_sub(budget.cells) { return Capture::Deferred; }
        budget.cells += candidates as usize;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let centre = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let d = centre - q[0];
                let w1 = d.perp_dot(d2) / denom;
                let w2 = d1.perp_dot(d) / denom;
                let w0 = 1.0 - w1 - w2;
                if w0.min(w1).min(w2) < -1e-5 { continue; }
                let depth = p[0][k]*w0 + p[1][k]*w1 + p[2][k]*w2;
                // Shared triangle edges may project to the same texel. Keep opposite faces
                // and separate depth layers, including thin geometry.
                let key = (k, face[k] > 0.0, x, y, (depth * 256.0).round() as i32);
                if !occupied.insert(key) { continue; }
                if result.len()/6 >= max_splats {
                    return if max_splats < MAX_SPLATS_PER_DRAW { Capture::Deferred } else { Capture::Unsupported };
                }
                let interp2 = |f: fn(&Vertex)->[f32;2]| -> Vec2 {
                    Vec2::from(f(&v[0]))*w0 + Vec2::from(f(&v[1]))*w1 + Vec2::from(f(&v[2]))*w2
                };
                let interp3 = |f: fn(&Vertex)->[f32;3]| -> Vec3 {
                    Vec3::from(f(&v[0]))*w0 + Vec3::from(f(&v[1]))*w1 + Vec3::from(f(&v[2]))*w2
                };
                let interp4 = |f: fn(&Vertex)->[f32;4]| -> Vec4 {
                    Vec4::from(f(&v[0]))*w0 + Vec4::from(f(&v[1]))*w1 + Vec4::from(f(&v[2]))*w2
                };
                let n = interp3(|v|v.normal).normalize_or(Vec3::Y);
                let raw_t = interp4(|v|v.tangent);
                let t = if raw_t.w.abs() > 0.5 && raw_t.truncate().length_squared() > 1e-10 {
                    raw_t.truncate().normalize().extend(raw_t.w.signum())
                } else { normal_tangent(&v, normal_uv, n) };
                let sample = Vertex {
                    position: [0.0;3], normal: n.to_array(), tangent: t.to_array(),
                    uv0: interp2(|v|v.uv0).to_array(), uv1: interp2(|v|v.uv1).to_array(),
                    color: interp4(|v|v.color).to_array(),
                };
                let corner = |dx: f32, dy: f32| -> Vertex {
                    let mut pos = Vec3::ZERO;
                    pos[a] = centre.x + dx; pos[b] = centre.y + dy;
                    // All corners share the texel depth, parallel to the capture plane.
                    // Sloping each quad to a different triangle produces broken,
                    // shard-like silhouettes instead of the square voxel-scale texels.
                    pos[k] = depth;
                    Vertex { position: inverse.transform_point3(pos).to_array(), ..sample }
                };
                let corners = [corner(-0.5,-0.5),corner(0.5,-0.5),corner(0.5,0.5),corner(-0.5,0.5)];
                let winding = if face[k] > 0.0 { [0,1,2,0,2,3] } else { [0,2,1,0,3,2] };
                result.extend(winding.map(|i| corners[i]));
            }
        }
    }
    if result.is_empty() { Capture::Unsupported } else { Capture::Vertices(result) }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vertex(x: f32, y: f32, z: f32) -> Vertex {
        Vertex { position:[x,y,z],normal:[0.0,0.0,1.0],uv0:[x,y],uv1:[0.0;2],color:[1.0;4],tangent:[0.0;4] }
    }
    #[test]
    fn one_voxel_world_quad_constant_material_no_double_transform() {
        let verts=[vertex(0.0,0.0,0.0),vertex(0.1,0.0,0.0),vertex(0.1,0.1,0.0),vertex(0.0,0.1,0.0)];
        let world=Mat4::from_scale_rotation_translation(Vec3::splat(10.0), glam::Quat::IDENTITY, Vec3::new(4.0,5.0,6.0));
        let Capture::Vertices(s)=capture(&verts,&[0,1,2,0,2,3],world,0,&mut SplatBudget::default(),MAX_SPLATS_PER_DRAW) else { panic!("capture"); };
        assert_eq!(s.len(),6);
        for v in &s {
            let p=world.transform_point3(v.position.into());
            assert!((p.z-6.0).abs()<1e-4);
            assert!((p.x-4.0).abs()<1e-4 || (p.x-5.0).abs()<1e-4);
            assert!((p.y-5.0).abs()<1e-4 || (p.y-6.0).abs()<1e-4);
            assert_eq!(v.uv0,s[0].uv0);
        }
    }
    #[test]
    fn slope_and_mirror_sample_original_depth_with_lattice_aligned_quads() {
        let v = [vertex(0.,0.,0.),vertex(2.,0.,0.4),vertex(0.,2.,0.6)];
        let world = Mat4::from_scale(Vec3::new(-1.,1.,1.));
        let p = v.map(|v|world.transform_point3(v.position.into()));
        let face = (p[1]-p[0]).cross(p[2]-p[0]);
        let Capture::Vertices(s) = capture(&v,&[0,1,2],world,0,&mut SplatBudget::default(),MAX_SPLATS_PER_DRAW) else { panic!("capture"); };
        for quad in s.chunks_exact(6) {
            let q: Vec<_> = quad.iter().map(|v|world.transform_point3(v.position.into())).collect();
            let centre = q.iter().copied().sum::<Vec3>() / q.len() as f32;
            assert!(face.dot(centre-p[0]).abs()<1e-4);
            for point in &q { assert!((point.z-centre.z).abs()<1e-4); }
            for tri in q.chunks_exact(3) {
                assert!((tri[1]-tri[0]).cross(tri[2]-tri[0]).dot(face)>0.0);
            }
            assert!(quad[0].tangent[3].abs()>0.5);
        }
    }
    #[test]
    fn silhouette_expansion_is_at_most_half_a_voxel_per_projected_axis() {
        let v=[vertex(0.35,0.35,0.),vertex(0.75,0.35,0.),vertex(0.35,0.75,0.)];
        let Capture::Vertices(s)=capture(&v,&[0,1,2],Mat4::IDENTITY,0,&mut SplatBudget::default(),MAX_SPLATS_PER_DRAW) else { panic!("capture"); };
        assert_eq!(s.len(),6);
        for vert in s { let p=Vec3::from(vert.position); assert!((0.35-0.5..=0.75+0.5).contains(&p.x)); assert!((0.35-0.5..=0.75+0.5).contains(&p.y)); }
    }
    #[test]
    fn work_budget_defers_without_partial_geometry() {
        let v=[vertex(0.,0.,0.),vertex(4.,0.,0.),vertex(0.,4.,0.)];
        let mut budget=SplatBudget{triangles:MAX_TRIANGLES_PER_FRAME,cells:0};
        assert!(matches!(capture(&v,&[0,1,2],Mat4::IDENTITY,0,&mut budget,MAX_SPLATS_PER_DRAW),Capture::Deferred));
        assert!(matches!(capture(&v,&[0,1,2],Mat4::IDENTITY,0,&mut SplatBudget::default(),1),Capture::Deferred));
    }
    #[test]
    fn depth_layers_stay_separate_and_large_capture_falls_back() {
        let v=[vertex(0.,0.,0.),vertex(1.,0.,0.),vertex(0.,1.,0.),vertex(0.,0.,2.),vertex(1.,0.,2.),vertex(0.,1.,2.)];
        let Capture::Vertices(s)=capture(&v,&[0,1,2,3,4,5],Mat4::IDENTITY,0,&mut SplatBudget::default(),MAX_SPLATS_PER_DRAW) else { panic!("capture"); };
        assert_eq!(s.len(),12);
        assert!(matches!(capture(&v,&[0,1,2],Mat4::from_scale(Vec3::splat(1000.)),0,&mut SplatBudget::default(),MAX_SPLATS_PER_DRAW),Capture::Unsupported));
    }
}
