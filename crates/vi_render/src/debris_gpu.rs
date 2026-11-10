//! Rock fragments drawn by ray marching their own voxel grid.
//!
//! Every fragment keeps its small voxel grid (an immutable [`FragmentShape`]) and is drawn as one
//! oriented box. The fragment shader turns the camera ray into the grid's local space, walks the
//! grid with a DDA and shades the hit like a world voxel, so moving or rotating a body only changes
//! its instance, never the stored cells. Grids live behind the light fields in the `materials`
//! storage buffer (no extra binding): a table of `MAX_DEBRIS_GRIDS` (offset, size) pairs, then the
//! cells packed three per f32 word (`objects.wgsl`, `debris_*`).
//!
//! The Rust functions at the bottom mirror the shader maths and are what the unit tests exercise.

use std::collections::HashMap;
use std::sync::Arc;

use glam::{IVec3, Quat, Vec3};
use vi_world::FragmentShape;

use crate::ObjectInstance;

/// First vec4 of the debris region in the `materials` buffer: behind 256 materials and both light
/// windows (`LIGHT_FAR_BASE_VEC4` plus 64³ f32). `DEBRIS_BASE` in common.wgsl must match.
pub const DEBRIS_BASE_VEC4: u64 = 256 + 2 * 65536;
/// Most distinct grids resident at once.
pub const MAX_DEBRIS_GRIDS: usize = 512;
const HEADER_WORDS: usize = MAX_DEBRIS_GRIDS * 2;
/// Cell storage, f32 words ([`CELLS_PER_WORD`] cells each): 4 MiB, about 3 million cells.
pub const DEBRIS_DATA_WORDS: usize = 1 << 20;
/// Bytes the debris region adds to the materials buffer.
pub const DEBRIS_REGION_BYTES: u64 = ((HEADER_WORDS + DEBRIS_DATA_WORDS) * 4) as u64;
/// Set in [`ObjectInstance::material`] of a debris box; bits 16..30 hold the grid slot plus one.
pub const DEBRIS_FLAG: u32 = 1 << 31;

/// Cells per stored word. The buffer is `array<vec4f>`, so a word is an f32 holding an integer;
/// three 8-bit cells use 24 bits, which f32 represents exactly and never turns into a NaN pattern.
pub const CELLS_PER_WORD: usize = 3;

/// Packs `cells` (x-fastest) three per word, first cell in the low byte.
pub fn pack_cells(cells: &[u8]) -> Vec<f32> {
    cells.chunks(CELLS_PER_WORD).map(|c| {
        let mut v = 0u32;
        for (k, &m) in c.iter().enumerate() { v |= (m as u32) << (8 * k); }
        v as f32
    }).collect()
}

/// Cell `index` of packed data, as the shader reads it.
pub fn packed_cell(words: &[f32], index: usize) -> u8 {
    ((words[index / CELLS_PER_WORD] as u32 >> (8 * (index % CELLS_PER_WORD))) & 255) as u8
}

/// One rigid body to draw: its grid and pose.
#[derive(Clone)]
pub struct DebrisBody {
    pub shape: Arc<FragmentShape>,
    /// Centre of mass, world voxels.
    pub position: Vec3,
    pub rotation: Quat,
    /// Stable per-body number that decorrelates the material mottling between bodies.
    pub seed: u32,
}

/// Resident grids, keyed by the address of their `Arc` (kept alive here so it cannot be reused).
#[derive(Default)]
pub struct DebrisStore {
    slots: HashMap<usize, u32>,
    pinned: Vec<Arc<FragmentShape>>,
    used_words: usize,
}

/// A pending upload: byte offset inside the debris region and the bytes.
pub type DebrisWrite = (u64, Vec<u8>);

impl DebrisStore {
    pub fn resident(&self) -> usize {
        self.pinned.len()
    }

    pub fn used_bytes(&self) -> usize {
        (HEADER_WORDS + self.used_words) * 4
    }

    fn key(shape: &Arc<FragmentShape>) -> usize {
        Arc::as_ptr(shape) as usize
    }

    fn words_needed(shape: &FragmentShape) -> usize {
        shape.cells.len().div_ceil(CELLS_PER_WORD)
    }

    /// Slot (0-based) of `shape`, uploading it when new; `None` when it does not fit.
    pub fn slot_for(&mut self, shape: &Arc<FragmentShape>, writes: &mut Vec<DebrisWrite>) -> Option<u32> {
        if let Some(&slot) = self.slots.get(&Self::key(shape)) {
            return Some(slot);
        }
        let words = Self::words_needed(shape);
        if self.pinned.len() >= MAX_DEBRIS_GRIDS || self.used_words + words > DEBRIS_DATA_WORDS {
            return None;
        }
        let slot = self.pinned.len() as u32;
        let offset = self.used_words as u32;
        self.used_words += words;
        self.slots.insert(Self::key(shape), slot);
        self.pinned.push(shape.clone());
        let size = shape.size;
        let header = [offset as f32, ((size.x as u32) | ((size.y as u32) << 8) | ((size.z as u32) << 16)) as f32];
        writes.push((slot as u64 * 8, bytemuck::cast_slice(&header).to_vec()));
        let packed = pack_cells(&shape.cells);
        writes.push(((HEADER_WORDS as u64 + offset as u64) * 4, bytemuck::cast_slice(&packed).to_vec()));
        Some(slot)
    }

    /// Forgets every grid; the next `slot_for` calls upload from scratch.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.pinned.clear();
        self.used_words = 0;
    }

    /// Whether every shape in `bodies` is resident or can still be added.
    pub fn fits(&self, bodies: &[DebrisBody]) -> bool {
        let mut seen: Vec<usize> = Vec::new();
        let (mut grids, mut words) = (self.pinned.len(), self.used_words);
        for body in bodies {
            let key = Self::key(&body.shape);
            if self.slots.contains_key(&key) || seen.contains(&key) { continue; }
            seen.push(key);
            grids += 1;
            words += Self::words_needed(&body.shape);
        }
        grids <= MAX_DEBRIS_GRIDS && words <= DEBRIS_DATA_WORDS
    }
}

/// World-space box instance for `body` in slot `slot`; centred on the grid's box, so the grid's
/// local origin is the box's minimum corner.
pub fn instance_for(body: &DebrisBody, slot: u32) -> ObjectInstance {
    let size = body.shape.size.as_vec3();
    let center = body.position + body.rotation * (size * 0.5 - body.shape.com);
    ObjectInstance {
        center: center.to_array(),
        block: (body.seed & 0xFFFF) as f32,
        half_extents: (size * 0.5).to_array(),
        material: DEBRIS_FLAG | ((slot + 1) << 16),
        rotation: body.rotation.to_array(),
    }
}

/// Whether `object` is a debris box (drawn by the ray-marching pass, not the box models).
pub fn is_debris(object: &ObjectInstance) -> bool {
    object.material & DEBRIS_FLAG != 0
}

// ------------------------------------------------------------ shader maths, mirrored for tests

/// World point to the grid's local space (cell `p` spans `p..p + 1`, origin at the box corner).
pub fn to_local(center: Vec3, rotation: Quat, half: Vec3, world: Vec3) -> Vec3 {
    rotation.conjugate() * (world - center) + half
}

/// Local point back to world space.
pub fn to_world(center: Vec3, rotation: Quat, half: Vec3, local: Vec3) -> Vec3 {
    center + rotation * (local - half)
}

/// Where a ray enters the box `0..size`: distance along the ray (clamped to 0 when it starts
/// inside) and the axis of the entered face. `None` on a miss.
pub fn ray_box(origin: Vec3, dir: Vec3, size: Vec3) -> Option<(f32, usize)> {
    let inv = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
    let a = (Vec3::ZERO - origin) * inv;
    let b = (size - origin) * inv;
    let lo = a.min(b);
    let hi = a.max(b);
    let enter = lo.max_element();
    let exit = hi.min_element();
    if exit < enter.max(0.0) { return None; }
    let axis = if lo.x >= lo.y && lo.x >= lo.z { 0 } else if lo.y >= lo.z { 1 } else { 2 };
    Some((enter.max(0.0), axis))
}

fn safe_inv(d: f32) -> f32 {
    if d.abs() < 1e-12 { 1e30f32.copysign(if d.is_sign_negative() { -1.0 } else { 1.0 }) } else { 1.0 / d }
}

/// First solid cell met by a ray in a grid, as the shader finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridHit {
    pub t: f32,
    pub cell: IVec3,
    /// Axis of the face that was crossed (the normal's axis).
    pub axis: usize,
    /// Local-space outward normal of the face.
    pub normal: Vec3,
}

/// Amanatides–Woo walk of `shape` along a local-space ray.
pub fn first_hit(shape: &FragmentShape, origin: Vec3, dir: Vec3) -> Option<GridHit> {
    let size = shape.size;
    let (t0, entry_axis) = ray_box(origin, dir, size.as_vec3())?;
    let p = origin + dir * (t0 + 1e-4);
    let mut cell = p.floor().as_ivec3().clamp(IVec3::ZERO, size - IVec3::ONE);
    let step = IVec3::new(sign(dir.x), sign(dir.y), sign(dir.z));
    let inv = Vec3::new(safe_inv(dir.x), safe_inv(dir.y), safe_inv(dir.z));
    // Same sign rule as `step`: a ray parallel to an axis looks at the far wall, so that axis never wins.
    let next = cell.as_vec3() + Vec3::new(
        if dir.x >= 0.0 { 1.0 } else { 0.0 }, if dir.y >= 0.0 { 1.0 } else { 0.0 }, if dir.z >= 0.0 { 1.0 } else { 0.0 });
    let mut t_max = (next - origin) * inv;
    let t_delta = inv.abs();
    let mut axis = entry_axis;
    let mut t = t0;
    for _ in 0..(size.x + size.y + size.z + 3) {
        if shape.get(cell) != vi_core::AIR {
            let mut normal = Vec3::ZERO;
            normal[axis] = -(step[axis] as f32);
            return Some(GridHit { t, cell, axis, normal });
        }
        axis = if t_max.x <= t_max.y && t_max.x <= t_max.z { 0 } else if t_max.y <= t_max.z { 1 } else { 2 };
        t = t_max[axis];
        t_max[axis] += t_delta[axis];
        cell[axis] += step[axis];
        if cell.cmplt(IVec3::ZERO).any() || cell.cmpge(size).any() { return None; }
    }
    None
}

fn sign(v: f32) -> i32 {
    if v < 0.0 { -1 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_core::{MaterialRegistry, MaterialId};

    fn registry() -> Arc<MaterialRegistry> {
        vi_world::test_util::load_materials()
    }

    fn rock_id(registry: &MaterialRegistry) -> MaterialId {
        registry.iter().find(|m| m.state == vi_core::MaterialState::Solid).expect("a solid material").id
    }

    fn shape(size: IVec3, solid: impl Fn(IVec3) -> bool) -> Arc<FragmentShape> {
        let registry = registry();
        let rock = rock_id(&registry);
        let mut cells = vec![0u8; (size.x * size.y * size.z) as usize];
        for z in 0..size.z { for y in 0..size.y { for x in 0..size.x {
            let p = IVec3::new(x, y, z);
            if solid(p) { cells[(x + y * size.x + z * size.x * size.y) as usize] = rock; }
        } } }
        Arc::new(FragmentShape::new(size, cells, Vec::new(), &registry, 0.1).expect("shape"))
    }

    fn body(shape: &Arc<FragmentShape>, position: Vec3, rotation: Quat) -> DebrisBody {
        DebrisBody { shape: shape.clone(), position, rotation, seed: 7 }
    }

    #[test]
    fn store_packs_cells_three_per_word_and_reuses_slots() {
        let s = shape(IVec3::new(3, 3, 3), |p| p.x != 1);
        let mut store = DebrisStore::default();
        let mut writes = Vec::new();
        assert_eq!(store.slot_for(&s, &mut writes), Some(0));
        assert_eq!(writes.len(), 2, "header and cells");
        assert_eq!(writes[1].1.len(), 36, "27 cells fill 9 words");
        assert_eq!(writes[1].0, (HEADER_WORDS as u64) * 4);
        let header: &[f32] = bytemuck::cast_slice(&writes[0].1);
        assert_eq!(header, &[0.0, (3 | (3 << 8) | (3 << 16)) as f32]);
        let words: &[f32] = bytemuck::cast_slice(&writes[1].1);
        for i in 0..27 {
            assert_eq!(packed_cell(words, i), s.cells[i], "cell {i}");
        }
        writes.clear();
        assert_eq!(store.slot_for(&s, &mut writes), Some(0));
        assert!(writes.is_empty(), "the same shape is not uploaded twice");
        let t = shape(IVec3::new(2, 2, 2), |_| true);
        assert_eq!(store.slot_for(&t, &mut writes), Some(1));
        let header: &[f32] = bytemuck::cast_slice(&writes[0].1);
        assert_eq!(header[0], 9.0, "second grid starts after the first one's 9 words");
    }

    #[test]
    fn store_refuses_when_full_and_can_be_cleared() {
        let s = shape(IVec3::new(2, 2, 2), |_| true);
        let mut store = DebrisStore::default();
        let mut writes = Vec::new();
        for _ in 0..MAX_DEBRIS_GRIDS {
            let own = shape(IVec3::new(1, 1, 1), |_| true);
            assert!(store.slot_for(&own, &mut writes).is_some());
        }
        assert_eq!(store.slot_for(&s, &mut writes), None);
        assert!(!store.fits(&[body(&s, Vec3::ZERO, Quat::IDENTITY)]));
        store.clear();
        assert!(store.fits(&[body(&s, Vec3::ZERO, Quat::IDENTITY)]));
        assert_eq!(store.slot_for(&s, &mut writes), Some(0));
    }

    #[test]
    fn instance_box_follows_body_pose_independently_of_cells() {
        let s = shape(IVec3::new(4, 2, 2), |p| p.x < 2);
        let rotation = Quat::from_rotation_y(0.6);
        let b = body(&s, Vec3::new(10.0, 5.0, -3.0), rotation);
        let i = instance_for(&b, 3);
        assert!(is_debris(&i));
        assert_eq!((i.material >> 16) & 0x7FFF, 4, "slot is stored plus one");
        assert_eq!(i.half_extents, [2.0, 1.0, 1.0]);
        // The grid point at the centre of mass maps to the body position.
        let center = Vec3::from_array(i.center);
        let local = to_local(center, rotation, Vec3::new(2.0, 1.0, 1.0), b.position);
        assert!((local - s.com).length() < 1e-4, "{local:?} vs {:?}", s.com);
        // A different pose leaves the stored cells (and so the slot) untouched.
        let moved = instance_for(&body(&s, Vec3::new(-4.0, 0.0, 9.0), Quat::from_rotation_x(1.0)), 3);
        assert_eq!(moved.material, i.material);
    }

    #[test]
    fn ray_into_local_space_round_trips_and_rotates() {
        let center = Vec3::new(5.0, 6.0, 7.0);
        let half = Vec3::new(2.0, 1.0, 3.0);
        let rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let world = Vec3::new(1.0, 2.0, 3.0);
        let local = to_local(center, rotation, half, world);
        assert!((to_world(center, rotation, half, local) - world).length() < 1e-4);
        // The body's +X axis points along world +Y after a quarter turn about Z.
        let dir = rotation.conjugate() * Vec3::Y;
        assert!((dir - Vec3::X).length() < 1e-5);
        assert!((to_local(center, rotation, half, center) - half).length() < 1e-6, "centre is half-size from the corner");
    }

    #[test]
    fn aabb_test_reports_entry_distance_axis_and_misses() {
        let size = Vec3::new(4.0, 2.0, 2.0);
        let (t, axis) = ray_box(Vec3::new(-3.0, 1.0, 1.0), Vec3::X, size).expect("hit");
        assert!((t - 3.0).abs() < 1e-5);
        assert_eq!(axis, 0);
        let (t, axis) = ray_box(Vec3::new(2.0, 5.0, 1.0), Vec3::NEG_Y, size).expect("hit");
        assert!((t - 3.0).abs() < 1e-5);
        assert_eq!(axis, 1);
        assert!(ray_box(Vec3::new(-3.0, 3.0, 1.0), Vec3::X, size).is_none(), "passes above");
        assert!(ray_box(Vec3::new(8.0, 1.0, 1.0), Vec3::X, size).is_none(), "box is behind");
        let (t, _) = ray_box(Vec3::new(1.0, 1.0, 1.0), Vec3::X, size).expect("inside");
        assert_eq!(t, 0.0);
    }

    #[test]
    fn dda_finds_the_first_solid_cell_and_its_face() {
        // A 4x1x1 bar with the first cell empty.
        let s = shape(IVec3::new(4, 1, 1), |p| p.x >= 1);
        let hit = first_hit(&s, Vec3::new(-2.0, 0.5, 0.5), Vec3::X).expect("hit");
        assert_eq!(hit.cell, IVec3::new(1, 0, 0));
        assert_eq!(hit.axis, 0);
        assert_eq!(hit.normal, Vec3::NEG_X);
        assert!((hit.t - 3.0).abs() < 1e-4, "{}", hit.t);
        let back = first_hit(&s, Vec3::new(7.0, 0.5, 0.5), Vec3::NEG_X).expect("hit from behind");
        assert_eq!(back.cell, IVec3::new(3, 0, 0));
        assert_eq!(back.normal, Vec3::X);
        assert!(first_hit(&s, Vec3::new(-2.0, 0.5, 2.5), Vec3::X).is_none());
    }

    #[test]
    fn dda_walks_through_empty_cells_and_skips_holes() {
        // An L: cells (0,0,0), (1,0,0), (1,1,0). A ray from above column 0 reaches (0,0,0) only.
        let s = shape(IVec3::new(2, 2, 1), |p| p != IVec3::new(0, 1, 0));
        let down = first_hit(&s, Vec3::new(0.5, 5.0, 0.5), Vec3::NEG_Y).expect("hit");
        assert_eq!(down.cell, IVec3::new(0, 0, 0));
        assert_eq!(down.normal, Vec3::Y);
        let diagonal = first_hit(&s, Vec3::new(-1.0, 3.0, 0.5), Vec3::new(1.0, -1.0, 0.0).normalize()).expect("hit");
        assert_eq!(s.get(diagonal.cell) != 0, true);
        assert!(diagonal.t > 0.0);
    }

    #[test]
    fn dda_through_a_rotated_body_matches_the_unrotated_walk() {
        let s = shape(IVec3::new(3, 3, 3), |p| (p - IVec3::ONE).abs().max_element() <= 1 && p != IVec3::ONE);
        let rotation = Quat::from_euler(glam::EulerRot::XYZ, 0.4, 1.1, -0.7);
        let b = body(&s, Vec3::new(20.0, 30.0, 40.0), rotation);
        let i = instance_for(&b, 0);
        let (center, half) = (Vec3::from_array(i.center), Vec3::from_array(i.half_extents));
        // A world ray aimed at the rotated box through a point 0.3 off the first face.
        let target = to_world(center, rotation, half, Vec3::new(1.5, 1.5, 0.3));
        let origin = target - rotation * Vec3::new(0.0, 0.0, 1.0) * 6.0;
        let dir = (target - origin).normalize();
        let hit = first_hit(&s, to_local(center, rotation, half, origin), rotation.conjugate() * dir).expect("hit");
        assert_eq!(hit.cell.z, 0, "the ray enters through the -Z face of the body");
        assert_eq!(hit.axis, 2);
    }
}
