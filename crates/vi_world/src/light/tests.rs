use super::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::time::Instant;

/// Flat world: solid below `ground` (brick y), open above, sky from `top` up. `carved` and
/// `filled` override single bricks to model digging and refilling.
struct Scene {
    ground: i32,
    top: i32,
    carved: RefCell<HashSet<IVec3>>,
    filled: RefCell<HashSet<IVec3>>,
}

impl Scene {
    fn new() -> Self {
        Self { ground: 10, top: 20, carved: Default::default(), filled: Default::default() }
    }
    fn carve_box(&self, lo: IVec3, hi: IVec3) {
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    self.carved.borrow_mut().insert(IVec3::new(x, y, z));
                }
            }
        }
    }
}

impl LightSource for Scene {
    fn kind(&self, b: IVec3) -> BrickKind {
        if self.filled.borrow().contains(&b) {
            return BrickKind::Opaque;
        }
        if b.y >= self.ground || self.carved.borrow().contains(&b) {
            BrickKind::Open
        } else {
            BrickKind::Opaque
        }
    }
    fn sky_exposed(&self, b: IVec3) -> bool {
        b.y >= self.top
    }
    fn up(&self, _: IVec3) -> Vec3 {
        Vec3::Y
    }
}

fn settled(scene: &Scene, size: i32, center: IVec3) -> LightField {
    let mut field = LightField::new(size);
    field.recenter(center);
    field.update(scene, usize::MAX);
    assert!(field.is_settled());
    field
}

fn sky(f: &LightField, x: i32, y: i32, z: i32) -> u8 {
    f.sky(IVec3::new(x, y, z)).unwrap()
}

fn block(f: &LightField, x: i32, y: i32, z: i32) -> u8 {
    f.block(IVec3::new(x, y, z)).unwrap()
}

const CENTER: IVec3 = IVec3::new(16, 10, 16);

#[test]
fn surface_is_full_sky_and_buried_rock_is_dark() {
    let scene = Scene::new();
    let f = settled(&scene, 32, CENTER);
    for (x, z) in [(2, 3), (16, 16), (30, 5)] {
        assert_eq!(sky(&f, x, 10, z), MAX_LIGHT, "surface brick");
        assert_eq!(sky(&f, x, 14, z), MAX_LIGHT, "open air");
        assert_eq!(sky(&f, x, 3, z), 0, "rock");
    }
}

#[test]
fn sealed_cave_without_exit_is_dark() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(10, 3, 10), IVec3::new(14, 6, 14));
    let f = settled(&scene, 32, CENTER);
    for z in 10..=14 {
        for y in 3..=6 {
            for x in 10..=14 {
                assert_eq!(sky(&f, x, y, z), 0);
                assert_eq!(block(&f, x, y, z), 0);
            }
        }
    }
}

#[test]
fn cave_mouth_fades_one_level_per_brick() {
    let scene = Scene::new();
    // Vertical shaft from the surface, then a tunnel leading away from its foot.
    scene.carve_box(IVec3::new(0, 5, 16), IVec3::new(0, 9, 16));
    scene.carve_box(IVec3::new(1, 5, 16), IVec3::new(20, 5, 16));
    let mut f = LightField::new(32);
    f.recenter(IVec3::new(10, 10, 16));
    f.update(&scene, usize::MAX);
    assert_eq!(f.sky(IVec3::new(0, 5, 16)), Some(15), "the shaft keeps full light all the way down");
    for x in 1..=20 {
        let expected = (15 - x).max(0) as u8;
        assert_eq!(f.sky(IVec3::new(x, 5, 16)), Some(expected), "tunnel x={x}");
    }
}

#[test]
fn lamp_lights_a_linear_radius() {
    let scene = Scene::new();
    let mut f = settled(&scene, 32, CENTER);
    let lamp = IVec3::new(16, 15, 16);
    f.set_emitters(&[(lamp, 12)]);
    f.update(&scene, usize::MAX);
    assert_eq!(block(&f, 16, 15, 16), 12);
    for d in 1..=12 {
        assert_eq!(block(&f, 16 + d, 15, 16), (12 - d).max(0) as u8, "d={d}");
    }
    assert_eq!(block(&f, 16 + 13, 15, 16), 0);
    // Taxicab distance: a bent path costs the same as a straight one.
    assert_eq!(block(&f, 18, 17, 19), 12 - 7);
}

#[test]
fn lamp_light_does_not_pass_rock() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(10, 3, 10), IVec3::new(14, 6, 14));
    let mut f = settled(&scene, 32, CENTER);
    f.set_emitters(&[(IVec3::new(16, 12, 12), 15)]);
    f.update(&scene, usize::MAX);
    assert_eq!(block(&f, 12, 5, 12), 0, "sealed cave below stays dark");
    assert!(block(&f, 12, 12, 12) > 0);
}

#[test]
fn moving_the_lamp_removes_the_old_light() {
    let scene = Scene::new();
    let mut f = settled(&scene, 32, CENTER);
    f.set_emitters(&[(IVec3::new(8, 14, 8), 10)]);
    f.update(&scene, usize::MAX);
    assert_eq!(block(&f, 8, 14, 8), 10);
    f.set_emitters(&[(IVec3::new(24, 14, 24), 10)]);
    f.update(&scene, usize::MAX);
    assert_eq!(block(&f, 8, 14, 8), 0);
    assert_eq!(block(&f, 9, 14, 8), 0);
    assert_eq!(block(&f, 24, 14, 24), 10);
    assert_eq!(block(&f, 23, 14, 24), 9);
    f.set_emitters(&[]);
    f.update(&scene, usize::MAX);
    assert_eq!(block(&f, 24, 14, 24), 0);
    assert_eq!(block(&f, 20, 14, 24), 0);
}

#[test]
fn digging_open_raises_cave_light_and_refilling_lowers_it() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(10, 3, 10), IVec3::new(14, 6, 14));
    let mut f = settled(&scene, 32, CENTER);
    assert_eq!(sky(&f, 12, 4, 12), 0);

    scene.carve_box(IVec3::new(12, 7, 12), IVec3::new(12, 9, 12));
    for y in 7..=9 {
        f.invalidate(IVec3::new(12, y, 12));
    }
    f.update(&scene, usize::MAX);
    assert_eq!(sky(&f, 12, 6, 12), 15, "light falls through the new opening");
    assert_eq!(sky(&f, 12, 3, 12), 15, "and down to the cave floor");
    assert_eq!(sky(&f, 10, 3, 10), 11, "then fades sideways");
    assert_eq!(sky(&f, 14, 6, 12), 13);

    scene.filled.borrow_mut().insert(IVec3::new(12, 8, 12));
    f.invalidate(IVec3::new(12, 8, 12));
    f.update(&scene, usize::MAX);
    for z in 10..=14 {
        for y in 3..=6 {
            for x in 10..=14 {
                assert_eq!(sky(&f, x, y, z), 0, "cave ({x},{y},{z}) dark again");
            }
        }
    }
    assert_eq!(sky(&f, 12, 9, 12), 15, "open part of the shaft above the plug stays lit");
    assert_eq!(sky(&f, 12, 7, 12), 0, "below the plug is dark");
}

fn assert_levels_equal(a: &LightField, b: &LightField) {
    assert_eq!(a.origin(), b.origin());
    let o = a.origin();
    for z in 0..a.size() {
        for y in 0..a.size() {
            for x in 0..a.size() {
                let p = o + IVec3::new(x, y, z);
                assert_eq!((a.sky(p), a.block(p)), (b.sky(p), b.block(p)), "brick {p} (sky, block)");
            }
        }
    }
}

#[test]
fn incremental_result_matches_full_recompute() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(4, 5, 4), IVec3::new(12, 7, 6));
    scene.carve_box(IVec3::new(8, 8, 5), IVec3::new(8, 9, 5));
    let mut f = settled(&scene, 32, CENTER);
    f.set_emitters(&[(IVec3::new(6, 6, 5), 11)]);
    f.update(&scene, usize::MAX);
    // Edits in several places, applied in small slices.
    scene.carve_box(IVec3::new(13, 6, 5), IVec3::new(20, 6, 5));
    scene.filled.borrow_mut().insert(IVec3::new(8, 9, 5));
    f.invalidate(IVec3::new(8, 9, 5));
    for x in 13..=20 {
        f.invalidate(IVec3::new(x, 6, 5));
    }
    while !f.is_settled() {
        f.update(&scene, 7);
    }
    let mut fresh = LightField::new(32);
    fresh.recenter(CENTER);
    fresh.set_emitters(&[(IVec3::new(6, 6, 5), 11)]);
    fresh.update(&scene, usize::MAX);
    assert_levels_equal(&f, &fresh);
}

#[test]
fn window_shift_leaves_no_seam() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(18, 5, 12), IVec3::new(45, 5, 12));
    scene.carve_box(IVec3::new(18, 6, 12), IVec3::new(18, 9, 12));
    let mut f = LightField::new(32);
    f.recenter(IVec3::new(24, 10, 16));
    f.update(&scene, usize::MAX);
    // Walk along x; the window shifts in steps and the toroidal storage wraps around.
    for cx in (24..=60).step_by(3) {
        f.recenter(IVec3::new(cx, 10, 16));
        f.update(&scene, usize::MAX);
    }
    let mut fresh = LightField::new(32);
    fresh.recenter(f.origin() + IVec3::splat(16));
    fresh.update(&scene, usize::MAX);
    assert_eq!(fresh.origin(), f.origin());
    // Everything that entered the window equals a field built from scratch there.
    // The trailing 15 bricks may still hold light from sources that already left.
    let o = f.origin();
    for z in 0..f.size() {
        for y in 0..f.size() {
            for x in 0..f.size() {
                let p = o + IVec3::new(x, y, z);
                if p.x < 18 + 15 && p.x >= 18 {
                    continue;
                }
                assert_eq!(f.sky(p), fresh.sky(p), "brick {p}");
            }
        }
    }
}

#[test]
fn budget_is_respected_and_resumes() {
    let scene = Scene::new();
    let mut f = LightField::new(32);
    f.recenter(CENTER);
    let mut rounds = 0;
    while !f.is_settled() {
        let done = f.update(&scene, 1000);
        assert!(done <= 1000);
        rounds += 1;
        assert!(rounds < 1000, "update must make progress");
    }
    let mut whole = LightField::new(32);
    whole.recenter(CENTER);
    whole.update(&scene, usize::MAX);
    assert_levels_equal(&f, &whole);
}

#[test]
fn single_edit_relights_within_budget() {
    let scene = Scene::new();
    scene.carve_box(IVec3::new(10, 3, 10), IVec3::new(24, 8, 24));
    let mut f = LightField::new(64);
    f.recenter(IVec3::new(32, 10, 32));
    let start = Instant::now();
    f.update(&scene, usize::MAX);
    let fill_ms = start.elapsed().as_secs_f64() * 1e3;

    // A hole in the roof of a 15x6x15 cavern lights it up.
    scene.carve_box(IVec3::new(16, 9, 16), IVec3::new(16, 9, 16));
    f.invalidate(IVec3::new(16, 9, 16));
    let start = Instant::now();
    let ops = f.update(&scene, usize::MAX);
    let edit_ms = start.elapsed().as_secs_f64() * 1e3;
    assert!(ops < 8_000, "edit flood touched {ops} bricks");
    assert!(edit_ms < 20.0, "edit took {edit_ms:.2} ms (initial fill {fill_ms:.1} ms)");
    assert_eq!(sky(&f, 16, 8, 16), 15);

    // Closing it again is as cheap.
    scene.filled.borrow_mut().insert(IVec3::new(16, 9, 16));
    f.invalidate(IVec3::new(16, 9, 16));
    let start = Instant::now();
    let ops = f.update(&scene, usize::MAX);
    let close_ms = start.elapsed().as_secs_f64() * 1e3;
    assert!(ops < 8_000 && close_ms < 20.0, "close: {ops} ops, {close_ms:.2} ms");
    assert_eq!(sky(&f, 16, 8, 16), 0);
}

#[test]
fn gpu_samples_pack_levels_and_fill_walls_from_open_neighbours() {
    let scene = Scene::new();
    let mut f = settled(&scene, 32, CENTER);
    f.set_emitters(&[(IVec3::new(16, 12, 16), 9)]);
    f.update(&scene, usize::MAX);
    let n = f.size();
    let mut out = Vec::new();
    f.slab_samples((16 & (n - 1)) as usize, &mut out);
    let at = |x: i32, y: i32| out[((x & (n - 1)) + (y & (n - 1)) * n) as usize] as u32;
    // Open brick beside the lamp: full sky and one level less than the lamp.
    assert_eq!(at(17, 12) & 15, 15);
    assert_eq!(at(17, 12) >> 4, 8);
    // A ground brick takes the light of the open brick above it.
    assert_eq!(at(5, 9) & 15, 15);
    // Deep rock has nothing to borrow.
    assert_eq!(at(5, 2), 0);
}

#[test]
fn opaque_bricks_two_steps_from_open_air_borrow_dimmed_light() {
    // Unloaded chunks read as opaque: those next to lit cave air must not render black.
    let scene = Scene::new();
    scene.carve_box(IVec3::new(0, 5, 16), IVec3::new(0, 9, 16));
    scene.carve_box(IVec3::new(1, 5, 16), IVec3::new(20, 5, 16));
    let mut f = LightField::new(32);
    f.recenter(IVec3::new(10, 10, 16));
    f.update(&scene, usize::MAX);
    let n = f.size();
    let sample = |x: i32, y: i32, z: i32| {
        let mut out = Vec::new();
        f.slab_samples((z & (n - 1)) as usize, &mut out);
        out[((x & (n - 1)) + (y & (n - 1)) * n) as usize] as u32 & 15
    };
    assert_eq!(sample(5, 5, 16), 10, "tunnel air keeps its own level");
    assert_eq!(sample(5, 5, 17), 10, "wall touching the tunnel takes the air level");
    assert_eq!(sample(5, 5, 18), 8, "second wall brick borrows the level minus the fall-off");
    assert_eq!(sample(5, 5, 19), 0, "deeper rock stays dark");
    f.take_dirty_slabs();
    f.set_emitters(&[(IVec3::new(5, 5, 16), 3)]);
    f.update(&scene, usize::MAX);
    let slabs = f.take_dirty_slabs();
    assert!(slabs.contains(&14) && slabs.contains(&18), "missing second wall: {slabs:?}");
}

#[test]
fn dirty_slabs_follow_changes() {
    let scene = Scene::new();
    let mut f = settled(&scene, 32, CENTER);
    assert!(!f.take_dirty_slabs().is_empty(), "first fill dirties everything");
    assert!(f.take_dirty_slabs().is_empty());
    f.set_emitters(&[(IVec3::new(16, 12, 16), 3)]);
    f.update(&scene, usize::MAX);
    let slabs = f.take_dirty_slabs();
    assert!(slabs.contains(&16) && slabs.contains(&15) && slabs.contains(&17));
    assert!(slabs.len() <= 8, "only the lamp's z range: {slabs:?}");
}

/// Real world: a pit dug from the surface is lit to its floor, a lid over its mouth darkens it
/// again, and every change reaches the field through `VoxelWorld::drain_light_dirty`.
#[test]
fn world_adapter_pit_open_then_sealed() {
    use crate::test_util::small_world;
    use vi_core::AIR;

    let mut world = small_world(96);
    let c = world.center().as_ivec3();
    let (_, max) = world.generator().height_range_global();
    let mut ground = c.y + max as i32 + 16;
    while world.get(IVec3::new(c.x, ground, c.z)) == AIR && ground > c.y {
        ground -= 1;
    }
    let ground = ground + 1;
    let rock = world.get(IVec3::new(c.x, ground - 3, c.z));
    assert_ne!(rock, AIR);
    world.prepare_region(
        Vec3::new((c.x - 64) as f32, (ground - 64) as f32, (c.z - 64) as f32),
        Vec3::new((c.x + 64) as f32, (ground + 40) as f32, (c.z + 64) as f32),
    );
    world.drain_light_dirty();

    let mut field = LightField::new(32);
    let center = brick_of_voxel(IVec3::new(c.x, ground, c.z));
    field.recenter(center);
    let top = max + 8.0;
    field.update(&WorldLight::new(&world, top), usize::MAX);
    let floor_brick = brick_of_voxel(IVec3::new(c.x, ground - 40, c.z));
    assert_eq!(field.sky(floor_brick), Some(0), "buried rock is dark");
    let above = brick_of_voxel(IVec3::new(c.x, ground + 16, c.z));
    assert_eq!(field.sky(above), Some(MAX_LIGHT), "open sky is bright");

    let apply = |world: &mut VoxelWorld, field: &mut LightField| {
        for (index, mask) in world.drain_light_dirty() {
            let region = world.chunk_coord(index as usize) * 4;
            for b in 0..64 {
                if mask >> b & 1 != 0 {
                    field.invalidate(region + IVec3::new(b % 4, b / 4 % 4, b / 16));
                }
            }
        }
        field.update(&WorldLight::new(world, top), usize::MAX)
    };

    // Dig a 24x24 pit, 48 deep.
    for z in c.z - 12..c.z + 12 {
        for x in c.x - 12..c.x + 12 {
            for y in ground - 48..ground {
                world.set(IVec3::new(x, y, z), AIR);
            }
        }
    }
    let start = Instant::now();
    let ops = apply(&mut world, &mut field);
    let dug_ms = start.elapsed().as_secs_f64() * 1e3;
    let bottom = brick_of_voxel(IVec3::new(c.x, ground - 44, c.z));
    assert_eq!(field.sky(bottom), Some(MAX_LIGHT), "light falls to the pit floor");
    assert!(ops < 40_000 && dug_ms < 100.0, "{ops} ops, {dug_ms:.1} ms");

    // Cover the mouth with rock, two bricks thick and wider than the pit.
    for z in c.z - 20..c.z + 20 {
        for x in c.x - 20..c.x + 20 {
            for y in ground - 16..ground {
                world.set(IVec3::new(x, y, z), rock);
            }
        }
    }
    apply(&mut world, &mut field);
    assert_eq!(field.sky(bottom), Some(0), "sealed pit is dark again");
    assert!(field.sky(above) == Some(MAX_LIGHT));
}

/// Far cascade over the real world: a pocket sealed by rock stays dark at any distance from the
/// camera, open sky above the terrain is full sky light.
#[test]
fn region_field_keeps_sealed_pocket_dark_and_sky_open() {
    let mut world = crate::test_util::small_world(160);
    let rock: vi_core::MaterialId = 1;
    let centre = world.center().as_ivec3();
    let pocket = region_of_voxel(centre);
    let origin = pocket * 32;
    // 16³ voxels of air (8 bricks) inside the region, rock in all six face neighbours.
    for z in 8..24 {
        for y in 8..24 {
            for x in 8..24 {
                world.set(origin + IVec3::new(x, y, z), vi_core::AIR);
            }
        }
    }
    for d in DIRS {
        let base = (pocket + d) * 32;
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    world.set(base + IVec3::new(x, y, z), rock);
                }
            }
        }
    }
    let top = world.generator().height_range_global().1 + 8.0;
    let src = RegionLight::new(&world, top);
    assert_eq!(src.kind(pocket), BrickKind::Open);
    for d in DIRS {
        assert_eq!(src.kind(pocket + d), BrickKind::Opaque, "rock neighbour {d}");
    }
    // Far outside the world: open sky regardless of the (empty) data there.
    let high = region_of_voxel(centre + IVec3::new(0, (top as i32) + 40, 0));
    assert!(src.sky_exposed(high));

    let mut field = LightField::new(32);
    field.recenter(pocket);
    field.update(&src, usize::MAX);
    assert!(field.is_settled());
    assert_eq!(field.sky(pocket), Some(0), "sealed pocket must not receive sky light");
    assert_eq!(field.sky(high), Some(MAX_LIGHT), "sky above the terrain is full");
}

#[test]
fn unclassified_bricks_are_never_sampled_as_light() {
    // A shifted window clears its new edge: those bricks must not read as full sky light
    // (they flashed bright in caves) but as the explicit unknown flag the shader skips.
    let scene = Scene::new();
    let mut f = settled(&scene, 32, CENTER);
    let n = f.size();
    let before = f.origin();
    f.recenter(CENTER + IVec3::new(n / 4, 0, 0));
    assert!(f.origin().x > before.x, "window moved");
    let z = CENTER.z;
    let mut out = Vec::new();
    f.slab_samples((z & (n - 1)) as usize, &mut out);
    let new_x = f.origin().x + n - 1;
    let at = |out: &[f32], x: i32, y: i32| out[((x & (n - 1)) + (y & (n - 1)) * n) as usize] as u32;
    assert_eq!(at(&out, new_x, 12), UNKNOWN_SAMPLE, "fresh edge brick is unknown, not bright");
    f.update(&scene, usize::MAX);
    f.slab_samples((z & (n - 1)) as usize, &mut out);
    assert_ne!(at(&out, new_x, 12) & UNKNOWN_SAMPLE, UNKNOWN_SAMPLE, "classified after the update");
    assert_eq!(at(&out, new_x, 12) & 15, 15, "open sky above the ground");
    assert!(out.iter().all(|&v| v as u32 & UNKNOWN_SAMPLE == 0 || v as u32 == UNKNOWN_SAMPLE));
}

#[test]
fn green_beacon_propagates_independently_and_is_removed() {
    let scene = Scene::new();
    let mut field = settled(&scene, 32, CENTER);
    let point = IVec3::new(16, 11, 16);
    field.set_emitters(&[(point, 8)]);
    field.set_green_emitters(&[(point, 13)]);
    field.update(&scene, usize::MAX);
    let nearby = point + IVec3::X;
    let i = field.index(nearby);
    assert_eq!(field.level[BLOCK][i], 7);
    assert_eq!(field.level[GREEN][i], 12);
    let mut slab = Vec::new();
    field.slab_samples(nearby.z.rem_euclid(32) as usize, &mut slab);
    let sample = slab[(nearby.x.rem_euclid(32) + nearby.y.rem_euclid(32) * 32) as usize] as u32;
    assert_eq!((sample >> 13) & 15, 12);
    assert_eq!(sample & UNKNOWN_SAMPLE, 0);
    field.set_green_emitters(&[]);
    field.update(&scene, usize::MAX);
    assert_eq!(field.level[GREEN][i], 0);
    assert_eq!(field.level[BLOCK][i], 7);
}
