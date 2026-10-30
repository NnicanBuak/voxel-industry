//! Conveyor cargo lives on the building lattice. World cells back each grain for
//! material accounting, tools and collision; only its local slot drives transport/drawing.
use super::*;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct Grain {
    pub cell: IVec3,
    pub material: MaterialId,
    pub previous: [i32; 3],
    pub travel: f32,
}

pub(super) fn local_center(slot: [i32; 3], v: f32) -> Vec3 {
    Vec3::new(-BLOCK_M * 0.5, BELT_HEIGHT_M, -BLOCK_M * 0.5)
        + (IVec3::from_array(slot).as_vec3() + Vec3::splat(0.5)) * v
}

pub(super) fn register(world: &mut World, state: &State, add: bool) {
    if let State::ConveyorGrid { slots, .. } = state {
        let cells: Vec<_> = slots.values().map(|g| g.cell).collect();
        if add { world.add_transport_cells(&cells); }
        else { world.remove_transport_cells(&cells); }
    }
}

fn supported(slot: [i32; 3], slots: &BTreeMap<[i32; 3], Grain>) -> bool {
    slot[1] == 0 || slots.contains_key(&[slot[0], slot[1] - 1, slot[2]])
}

pub(super) fn release_unsupported(world: &mut World, slots: &mut BTreeMap<[i32; 3], Grain>) {
    let mut keys: Vec<_> = slots.keys().copied().collect();
    keys.sort_by_key(|s| s[1]);
    for slot in keys {
        let g = slots[&slot];
        if world.get(g.cell) != g.material || !supported(slot, slots) {
            slots.remove(&slot);
            world.remove_transport_cells(&[g.cell]);
            world.wake_around(g.cell);
        }
    }
}

fn backing_cell(world: &World, x: Xform, slot: [i32; 3], v: f32, source: IVec3,
    occupied: &Occupancy, id: u32, exiting: bool) -> Option<IVec3> {
    let center = x.to_world(local_center(slot, v));
    let ideal = center.floor().as_ivec3();
    let material = world.get(ideal);
    if ideal != source && material != AIR && occupied.get(&ideal) != Some(&id)
        && !world.is_transport_cell(ideal) { return None; }
    let mut best = None;
    let mut distance = f32::INFINITY;
    for dz in -1..=1 { for dy in -1..=1 { for dx in -1..=1 {
        let c = ideal + IVec3::new(dx, dy, dz);
        if c != source && world.get(c) != AIR { continue; }
        let l = x.to_local(c.as_vec3() + Vec3::splat(0.5));
        if !exiting && (l.x.abs() >= BLOCK_M * 0.5 || l.z.abs() >= BLOCK_M * 0.5
            || l.y < BELT_HEIGHT_M || l.y >= BLOCK_M) { continue; }
        if exiting && l.z <= BLOCK_M * 0.5 { continue; }
        let d = (c.as_vec3() + Vec3::splat(0.5)).distance_squared(center);
        if d < distance { distance = d; best = Some(c); }
    } } }
    best
}

pub(super) fn advance(
    world: &mut World, placement: &Placement, rates: &Rates, progress: &mut f32,
    slots: &mut BTreeMap<[i32; 3], Grain>, zone: &CellSet, scratch: &mut Vec<u32>, occupied: &Occupancy, id: u32,
) {
    let v = rates.voxel_m;
    let x = Xform::new(placement, v);
    let min = Vec3::new(-BLOCK_M * 0.5, BELT_HEIGHT_M, -BLOCK_M * 0.5);
    let dims = Vec3::new(BLOCK_M, BLOCK_M - BELT_HEIGHT_M, BLOCK_M) / v;
    let dims = dims.round().as_ivec3();
    release_unsupported(world, slots);
    for grain in slots.values_mut() { grain.travel = (grain.travel + rates.belt_steps).min(1.0); }
    zone.matching(world, |m| world.materials().is_granular(m), scratch);
    // Bottom first: new sand is picked up only after reaching the bed or carried cargo.
    scratch.sort_by_key(|&i| ((x.to_local(zone.cells[i as usize].as_vec3() + Vec3::splat(0.5)).y - BELT_HEIGHT_M) / v).floor() as i32);
    for &i in scratch.iter() {
        let cell = zone.cells[i as usize];
        if world.is_transport_cell(cell) { continue; }
        let material = world.get(cell);
        if !world.materials().is_granular(material) { continue; }
        let local = x.to_local(cell.as_vec3() + Vec3::splat(0.5));
        if local.x.abs() >= BLOCK_M * 0.5 || local.z.abs() >= BLOCK_M * 0.5
            || local.y < BELT_HEIGHT_M || local.y >= BLOCK_M { continue; }
        let s = ((local - min) / v - Vec3::splat(0.0001)).floor().as_ivec3();
        if !s.cmpge(IVec3::ZERO).all() || !s.cmplt(dims).all() { continue; }
        let slot = s.to_array();
        if slots.contains_key(&slot) || !supported(slot, slots) { continue; }
        let Some(proxy) = backing_cell(world, x, slot, v, cell, occupied, id, false) else { continue };
        world.set_quiet(cell, AIR);
        world.set_quiet(proxy, material);
        world.add_transport_cells(&[proxy]);
        slots.insert(slot, Grain { cell: proxy, material, previous: slot, travel: 1.0 });
        // A pile above the block must fall into the newly opened space.
        world.wake_around(cell);
    }
    *progress += rates.belt_steps;
    while *progress >= 1.0 {
        *progress -= 1.0;
        let mut keys: Vec<_> = slots.keys().copied().collect();
        keys.sort_by_key(|s| std::cmp::Reverse(s[2]));
        for slot in keys {
            let g = slots[&slot];
            let next = [slot[0], slot[1], slot[2] + 1];
            if slots.contains_key(&next) { continue; }
            let exiting = next[2] >= dims.z;
            let Some(to) = backing_cell(world, x, next, v, g.cell, occupied, id, exiting) else { continue };
            world.remove_transport_cells(&[g.cell]);
            world.set_quiet(g.cell, AIR);
            world.set_quiet(to, g.material);
            slots.remove(&slot);
            if next[2] < dims.z {
                world.add_transport_cells(&[to]);
                slots.insert(next, Grain { cell: to, previous: slot, travel: 0.0, ..g });
            } else {
                // The first step outside the block releases the grain to ordinary gravity.
                world.wake_around(to);
                world.fly_into(g.cell.as_vec3(), to, g.material, 1);
            }
            world.wake_around(g.cell);
        }
    }
    release_unsupported(world, slots);
}


#[cfg(test)]
mod tests {
    use super::*;
    use vi_world::test_util::small_world;

    fn fixture(rotation: Quat) -> (World, MachineSystem, Placement, MaterialId) {
        let mut world = small_world(640);
        let sand = world.materials().require("anorthosite_sand").unwrap();
        let mut machines = MachineSystem::new(world.materials()).unwrap();
        let origin = (world.center() + Vec3::Y * (world.radius() + 50.0)).floor() + Vec3::new(0.5, 0.0, 0.5);
        let placement = Placement::new(MachineKind::Conveyor, origin, rotation);
        machines.place(&mut world, placement).unwrap();
        (world, machines, placement, sand)
    }

    #[test]
    fn airborne_sand_inside_and_above_the_block_keeps_falling_without_capture() {
        let (mut world, mut machines, placement, sand) = fixture(Quat::IDENTITY);
        let x = Xform::new(&placement, 0.1);
        let inside = x.to_world(Vec3::new(0.0, 0.35, 0.0)).floor().as_ivec3();
        let above = x.to_world(Vec3::new(0.0, BLOCK_M + 0.35, 0.0)).floor().as_ivec3();
        world.set(inside, sand);
        world.set(above, sand);
        for _ in 0..4 { machines.tick(&mut world); }
        assert_eq!(world.get(inside), sand, "suspended grain was transported");
        assert_eq!(world.get(above), sand, "grain above the block was transported");
        assert!(!world.is_transport_cell(inside));
        assert!(!world.is_transport_cell(above));
        let mut sim = vi_sim::GranularSim::new(&world);
        for _ in 0..30 { sim.step(&mut world); }
        assert_eq!(world.get(above), AIR, "external sand froze above the block");
        assert_eq!(world.get(inside), AIR, "unsupported sand froze inside the block");
    }

    #[test]
    fn only_supported_layers_inside_the_block_ride_the_local_lattice() {
        let (mut world, mut machines, placement, sand) = fixture(Quat::IDENTITY);
        let x = Xform::new(&placement, 0.1);
        let base = x.to_world(local_center([2, 0, 1], 0.1)).floor().as_ivec3();
        for y in 0..7 { world.set(base + IVec3::Y * y, sand); }
        for _ in 0..4 { machines.tick(&mut world); }
        for y in 0..4 {
            assert_eq!(world.get(base + IVec3::Y * y), AIR);
            assert_eq!(world.get(base + IVec3::Y * y + IVec3::Z), sand);
        }
        for y in 4..7 {
            assert_eq!(world.get(base + IVec3::Y * y), sand, "outside layer {y} rode through the air");
            assert!(!world.is_transport_cell(base + IVec3::Y * y));
        }
        let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
        assert_eq!(slots.len(), 4);
        assert!(slots.keys().all(|s| s[2] == 2));
        // Removing a lower carried voxel must release the layers it used to support.
        world.set(base + IVec3::Z, AIR);
        machines.tick(&mut world);
        assert!(!world.is_transport_cell(base + IVec3::Y + IVec3::Z));
    }

    #[test]
    fn falling_sand_joins_carried_sand_only_after_landing() {
        let (mut world, mut machines, placement, sand) = fixture(Quat::IDENTITY);
        let x = Xform::new(&placement, 0.1);
        let bottom = x.to_world(local_center([2, 0, 2], 0.1)).floor().as_ivec3();
        let above = bottom + IVec3::Y * 6;
        for xx in 1..4 { for zz in 0..5 {
            let cell = x.to_world(local_center([xx, 0, zz], 0.1)).floor().as_ivec3();
            if world.get(cell) == AIR { world.set(cell, sand); }
        } }
        world.set(above, sand);
        let speed = machines.rates.belt_steps;
        machines.rates.belt_steps = 0.0; // Hold the receiving pile in place during the drop.
        machines.tick(&mut world);
        assert!(world.is_transport_cell(bottom));
        assert!(!world.is_transport_cell(above));
        let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
        let initial = slots.len();
        let mut sim = vi_sim::GranularSim::new(&world);
        let mut landed = false;
        for _ in 0..60 {
            sim.step(&mut world);
            machines.tick(&mut world);
            let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
            if slots.len() == initial + 1 { landed = true; break; }
        }
        assert!(landed, "falling grain never landed on the carried pile");
        let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
        assert!(slots.keys().any(|s| s[1] == 1), "landing should fill the next local layer");
        let before: Vec<_> = slots.keys().filter(|s| s[1] == 1).copied().collect();
        machines.rates.belt_steps = speed;
        for _ in 0..4 { machines.tick(&mut world); }
        let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
        for slot in before { assert!(slots.contains_key(&[slot[0], slot[1], slot[2] + 1])); }
    }

    #[test]
    fn rotated_cargo_centres_and_faces_follow_the_conveyor_grid_and_survive_saving() {
        for (pitch, roll) in [(0.0_f32, 0.0_f32), (45.0, 0.0), (-45.0, 0.0), (90.0, 0.0), (-90.0, 0.0), (0.0, 90.0), (0.0, 180.0), (37.0, 53.0)] {
            let rotation = Quat::from_rotation_x(pitch.to_radians()) * Quat::from_rotation_z(roll.to_radians());
            let (mut world, mut machines, placement, sand) = fixture(rotation);
            let x = Xform::new(&placement, 0.1);
            let mut count = 0;
            for z in 1..4 {
                for y in 0..4 {
                    let cell = x.to_world(local_center([2, y, z], 0.1)).floor().as_ivec3();
                    if world.get(cell) == AIR { world.set(cell, sand); count += 1; }
                }
            }
            machines.tick(&mut world);
            let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
            assert!(!slots.is_empty(), "pitch {pitch}, roll {roll}: no bed contact captured");
            let count_before = slots.len();
            let visuals: Vec<_> = machines.visuals(1.0).into_iter().filter(|v| v.material == sand).collect();
            assert_eq!(visuals.len(), slots.len());
            for visual in visuals {
                assert!(visual.obb.rotation.dot(rotation).abs() > 0.9999);
                let local = x.to_local(visual.obb.center);
                let lattice = (local - Vec3::new(-BLOCK_M * 0.5, BELT_HEIGHT_M, -BLOCK_M * 0.5)) / 0.1 - Vec3::splat(0.5);
                assert!((lattice - lattice.round()).abs().max_element() < 0.001);
                assert!(local.y < BLOCK_M && local.y > BELT_HEIGHT_M);
            }
            let saved_bytes = cargo_snapshot(&machines);
            let encoded = ron::ser::to_string(&machines.save_state()).unwrap();
            let saved: MachinesSave = ron::from_str(&encoded).unwrap();
            machines.restore_state(&mut world, saved);
            let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
            assert_eq!(slots.len(), count_before);
            assert!(slots.values().all(|g| world.is_transport_cell(g.cell)));
            assert_eq!(saved_bytes, cargo_snapshot(&machines));
            let mut actual = 0;
            let c = placement.origin.floor().as_ivec3();
            for z in -10..=10 { for y in -10..=10 { for xx in -10..=10 {
                actual += usize::from(world.get(c + IVec3::new(xx, y, z)) == sand);
            } } }
            assert_eq!(actual, count, "pitch {pitch}, roll {roll}: material count changed");
        }
    }

    fn cargo_snapshot(machines: &MachineSystem) -> Vec<([i32; 3], IVec3, MaterialId)> {
        let State::ConveyorGrid { slots, .. } = &machines.machines[0].state else { panic!() };
        slots.iter().map(|(&s, g)| (s, g.cell, g.material)).collect()
    }
}
