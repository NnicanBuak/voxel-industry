use super::*;
use glam::{IVec3, Quat};
use vi_machines::{MachineKind, Placement, BLOCK_M};
use vi_world::test_util::{load_config, load_materials};

#[test]
fn f_captures_the_first_grid_and_removes_exactly_the_previewed_blocks() {
    let mut game = Game::new(load_config(96), load_materials()).unwrap();
    let block = BLOCK_M * vi_core::units::VOXELS_PER_METRE;
    let origin = game.world.center() + Vec3::Y * 200.0;
    let rotation = Quat::from_rotation_y(0.43) * Quat::from_rotation_z(0.2);
    for x in -1..=3 {
        game.machines.place(&mut game.world, Placement::new(MachineKind::Block,
            origin + rotation * Vec3::X * (x as f32 * block), rotation)).unwrap();
    }
    // A separate grid under the other corner must not change the captured orientation.
    let foreign = origin + rotation * Vec3::new(block * 2.0, 0.0, block * 2.0);
    game.machines.place(&mut game.world, Placement::new(MachineKind::Block,
        foreign, Quat::from_rotation_y(-0.3))).unwrap();
    let aim = |game: &mut Game, base: Vec3, up: Vec3| {
        game.camera_override = Some(Camera { position: base + up * (block * 3.0), forward: -up, up: Vec3::Z, fov_y: 1.0 });
        game.refresh_target();
        assert!(game.target.is_some());
    };
    aim(&mut game, origin, rotation * Vec3::Y);
    game.press_remove();
    game.refresh_target();
    let first = game.preview().unwrap();
    assert!(first.half_extents.distance(Vec3::splat(block * 0.5)) < 1e-3);
    assert!(first.rotation.dot(rotation).abs() > 0.99999);

    aim(&mut game, foreign, Vec3::Y);
    let preview = game.preview().unwrap();
    assert!(preview.rotation.dot(rotation).abs() > 0.99999);
    let sizes = preview.half_extents * (2.0 / block);
    assert!(sizes.distance(sizes.round()) < 1e-3);
    let remembered = preview.center;
    game.camera_override.as_mut().unwrap().forward = Vec3::Y;
    game.refresh_target();
    assert!(game.target.is_none());
    assert!(game.preview().unwrap().center.distance(remembered) < 1e-3);
    game.release_remove();
    assert!(game.remove_zone.is_none());
    let bounds = game.remove_latched.take().unwrap();
    assert!(bounds.center.distance(preview.center) < 1e-3);
    assert_eq!(bounds.half_extents, preview.half_extents);
    assert!(bounds.rotation.dot(preview.rotation).abs() > 0.99999);
    let input = ToolInput { remove: Some(bounds), ..Default::default() };
    game.tools.apply(&mut game.world, &mut game.machines, None, Vec3::ZERO, Vec3::Z, input, 1.0 / SIM_HZ);
    assert_eq!(game.machines.count(), 2, "only the two neighbouring blocks outside the selection should remain");
    for x in [-1, 3] {
        let cell = (origin + rotation * Vec3::new(x as f32 * block, block * 0.5, 0.0)).floor().as_ivec3();
        assert!(game.machines.remove_at(&mut game.world, cell));
    }
    assert_eq!(game.machines.count(), 0);

    // Empty aim does not start a zone, and cancelling never queues removal.
    game.press_remove();
    assert!(game.remove_zone.is_none());
    game.remove_zone = Some(crate::build::RemoveZone::start(&game.world, &game.machines,
        &RayHit { cell: IVec3::ZERO, point: origin, normal: IVec3::Y, distance: 1.0, material: vi_core::AIR }, Vec3::Z));
    game.cancel_remove();
    game.release_remove();
    assert!(game.remove_latched.is_none());
}
