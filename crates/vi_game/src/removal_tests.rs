use super::*;
use glam::Quat;
use vi_machines::{MachineKind, Placement, BLOCK_M};
use vi_world::test_util::{load_config, load_materials};

#[test]
fn removal_targets_one_machine_and_release_cancels() {
    let mut game = Game::new(load_config(96), load_materials()).unwrap();
    let block = BLOCK_M * vi_core::units::VOXELS_PER_METRE;
    let origin = game.world.center() + Vec3::Y * 200.0;
    for x in 0..2 {
        game.machines.place(&mut game.world, Placement::new(MachineKind::Platform,
            origin + Vec3::X * x as f32 * block, Quat::IDENTITY)).unwrap();
    }
    game.camera_override = Some(Camera { position: origin + Vec3::Y * (block * 3.0), forward: -Vec3::Y, up: Vec3::Z, fov_y: 1.0 });
    game.refresh_target();
    game.press_remove();
    assert_eq!(game.removal_progress(), Some(0.0));
    game.release_remove();
    assert!(game.remove_latched.is_none());
    game.press_remove();
    let id = game.remove_zone.unwrap().0;
    game.tools.apply(&mut game.world, &mut game.machines, None, Vec3::ZERO, Vec3::Z,
        ToolInput { remove: Some(id), ..Default::default() }, 1.0 / SIM_HZ);
    assert_eq!(game.machines.count(), 1);
}
