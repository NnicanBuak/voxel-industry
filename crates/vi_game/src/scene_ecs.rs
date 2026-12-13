//! Presentation ECS. Simulation IDs, saves and replay hashes never depend on Bevy entity IDs.
use crate::{body_rig::BodyRig, player_model::PlayerModel};
use bevy::prelude::{Component, Entity, World};
use vi_render::ModelInstance;

#[derive(Component)]
pub struct Avatar {
    pub model: PlayerModel,
    pub rig: BodyRig,
}

#[derive(Component)]
struct Imported(ModelInstance);

pub struct Scene {
    world: World,
    local: Entity,
    // Keep draw order independent of archetype changes.
    imports: Vec<Entity>,
}

impl Scene {
    pub fn new(model: PlayerModel, heading: glam::Vec3) -> Self {
        let mut world = World::new();
        let local = world
            .spawn(Avatar {
                model,
                rig: BodyRig::new(heading),
            })
            .id();
        Self {
            world,
            local,
            imports: Vec::new(),
        }
    }

    pub fn avatar(&self) -> &Avatar {
        self.world.get(self.local).expect("local avatar")
    }

    pub fn rig_mut(&mut self) -> &mut BodyRig {
        &mut self
            .world
            .get_mut::<Avatar>(self.local)
            .expect("local avatar")
            .into_inner()
            .rig
    }

    pub fn import(&mut self, model: ModelInstance) {
        self.imports.push(self.world.spawn(Imported(model)).id());
    }

    pub fn clear_imports(&mut self) {
        for id in self.imports.drain(..) {
            self.world.despawn(id);
        }
    }

    pub fn imported_models(&self, time: f32) -> Vec<ModelInstance> {
        self.imports
            .iter()
            .map(|&id| {
                let mut model = self
                    .world
                    .get::<Imported>(id)
                    .expect("imported model")
                    .0
                    .clone();
                model.time += time;
                model
            })
            .collect()
    }
}
