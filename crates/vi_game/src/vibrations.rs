//! Control signals for structure-borne suit audio, shared by both audio backends.
use crate::{game::Game, tools::Tool};

#[derive(Default)]
pub struct Vibrations {
    pub drill: f32,
    pub conveyor: f32,
    pub tool: f32,
    pub impact: f32,
    pub grounded: bool,
    pub tool_rate: f32,
}

#[derive(Default)]
pub struct Tracker { meteor: u64, blast: u64 }

impl Tracker {
    pub fn sample(&mut self, game: &Game, primary: bool, secondary: bool) -> Vibrations {
        let grounded = game.player.grounded && !game.player.noclip;
        let (drill, conveyor) = if grounded {
            game.machines.vibration_levels(game.player.feet, game.world.body().voxel_m())
        } else { (0.0, 0.0) };
        let tool = if grounded && (primary || secondary) {
            match game.tools.tool {
                Tool::HandDrill if game.target.is_some() => 0.8,
                Tool::Hammer if game.target.is_some() => 0.65,
                Tool::Shovel if game.target.is_some() => 0.4,
                Tool::Vacuum => 0.35,
                Tool::Build(_) if game.target.is_some() => 0.3,
                _ => 0.0,
            }
        } else { 0.0 };
        let mut impact = 0.0_f32;
        let voxel_m = game.world.body().voxel_m();
        let attenuation = |event: Option<(glam::Vec3, f32)>| {
            event.map(|(pos, energy)| {
                impact_strength(pos.distance(game.player.feet) * voxel_m, energy)
            }).unwrap_or(0.0)
        };
        if grounded && game.meteors.impacts != self.meteor { impact += attenuation(game.meteors.last_impact); }
        if grounded && game.tools.blast_count != self.blast { impact += attenuation(game.tools.last_blast); }
        self.meteor = game.meteors.impacts;
        self.blast = game.tools.blast_count;
        let tool_rate = match game.tools.tool {
            Tool::HandDrill => 1.5, Tool::Hammer => 0.7, Tool::Shovel => 0.9,
            Tool::Vacuum => 1.15, Tool::Build(_) => 1.3, _ => 1.0,
        };
        Vibrations { drill, conveyor, tool, impact: impact.min(1.0), grounded, tool_rate }
    }
}

fn impact_strength(distance_m: f32, energy_j: f32) -> f32 {
    (energy_j.max(0.0) / 100_000.0).sqrt().min(2.0) / (1.0 + (distance_m / 18.0).powi(2))
}

#[cfg(test)]
mod tests {
    use super::impact_strength;
    #[test]
    fn shock_weakens_with_distance_and_scales_with_energy() {
        assert!(impact_strength(0.0, 100_000.0) > impact_strength(18.0, 100_000.0));
        assert!(impact_strength(18.0, 400_000.0) > impact_strength(18.0, 100_000.0));
        assert_eq!(impact_strength(0.0, 0.0), 0.0);
    }
}
