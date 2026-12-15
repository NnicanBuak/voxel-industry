//! Event signals for spatial sound and captions.
use crate::{game::Game, tools::Tool};

#[derive(Default)]
pub struct Vibrations {
    pub drill: f32,
    pub tool: f32,
    pub tool_contact: f32,
    pub impact: f32,
    pub dynamite: f32,
    pub jump: f32,
    pub landing: f32,
    pub jetpack: f32,
    pub suit_hit: f32,
    pub grounded: bool,
    pub tool_rate: f32,
    pub positions: [Option<glam::Vec3>; 7],
}

#[derive(Default)]
pub struct Tracker { meteor: u64, blast: u64, suit_hit: u64, support_grace: f32, jump: u64, landing: u64, tool_contact: u64 }

impl Tracker {
    pub fn sample(&mut self, game: &Game, primary: bool, secondary: bool, dt: f32) -> Vibrations {
        let jump = if !game.player.noclip && game.player.jump_count != self.jump { 1.0 } else { 0.0 };
        let landing = if !game.player.noclip && game.player.landing_count != self.landing {
            landing_strength(game.player.last_landing_speed_m_s)
        } else { 0.0 };
        self.jump = game.player.jump_count;
        self.landing = game.player.landing_count;
        let grounded = game.player.grounded && !game.player.noclip;
        self.support_grace = if grounded { 0.2 } else { (self.support_grace - dt.max(0.0)).max(0.0) };

        let suit_hit = if !game.player.noclip && game.tools.suit_hit_count != self.suit_hit {
            suit_hit_strength(game.tools.suit_hit_energy)
        } else { 0.0 };
        self.suit_hit = game.tools.suit_hit_count;
        let tool_contact = if !game.player.noclip && game.tools.tool_contact_count != self.tool_contact {
            match game.tools.tool_contact_kind { Tool::Pickaxe => 0.65, Tool::Shovel => 0.24, _ => 0.0 }
        } else { 0.0 };
        self.tool_contact = game.tools.tool_contact_count;
        let drill = game.machines.vibration_level(game.player.feet, game.world.body().voxel_m());
        let tool = if primary || secondary {
            match game.tools.tool {
                Tool::HandDrill if game.target.is_some() => 0.8,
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
        if game.meteors.impacts != self.meteor { impact += attenuation(game.meteors.last_impact); }
        let dynamite = if game.tools.blast_count != self.blast {
            game.tools.last_blast.map(|event| impact_strength(event.0.distance(game.player.feet) * voxel_m, event.1)).unwrap_or(0.0)
        } else { 0.0 };
        let impact_position = if game.tools.blast_count != self.blast { game.tools.last_blast.map(|event| event.0) } else if game.meteors.impacts != self.meteor { game.meteors.last_impact.map(|event| event.0) } else { None };
        self.meteor = game.meteors.impacts;
        self.blast = game.tools.blast_count;
        let tool_rate = match game.tools.tool {
            Tool::HandDrill => 1.5, Tool::Pickaxe => 0.7, Tool::Shovel => 0.9,
            Tool::Vacuum => 1.15, Tool::Build(_) => 1.3, _ => 1.0,
        };
        let positions = [game.machines.vibration_origins(game.player.feet)[0], game.target.map(|hit| hit.point), impact_position, None, None, None, None];
        Vibrations { drill, tool, tool_contact, suit_hit, dynamite, jump, landing, impact: impact.min(1.0), jetpack: if game.player.jetting() && !game.player.noclip { 1.0 } else { 0.0 }, grounded, tool_rate, positions }
    }
}

/// Wide dynamic range: ordinary fragments stay quiet, energetic direct hits stay distinct.
fn suit_hit_strength(energy_j: f32) -> f32 {
    ((energy_j.max(0.0) / 10.0).ln_1p() / 41.0_f32.ln()).min(1.0)
}

fn landing_strength(speed_m_s: f32) -> f32 {
    ((speed_m_s - 0.6).max(0.0) / 6.0).sqrt().clamp(0.0, 1.0)
}

/// Finite contact sounds have a fast, click-free onset and no looping tail.
#[derive(Default)]
struct ContactPulse { strength: f32, age: f32 }
impl ContactPulse {
    fn update(&mut self, trigger: f32, dt: f32, duration: f32) -> f32 {
        self.age += dt.max(0.0);
        if trigger > 0.0 { self.strength = trigger; self.age = 0.0; }
        if self.age >= duration { return 0.0; }
        let attack = ((self.age + dt.max(0.0)) / 0.012).min(1.0);
        self.strength * attack * (1.0 - self.age / duration).powi(2)
    }
}

/// A nearby charge directly excites the suit even if it has just destroyed the footing.
/// This local impulse is separate from the long-range wave conducted through the ground.
fn dynamite_at_suit(event: Option<(glam::Vec3, f32)>, feet: glam::Vec3, voxel_m: f32, contacted: bool, noclip: bool) -> f32 {
    if noclip { return 0.0; }
    let Some((position, energy)) = event else { return 0.0; };
    let distance = position.distance(feet) * voxel_m;
    let direct = (1.0 - distance / 3.0).max(0.0) * (energy.max(0.0) / 100_000.0).sqrt();
    let ground = if contacted { 1.8 * impact_strength(distance, energy) } else { 0.0 };
    direct.max(ground).min(1.0)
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

/// Shared envelopes keep both backends soft on starts, stops and overlapping sources.
#[derive(Default)]
pub struct Mix {
    gains: [f32; 7],
    impact: f32,
    suit_hit: ContactPulse,
    dynamite_strength: f32,
    dynamite_age: f32,
    pub tool_rate: f32,
    contacts: [ContactPulse; 2],
    tool_pulse: ContactPulse,
}

impl Mix {
    pub fn update(&mut self, signal: &Vibrations, dt: f32) -> [f32; 7] {
        let suit_hit_gain = self.suit_hit.update(signal.suit_hit, dt, 0.11) * 0.85;
        let tool_gain = self.tool_pulse.update(signal.tool_contact, dt, 0.18) * 0.6;
        let jump_gain = self.contacts[0].update(signal.jump, dt, 0.22) * 0.45;
        let landing_gain = self.contacts[1].update(signal.landing, dt, 0.48) * 1.15;
        // The dynamite envelope has a finite one-second lifetime, independent of frame rate.
        self.dynamite_age += dt.max(0.0);
        if signal.dynamite > 0.0 {
            self.dynamite_strength = signal.dynamite;
            self.dynamite_age = 0.0;
        }
        let age = self.dynamite_age;
        let dynamite_gain = if age < 1.0 {
            let attack = ((age + dt.max(0.0)) / 0.025).min(1.0);
            self.dynamite_strength * attack * (1.0 - age).powi(2) * 1.8
        } else { 0.0 };
        let dt = dt.clamp(0.0, 0.1);
        // Once a wave has entered the suit, losing footing cannot cancel its resonance.
        self.impact = (self.impact * (-dt / 1.8).exp()).max(signal.impact);
        let rate = if self.tool_rate == 0.0 { signal.tool_rate } else { self.tool_rate };
        self.tool_rate = rate + (signal.tool_rate - rate) * (1.0 - (-dt / 0.18).exp());
        let targets = [signal.drill * 0.48, signal.tool * 0.60, self.impact * 1.80, signal.jetpack * 0.65, 0.0, 0.0, 0.0];
        for (index, (gain, target)) in self.gains.iter_mut().zip(targets).enumerate() {
            let time = if target > *gain { if index == 4 { 0.008 } else if index == 2 { 0.035 } else { 0.09 } } else { 0.22 };
            *gain += (target - *gain) * (1.0 - (-dt / time).exp());
        }
        // Keep a nearby factory plus a tool plus a blast from becoming overpowering.
        let mut output = self.gains;
        output[1] = output[1].max(tool_gain);
        output[2] = output[2].max(dynamite_gain);
        output[4] = suit_hit_gain;
        output[5] = jump_gain;
        output[6] = landing_gain;
        let total: f32 = output.iter().sum();
        let scale = 0.95 / total.max(0.95);
        output.map(|gain| gain * scale)
    }
}

#[cfg(test)]
mod mix_tests {
    use super::*;

    #[test]
    fn vibration_mix_fades_and_limits_overlapping_sources() {
        let mut mix = Mix::default();
        let signal = Vibrations { grounded: true, drill: 1.0, tool: 1.0, impact: 1.0, tool_rate: 1.0, ..Default::default() };
        let first = mix.update(&signal, 0.016);
        assert!(first.iter().sum::<f32>() < 0.95, "no abrupt full-volume start");
        for _ in 0..120 { mix.update(&signal, 0.016); }
        let loud = mix.update(&signal, 0.016);
        assert!(loud.iter().sum::<f32>() <= 0.951);
        assert!(loud[2] > loud[..2].iter().sum::<f32>(), "shock dominates the machinery and tool mix");
        let quiet = Vibrations { tool_rate: 1.0, ..Default::default() };
        for _ in 0..900 { mix.update(&quiet, 0.016); }
        assert!(mix.update(&quiet, 0.016).iter().all(|gain| *gain < 0.001));
    }
}

#[cfg(test)]
mod jetpack_tests {
    use super::*;
    #[test]
    fn jetpack_is_audible_in_flight_and_fades_when_thrust_stops() {
        let mut mix = Mix::default();
        let burning = Vibrations { jetpack: 1.0, grounded: false, tool_rate: 1.0, ..Default::default() };
        for _ in 0..60 { mix.update(&burning, 0.016); }
        let gains = mix.update(&burning, 0.016);
        assert!(gains[3] > 0.5);
        assert!(gains[..3].iter().all(|gain| *gain == 0.0));
        let stopped = Vibrations { tool_rate: 1.0, ..Default::default() };
        let fading = mix.update(&stopped, 0.016)[3];
        assert!(fading > 0.0 && fading < gains[3]);
        for _ in 0..120 { mix.update(&stopped, 0.016); }
        assert!(mix.update(&stopped, 0.016)[3] < 0.001);
    }
}

#[cfg(test)]
mod blast_tests {
    use super::*;
    #[test]
    fn a_meteor_has_a_strong_onset_and_a_long_tail() {
        let mut mix = Mix::default();
        let blast = Vibrations { grounded: true, impact: 1.0, tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&blast, 0.016)[2] > 0.5);
        let tail = Vibrations { grounded: true, tool_rate: 1.0, ..Default::default() };
        for _ in 0..125 { mix.update(&tail, 0.016); }
        assert!(mix.update(&tail, 0.016)[2] > 0.5, "the wave should remain substantial after two seconds");
        for _ in 0..750 { mix.update(&tail, 0.016); }
        assert!(mix.update(&tail, 0.016)[2] < 0.001);
    }
}

#[cfg(test)]
mod suit_tests {
    use super::*;
    #[test]
    fn losing_ground_does_not_cancel_wave_and_airborne_debris_is_audible() {
        let mut mix = Mix::default();
        mix.update(&Vibrations { grounded: true, impact: 1.0, tool_rate: 1.0, ..Default::default() }, 0.016);
        let airborne = Vibrations { suit_hit: 1.0, tool_rate: 1.0, ..Default::default() };
        let gains = mix.update(&airborne, 0.016);
        assert!(gains[2] > 0.1, "resonance must survive loss of support");
        assert!(gains[4] > 0.3, "direct debris impact must sound in flight");
    }
}

#[cfg(test)]
mod dynamite_tests {
    use super::*;
    #[test]
    fn dynamite_stops_within_one_second_including_fade() {
        for dt in [1.0 / 30.0, 1.0 / 60.0, 1.0 / 144.0] {
            let mut mix = Mix::default();
            let hit = Vibrations { dynamite: 1.0, tool_rate: 1.0, ..Default::default() };
            assert!(mix.update(&hit, dt)[2] > 0.4);
            let quiet = Vibrations { tool_rate: 1.0, ..Default::default() };
            let mut elapsed = 0.0;
            while elapsed < 1.01 {
                let gain = mix.update(&quiet, dt)[2];
                elapsed += dt;
                if elapsed >= 1.001 { assert_eq!(gain, 0.0); }
            }
            assert_eq!(mix.update(&quiet, 0.5)[2], 0.0);
        }
    }
}

#[cfg(test)]
mod close_blast_tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn point_blank_charge_sounds_without_ground_and_still_stops_in_one_second() {
        let feet = Vec3::splat(100.0);
        let event = Some((feet, 100_000.0));
        let strength = dynamite_at_suit(event, feet, 0.1, false, false);
        assert_eq!(strength, 1.0);
        let mut mix = Mix::default();
        let hit = Vibrations { dynamite: strength, tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&hit, 1.0 / 60.0)[2] > 0.5);
        let quiet = Vibrations { tool_rate: 1.0, ..Default::default() };
        for _ in 0..61 { mix.update(&quiet, 1.0 / 60.0); }
        assert_eq!(mix.update(&quiet, 1.0 / 60.0)[2], 0.0);
    }

    #[test]
    fn distant_charge_needs_ground_and_noclip_stays_silent() {
        let event = Some((Vec3::ZERO, 100_000.0));
        let distant = Vec3::X * 100.0;
        assert_eq!(dynamite_at_suit(event, distant, 0.1, false, false), 0.0);
        assert!(dynamite_at_suit(event, distant, 0.1, true, false) > 0.0);
        assert_eq!(dynamite_at_suit(event, Vec3::ZERO, 0.1, false, true), 0.0);
    }
}

#[cfg(test)]
mod contact_tests {
    use super::*;
    #[test]
    fn contact_sounds_are_short_and_harder_landings_are_louder() {
        assert!(landing_strength(8.0) > landing_strength(2.0));
        assert_eq!(landing_strength(0.0), 0.0);
        let mut mix = Mix::default();
        let takeoff = Vibrations { jump: 1.0, tool_rate: 1.0, ..Default::default() };
        let gains = mix.update(&takeoff, 0.016);
        assert!(gains[5] > 0.3 && gains[6] == 0.0);
        let quiet = Vibrations { tool_rate: 1.0, ..Default::default() };
        for _ in 0..16 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[5], 0.0);
        let landing = Vibrations { landing: landing_strength(6.0), tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&landing, 0.016)[6] > gains[5]);
        for _ in 0..32 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[6], 0.0);
    }
}

#[cfg(test)]
mod tool_contact_tests {
    use super::*;
    #[test]
    fn contact_pulse_is_quiet_without_contact_and_soft_for_shovel() {
        let mut mix = Mix::default();
        let quiet = Vibrations { grounded: true, tool_rate: 1.0, ..Default::default() };
        assert_eq!(mix.update(&quiet, 0.016)[1], 0.0);
        let scoop = Vibrations { tool_contact: 0.24, ..quiet };
        assert!(mix.update(&scoop, 0.016)[1] > 0.0);
        for _ in 0..15 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[1], 0.0);
        assert_eq!(landing_strength(0.5), 0.0, "minor walking corrections are not landings");
    }
}

#[cfg(test)]
mod debris_audio_tests {
    use super::*;
    #[test]
    fn small_debris_is_quiet_and_direct_hit_does_not_leave_a_long_tail() {
        assert!(suit_hit_strength(1.0) < 0.03);
        assert!(suit_hit_strength(12.0) < 0.25);
        assert!(suit_hit_strength(400.0) > 0.99);
        let mut mix = Mix::default();
        let hit = Vibrations { suit_hit: suit_hit_strength(100.0), tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&hit, 0.016)[4] > 0.3);
        let quiet = Vibrations { tool_rate: 1.0, ..Default::default() };
        for _ in 0..8 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[4], 0.0);
        for _ in 0..120 {
            let tiny = Vibrations { suit_hit: suit_hit_strength(1.0), tool_rate: 1.0, ..Default::default() };
            assert!(mix.update(&tiny, 0.016)[4] < 0.03, "a rain of small hits stays quiet");
        }
    }
}
