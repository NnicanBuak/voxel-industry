//! Event signals for spatial sound and captions.
use crate::{game::Game, tools::Tool};

/// Distinct mixer voices: the last voice is dynamite; the original impact
/// voice is reserved for meteor strikes so simultaneous/retriggered events
/// do not replace each other's sample, bearing or decay.
pub const VOICES: usize = 8;
pub const METEOR_VOICE: usize = 2;
/// Duration of the embedded meteor rock-impact clip.
pub const METEOR_STRIKE_SECONDS: f32 = 1.8;
pub const DYNAMITE_VOICE: usize = 7;

#[derive(Default)]
pub struct SoundEvents {
    pub drill: f32,
    pub tool: f32,
    pub tool_contact: f32,
    pub swing: Option<Tool>,
    pub impact: f32,
    pub dynamite: f32,
    pub jump: f32,
    pub landing: f32,
    pub jetpack: f32,
    pub suit_hit: f32,
    pub tool_rate: f32,
    pub positions: [Option<glam::Vec3>; VOICES],
}

#[derive(Default)]
pub struct Tracker {
    meteor: u64, blast: u64, suit_hit: u64, jump: u64, landing: u64, tool_contact: u64,
    previous: Option<(Tool, f32)>,
    scoop_cooldown: f32,
    sand_touching_suit: bool,
}

impl Tracker {
    fn swing(&mut self, tool: Tool, phase: Option<f32>) -> Option<Tool> {
        let previous = self.previous;
        self.previous = phase.map(|p| (tool, p));
        let phase = phase?;
        let onset = match tool { Tool::Pickaxe => 0.0, Tool::Shovel => 0.06, _ => return None };
        let fired = previous.is_some_and(|(old, p)| old == tool && p >= onset && p <= phase);
        (phase >= onset && !fired).then_some(tool)
    }

    fn contact(&mut self, count: u64, kind: Tool, dt: f32) -> f32 {
        self.scoop_cooldown = (self.scoop_cooldown - dt.max(0.)).max(0.);
        if self.tool_contact == count { return 0.; }
        self.tool_contact = count;
        match kind {
            Tool::Pickaxe => 0.85,
            // Collection reports up to four successive ticks for one blade movement.
            Tool::Shovel if self.scoop_cooldown == 0. => {
                self.scoop_cooldown = 0.22;
                0.72
            }
            _ => 0.,
        }
    }

    pub fn sample(&mut self, game: &Game, primary: bool, secondary: bool, dt: f32) -> SoundEvents {
        let jump = if !game.player.noclip && game.player.jump_count != self.jump { 1.0 } else { 0.0 };
        let landing = if !game.player.noclip && game.player.landing_count != self.landing {
            landing_strength(game.player.last_landing_speed_m_s)
        } else { 0.0 };
        self.jump = game.player.jump_count;
        self.landing = game.player.landing_count;

        let mut suit_hit = if !game.player.noclip && game.tools.suit_hit_count != self.suit_hit {
            suit_hit_strength(game.tools.suit_hit_energy)
        } else { 0.0 };
        self.suit_hit = game.tools.suit_hit_count;
        // Inspect the same motion that is rendered, without adding the player to debris physics.
        let sand_touching_suit = !game.player.noclip && {
            let capsule = game.player.collider(&game.world);
            game.world.flights().iter().any(|flight| sand_contacts_suit(flight, capsule))
        };
        if sand_touching_suit && !self.sand_touching_suit {
            suit_hit = suit_hit.max(0.65);
        }
        self.sand_touching_suit = sand_touching_suit;
        let swing = self.swing(game.tools.tool, game.tools.swing_phase(0.0));
        let tool_contact = self.contact(game.tools.tool_contact_count, game.tools.tool_contact_kind, dt);
        let drill = game.machines.vibration_level(game.player.feet, game.world.body().voxel_m());
        let tool = if primary || secondary {
            match game.tools.tool {
                Tool::HandDrill if game.target.is_some() => 0.8,
                Tool::DrillVacuum => if primary && game.target.as_ref().is_some_and(|hit| game.world.materials().get(hit.material).state == vi_core::MaterialState::Solid) { 0.7 } else { 0.35 },
                Tool::Vacuum => 0.35,
                Tool::Build(_) if game.target.is_some() => 0.3,
                _ => 0.0,
            }
        } else { 0.0 };
        let voxel_m = game.world.body().voxel_m();
        let listener = game.player.eye(&game.world);
        let (impact, meteor_position) = impact_event(&mut self.meteor, game.meteors.impacts,
            game.meteors.last_impact, listener, voxel_m);
        let (dynamite, dynamite_position) = impact_event(&mut self.blast, game.tools.blast_count,
            game.tools.last_blast, listener, voxel_m);
        let tool_rate = match game.tools.tool {
            Tool::HandDrill | Tool::DrillVacuum => 1.5, Tool::Pickaxe => 0.7, Tool::Shovel => 0.9,
            Tool::Vacuum => 1.15, Tool::Build(_) => 1.3, _ => 1.0,
        };
        let positions = [game.machines.vibration_origins(game.player.feet)[0], game.target.map(|hit| hit.point), meteor_position, None, None, None, None, dynamite_position];
        SoundEvents { swing, drill, tool, tool_contact, suit_hit, dynamite, jump, landing, impact: impact.min(1.0), jetpack: if game.player.jetting() && !game.player.noclip { 1.0 } else { 0.0 }, tool_rate, positions }
    }
}

fn sand_contacts_suit(flight: &vi_world::Flight, suit: vi_core::OrientedCapsule) -> bool {
    if flight.radius <= 0.0 { return false; }
    let offset = glam::Vec3::splat(flight.radius);
    let from = flight.from + offset;
    let to = flight.to + offset;
    let half = suit.aabb_half() + offset;
    if from.min(to).cmpgt(suit.center + half).any() ||
        from.max(to).cmplt(suit.center - half).any() {
        return false;
    }

    // Sample the trajectory at the same half-voxel spacing as sand collision.
    let steps = (from.distance(to) * 2.0).ceil().max(1.0) as u32;
    (0..=steps).any(|step| {
        let relative = from.lerp(to, step as f32 / steps as f32) - suit.center;
        let along = relative.dot(suit.axis).clamp(-suit.half_segment, suit.half_segment);
        (relative - suit.axis * along).length_squared() <= (suit.radius + flight.radius).powi(2)
    })
}

/// A consumed counter and its optional world position represent exactly
/// one event. Ignore rewound counters (world load/reconciliation) rather
/// than playing a historical strike again.
fn impact_event(
    seen: &mut u64, count: u64, event: Option<(glam::Vec3, f32)>,
    listener: glam::Vec3, voxel_m: f32,
) -> (f32, Option<glam::Vec3>) {
    let fresh = count > *seen;
    *seen = count;
    if !fresh { return (0.0, None); }
    event.map_or((0.0, None), |(pos, energy)| {
        let strength = impact_strength(pos.distance(listener) * voxel_m, energy);
        (strength, (strength > 0.0).then_some(pos))
    })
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

fn impact_strength(distance_m: f32, energy_j: f32) -> f32 {
    (energy_j.max(0.0) / 100_000.0).sqrt().min(2.0) / (1.0 + (distance_m / 18.0).powi(2))
}

#[cfg(test)]
mod tests {
    use super::{impact_strength, sand_contacts_suit};
    use glam::Vec3;

    #[test]
    fn sand_contact_detects_a_sweep_through_the_suit_and_ignores_nearby_grains() {
        let suit = vi_core::OrientedCapsule {
            center: Vec3::ZERO, axis: Vec3::Y, radius: 2.0, half_segment: 4.0,
        };
        let mut flight = vi_world::Flight {
            from: Vec3::new(-11.0, 3.0, -1.0), to: Vec3::new(9.0, 3.0, -1.0),
            material: 1, age: 0, duration: 1, hides_destination: false,
            tag: 0, radius: 1.0, source_normal: Vec3::ZERO,
        };
        assert!(sand_contacts_suit(&flight, suit));
        flight.from.z += 4.0;
        flight.to.z += 4.0;
        assert!(!sand_contacts_suit(&flight, suit));
        flight.from.z -= 4.0;
        flight.to.z -= 4.0;
        flight.radius = 0.0;
        assert!(!sand_contacts_suit(&flight, suit));
    }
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
    gains: [f32; VOICES],
    impact: f32,
    meteor_age: f32,
    suit_hit: ContactPulse,
    dynamite_strength: f32,
    dynamite_age: f32,
    pub tool_rate: f32,
    contacts: [ContactPulse; 2],
}

impl Mix {
    pub fn update(&mut self, signal: &SoundEvents, dt: f32) -> [f32; VOICES] {
        let suit_hit_gain = self.suit_hit.update(signal.suit_hit, dt, 0.11) * 0.85;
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
        // Match the actual finite sample. An exponential envelope outlived
        // the clip for seconds, ducking tools even after the strike was silent.
        self.meteor_age += dt.max(0.0);
        if signal.impact > 0.0 {
            self.impact = signal.impact;
            self.meteor_age = 0.0;
        }
        let meteor_fade = ((METEOR_STRIKE_SECONDS - self.meteor_age)
            / (METEOR_STRIKE_SECONDS - 0.6)).clamp(0.0, 1.0);
        let dt = dt.clamp(0.0, 0.1);
        let rate = if self.tool_rate == 0.0 { signal.tool_rate } else { self.tool_rate };
        self.tool_rate = rate + (signal.tool_rate - rate) * (1.0 - (-dt / 0.18).exp());
        let targets = [signal.drill * 0.48, signal.tool * 0.60, self.impact * 1.80 * meteor_fade, signal.jetpack * 0.65, 0.0, 0.0, 0.0, 0.0];
        for (index, (gain, target)) in self.gains.iter_mut().zip(targets).enumerate() {
            let time = if target > *gain { if index == 4 { 0.008 } else if index == 2 { 0.035 } else { 0.09 } } else { 0.22 };
            *gain += (target - *gain) * (1.0 - (-dt / time).exp());
        }
        // Keep a nearby factory plus a tool plus a blast from becoming overpowering.
        let mut output = self.gains;
        if self.meteor_age >= METEOR_STRIKE_SECONDS {
            self.gains[METEOR_VOICE] = 0.0;
            output[METEOR_VOICE] = 0.0;
        }
        output[DYNAMITE_VOICE] = dynamite_gain;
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
        let signal = SoundEvents { drill: 1.0, tool: 1.0, impact: 1.0, tool_rate: 1.0, ..Default::default() };
        let first = mix.update(&signal, 0.016);
        assert!(first.iter().sum::<f32>() < 0.95, "no abrupt full-volume start");
        for _ in 0..120 { mix.update(&signal, 0.016); }
        let loud = mix.update(&signal, 0.016);
        assert!(loud.iter().sum::<f32>() <= 0.951);
        assert!(loud[2] > loud[..2].iter().sum::<f32>(), "shock dominates the machinery and tool mix");
        let quiet = SoundEvents { tool_rate: 1.0, ..Default::default() };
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
        let burning = SoundEvents { jetpack: 1.0, tool_rate: 1.0, ..Default::default() };
        for _ in 0..60 { mix.update(&burning, 0.016); }
        let gains = mix.update(&burning, 0.016);
        assert!(gains[3] > 0.5);
        assert!(gains[..3].iter().all(|gain| *gain == 0.0));
        let stopped = SoundEvents { tool_rate: 1.0, ..Default::default() };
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
    fn a_meteor_has_a_strong_onset_and_a_finite_tail() {
        for dt in [1. / 30., 1. / 60., 1. / 144.] {
            let mut mix = Mix::default();
            let blast = SoundEvents { impact: 1.0, tool_rate: 1.0, ..Default::default() };
            assert!(mix.update(&blast, dt)[METEOR_VOICE] > 0.25);
            let tail = SoundEvents { tool_rate: 1.0, ..Default::default() };
            for _ in 0..(0.5/dt) as usize { mix.update(&tail, dt); }
            assert!(mix.update(&tail, dt)[METEOR_VOICE] > 0.5);
            for _ in 0..(METEOR_STRIKE_SECONDS/dt) as usize { mix.update(&tail, dt); }
            assert_eq!(mix.update(&tail, dt)[METEOR_VOICE], 0.0,
                "a silent meteor must no longer duck other sound voices");
        }
    }
}

#[cfg(test)]
mod suit_tests {
    use super::*;
    #[test]
    fn losing_ground_does_not_cancel_wave_and_airborne_debris_is_audible() {
        let mut mix = Mix::default();
        mix.update(&SoundEvents { impact: 1.0, tool_rate: 1.0, ..Default::default() }, 0.016);
        let airborne = SoundEvents { suit_hit: 1.0, tool_rate: 1.0, ..Default::default() };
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
            let hit = SoundEvents { dynamite: 1.0, tool_rate: 1.0, ..Default::default() };
            assert!(mix.update(&hit, dt)[DYNAMITE_VOICE] > 0.4);
            let quiet = SoundEvents { tool_rate: 1.0, ..Default::default() };
            let mut elapsed = 0.0;
            while elapsed < 1.01 {
                let gain = mix.update(&quiet, dt)[DYNAMITE_VOICE];
                elapsed += dt;
                if elapsed >= 1.001 { assert_eq!(gain, 0.0); }
            }
            assert_eq!(mix.update(&quiet, 0.5)[DYNAMITE_VOICE], 0.0);
        }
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
        let takeoff = SoundEvents { jump: 1.0, tool_rate: 1.0, ..Default::default() };
        let gains = mix.update(&takeoff, 0.016);
        assert!(gains[5] > 0.3 && gains[6] == 0.0);
        let quiet = SoundEvents { tool_rate: 1.0, ..Default::default() };
        for _ in 0..16 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[5], 0.0);
        let landing = SoundEvents { landing: landing_strength(6.0), tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&landing, 0.016)[6] > gains[5]);
        for _ in 0..32 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[6], 0.0);
    }
}

#[cfg(test)]
mod tool_contact_tests {
    use super::*;
    #[test]
    fn hammer_audio_starts_with_the_immediate_strike() {
        let mut tracker = Tracker::default();
        assert_eq!(tracker.swing(Tool::Pickaxe, Some(0.0)), Some(Tool::Pickaxe));
        assert_eq!(tracker.swing(Tool::Pickaxe, Some(0.2)), None);
        assert_eq!(tracker.swing(Tool::Pickaxe, Some(0.0)), Some(Tool::Pickaxe));
    }

    #[test]
    fn hand_tools_swing_once_per_cycle_and_scoop_once_per_contact_group() {
        let mut tracker = Tracker::default();
        for tool in [Tool::Shovel, Tool::Pickaxe] {
            for _ in 0..2 {
                let swings = (0..14).filter_map(|i| tracker.swing(tool, Some(i as f32 / 14.))).collect::<Vec<_>>();
                assert_eq!(swings, vec![tool]);
            }
        }
        assert!(tracker.contact(1, Tool::Shovel, 0.03) > 0.);
        for count in 2..=4 { assert_eq!(tracker.contact(count, Tool::Shovel, 0.033), 0.); }
        assert!(tracker.contact(5, Tool::Shovel, 0.36) > 0.);
        assert!(tracker.contact(6, Tool::Pickaxe, 0.03) > 0.);
        assert_eq!(tracker.contact(6, Tool::Pickaxe, 0.03), 0.);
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
        let hit = SoundEvents { suit_hit: suit_hit_strength(100.0), tool_rate: 1.0, ..Default::default() };
        assert!(mix.update(&hit, 0.016)[4] > 0.3);
        let quiet = SoundEvents { tool_rate: 1.0, ..Default::default() };
        for _ in 0..8 { mix.update(&quiet, 0.016); }
        assert_eq!(mix.update(&quiet, 0.016)[4], 0.0);
        for _ in 0..120 {
            let tiny = SoundEvents { suit_hit: suit_hit_strength(1.0), tool_rate: 1.0, ..Default::default() };
            assert!(mix.update(&tiny, 0.016)[4] < 0.03, "a rain of small hits stays quiet");
        }
    }
}

#[cfg(test)]
mod independent_impact_tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn separate_impact_counters_keep_their_own_position_and_ignore_rewinds() {
        let (mut meteor, mut blast) = (0, 0);
        let strike = Some((Vec3::X * 100.0, 100_000.0));
        let explosion = Some((-Vec3::Z * 5.0, 80_000.0));
        let a = impact_event(&mut meteor, 1, strike, Vec3::ZERO, 0.1);
        let b = impact_event(&mut blast, 4, explosion, Vec3::ZERO, 0.1);
        assert!(a.0 > 0.0 && b.0 > 0.0);
        assert_eq!(a.1, strike.map(|e| e.0));
        assert_eq!(b.1, explosion.map(|e| e.0));
        assert_eq!(impact_event(&mut meteor, 1, strike, Vec3::ZERO, 0.1), (0.0, None));
        assert_eq!(impact_event(&mut blast, 2, explosion, Vec3::ZERO, 0.1), (0.0, None));
        assert!(impact_event(&mut blast, 3, explosion, Vec3::ZERO, 0.1).0 > 0.0);
    }

    #[test]
    fn simultaneous_dynamite_and_meteor_have_independent_audible_tails() {
        let mut mix = Mix::default();
        let both = SoundEvents { dynamite: 1.0, impact: 1.0, tool_rate: 1.0, ..Default::default() };
        let onset = mix.update(&both, 0.016);
        assert!(onset[METEOR_VOICE] > 0.1);
        assert!(onset[DYNAMITE_VOICE] > 0.1);
        assert!(onset.iter().sum::<f32>() <= 0.951);
        let quiet = SoundEvents { tool_rate: 1.0, ..Default::default() };
        for _ in 0..70 { mix.update(&quiet, 0.016); }
        let tail = mix.update(&quiet, 0.016);
        assert_eq!(tail[DYNAMITE_VOICE], 0.0);
        assert!(tail[METEOR_VOICE] > 0.5);
    }
}
