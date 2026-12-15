//! Embedded, gapless default suit ambience; only interactive play opens an audio device.
use std::io::Cursor;

use anyhow::Result;
use rodio::{buffer::SamplesBuffer, Decoder, OutputStream, OutputStreamBuilder, Sink, Source, SpatialSink};

const BREATHING: &[u8] = include_bytes!("../../../assets/audio/suit_breathing_loop.ogg");
const MOVEMENT: &[u8] = include_bytes!("../../../assets/audio/suit_movement_loop.ogg");

pub struct SuitAudio {
    breathing: Sink,
    movement: Sink,
    movement_gain: f32,
    sound_events: [SpatialSink; 7],
    echoes: [Sink; 3],
    tracker: crate::sound_events::Tracker,
    mix: crate::sound_events::Mix,
    impact_position: Option<glam::Vec3>,
    footsteps: Sink,
    impacts: Sink,
    step_timer: f32,
    sound_seed: u32,
    room_timer: f32,
    echo_delay: f32,
    echo_gain: f32,
    // Must outlive the sinks. Embedded assets also work in a standalone executable.
    _stream: OutputStream,
}

fn decode(bytes: &'static [u8]) -> Result<SamplesBuffer> {
    let source = Decoder::new(Cursor::new(bytes))?;
    let (channels, rate) = (source.channels(), source.sample_rate());
    Ok(SamplesBuffer::new(channels, rate, source.collect::<Vec<f32>>()))
}

/// Sample a bounded number of points, requiring a local cluster to reject isolated fragments.
fn acoustic_voxel_hit(world: &vi_world::VoxelWorld, origin: glam::Vec3, dir: glam::Vec3, reach: f32) -> Option<f32> {
    let step = 0.5_f32.max(reach / 512.0);
    let mut distance = step;
    while distance < reach {
        let cell = (origin + dir * distance).floor().as_ivec3();
        let occupied = |p| world.in_bounds(p) && world.get(p) != vi_core::AIR && !world.materials().is_machine(world.get(p));
        if occupied(cell) && [glam::IVec3::X, glam::IVec3::Y, glam::IVec3::Z, glam::IVec3::NEG_X, glam::IVec3::NEG_Y, glam::IVec3::NEG_Z].iter().filter(|&&offset| occupied(cell + offset)).take(2).count() >= 2 {
            return Some(distance);
        }
        distance += step;
    }
    None
}

impl SuitAudio {
    pub fn new() -> Option<Self> {
        match Self::open() {
            Ok(audio) => Some(audio),
            Err(error) => {
                log::warn!("suit audio unavailable: {error:#}");
                None
            }
        }
    }

    fn open() -> Result<Self> {
        let breathing_source = decode(BREATHING)?;
        let movement_source = decode(MOVEMENT)?;
        let mut stream = OutputStreamBuilder::open_default_stream()?;
        stream.log_on_drop(false);
        let breathing = Sink::connect_new(stream.mixer());
        let movement = Sink::connect_new(stream.mixer());
        breathing.pause();
        movement.pause();
        breathing.set_volume(0.05625);
        movement.set_volume(0.0);
        breathing.append(breathing_source.repeat_infinite());
        movement.append(movement_source.repeat_infinite());
        let sound_events = [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_impact.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jetpack.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_collision.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jump.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_landing.ogg").as_slice(),
        ].map(|bytes| {
            let sink = SpatialSink::connect_new(stream.mixer(), [0.0, 0.0, -1.0], [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]);
            sink.set_volume(0.0);
            sink.append(decode(bytes).expect("embedded vibration asset").repeat_infinite());
            sink.pause();
            sink
        });
        let echoes = [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_impact.ogg").as_slice(),
        ].map(|bytes| {
            let sink = Sink::connect_new(stream.mixer());
            sink.append(decode(bytes).expect("embedded sound asset").repeat_infinite().delay(std::time::Duration::from_millis(75)));
            sink.set_volume(0.0);
            sink.pause();
            sink
        });
        let footsteps = Sink::connect_new(stream.mixer());
        let impacts = Sink::connect_new(stream.mixer());
        log::info!("spatial sound ready");
        Ok(Self { breathing, movement, movement_gain: 0.0, sound_events, echoes, tracker: Default::default(), mix: Default::default(), impact_position: None, footsteps, impacts, step_timer: 0.0, sound_seed: 1, room_timer: 0.0, echo_delay: 0.0, echo_gain: 0.0, _stream: stream })
    }

    pub fn update(&mut self, active: bool, moving: bool, dt: f32, volume: f32, game: &crate::game::Game, primary: bool, secondary: bool) -> crate::sound_events::SoundEvents {
        if !active {
            self.pause();
            return Default::default();
        }
        let volume = volume.clamp(0.0, 1.0);
        self.room_timer -= dt.max(0.0);
        if self.room_timer <= 0.0 {
            self.room_timer = 0.4;
            let eye = game.player.eye(&game.world);
            let scale = game.world.body().voxel_m();
            let mut distances = Vec::new();
            for dir in [glam::Vec3::X, glam::Vec3::NEG_X, glam::Vec3::Y, glam::Vec3::NEG_Y, glam::Vec3::Z, glam::Vec3::NEG_Z] {
                let reach = 20.0 / scale;
                let voxel = acoustic_voxel_hit(&game.world, eye, dir, reach);
                let model = game.machines.raycast_model(eye, dir, reach).map(|h| h.distance);
                if let Some(distance) = voxel.into_iter().chain(model).min_by(f32::total_cmp) {
                    distances.push(distance * scale);
                }
            }
            let upward = game.world.up_at(eye);
            let roof = acoustic_voxel_hit(&game.world, eye, upward, 20.0 / scale).is_some()
                || game.machines.raycast_model(eye, upward, 20.0 / scale).is_some();
            if roof && distances.len() >= 3 {
                let distance = distances.iter().sum::<f32>() / distances.len() as f32;
                self.echo_delay = (distance * 2.0 / 343.0).clamp(0.025, 0.12);
                self.echo_gain = (distances.len() as f32 / 6.0 * 0.24).clamp(0.0, 0.24);
            } else {
                self.echo_gain = 0.0;
            }
        }
        self.breathing.set_volume(0.05625 * volume);
        self.breathing.play();
        let signal = self.tracker.sample(game, primary, secondary, dt);
        let targets = self.mix.update(&signal, dt);
        if signal.positions[2].is_some() { self.impact_position = signal.positions[2]; }
        self.sound_events[1].set_speed(self.mix.tool_rate);
        self.echoes[1].set_speed(self.mix.tool_rate);
        self.step_timer -= dt.max(0.0);
        if moving && game.player.grounded && self.step_timer <= 0.0 {
            self.step_timer = 0.40 + (self.sound_seed % 5) as f32 * 0.012;
            self.footsteps.append(make_transient(self.sound_seed, false, self.echo_delay, self.echo_gain).amplify(volume * 0.24));
            self.sound_seed = self.sound_seed.wrapping_add(1);
        }
        if signal.tool_contact > 0.0 {
            self.impacts.append(make_transient(self.sound_seed, true, self.echo_delay, self.echo_gain).amplify(volume * signal.tool_contact * 0.35));
            self.sound_seed = self.sound_seed.wrapping_add(1);
        }
        let listener = game.player.eye(&game.world);
        let forward = game.player.view_dir(&game.world);
        let up = game.player.up(&game.world);
        let right = forward.cross(up).normalize_or_zero();
        for (index, (sink, gain)) in self.sound_events.iter().zip(targets).enumerate() {
            if gain < 0.0001 { sink.set_volume(0.0); if index < 3 { self.echoes[index].set_volume(0.0); } continue; }
            let mut transmission = 1.0;
            let position = if index == 2 { self.impact_position } else { signal.positions[index] };
            if let Some(position) = position {
                let delta = position - listener;
                let distance = delta.length();
                if distance > 0.1 && distance * game.world.body().voxel_m() < 100.0 {
                    let direction = delta / distance;
                    let reach = (distance - 1.0 / game.world.body().voxel_m()).max(0.0);
                    if acoustic_voxel_hit(&game.world, listener, direction, reach).is_some()
                        || game.machines.raycast_model(listener, direction, reach).is_some() {
                        transmission = 0.25;
                    }
                    let bearing = [direction.dot(right), direction.dot(up), -direction.dot(forward)];
                    sink.set_emitter_position(bearing);
                }
            } else {
                sink.set_emitter_position([0.0, 0.0, -1.0]);
            }
            sink.set_volume(gain * transmission * volume);
            if index < 3 { self.echoes[index].set_volume(gain * transmission * volume * self.echo_gain); self.echoes[index].play(); }
            sink.play();
        }
        // Fade between walking and standing without restarting the recording every frame.
        let target = if moving { 0.30 } else { 0.0 };
        self.movement_gain += (target - self.movement_gain) * (1.0 - (-dt.max(0.0) / 0.08).exp());
        self.movement.set_volume(self.movement_gain * volume.clamp(0.0, 1.0));
        if moving || self.movement_gain > 0.001 {
            self.movement.play();
        } else {
            self.movement.pause();
        }
        signal
    }

    pub fn pause(&mut self) {
        self.breathing.pause();
        self.movement.pause();
        for sink in &self.sound_events { sink.pause(); }
        for sink in &self.echoes { sink.pause(); sink.set_volume(0.0); }
        self.mix = Default::default();
        for sink in &self.sound_events { sink.set_volume(0.0); }
        self.movement_gain = 0.0;
        self.movement.set_volume(0.0);
        self.step_timer = 0.0;
        self.footsteps.clear();
        self.impacts.clear();
    }
}

/// A short filtered-noise transient with reflected copies computed outside the audio callback.
fn make_transient(seed: u32, digging: bool, delay: f32, reflection: f32) -> SamplesBuffer {
    let rate = 24_000u32;
    let length = if digging { 2400 } else { 1900 };
    let mut samples = vec![0.0f32; length + (rate as f32 * delay * 2.0) as usize + 1];
    let mut rng = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let mut filtered = 0.0;
    for i in 0..length {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = ((rng >> 8) as f32 / 8_388_608.0) - 1.0;
        filtered += (noise - filtered) * if digging { 0.38 } else { 0.22 };
        let t = i as f32 / length as f32;
        let attack = (t * 35.0).min(1.0);
        let frequency = if digging { 470.0 + (seed % 7) as f32 * 55.0 } else { 145.0 + (seed % 6) as f32 * 23.0 };
        let tone = (i as f32 * frequency * std::f32::consts::TAU / rate as f32).sin();
        let body = (filtered * 0.75 + tone * 0.25) * attack * (1.0 - t).powi(3);
        samples[i] += body;
        let offset = (rate as f32 * delay) as usize;
        samples[i + offset] += body * reflection;
        samples[i + offset * 2] += body * reflection * reflection * 0.65;
    }
    SamplesBuffer::new(1, rate, samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_assets_are_audible_and_decode() {
        for bytes in [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_impact.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jetpack.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_collision.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jump.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_landing.ogg").as_slice(),
        ] {
            let mut source = decode(bytes).unwrap();
            assert!(source.any(|sample| sample.abs() > 0.01));
        }
    }

    #[test]
    fn procedural_transients_vary_and_have_reflection_tail() {
        let dry: Vec<_> = make_transient(1, true, 0.1, 0.0).collect();
        let other: Vec<_> = make_transient(2, true, 0.1, 0.0).collect();
        let wet: Vec<_> = make_transient(1, true, 0.1, 0.3).collect();
        assert_ne!(dry, other);
        assert!(dry.iter().all(|sample| sample.is_finite()));
        assert!(wet[2400..].iter().any(|sample| sample.abs() > 0.001));
        assert!(dry[2400..].iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn embedded_loops_decode_and_repeat_without_a_device() {
        for (bytes, expected_seconds) in [(BREATHING, 61.9), (MOVEMENT, 33.0)] {
            let source = decode(bytes).unwrap();
            let duration = source.total_duration().unwrap().as_secs_f32();
            assert!((duration - expected_seconds).abs() < 0.15, "duration: {duration}");
            let count = source.clone().count();
            assert!(source.clone().any(|s| s.abs() > 0.01), "silent asset");
            let repeated: Vec<_> = source.repeat_infinite().take(count + 128).collect();
            assert_eq!(&repeated[..128], &repeated[count..]);
            assert!(repeated.iter().all(|s| s.is_finite()));
        }
    }
}



#[cfg(test)]
mod acoustic_tests {
    use super::acoustic_voxel_hit;
    use glam::{IVec3, Vec3};
    use vi_world::test_util::small_world;

    #[test]
    fn isolated_voxel_is_ignored_but_clustered_wall_is_hit() {
        let mut world = small_world(32);
        let stone = world.materials().require("basalt").unwrap();
        let base = world.center().as_ivec3() + IVec3::new(0, 40, 0);
        for x in 0..20 {
            for y in -1..=1 {
                for z in -1..=1 {
                    world.set_quiet(base + IVec3::new(x, y, z), vi_core::AIR);
                }
            }
        }
        let target = base + IVec3::new(6, 0, 0);
        world.set_quiet(target, stone);
        let origin = base.as_vec3() + Vec3::splat(0.5);
        assert!(acoustic_voxel_hit(&world, origin, Vec3::X, 15.0).is_none());
        world.set_quiet(target + IVec3::Y, stone);
        world.set_quiet(target - IVec3::Y, stone);
        assert!(acoustic_voxel_hit(&world, origin, Vec3::X, 15.0).is_some());
    }
}
