//! Embedded, gapless default suit ambience; only interactive play opens an audio device.
use std::io::Cursor;
use crate::tools::Tool;
use crate::acoustics::{self, Room, Control};
use crate::sound_events::{VOICES, METEOR_VOICE, DYNAMITE_VOICE};


use anyhow::Result;
use rodio::{buffer::SamplesBuffer, Decoder, OutputStream, OutputStreamBuilder, Sink, Source, SpatialSink};

const BREATHING: &[u8] = include_bytes!("../../../assets/audio/suit_breathing_loop.ogg");
const MOVEMENT: &[u8] = include_bytes!("../../../assets/audio/suit_movement_loop.ogg");
const ENTRY: &[u8] = include_bytes!("../../../assets/audio/suit_meteor.ogg");
const STRIKE: &[u8] = include_bytes!("../../../assets/audio/suit_meteor_hit.ogg");

struct Flyby {
    sink: SpatialSink,
    control: Control,
    gain: f32,
}

fn approach(distance_m: f32, closing: f32) -> (f32, f32) {
    let proximity = 1.0 / (1.0 + (distance_m / 39.0).powi(2));
    let gain = 0.72 * proximity * (1.0 - distance_m / 190.0).clamp(0.0, 1.0);
    // A six-metre-per-second flyby gives only a subtle Doppler change.
    // Avoid sweeping the timbre up from a low pitch as distance closes.
    let pitch = 1.0 + 0.018 * closing.clamp(-1.0, 1.0);
    (gain, pitch)
}

impl Flyby {
    fn new(stream: &OutputStream) -> Result<Self> {
        let control = Control::default();
        let sink = SpatialSink::connect_new(stream.mixer(), [0.,0.,-1.], [-0.1,0.,0.], [0.1,0.,0.]);
        sink.pause();
        sink.set_volume(0.);
        sink.append(control.source(decode(ENTRY)?.repeat_infinite()));
        Ok(Self { sink, control, gain: 0. })
    }

    fn update(&mut self, game: &crate::game::Game, room: Room, volume: f32, dt: f32) {
        let eye = game.player.eye(&game.world);
        let nearest = game.meteors.active.iter().min_by(|a,b|
            eye.distance_squared(a.position).total_cmp(&eye.distance_squared(b.position)));
        let mut target = 0.;
        if let Some(meteor) = nearest {
            let delta = eye - meteor.position;
            let distance = delta.length() * game.world.body().voxel_m();
            let (gain, pitch) = approach(distance, delta.normalize_or_zero().dot(meteor.direction()));
            if gain > 0. {
                let path = acoustics::path(game, meteor.position);
                self.control.set(path.blocked, room);
                self.sink.set_emitter_position(path.bearing);
                self.sink.set_speed(pitch);
                // Smaller bodies have a gentler air layer; a 5 m diameter
                // meteor reaches the reference gain.
                let size_gain = (meteor.radius_m / 2.5).clamp(0.08, 1.0).sqrt();
                target = gain * size_gain * if path.blocked { 0.38 } else { 1. };
            }
        }
        let tau = if target > self.gain { 0.24 } else { 0.085 };
        self.gain += (target - self.gain) * (1. - (-dt.max(0.) / tau).exp());
        self.sink.set_volume(volume * self.gain);
        if self.gain > 0.0001 { self.sink.play(); } else { self.sink.pause(); }
    }
}

pub struct SuitAudio {
    flyby: Flyby,
    breathing: Sink,
    movement: Sink,
    movement_gain: f32,
    sound_events: [SpatialSink; VOICES],
    clips: [SamplesBuffer; VOICES],
    controls: [Control; VOICES],
    tracker: crate::sound_events::Tracker,
    mix: crate::sound_events::Mix,
    impact_positions: [Option<glam::Vec3>; VOICES],
    footsteps: Sink,
    impacts: Sink,
    swings: Sink,
    step_timer: f32,
    sound_seed: u32,
    room_timer: f32,
    pub room: Room,
    // Must outlive the sinks. Embedded assets also work in a standalone executable.
    _stream: OutputStream,
}

fn decode(bytes: &'static [u8]) -> Result<SamplesBuffer> {
    let source = Decoder::new(Cursor::new(bytes))?;
    let (channels, rate) = (source.channels(), source.sample_rate());
    Ok(SamplesBuffer::new(channels, rate, source.collect::<Vec<f32>>()))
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
        let flyby = Flyby::new(&stream)?;
        let breathing = Sink::connect_new(stream.mixer());
        let movement = Sink::connect_new(stream.mixer());
        breathing.pause();
        movement.pause();
        breathing.set_volume(0.05625);
        movement.set_volume(0.0);
        breathing.append(breathing_source.repeat_infinite());
        movement.append(movement_source.repeat_infinite());
        let controls: [Control; VOICES] = Default::default();
        let clips = [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            STRIKE,
            include_bytes!("../../../assets/audio/suit_jetpack.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_collision.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jump.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_landing.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_impact.ogg").as_slice(),
        ].map(|bytes| decode(bytes).expect("embedded sound asset"));
        let sound_events = std::array::from_fn(|i| {
            let sink = SpatialSink::connect_new(stream.mixer(), [0.0, 0.0, -1.0], [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]);
            sink.set_volume(0.0);
            if matches!(i, 0 | 1 | 3) { sink.append(controls[i].source(clips[i].clone().repeat_infinite())); }
            sink.pause();
            sink
        });
        let footsteps = Sink::connect_new(stream.mixer());
        let impacts = Sink::connect_new(stream.mixer());
        let swings = Sink::connect_new(stream.mixer());
        log::info!("spatial sound ready");
        Ok(Self { flyby, breathing, movement, movement_gain: 0.0, sound_events, clips, controls, tracker: Default::default(), mix: Default::default(), impact_positions: [None; VOICES], footsteps, impacts, swings, step_timer: 0.0, sound_seed: 1, room_timer: 0.0, room: Room::default(), _stream: stream })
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
            self.room = acoustics::probe(game);
        }
        self.breathing.set_volume(0.05625 * volume);
        self.breathing.play();
        self.flyby.update(game, self.room, volume, dt);
        let signal = self.tracker.sample(game, primary, secondary, dt);
        let targets = self.mix.update(&signal, dt);
        for index in [METEOR_VOICE, DYNAMITE_VOICE] {
            if signal.positions[index].is_some() { self.impact_positions[index] = signal.positions[index]; }
        }
        self.sound_events[1].set_speed(self.mix.tool_rate);

        self.step_timer -= dt.max(0.0);
        if moving && game.player.grounded && self.step_timer <= 0.0 {
            self.step_timer = 0.40 + (self.sound_seed % 5) as f32 * 0.012;
            self.footsteps.append(make_transient(self.sound_seed, false, self.room.delay, self.room.wet).amplify(volume * 0.24));
            self.sound_seed = self.sound_seed.wrapping_add(1);
        }
        self.swings.set_volume(volume);
        self.impacts.set_volume(volume);
        if let Some(tool) = signal.swing {
            self.swings.append(hand_tool(tool, false, self.sound_seed, self.room));
            self.swings.play();
            self.sound_seed = self.sound_seed.wrapping_add(1);
        }
        if signal.tool_contact > 0.0 {
            self.impacts.append(hand_tool(game.tools.tool_contact_kind, true, self.sound_seed, self.room)
                .amplify(signal.tool_contact));
            self.impacts.play();
            self.sound_seed = self.sound_seed.wrapping_add(1);
        }
        // Restart finite events at the designed attack, even on rapid retriggers.
        for (i, strength) in [(METEOR_VOICE, signal.impact), (DYNAMITE_VOICE, signal.dynamite), (4, signal.suit_hit), (5, signal.jump), (6, signal.landing)] {
            if strength <= 0. { continue; }
            let sink = SpatialSink::connect_new(self.mixer(), [0.,0.,-1.], [-0.1,0.,0.], [0.1,0.,0.]);
            sink.pause();
            let clip = self.controls[i].source(self.clips[i].clone());
            if i == 4 {
                sink.append(clip.take_duration(std::time::Duration::from_millis(110)));
            } else {
                sink.append(clip);
            }
            self.sound_events[i] = sink;
        }
        for (index, (sink, gain)) in self.sound_events.iter().zip(targets).enumerate() {
            if gain < 0.0001 { sink.set_volume(0.0); continue; }
            let position = if matches!(index, METEOR_VOICE | DYNAMITE_VOICE) {
                self.impact_positions[index]
            } else { signal.positions[index] };
            let path = position.map(|pos| acoustics::path(game, pos)).unwrap_or_default();
            sink.set_emitter_position(path.bearing);
            self.controls[index].set(path.blocked, self.room);
            // Drill and blast envelopes already include distance and event energy.
            sink.set_volume(gain * volume * if path.blocked { 0.38 } else { 1.0 });
            sink.play();
        }
        // Fade between walking and standing without restarting the recording every frame.
        let target = if moving { 0.17 } else { 0.0 };
        self.movement_gain += (target - self.movement_gain) * (1.0 - (-dt.max(0.0) / 0.08).exp());
        self.movement.set_volume(self.movement_gain * volume.clamp(0.0, 1.0));
        if moving || self.movement_gain > 0.001 {
            self.movement.play();
        } else {
            self.movement.pause();
        }
        signal
    }

    pub fn mixer(&self) -> &rodio::mixer::Mixer { self._stream.mixer() }

    pub fn pause(&mut self) {
        self.flyby.sink.pause();
        self.flyby.gain = 0.;
        self.flyby.sink.set_volume(0.);
        self.breathing.pause();
        self.movement.pause();
        for sink in &self.sound_events { sink.pause(); }
        self.room_timer = 0.0;
        self.mix = Default::default();
        self.impact_positions = [None; VOICES];
        for sink in &self.sound_events { sink.set_volume(0.0); }
        self.movement_gain = 0.0;
        self.movement.set_volume(0.0);
        self.step_timer = 0.0;
        self.footsteps.clear();
        self.impacts.clear();
        self.swings.clear();
    }
}

/// Blade rush and hammer downswing play even on misses. Contact adds a separate
/// granular scrape or a damped metal strike without retriggering the motor loop.
fn hand_tool(tool: Tool, contact: bool, seed: u32, room: Room) -> SamplesBuffer {
    let hammer = tool == Tool::Pickaxe;
    let rate = 24000;
    let length = match (hammer, contact) {
        (true, true) => 9600, (true, false) => 7200,
        // Even with the longest room reflection, a shovel cue fits between scoops.
        (false, _) => 2400,
    };
    let mut samples = vec![0.; length + (room.delay * rate as f32) as usize];
    let mut rng = seed.wrapping_mul(2654435761);
    let pitch = 0.965 + (rng % 73) as f32 * 0.001;
    let (mut air, mut low, mut grain) = (0., 0., 0.);
    for (i, sample) in samples.iter_mut().take(length).enumerate() {
        let t = i as f32 / rate as f32;
        let phase = i as f32 / length as f32;
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let noise = (rng >> 8) as f32 / 8388608. - 1.;
        air += (noise - air) * if hammer { 0.28 } else { 0.5 };
        low += (air - low) * 0.075;
        let ring = |f: f32| (std::f32::consts::TAU * f * pitch * t).sin();
        *sample = if !contact {
            let envelope = (std::f32::consts::PI * phase).sin().powi(2);
            (air * 0.39 + low * 0.42) * envelope
        } else if hammer {
            let attack = (t * 650.).min(1.);
            attack * (air * 1.15 * (-36.*t).exp()
                + 0.34 * ring(194.) * (-27.*t).exp()
                + 0.19 * ring(577.) * (-17.*t).exp()
                + 0.09 * ring(1382.) * (-23.*t).exp())
        } else {
            if rng % 107 == 0 { grain = 0.8; }
            grain *= 0.956;
            ((air-low)*(0.48+grain) + low*0.9 + ring(345.)*0.09*(-26.*t).exp())
                * (t*125.).min(1.) * (1.-phase).powi(2)
        };
        *sample = sample.clamp(-0.94, 0.94);
    }
    acoustics::Filter::default().process(&mut samples, rate, false, room);
    SamplesBuffer::new(1, rate, samples)
}

#[test]
fn hand_tool_swings_and_hits_have_distinct_audible_samples() {
    for contact in [false, true] {
        let render = |tool| hand_tool(tool, contact, 123, Room::default()).collect::<Vec<_>>();
        let hammer = render(Tool::Pickaxe);
        let shovel = render(Tool::Shovel);
        assert_ne!(hammer[..1000], shovel[..1000]);
        for clip in [hammer, shovel] {
            let rms = (clip.iter().map(|x| x*x).sum::<f32>() / clip.len() as f32).sqrt();
            assert!(rms > 0.03 && rms < 0.25, "{rms}");
        }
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
        let resonance = if digging { 0.12 } else { 0.045 };
        let body = (filtered * 0.75 + tone * resonance) * attack * (1.0 - t).powi(3);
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
    fn meteor_approach_is_soft_at_range_and_drops_in_pitch_after_passing() {
        assert_eq!(approach(200., 1.).0, 0.);
        assert!(approach(90., 1.).0 < approach(12., 1.).0);
        assert!(approach(12., 1.).1 > approach(12., -1.).1);
        assert_eq!(approach(90., 0.).1, approach(12., 0.).1);
        assert!((approach(12., 1.).1 - approach(12., -1.).1) < 0.04);
        let strike = decode(STRIKE).unwrap();
        let duration = strike.total_duration().unwrap().as_secs_f32();
        assert!((duration - crate::sound_events::METEOR_STRIKE_SECONDS).abs() < 0.01);
        for bytes in [ENTRY, STRIKE] {
            let clip = decode(bytes).unwrap();
            assert_eq!(clip.channels(), 1);
            let peak = clip.map(f32::abs).fold(0., f32::max);
            assert!(peak > 0.1 && peak < 1.);
        }
    }

    #[test]
    fn spatial_assets_are_audible_and_decode() {
        for bytes in [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            STRIKE,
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
