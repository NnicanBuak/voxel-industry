//! Embedded, gapless default suit ambience; only interactive play opens an audio device.
use std::io::Cursor;
use crate::tools::Tool;
use crate::acoustics::{self, Room, Control};
use crate::sound_events::{VOICES, METEOR_VOICE, DYNAMITE_VOICE};


use anyhow::Result;
use rodio::{buffer::SamplesBuffer, mixer::{self, Mixer}, source::Zero, Decoder, OutputStream, OutputStreamBuilder, Sink, Source, SpatialSink};

const BREATHING: &[u8] = include_bytes!("../../../assets/audio/suit_breathing_loop.ogg");
const MOVEMENT: &[u8] = include_bytes!("../../../assets/audio/suit_movement_loop.ogg");
const ENTRY: &[u8] = include_bytes!("../../../assets/audio/suit_meteor.ogg");
const STRIKE: &[u8] = include_bytes!("../../../assets/audio/suit_meteor_hit.ogg");

/// Process the summed effects (not speech), once per stereo frame. A gentle
/// high shelf takes the edge off noise and metal without dulling low rumbles.
/// Linked soft-knee peak control keeps a blast layered on a tool from clipping
/// or shifting its stereo position. Release is slow enough to avoid chatter.
struct ComfortFilter {
    low: [f32; 2],
    alpha: f32,
    release: f32,
    gain: f32,
}

impl ComfortFilter {
    fn new(rate: u32) -> Self {
        let rate = rate.max(1) as f32;
        Self {
            low: [0.0; 2],
            alpha: 1.0 - (-std::f32::consts::TAU * 2200.0 / rate).exp(),
            release: 1.0 - (-1.0 / (0.055 * rate)).exp(),
            gain: 1.0,
        }
    }

    fn frame(&mut self, input: [f32; 2]) -> [f32; 2] {
        let mut frame = [0.0; 2];
        for i in 0..2 {
            let sample = if input[i].is_finite() { input[i] } else { 0.0 };
            self.low[i] += (sample - self.low[i]) * self.alpha;
            frame[i] = 0.48 * sample + 0.52 * self.low[i];
        }
        let peak = frame[0].abs().max(frame[1].abs());
        const KNEE: f32 = 0.24;
        const HEADROOM: f32 = 0.42;
        let target = if peak <= KNEE { 1.0 } else {
            // Smooth knee, unit slope at the threshold; asymptotic ceiling 0.66.
            let excess = peak - KNEE;
            (KNEE + excess / (1.0 + excess / HEADROOM)) / peak
        };
        // Catch the first peak immediately, recover smoothly.
        self.gain = if target < self.gain { target } else {
            self.gain + (target - self.gain) * self.release
        };
        [frame[0] * self.gain, frame[1] * self.gain]
    }
}

/// The private effects mixer stays alive even when all individual sinks
/// pause. Speech deliberately bypasses this processing path.
struct ComfortMix<S> {
    inner: S,
    filter: ComfortFilter,
    right: Option<f32>,
}

impl<S: Source> ComfortMix<S> {
    fn new(inner: S) -> Self {
        debug_assert_eq!(inner.channels(), 2);
        Self { filter: ComfortFilter::new(inner.sample_rate()), inner, right: None }
    }
}

impl<S: Source> Iterator for ComfortMix<S> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if let Some(right) = self.right.take() { return Some(right); }
        let left = self.inner.next()?;
        let right = self.inner.next().unwrap_or(0.0);
        let frame = self.filter.frame([left, right]);
        self.right = Some(frame[1]);
        Some(frame[0])
    }
}

impl<S: Source> Source for ComfortMix<S> {
    fn current_span_len(&self) -> Option<usize> { None }
    fn channels(&self) -> u16 { 2 }
    fn sample_rate(&self) -> u32 { self.inner.sample_rate() }
    fn total_duration(&self) -> Option<std::time::Duration> { self.inner.total_duration() }
}

/// Preserve finite cue lengths while removing the instant attack/stop edges.
fn soften_boundaries(samples: &mut [f32], channels: u16, rate: u32) {
    let channels = usize::from(channels);
    let frames = samples.len() / channels;
    let attack = (rate as usize * 8 / 1000).max(1);
    let release = (rate as usize * 24 / 1000).max(1);
    for (i, frame) in samples.chunks_exact_mut(channels).enumerate() {
        let t = (i as f32 / attack as f32)
            .min((frames - 1 - i) as f32 / release as f32).clamp(0.0, 1.0);
        let envelope = t * t * (3.0 - 2.0 * t);
        for sample in frame { *sample *= envelope; }
    }
}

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
    fn new(effects: &Mixer) -> Result<Self> {
        let control = Control::default();
        let sink = SpatialSink::connect_new(effects, [0.,0.,-1.], [-0.1,0.,0.], [0.1,0.,0.]);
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
    effects: Mixer,
    _stream: OutputStream,
}

fn decode(bytes: &'static [u8]) -> Result<SamplesBuffer> {
    let source = Decoder::new(Cursor::new(bytes))?;
    let (channels, rate) = (source.channels(), source.sample_rate());
    Ok(SamplesBuffer::new(channels, rate, source.collect::<Vec<f32>>()))
}

fn decode_event(bytes: &'static [u8], limit_ms: Option<usize>) -> Result<SamplesBuffer> {
    let source = decode(bytes)?;
    let (channels, rate) = (source.channels(), source.sample_rate());
    let mut samples: Vec<_> = source.collect();
    if let Some(ms) = limit_ms {
        samples.truncate(rate as usize * ms / 1000 * usize::from(channels));
    }
    soften_boundaries(&mut samples, channels, rate);
    Ok(SamplesBuffer::new(channels, rate, samples))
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
        let rate = stream.config().sample_rate();
        let (effects, summed) = mixer::mixer(2, rate);
        effects.add(Zero::new(2, rate));
        stream.mixer().add(ComfortMix::new(summed));
        let flyby = Flyby::new(&effects)?;
        let breathing = Sink::connect_new(&effects);
        let movement = Sink::connect_new(&effects);
        breathing.pause();
        movement.pause();
        breathing.set_volume(0.05625);
        movement.set_volume(0.0);
        breathing.append(breathing_source.repeat_infinite());
        movement.append(movement_source.repeat_infinite());
        let controls: [Control; VOICES] = Default::default();
        let bytes = [
            include_bytes!("../../../assets/audio/suit_drill.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_tool.ogg").as_slice(),
            STRIKE,
            include_bytes!("../../../assets/audio/suit_jetpack.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_collision.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_jump.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_landing.ogg").as_slice(),
            include_bytes!("../../../assets/audio/suit_impact.ogg").as_slice(),
        ];
        let clips: [SamplesBuffer; VOICES] = std::array::from_fn(|i| {
            let clip = if matches!(i, 0 | 1 | 3) { decode(bytes[i]) }
                else { decode_event(bytes[i], (i == 4).then_some(110)) };
            clip.expect("embedded sound asset")
        });
        let sound_events = std::array::from_fn(|i| {
            let sink = SpatialSink::connect_new(&effects, [0.0, 0.0, -1.0], [-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]);
            sink.set_volume(0.0);
            if matches!(i, 0 | 1 | 3) { sink.append(controls[i].source(clips[i].clone().repeat_infinite())); }
            sink.pause();
            sink
        });
        let footsteps = Sink::connect_new(&effects);
        let impacts = Sink::connect_new(&effects);
        let swings = Sink::connect_new(&effects);
        log::info!("spatial sound ready");
        Ok(Self { flyby, breathing, movement, movement_gain: 0.0, sound_events, clips, controls, tracker: Default::default(), mix: Default::default(), impact_positions: [None; VOICES], footsteps, impacts, swings, step_timer: 0.0, sound_seed: 1, room_timer: 0.0, room: Room::default(), effects, _stream: stream })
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
            let sink = SpatialSink::connect_new(&self.effects, [0.,0.,-1.], [-0.1,0.,0.], [0.1,0.,0.]);
            sink.pause();
            let clip = self.controls[i].source(self.clips[i].clone());
            sink.append(clip);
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

    /// Direct output for multiplayer speech: retain consonants and dynamics.
    pub fn mixer(&self) -> &Mixer { self._stream.mixer() }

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
            let attack = (t * 200.).min(1.);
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
    soften_boundaries(&mut samples, 1, rate);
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
    soften_boundaries(&mut samples, 1, rate);
    SamplesBuffer::new(1, rate, samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfort_retains_quiet_low_tones_and_reduces_harsh_treble() {
        let response = |hz: f32| {
            let mut f = ComfortFilter::new(48000);
            let mut sums = [0.0; 2];
            for i in 0..4800 {
                let x = 0.12 * (std::f32::consts::TAU * hz * i as f32 / 48000.0).sin();
                let out = f.frame([x, x]);
                if i >= 2400 { sums[0] += x * x; sums[1] += out[0] * out[0]; }
            }
            (sums[1] / sums[0]).sqrt()
        };
        assert!(response(200.0) > 0.98);
        assert!(response(8000.0) < 0.70);
    }

    #[test]
    fn effects_bus_limits_overlaps_and_stays_live_in_silence() {
        let (bus, source) = mixer::mixer(2, 48000);
        bus.add(Zero::new(2, 48000));
        let mut output = ComfortMix::new(source);
        assert_eq!(output.by_ref().take(128).collect::<Vec<_>>(), vec![0.0; 128]);
        for _ in 0..4 {
            bus.add(SamplesBuffer::new(2, 48000, vec![1.0; 1024]));
        }
        let mixed: Vec<_> = output.by_ref().take(1024).collect();
        assert!(mixed.iter().all(|sample| sample.is_finite() && sample.abs() <= 0.661));
        assert!(mixed.iter().any(|sample| sample.abs() > 0.5));
        assert!(output.by_ref().take(48000).last().unwrap().abs() < 0.001);
        bus.add(SamplesBuffer::new(2, 48000, vec![0.12; 1024]));
        assert!(output.take(1024).any(|sample| sample > 0.11));
    }

    #[test]
    fn comfort_is_stereo_linked_without_cross_talk() {
        let mut f = ComfortFilter::new(48000);
        let sample = f.frame([2.0, 1.0]);
        assert!((sample[0] - 2.0 * sample[1]).abs() < 0.00001);
        assert!(sample[0] <= 0.66);
        let mut f = ComfortFilter::new(48000);
        for _ in 0..100 { assert_eq!(f.frame([1.0, 0.0])[1], 0.0); }
    }

    #[test]
    fn finite_boundaries_ramp_smoothly_without_changing_cue_length() {
        let mut samples = vec![1.0; 4800];
        soften_boundaries(&mut samples, 2, 24000);
        assert_eq!(&samples[..2], &[0.0, 0.0]);
        assert_eq!(&samples[4798..], &[0.0, 0.0]);
        assert_eq!(samples[1000], 1.0);
        assert!(samples[2] < samples[100]);
        let hit = decode_event(include_bytes!("../../../assets/audio/suit_collision.ogg"), Some(110)).unwrap();
        assert!((hit.total_duration().unwrap().as_secs_f32() - 0.11).abs() <= 0.001);
        let hit: Vec<_> = hit.collect();
        assert_eq!(hit[0], 0.0);
        assert_eq!(*hit.last().unwrap(), 0.0);
        assert!(hit.iter().any(|sample| sample.abs() > 0.01));
        let strike = decode_event(STRIKE, None).unwrap();
        assert_eq!(strike.total_duration(), decode(STRIKE).unwrap().total_duration());
    }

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
