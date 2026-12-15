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
    vibrations: [SpatialSink; 7],
    tracker: crate::vibrations::Tracker,
    mix: crate::vibrations::Mix,
    impact_position: Option<glam::Vec3>,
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
        let breathing = Sink::connect_new(stream.mixer());
        let movement = Sink::connect_new(stream.mixer());
        breathing.pause();
        movement.pause();
        breathing.set_volume(0.05625);
        movement.set_volume(0.0);
        breathing.append(breathing_source.repeat_infinite());
        movement.append(movement_source.repeat_infinite());
        let vibrations = [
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
        log::info!("default suit breathing and movement loops ready");
        Ok(Self { breathing, movement, movement_gain: 0.0, vibrations, tracker: Default::default(), mix: Default::default(), impact_position: None, _stream: stream })
    }

    pub fn update(&mut self, active: bool, moving: bool, dt: f32, volume: f32, game: &crate::game::Game, primary: bool, secondary: bool) -> crate::vibrations::Vibrations {
        if !active {
            self.pause();
            return Default::default();
        }
        self.breathing.set_volume(0.05625 * volume.clamp(0.0, 1.0));
        self.breathing.play();
        let signal = self.tracker.sample(game, primary, secondary, dt);
        let targets = self.mix.update(&signal, dt);
        if signal.positions[2].is_some() { self.impact_position = signal.positions[2]; }
        self.vibrations[1].set_speed(self.mix.tool_rate);
        let listener = game.player.eye(&game.world);
        let forward = game.player.view_dir(&game.world);
        let up = game.player.up(&game.world);
        let right = forward.cross(up).normalize_or_zero();
        for (index, (sink, gain)) in self.vibrations.iter().zip(targets).enumerate() {
            let mut transmission = 1.0;
            let position = if index == 2 { self.impact_position } else { signal.positions[index] };
            if let Some(position) = position {
                let delta = position - listener;
                let distance = delta.length();
                if distance > 0.1 && distance * game.world.body().voxel_m() < 100.0 {
                    let direction = delta / distance;
                    let reach = (distance - 0.5).max(0.0);
                    if vi_world::raycast(&game.world, listener, direction, reach).is_some()
                        || game.machines.raycast_model(listener, direction, reach).is_some() {
                        transmission = 0.25;
                    }
                    let bearing = [direction.dot(right), direction.dot(up), -direction.dot(forward)];
                    sink.set_emitter_position(bearing);
                }
            } else {
                sink.set_emitter_position([0.0, 0.0, -1.0]);
            }
            sink.set_volume(gain * transmission * volume.clamp(0.0, 1.0));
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
        for sink in &self.vibrations { sink.pause(); }
        self.mix = Default::default();
        for sink in &self.vibrations { sink.set_volume(0.0); }
        self.movement_gain = 0.0;
        self.movement.set_volume(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vibration_assets_are_audible_and_decode() {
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


