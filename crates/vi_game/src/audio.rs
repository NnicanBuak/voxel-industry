//! Embedded, gapless default suit ambience; only interactive play opens an audio device.
use std::io::Cursor;

use anyhow::Result;
use rodio::{buffer::SamplesBuffer, Decoder, OutputStream, OutputStreamBuilder, Sink, Source};

const BREATHING: &[u8] = include_bytes!("../../../assets/audio/suit_breathing_loop.ogg");
const MOVEMENT: &[u8] = include_bytes!("../../../assets/audio/suit_movement_loop.ogg");

pub struct SuitAudio {
    breathing: Sink,
    movement: Sink,
    movement_gain: f32,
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
        breathing.set_volume(0.45);
        movement.set_volume(0.0);
        breathing.append(breathing_source.repeat_infinite());
        movement.append(movement_source.repeat_infinite());
        log::info!("default suit breathing and movement loops ready");
        Ok(Self { breathing, movement, movement_gain: 0.0, _stream: stream })
    }

    pub fn update(&mut self, active: bool, moving: bool, dt: f32, volume: f32) {
        if !active {
            self.pause();
            return;
        }
        self.breathing.set_volume(0.45 * volume.clamp(0.0, 1.0));
        self.breathing.play();
        // Fade between walking and standing without restarting the recording every frame.
        let target = if moving { 0.65 } else { 0.0 };
        self.movement_gain += (target - self.movement_gain) * (1.0 - (-dt.max(0.0) / 0.08).exp());
        self.movement.set_volume(self.movement_gain * volume.clamp(0.0, 1.0));
        if moving || self.movement_gain > 0.001 {
            self.movement.play();
        } else {
            self.movement.pause();
        }
    }

    pub fn pause(&mut self) {
        self.breathing.pause();
        self.movement.pause();
        self.movement_gain = 0.0;
        self.movement.set_volume(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "plays the suit loops briefly through the system audio device"]
    fn default_device_plays_and_pauses_both_loops() {
        let mut audio = SuitAudio::open().unwrap();
        assert!(audio.breathing.is_paused() && audio.movement.is_paused());
        audio.update(true, false, 0.1, 1.0);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!audio.breathing.is_paused() && audio.movement.is_paused());
        audio.update(true, true, 0.1, 1.0);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(!audio.breathing.empty() && !audio.movement.empty());
        assert!(!audio.movement.is_paused() && audio.movement.volume() > 0.0);
        audio.update(false, true, 0.1, 1.0);
        assert!(audio.breathing.is_paused() && audio.movement.is_paused());
        audio.update(true, false, 0.1, 1.0);
        assert!(!audio.breathing.is_paused() && audio.movement.is_paused());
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
