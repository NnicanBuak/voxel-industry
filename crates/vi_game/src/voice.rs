//! Transient proximity speech. Voice data never enters the simulation, saves, or replays.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rodio::{buffer::SamplesBuffer, mixer::Mixer, SpatialSink};

use crate::{acoustics, game::Game};

const RATE: u32 = 24_000;
const FRAME_SAMPLES: usize = RATE as usize / 50;
pub(crate) const MAX_AGE: Duration = Duration::from_millis(150);
const PREFIX: &[u8; 3] = b"VP1";
const HEADER: usize = PREFIX.len() + 8 + 4;
const LEFT_EAR: [f32; 3] = [-0.1, 0.0, 0.0];
const RIGHT_EAR: [f32; 3] = [0.1, 0.0, 0.0];

pub(crate) struct Frame {
    sequence: u32,
    samples: [u8; FRAME_SAMPLES],
}

impl Frame {
    pub(crate) fn encode(&self, manifest: u64) -> [u8; HEADER + FRAME_SAMPLES] {
        let mut packet = [0; HEADER + FRAME_SAMPLES];
        packet[..3].copy_from_slice(PREFIX);
        packet[3..11].copy_from_slice(&manifest.to_le_bytes());
        packet[11..HEADER].copy_from_slice(&self.sequence.to_le_bytes());
        packet[HEADER..].copy_from_slice(&self.samples);
        packet
    }

    pub(crate) fn decode(manifest: u64, packet: &[u8]) -> Option<Self> {
        if packet.len() != HEADER + FRAME_SAMPLES
            || !packet.starts_with(PREFIX)
            || packet[3..11] != manifest.to_le_bytes()
        {
            return None;
        }
        Some(Self {
            sequence: u32::from_le_bytes(packet[11..HEADER].try_into().ok()?),
            samples: packet[HEADER..].try_into().ok()?,
        })
    }
}

// G.711 μ-law companding, applied to 24 kHz mono PCM to preserve speech consonants.
fn encode_sample(sample: f32) -> u8 {
    let pcm = (sample.clamp(-1.0, 1.0) * 32_767.0) as i32;
    let sign = if pcm < 0 { 0x80 } else { 0 };
    let biased = pcm.unsigned_abs().min(32_635) + 132;
    let exponent = 24 - biased.leading_zeros();
    !(sign | (exponent as u8) << 4 | ((biased >> (exponent + 3)) as u8 & 15))
}

fn decode_sample(sample: u8) -> f32 {
    let sample = !sample;
    let step = (u32::from(sample & 15) << 3) + 132;
    let magnitude = ((step << ((sample >> 4) & 7)) - 132) as f32 / 32_768.0;
    if sample & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

struct Capture {
    _stream: cpal::Stream,
    incoming: Receiver<([u8; FRAME_SAMPLES], Instant)>,
    failed: Arc<AtomicBool>,
}

impl Capture {
    fn open() -> Result<Self> {
        let device = cpal::default_host()
            .default_input_device()
            .context("No default microphone")?;
        let supported = device.default_input_config()?;
        let config = supported.config();
        anyhow::ensure!(
            config.channels > 0 && config.sample_rate.0 >= 8_000,
            "Unsupported microphone configuration"
        );
        let (sender, incoming) = mpsc::sync_channel(6);
        let failed = Arc::new(AtomicBool::new(false));
        macro_rules! input {
            ($sample:ty) => {
                build_input::<$sample>(&device, &config, sender, Arc::clone(&failed))
            };
        }
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => input!(f32),
            cpal::SampleFormat::F64 => input!(f64),
            cpal::SampleFormat::I8 => input!(i8),
            cpal::SampleFormat::I16 => input!(i16),
            cpal::SampleFormat::I24 => input!(cpal::I24),
            cpal::SampleFormat::I32 => input!(i32),
            cpal::SampleFormat::I64 => input!(i64),
            cpal::SampleFormat::U8 => input!(u8),
            cpal::SampleFormat::U16 => input!(u16),
            cpal::SampleFormat::U32 => input!(u32),
            cpal::SampleFormat::U64 => input!(u64),
            format => anyhow::bail!("Unsupported microphone sample format: {format}"),
        }?;
        stream.play()?;
        Ok(Self {
            _stream: stream,
            incoming,
            failed,
        })
    }
}

fn build_input<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sender: SyncSender<([u8; FRAME_SAMPLES], Instant)>,
    failed: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: cpal::SizedSample + Copy,
    f32: cpal::FromSample<T>,
{
    use cpal::Sample;
    let input_rate = config.sample_rate.0;
    let channels = usize::from(config.channels);
    let dc = 1.0 - (-std::f32::consts::TAU * 80.0 / input_rate as f32).exp();
    let mut baseline = 0.0;
    let mut phase = 0;
    let mut total = 0.0;
    let mut count = 0;
    let mut packet = [0; FRAME_SAMPLES];
    let mut index = 0;
    Ok(device.build_input_stream(
        config,
        move |data: &[T], _| {
            for input in data.chunks_exact(channels) {
                let mono = input
                    .iter()
                    .map(|&sample| f32::from_sample(sample))
                    .sum::<f32>()
                    / channels as f32;
                let mono = if mono.is_finite() {
                    mono.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                baseline += dc * (mono - baseline);
                let speech = mono - baseline;
                total += speech;
                count += 1;
                phase += RATE;
                while phase >= input_rate {
                    packet[index] = encode_sample(if count == 0 {
                        speech
                    } else {
                        total / count as f32
                    });
                    index += 1;
                    phase -= input_rate;
                    total = 0.0;
                    count = 0;
                    if index == FRAME_SAMPLES {
                        let _ = sender.try_send((packet, Instant::now()));
                        index = 0;
                    }
                }
            }
        },
        move |_| {
            failed.store(true, Ordering::Relaxed);
        },
        None,
    )?)
}

struct Speaker {
    sink: SpatialSink,
    filter: acoustics::Filter,
    path: acoustics::Path,
    measured_at: Instant,
    last_frame: Instant,
    sequence: Option<u32>,
}

#[derive(Default)]
pub(crate) struct VoiceChat {
    session: Option<u64>,
    capture: Option<Capture>,
    capture_error: Option<String>,
    retry_at: Option<Instant>,
    sequence: u32,
    speakers: BTreeMap<u32, Speaker>,
}

impl VoiceChat {
    pub(crate) fn suspend(&mut self) {
        self.capture = None;
        self.speakers.clear();
    }

    pub(crate) fn capture_error(&self) -> Option<&str> {
        self.capture_error.as_deref()
    }

    pub(crate) fn update(
        &mut self,
        game: &mut Game,
        mixer: Option<&Mixer>,
        receive: bool,
        transmit: bool,
        volume: f32,
        room: acoustics::Room,
    ) {
        let session = game.voice_session();
        if self.session != session {
            *self = Self {
                session,
                ..Self::default()
            };
        }
        let now = Instant::now();
        self.capture(game, transmit && session.is_some(), now);
        let frames = game.drain_voice();
        let Some(mixer) = mixer.filter(|_| receive && session.is_some() && volume > 0.0) else {
            self.speakers.clear();
            return;
        };
        self.speakers
            .retain(|_, s| now.duration_since(s.last_frame) < Duration::from_secs(1));
        for (actor, feet, frame) in frames {
            let radial = feet - game.world.center();
            if !feet.is_finite()
                || radial.length_squared() < 1e-4
                || radial.length_squared() > (game.world.boundary_radius() * 2.0).powi(2)
            {
                continue;
            }
            let position = feet + game.world.up_at(feet) * (1.65 / game.world.body().voxel_m());
            let speaker = self.speakers.entry(actor).or_insert_with(|| {
                let path = acoustics::path(game, position);
                Speaker {
                    sink: SpatialSink::connect_new(mixer, path.bearing, LEFT_EAR, RIGHT_EAR),
                    filter: acoustics::Filter::default(),
                    path,
                    measured_at: now,
                    last_frame: now,
                    sequence: None,
                }
            });
            if speaker.sequence.is_some_and(|seq| {
                let step = frame.sequence.wrapping_sub(seq);
                step == 0 || step >= 1 << 31
            }) {
                continue;
            }
            speaker.sequence = Some(frame.sequence);
            speaker.last_frame = now;
            if now.duration_since(speaker.measured_at) >= Duration::from_millis(80) {
                speaker.path = acoustics::path(game, position);
                speaker.measured_at = now;
                speaker.sink.set_emitter_position(speaker.path.bearing);
            }
            speaker
                .sink
                .set_volume(volume.clamp(0.0, 1.0) * speaker.path.gain);
            if speaker.path.gain <= 0.001 || speaker.sink.len() >= 5 {
                continue;
            }
            let mut samples = frame.samples.map(decode_sample).to_vec();
            speaker
                .filter
                .process(&mut samples, RATE, speaker.path.blocked, room);
            if speaker.sink.empty() {
                // One frame of extra headroom for scheduling jitter at talk-spurt start.
                speaker
                    .sink
                    .append(SamplesBuffer::new(1, RATE, vec![0.0; FRAME_SAMPLES]));
            }
            speaker.sink.append(SamplesBuffer::new(1, RATE, samples));
        }
    }

    fn capture(&mut self, game: &Game, transmit: bool, now: Instant) {
        if !transmit {
            self.capture = None;
            return;
        }
        if self
            .capture
            .as_ref()
            .is_some_and(|capture| capture.failed.load(Ordering::Relaxed))
        {
            self.capture = None;
            self.capture_error = Some("Потеряно подключение к микрофону".into());
            self.retry_at = Some(now + Duration::from_secs(2));
        }
        if self.capture.is_none() && self.retry_at.is_none_or(|retry| now >= retry) {
            match Capture::open() {
                Ok(capture) => {
                    self.capture = Some(capture);
                    self.capture_error = None;
                    self.retry_at = None;
                }
                Err(error) => {
                    log::warn!("Could not open voice chat input: {error:#}");
                    self.capture_error = Some("Не удалось открыть микрофон".into());
                    self.retry_at = Some(now + Duration::from_secs(2));
                }
            }
        }
        if let Some(capture) = &self.capture {
            for _ in 0..6 {
                let Ok((samples, captured)) = capture.incoming.try_recv() else {
                    break;
                };
                if captured.elapsed() > MAX_AGE {
                    continue;
                }
                self.sequence = self.sequence.wrapping_add(1);
                game.send_voice(
                    Frame {
                        sequence: self.sequence,
                        samples,
                    },
                    captured,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_packet_requires_exact_length_and_session() {
        let original = Frame {
            sequence: 91,
            samples: [42; FRAME_SAMPLES],
        };
        let packet = original.encode(17);
        assert!(packet.len() < 1170);
        assert!(Frame::decode(18, &packet).is_none());
        assert!(Frame::decode(17, &packet[..packet.len() - 1]).is_none());
        let decoded = Frame::decode(17, &packet).unwrap();
        assert_eq!(decoded.sequence, original.sequence);
        assert_eq!(decoded.samples, original.samples);
    }

    #[test]
    fn companding_keeps_speech_sign_and_level() {
        assert_eq!(decode_sample(encode_sample(0.0)), 0.0);
        for sample in [-1.0, -0.5, -0.1, -0.01, 0.01, 0.1, 0.5, 1.0] {
            let decoded = decode_sample(encode_sample(sample));
            assert!((decoded - sample).abs() <= sample.abs() * 0.05 + 0.0003);
        }
    }
}
