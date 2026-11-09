//! Writes a recording while the game runs. Everything here is debug-build tooling: it never
//! feeds back into the simulation, so recording cannot change what is being recorded.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use glam::Vec3;
use vi_core::determinism::SIMULATION_RULES_VERSION;
use vi_render::Camera;

use super::format::*;
use super::metrics::{self, Metrics};
use super::store::{self, FrameStats, Summary};
use crate::game::{Game, SIM_HZ};
use crate::profiling::{percentiles, FrameCpu, SimTimings};
use crate::save::PendingSave;
use crate::sim_worker::{SimWorker, StateHashes, TickRequest, TickResult};

/// Ticks between state hashes: one per second of game time. Hashing walks every edited voxel,
/// so it is far too slow for each tick.
pub const HASH_INTERVAL_TICKS: u64 = SIM_HZ as u64;

/// Facts the game cannot see from `Game` alone.
pub struct StartContext {
    pub window: (u32, u32),
    pub system: BTreeMap<String, String>,
}

/// What `on_frame` needs from the window thread.
pub struct FrameInput<'a> {
    pub dt_ms: f32,
    pub camera: Camera,
    pub lmb: bool,
    pub rmb: bool,
    pub cpu: FrameCpu,
    /// Worker ticks that finished since the previous frame.
    pub sim_ticks: &'a [SimTimings],
    pub renderer: Option<&'a vi_render::VoxelRenderer>,
}

pub struct Recorder {
    pub name: String,
    pub mode: Mode,
    dir: PathBuf,
    out: BufWriter<File>,
    started: Instant,
    created_unix: u64,
    new_world: bool,
    rules_version: u32,
    git_commit: String,
    ticks: u64,
    frames: u64,
    hashes_written: u64,
    bytes: u64,
    pending_hashes: Vec<(u64, Receiver<StateHashes>)>,
    snapshot: Option<PendingSave>,
    snapshot_dir: PathBuf,
    next_hash_at: u64,
    frame_ms: Vec<f32>,
    last_flush: Instant,
    last_message: Option<String>,
    /// First write failure; recording stops there and the menu shows it.
    pub error: Option<String>,
}

impl Recorder {
    /// Starts recording `game` into `dir`. The worker must be running: commands and hashes are
    /// taken from it. A world that already ran gets a snapshot, a new one only its settings.
    pub fn start(game: &mut Game, mode: Mode, ctx: StartContext, dir: &Path) -> Result<Self> {
        anyhow::ensure!(game.recording_ready(), "the simulation is not running yet");
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let created_unix = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let name = store::new_name(created_unix, mode);
        let new_world = game.completed_ticks() == 0;
        let snapshot_dir = store::snapshot_dir(dir, &name);
        // Save first: it can release matter in transit, which changes the state the baseline hashes.
        let snapshot = if new_world { None } else { Some(game.begin_save(dir)?) };
        let baseline = game.request_sim_hashes()?;
        let header = Header {
            format: FORMAT_VERSION, mode, name: name.clone(), created_unix,
            game_version: env!("CARGO_PKG_VERSION").to_owned(), git_commit: env!("VI_GIT_COMMIT").to_owned(),
            debug_build: cfg!(debug_assertions), rules_version: SIMULATION_RULES_VERSION, sim_hz: SIM_HZ,
            config: game.config.clone(),
            graphics: serde_json::to_value(&game.graphics).context("serializing graphics settings")?,
            start: if new_world { Start::New } else {
                Start::Snapshot { file: format!("{name}{}/world.sav", store::SNAPSHOT_SUFFIX) }
            },
            window: [ctx.window.0, ctx.window.1], system: ctx.system, warmup: game.warmup.clone(),
        };
        let file = File::create(store::recording_path(dir, &name)).context("creating the recording file")?;
        let mut recorder = Self {
            name, mode, dir: dir.to_owned(), out: BufWriter::new(file), started: Instant::now(), created_unix,
            new_world, rules_version: SIMULATION_RULES_VERSION, git_commit: header.git_commit.clone(),
            ticks: 0, frames: 0, hashes_written: 0, bytes: 0,
            pending_hashes: vec![(0, baseline)], snapshot, snapshot_dir, next_hash_at: HASH_INTERVAL_TICKS,
            frame_ms: Vec::new(), last_flush: Instant::now(), last_message: None, error: None,
        };
        recorder.write(&Line::Header(Box::new(header)));
        recorder.flush();
        match recorder.error.take() {
            Some(error) => anyhow::bail!(error),
            None => Ok(recorder),
        }
    }

    pub fn elapsed_s(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn write(&mut self, line: &Line) {
        if self.error.is_some() { return; }
        let result = serde_json::to_vec(line).map_err(anyhow::Error::from).and_then(|mut bytes| {
            bytes.push(b'\n');
            self.bytes += bytes.len() as u64;
            self.out.write_all(&bytes).map_err(Into::into)
        });
        if let Err(error) = result {
            log::error!("recording stopped: {error:#}");
            self.error = Some(format!("{error:#}"));
        }
    }

    fn flush(&mut self) {
        if let Err(error) = self.out.flush() {
            self.error.get_or_insert(format!("{error:#}"));
        }
        self.last_flush = Instant::now();
    }

    /// Called with every request just before it goes to the worker.
    pub fn on_tick(&mut self, request: &TickRequest) {
        self.ticks += 1;
        let line = Line::Tick { n: self.ticks, cmd: Box::new(TickCommand::from_request(request)) };
        self.write(&line);
    }

    /// Called right after the request was submitted: a hash asked now follows that tick in the
    /// worker's queue, so it describes the state after tick `n`.
    pub fn after_submit(&mut self, worker: &mut SimWorker) {
        if self.ticks < self.next_hash_at { return; }
        self.next_hash_at = self.ticks + HASH_INTERVAL_TICKS;
        match worker.request_state_hashes() {
            Ok(receiver) => self.pending_hashes.push((self.ticks, receiver)),
            Err(error) => log::warn!("recording: no state hash: {error:#}"),
        }
    }

    /// Called with each finished worker tick, before the game consumes it.
    pub fn on_result(&mut self, result: &TickResult) {
        if self.mode != Mode::World { return; }
        let n = self.ticks;
        let s = &result.stats;
        let mut v = BTreeMap::new();
        for (key, value) in [
            ("tick_id", result.tick.0 as f64), ("tick_ms", f64::from(result.tick_ms)),
            ("chunk_updates", result.updates.len() as f64),
            ("active_chunks", s.active_chunks as f64), ("active_bricks", s.active_bricks as f64),
            ("processed_bricks", s.processed_bricks as f64), ("deferred_bricks", s.deferred_bricks as f64),
            ("frozen_bricks", s.frozen_bricks as f64), ("budget_exhausted", f64::from(u8::from(s.budget_exhausted))),
            ("granular_moves", s.moves as f64), ("flights", result.flights.len() as f64),
            ("fragments", result.fragments.len() as f64), ("grains", result.grains as f64),
            ("machines", result.machines.count() as f64),
            ("machines_processed", result.machines.stats.processed as f64),
            ("machines_deferred", result.machines.stats.deferred as f64),
            ("blasts", result.tools.blast_events.len() as f64),
        ] {
            v.insert(key.to_owned(), value);
        }
        self.write(&Line::Event(EventRecord { n, kind: "sim".into(), v, text: None }));
        if result.tools.message != self.last_message {
            self.last_message = result.tools.message.clone();
            if let Some(text) = &self.last_message {
                self.write(&Line::Event(EventRecord { n, kind: "message".into(), v: BTreeMap::new(), text: Some(text.clone()) }));
            }
        }
    }

    pub fn on_frame(&mut self, game: &Game, input: FrameInput) {
        let mut m: Metrics = BTreeMap::new();
        metrics::add_cpu(&mut m, &input.cpu);
        metrics::add_sim(&mut m, input.sim_ticks);
        if let Some(renderer) = input.renderer {
            metrics::add_renderer(&mut m, renderer, self.mode == Mode::Render);
        }
        let frame = frame_record(game, self.frames, self.elapsed_s(), self.ticks, input.dt_ms, &input.camera, input.lmb, input.rmb, m);
        self.frames += 1;
        self.frame_ms.push(input.dt_ms);
        self.write(&Line::Frame(Box::new(frame)));
        self.poll();
    }

    /// Writes finished hashes and the snapshot; flushes about once a second.
    pub fn poll(&mut self) {
        while let Some((n, receiver)) = self.pending_hashes.first() {
            let n = *n;
            match receiver.try_recv() {
                Ok(hashes) => {
                    self.pending_hashes.remove(0);
                    self.hashes_written += 1;
                    self.write(&Line::Hash { n, hashes: HashRecord::new(&hashes) });
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => { self.pending_hashes.remove(0); }
            }
        }
        if let Some(pending) = self.snapshot.take() {
            match pending.try_finish() {
                Ok(Ok((_, header, state))) => {
                    if let Err(error) = crate::save::write(&self.snapshot_dir, &header, &state) {
                        self.error.get_or_insert(format!("snapshot: {error:#}"));
                    }
                }
                Ok(Err(still_waiting)) => self.snapshot = Some(still_waiting),
                Err(error) => { self.error.get_or_insert(format!("snapshot: {error:#}")); }
            }
        }
        if self.last_flush.elapsed() > Duration::from_secs(1) {
            self.flush();
        }
    }

    /// Stops recording: waits for the pending hashes and snapshot, writes the closing line and
    /// the summary. Returns the summary, or the first error that occurred while recording.
    pub fn finish(mut self, worker: Option<&mut SimWorker>) -> Result<Summary> {
        if let Some(worker) = worker {
            if self.ticks > 0 && self.pending_hashes.last().map(|(n, _)| *n) != Some(self.ticks) {
                if let Ok(receiver) = worker.request_state_hashes() {
                    self.pending_hashes.push((self.ticks, receiver));
                }
            }
        }
        let deadline = Instant::now() + Duration::from_secs(20);
        while (!self.pending_hashes.is_empty() || self.snapshot.is_some()) && Instant::now() < deadline {
            self.poll();
            std::thread::sleep(Duration::from_millis(5));
        }
        let duration_s = self.elapsed_s();
        self.write(&Line::End { ticks: self.ticks, frames: self.frames, duration_s });
        self.flush();
        if let Some(error) = self.error.take() {
            anyhow::bail!("recording {} is incomplete: {error}", self.name);
        }
        let p = percentiles(self.frame_ms.iter().copied());
        let summary = Summary {
            name: self.name.clone(), mode: self.mode, created_unix: self.created_unix, duration_s,
            ticks: self.ticks, frames: self.frames, hashes: self.hashes_written, new_world: self.new_world,
            rules_version: self.rules_version, git_commit: self.git_commit.clone(),
            frame_ms: FrameStats { p50: p.p50, p95: p.p95, p99: p.p99, max: p.max }, complete: true,
        };
        std::fs::write(store::summary_path(&self.dir, &self.name), serde_json::to_vec_pretty(&summary)?)
            .context("writing the summary")?;
        Ok(summary)
    }
}

/// Camera yaw and pitch in the local tangent frame, degrees (as the Alt+F3 camera panel shows).
fn yaw_pitch(camera: &Camera) -> (f32, f32) {
    let frame = crate::scene::SurfaceFrame::at(camera.up);
    let forward = camera.forward.normalize_or_zero();
    let yaw = forward.dot(frame.east).atan2(forward.dot(frame.north)).to_degrees().rem_euclid(360.0);
    let pitch = forward.dot(frame.up).clamp(-1.0, 1.0).asin().to_degrees();
    (yaw, pitch)
}

/// Camera height over the generated surface in metres; negative underground.
pub fn altitude_m(game: &Game, position: Vec3) -> f32 {
    let offset = position - game.world.center();
    let radius = offset.length();
    if radius < 1e-3 { return 0.0; }
    (radius - game.world.generator().surface_radius(offset / radius)) * vi_core::units::WORLD_VOXEL_SIZE_M
}

#[allow(clippy::too_many_arguments)]
pub fn frame_record(game: &Game, i: u64, t_s: f64, tick: u64, dt_ms: f32, camera: &Camera, lmb: bool, rmb: bool, m: Metrics) -> FrameRecord {
    let (yaw_deg, pitch_deg) = yaw_pitch(camera);
    FrameRecord {
        i, t_s, tick, frame_ms: dt_ms, pos: camera.position, fwd: camera.forward, up: camera.up, fov_y: camera.fov_y,
        yaw_deg, pitch_deg, feet: game.player.feet, alt_m: altitude_m(game, camera.position),
        noclip: game.player.noclip, grounded: game.player.grounded, tool: game.tools.tool, lmb, rmb, m,
    }
}
