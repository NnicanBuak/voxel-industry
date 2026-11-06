//! Lifecycle of the ray tracing renderer inside [`crate::VoxelRenderer`]: created on first use,
//! gated by the startup self-test, fed with world changes, falling back to the DDA when anything fails.

use std::sync::mpsc::{Receiver, TryRecvError};

use super::caps::{self, SelfTest};
use super::{RtBuildStats, RtFrame, RtScene, RtStats};

/// Which tracer draws the voxel world.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RenderMode {
    /// Software hierarchical DDA in the fragment shader; runs on any GPU.
    #[default]
    Standard,
    /// Diagnostic: the DDA fills the same G-buffer as [`RenderMode::Rt`] and the later passes are
    /// shared, so the two tracers differ in the trace and shadow stages only.
    /// Needs a device with ray query for the shared diagnostic pipeline.
    Dda,
    /// Hardware ray tracing: G-buffer, shadows and lighting passes over a BLAS/TLAS of the chunks.
    /// Needs ray query support; falls back to [`RenderMode::Standard`] until the self-test passes.
    /// Uses the same resident LOD and procedural far field as the software path.
    Rt,
}

impl std::str::FromStr for RenderMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "standard" => Ok(Self::Standard),
            "dda" => Ok(Self::Dda),
            "rt" => Ok(Self::Rt),
            _ => anyhow::bail!("unknown render mode '{value}' (standard, dda, rt)"),
        }
    }
}

enum Phase {
    Testing(Receiver<Result<SelfTest, String>>),
    Passed(SelfTest),
    Failed(String),
}

/// Resources that exist only while the RT path is in use.
pub struct RtRuntime {
    pub scene: RtScene,
    software: bool,
    pub frame: Option<RtFrame>,
    pub build: RtBuildStats,
    phase: Phase,
}

pub enum RtSlot {
    /// Never requested.
    Idle,
    /// Requested, but the device cannot do it.
    Unavailable(String),
    Running(Box<RtRuntime>),
}

/// Snapshot for the debug screen and benchmark reports.
#[derive(Clone, Debug)]
pub struct RtStatus {
    pub requested: bool,
    /// The RT passes drew the last frame.
    pub active: bool,
    /// Human-readable state: testing, ready, the reason for a fallback.
    pub state: String,
    pub self_test_ms: Option<f32>,
    pub stats: RtStats,
    pub build: RtBuildStats,
    pub gbuffer_bytes: u64,
}

impl RtSlot {
    /// Starts the runtime on `device`, which must have been created with ray query for it to run.
    pub fn start(
        device: &wgpu::Device, queue: &wgpu::Queue, regions_per_axis: u32, split: u32,
        registry: Option<std::sync::Arc<crate::ShaderCache>>,
    ) -> Self {
        let regions = regions_per_axis.saturating_pow(3);
        if let Err(reason) = caps::check_device(device, regions) {
            log::warn!("ray tracing unavailable: {reason}");
            return Self::Unavailable(reason);
        }
        let phase = match registry.as_ref().and_then(|registry| registry.rt_self_test.get()) {
            Some(Ok(test)) => Phase::Passed(test.clone()),
            Some(Err(reason)) => return Self::Unavailable(reason.clone()),
            None => {
                log::info!("ray tracing: running the startup self-test");
                Phase::Testing(caps::spawn_self_test(device.clone(), queue.clone(), registry))
            }
        };
        Self::Running(Box::new(RtRuntime {
            scene: RtScene::new_candidates(device, regions_per_axis, split),
            frame: None,
            build: RtBuildStats::default(),
            software: false,
            phase,
        }))
    }

    /// The DDA comparison uses the shared bindings with an empty TLAS.
    pub fn start_dda(device: &wgpu::Device, queue: &wgpu::Queue, regions_per_axis: u32) -> Self {
        if let Err(reason) = caps::check_device(device, 0) {
            return Self::Unavailable(reason);
        }
        let scene = RtScene::new(device, regions_per_axis, 1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("DDA empty TLAS"),
        });
        encoder.build_acceleration_structures(std::iter::empty(), Some(scene.tlas()));
        queue.submit([encoder.finish()]);
        Self::Running(Box::new(RtRuntime {
            scene,
            frame: None,
            build: RtBuildStats::default(),
            phase: Phase::Passed(caps::SelfTest { ms: 0.0 }),
            software: true,
        }))
    }

    pub fn runtime(&self) -> Option<&RtRuntime> {
        match self {
            Self::Running(rt) => Some(rt),
            _ => None,
        }
    }

    pub fn runtime_mut(&mut self) -> Option<&mut RtRuntime> {
        match self {
            Self::Running(rt) => Some(rt),
            _ => None,
        }
    }

    /// The RT path cannot run: the device lacks support or the self-test failed.
    pub fn failed(&self) -> bool {
        match self {
            Self::Idle => false,
            Self::Unavailable(_) => true,
            Self::Running(rt) => matches!(rt.phase, Phase::Failed(_)),
        }
    }

    /// The self-test passed and every queued region is built.
    pub fn settled(&self) -> bool {
        self.runtime().is_some_and(|rt| matches!(rt.phase, Phase::Passed(_)) && rt.scene.stats().queued == 0)
    }

    /// The self-test passed and the TLAS holds geometry, so the RT passes may run.
    pub fn ready(&self) -> bool {
        self.runtime().is_some_and(|rt| matches!(rt.phase, Phase::Passed(_)) && (rt.software || rt.scene.ready()))
    }
}

impl RtRuntime {
    /// Moves the self-test forward; returns whether it has passed.
    pub fn poll(&mut self) -> bool {
        if let Phase::Testing(rx) = &self.phase {
            match rx.try_recv() {
                Ok(Ok(test)) => {
                    log::info!("ray tracing: self-test passed in {:.0} ms", test.ms);
                    self.phase = Phase::Passed(test);
                }
                Ok(Err(reason)) => {
                    log::warn!("ray tracing: self-test failed: {reason}");
                    self.phase = Phase::Failed(reason);
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    self.phase = Phase::Failed("the self-test thread ended without a result".into());
                }
            }
        }
        matches!(self.phase, Phase::Passed(_))
    }

    fn describe(&self) -> (String, Option<f32>) {
        match &self.phase {
            Phase::Testing(_) => ("self-test running".into(), None),
            Phase::Passed(test) if self.scene.stats().queued > 0 => {
                (format!("building {} regions", self.scene.stats().queued), Some(test.ms))
            }
            Phase::Passed(test) => ("ready".into(), Some(test.ms)),
            Phase::Failed(reason) => (format!("self-test failed: {reason}"), None),
        }
    }
}

impl RtSlot {
    pub fn status(&self, requested: bool, active: bool) -> RtStatus {
        match self {
            Self::Idle => RtStatus {
                requested,
                active,
                state: "off".into(),
                self_test_ms: None,
                stats: RtStats::default(),
                build: RtBuildStats::default(),
                gbuffer_bytes: 0,
            },
            Self::Unavailable(reason) => RtStatus {
                requested,
                active,
                state: format!("unavailable: {reason}"),
                self_test_ms: None,
                stats: RtStats::default(),
                build: RtBuildStats::default(),
                gbuffer_bytes: 0,
            },
            Self::Running(rt) => {
                let (state, self_test_ms) = rt.describe();
                RtStatus {
                    requested,
                    active,
                    state,
                    self_test_ms,
                    stats: rt.scene.stats(),
                    build: rt.build,
                    gbuffer_bytes: rt.frame.as_ref().map_or(0, RtFrame::bytes),
                }
            }
        }
    }
}
