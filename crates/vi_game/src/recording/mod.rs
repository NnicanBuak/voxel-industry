//! Reproducible recordings of play sessions (debug builds): the F6 menu records, `--replay`
//! plays a recording back without a window and reports where the time went.
//! Format and workflow: `docs/recordings.md`.

pub mod cli;
pub mod format;
pub mod menu;
pub mod metrics;
pub mod recorder;
pub mod replay;
pub mod report;
pub mod stage_stats;
pub mod store;
pub mod synthetic;
pub mod window;
#[cfg(test)]
mod tests;

pub use format::Mode;
pub use recorder::{FrameInput, Recorder, StartContext};
