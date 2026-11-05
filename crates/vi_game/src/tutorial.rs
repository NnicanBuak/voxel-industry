//! First landing and the first quota. Persist the step, so reloading never restarts a lesson.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step { Descent, FindResource, Inspector, Shovel, Gather, Deliver, Rocket, Upgrade, Complete }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tutorial {
    pub step: Step,
    pub elapsed: f32,
}

impl Default for Tutorial {
    fn default() -> Self { Self { step: Step::Complete, elapsed: 0.0 } }
}

impl Tutorial {
    pub fn start() -> Self { Self { step: Step::Descent, ..Self::default() } }
    pub fn enter(&mut self, step: Step) { self.step = step; self.elapsed = 0.0; }
}
