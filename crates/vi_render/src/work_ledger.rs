//! Work ledger of the CPU render preparation: what ran, what was pushed to a later sync and what
//! was thrown away, split by the reason the work existed. Plain counters (no allocation), reset
//! once per `VoxelRenderer::sync` and read by F3 and the recording metrics.

use vi_world::DirtyOrigin;

/// Why a unit of preparation work exists. The same region can have several reasons in one sync;
/// the strongest ([`WorkReason::priority`]) is the one that is charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkReason {
    /// A new region the camera (GPU feedback or lookahead) asked for.
    VisibleDemand,
    /// A voxel write applied directly to the render world.
    Edit,
    /// A simulation update from the worker (player edits arrive this way too).
    Simulation,
    /// A neighbour of a changed region whose surface sums depend on the shared face.
    FaceNeighbour,
    /// A far-tier region re-uploaded as exact.
    ResidencyPromotion,
    /// An exact region dropped to the far tier.
    ResidencyDemotion,
    /// Ray-tracing acceleration structure rebuild.
    Rt,
    /// Light field flood.
    Lighting,
}

pub const REASON_COUNT: usize = 8;

impl WorkReason {
    pub const ALL: [WorkReason; REASON_COUNT] = [
        Self::VisibleDemand, Self::Edit, Self::Simulation, Self::FaceNeighbour,
        Self::ResidencyPromotion, Self::ResidencyDemotion, Self::Rt, Self::Lighting,
    ];

    /// Stable name used in F3 and in metric keys (`work.<kind>.<name>`).
    pub fn name(self) -> &'static str {
        match self {
            Self::VisibleDemand => "visible-demand",
            Self::Edit => "edit",
            Self::Simulation => "simulation",
            Self::FaceNeighbour => "face-neighbour",
            Self::ResidencyPromotion => "residency-promotion",
            Self::ResidencyDemotion => "residency-demotion",
            Self::Rt => "rt",
            Self::Lighting => "lighting",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// Higher wins when one region has several reasons: data changes before derived work.
    fn priority(self) -> u8 {
        match self {
            Self::Edit => 7,
            Self::Simulation => 6,
            Self::ResidencyPromotion => 5,
            Self::VisibleDemand => 4,
            Self::FaceNeighbour => 3,
            Self::ResidencyDemotion => 2,
            Self::Rt | Self::Lighting => 1,
        }
    }

    /// The stronger of two reasons.
    pub fn stronger(self, other: Self) -> Self {
        if other.priority() > self.priority() { other } else { self }
    }

    /// Reason of a dirty chunk from its origin bits. Edits and simulation win over streaming.
    pub fn from_origin(origin: u8) -> Self {
        if origin & DirtyOrigin::EDIT != 0 { Self::Edit }
        else if origin & DirtyOrigin::SIM != 0 { Self::Simulation }
        else { Self::VisibleDemand }
    }
}

/// One counter per [`WorkReason`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReasonCounts(pub [u32; REASON_COUNT]);

impl ReasonCounts {
    pub fn add(&mut self, reason: WorkReason, n: u32) {
        let slot = &mut self.0[reason.index()];
        *slot = slot.saturating_add(n);
    }

    pub fn get(&self, reason: WorkReason) -> u32 {
        self.0[reason.index()]
    }

    pub fn total(&self) -> u32 {
        self.0.iter().fold(0u32, |a, &b| a.saturating_add(b))
    }
}

/// Executed, deferred (pushed to a later sync) and cancelled (obsolete before it finished) work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkLedger {
    pub executed: ReasonCounts,
    pub deferred: ReasonCounts,
    pub cancelled: ReasonCounts,
}

impl WorkLedger {
    pub fn executed(&mut self, reason: WorkReason, n: u32) { self.executed.add(reason, n); }
    pub fn deferred(&mut self, reason: WorkReason, n: u32) { self.deferred.add(reason, n); }
    pub fn cancelled(&mut self, reason: WorkReason, n: u32) { self.cancelled.add(reason, n); }
}

/// The same three counters for one stage of `VoxelRenderer::sync`, in the stage's own unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageWork {
    pub executed: u32,
    pub deferred: u32,
    pub cancelled: u32,
}

/// Per-stage work of the last sync. Units: feedback — region ids read back; stream — generator
/// jobs (executed = applied + restored + started, cancelled = stale results); light — flood
/// steps; flights — voxels in flight; mirror — regions merged / deferred / cancelled; rt —
/// regions rebuilt / queued.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageLedger {
    pub feedback: StageWork,
    pub stream: StageWork,
    pub light: StageWork,
    pub flights: StageWork,
    pub mirror: StageWork,
    pub rt: StageWork,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_bits_map_to_the_strongest_reason() {
        assert_eq!(WorkReason::from_origin(DirtyOrigin::STREAM), WorkReason::VisibleDemand);
        assert_eq!(WorkReason::from_origin(DirtyOrigin::SIM), WorkReason::Simulation);
        assert_eq!(WorkReason::from_origin(DirtyOrigin::SIM | DirtyOrigin::STREAM), WorkReason::Simulation);
        assert_eq!(WorkReason::from_origin(DirtyOrigin::EDIT | DirtyOrigin::SIM), WorkReason::Edit);
        assert_eq!(WorkReason::from_origin(0), WorkReason::VisibleDemand);
    }

    #[test]
    fn stronger_prefers_data_changes_over_derived_work() {
        assert_eq!(WorkReason::FaceNeighbour.stronger(WorkReason::Edit), WorkReason::Edit);
        assert_eq!(WorkReason::Edit.stronger(WorkReason::FaceNeighbour), WorkReason::Edit);
        assert_eq!(WorkReason::VisibleDemand.stronger(WorkReason::ResidencyPromotion), WorkReason::ResidencyPromotion);
        // Equal priority keeps the first.
        assert_eq!(WorkReason::Rt.stronger(WorkReason::Lighting), WorkReason::Rt);
    }

    #[test]
    fn names_are_unique_and_match_the_plan() {
        let names: Vec<_> = WorkReason::ALL.iter().map(|r| r.name()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), REASON_COUNT);
        assert!(names.contains(&"visible-demand") && names.contains(&"residency-demotion"));
        for (i, r) in WorkReason::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
        }
    }

    #[test]
    fn counters_add_and_total() {
        let mut ledger = WorkLedger::default();
        ledger.executed(WorkReason::Edit, 3);
        ledger.executed(WorkReason::Edit, 2);
        ledger.deferred(WorkReason::VisibleDemand, 7);
        ledger.cancelled(WorkReason::Simulation, 1);
        assert_eq!(ledger.executed.get(WorkReason::Edit), 5);
        assert_eq!(ledger.executed.total(), 5);
        assert_eq!(ledger.deferred.total(), 7);
        assert_eq!(ledger.cancelled.get(WorkReason::Simulation), 1);
        let mut saturated = ReasonCounts([u32::MAX; REASON_COUNT]);
        saturated.add(WorkReason::Rt, 1);
        assert_eq!(saturated.get(WorkReason::Rt), u32::MAX);
    }
}
