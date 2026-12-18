//! Bounded client prediction/reconciliation independent of game state and transport.
//! A confirmed state never contains a speculative operation. The caller must
//! authenticate and validate grants before confirming them, and keep immutable
//! local proposals separate from the guesses stored here.

use std::collections::VecDeque;

use crate::determinism::TickId;

/// Eight shared 30 Hz world steps cover about 267 ms. An outage must not create
/// an unbounded speculative history or keep inventing world changes forever.
pub const MAX_PREDICTED_ROUNDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredictionFault {
    WindowFull,
    TickOverflow,
    OutOfOrder { expected: TickId, got: TickId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconcile {
    /// An already applied reliable grant was received again.
    Stale,
    /// Canonical input equals the simulated guess. No visual rollback needed.
    Matched,
    /// Canonical input differs: rebuilt the predicted branch from the confirmed
    /// state and applied the remaining (rebased) guesses in order.
    Corrected { replayed: usize },
    /// The client had no prediction for this grant.
    Unpredicted,
}

struct PredictedRound<C> {
    tick: TickId,
    guess: C,
}

/// One confirmed checkpoint and one disposable prediction branch; command memory
/// remains bounded. A matched grant still advances the independent checkpoint,
/// without replaying presentation or touching the already predicted branch.
///
/// The caller supplies an independent logical snapshot of all authoritative
/// state (no shared mutable fields) and a deterministic, side-effect-free step.
/// In the game the state must include exact voxels/archive edits, activity and
/// timers, actor inventories, machine/debris/meteor/moon state, and tick identity.
/// Sound, GPU deltas, network packets, saves, and irreversible UI effects must
/// not be emitted by speculative steps. Present only the disposable branch and
/// publish authoritative hashes/effects from the confirmed state.
pub struct PredictionWindow<S, C> {
    confirmed_tick: TickId,
    confirmed: S,
    predicted: S,
    pending: VecDeque<PredictedRound<C>>,
}

impl<S, C: PartialEq> PredictionWindow<S, C> {
    pub fn new(confirmed: S, tick: TickId, snapshot: impl FnOnce(&S) -> S) -> Self {
        let predicted = snapshot(&confirmed);
        Self { confirmed_tick: tick, confirmed, predicted, pending: VecDeque::new() }
    }

    pub fn confirmed_tick(&self) -> TickId { self.confirmed_tick }
    pub fn predicted_tick(&self) -> TickId {
        self.pending.back().map_or(self.confirmed_tick, |round| round.tick)
    }
    pub fn confirmed(&self) -> &S { &self.confirmed }
    pub fn predicted(&self) -> &S { &self.predicted }
    pub fn pending_len(&self) -> usize { self.pending.len() }
    pub fn can_predict(&self) -> bool {
        self.pending.len() < MAX_PREDICTED_ROUNDS && self.predicted_tick().0 < u64::MAX
    }

    /// Only the next consecutive unconfirmed tick can be predicted. Validation
    /// failures leave both state branches and the command log unchanged.
    pub fn predict(
        &mut self,
        tick: TickId,
        guess: C,
        apply: impl FnOnce(&mut S, &C),
    ) -> Result<(), PredictionFault> {
        if self.pending.len() >= MAX_PREDICTED_ROUNDS {
            return Err(PredictionFault::WindowFull);
        }
        let expected = next(self.predicted_tick())?;
        if tick != expected { return Err(PredictionFault::OutOfOrder { expected, got: tick }); }
        apply(&mut self.predicted, &guess);
        self.pending.push_back(PredictedRound { tick, guess });
        Ok(())
    }

    /// Apply one authenticated host grant. Stale and out-of-order grants do not
    /// alter state. A differing command, active roster or other canonical input
    /// restores the confirmed checkpoint and replays bounded guesses.
    ///
    /// `rebase_guess` may replace **guessed remote** data (e.g. neutralize a
    /// retired actor) using the restored state before each replayed step. Keep
    /// the local proposal's sequence and bytes immutable outside this window;
    /// rebasing never re-sends a proposal or decides the authoritative roster.
    pub fn confirm(
        &mut self,
        tick: TickId,
        authoritative: C,
        snapshot: impl FnOnce(&S) -> S,
        mut apply: impl FnMut(&mut S, &C),
        mut rebase_guess: impl FnMut(&S, &mut C),
    ) -> Result<Reconcile, PredictionFault> {
        if tick <= self.confirmed_tick { return Ok(Reconcile::Stale); }
        let expected = next(self.confirmed_tick)?;
        if tick != expected { return Err(PredictionFault::OutOfOrder { expected, got: tick }); }
        let completed = self.pending.pop_front();
        let matched = completed.as_ref().is_some_and(|round| {
            debug_assert_eq!(round.tick, tick);
            round.guess == authoritative
        });
        apply(&mut self.confirmed, &authoritative);
        self.confirmed_tick = tick;
        if matched {
            // The speculative branch already contains precisely this input.
            return Ok(Reconcile::Matched);
        }

        self.predicted = snapshot(&self.confirmed);
        for round in &mut self.pending {
            rebase_guess(&self.predicted, &mut round.guess);
            apply(&mut self.predicted, &round.guess);
        }
        if completed.is_some() {
            Ok(Reconcile::Corrected { replayed: self.pending.len() })
        } else {
            Ok(Reconcile::Unpredicted)
        }
    }

    /// Connection/epoch ended: throw away all speculative work and expose
    /// exactly the last confirmed state. Checkpoints/saves use confirmed().
    pub fn discard_pending(&mut self, snapshot: impl FnOnce(&S) -> S) -> usize {
        let count = self.pending.len();
        self.pending.clear();
        self.predicted = snapshot(&self.confirmed);
        count
    }
}

fn next(tick: TickId) -> Result<TickId, PredictionFault> {
    tick.0.checked_add(1).map(TickId).ok_or(PredictionFault::TickOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct World {
        total: i32,
        history: Vec<i32>,
        remote_active: bool,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Batch {
        /// Local action sequence remains identical through a rebase.
        local: i32,
        remote: i32,
        remote_active: bool,
    }

    fn step(world: &mut World, batch: &Batch) {
        world.remote_active = batch.remote_active;
        // Deliberately noncommutative, making replay order and duplicate
        // consumption visible in the final state.
        let amount = batch.local + if batch.remote_active { batch.remote } else { 0 };
        world.total = world.total * 3 + amount;
        world.history.push(amount);
    }
    fn guess(local: i32, remote: i32) -> Batch { Batch { local, remote, remote_active: true } }
    fn rebase(world: &World, batch: &mut Batch) {
        batch.remote_active = world.remote_active;
        if !world.remote_active { batch.remote = 0; }
    }
    fn begin() -> PredictionWindow<World, Batch> {
        PredictionWindow::new(World { remote_active: true, ..Default::default() }, TickId::ZERO, Clone::clone)
    }

    #[test]
    fn matching_grant_advances_checkpoint_without_replaying_display_branch() {
        let mut window = begin();
        window.predict(TickId(1), guess(2, 1), step).unwrap();
        window.predict(TickId(2), guess(5, 1), step).unwrap();
        assert_eq!(window.confirmed().history, []);
        assert_eq!(window.predicted().history, [3, 6]);
        let old_prediction = window.predicted().clone();
        assert_eq!(window.confirm(TickId(1), guess(2, 1), |_| panic!("matched grant rebuild"), step,
            |_, _| panic!("matched grant replay")), Ok(Reconcile::Matched));
        assert_eq!(window.confirmed().history, [3]);
        assert_eq!(window.predicted(), &old_prediction);
        assert_eq!(window.pending_len(), 1);
        assert_eq!(window.confirm(TickId(2), guess(5, 1), Clone::clone, step, rebase), Ok(Reconcile::Matched));
        assert_eq!(window.confirmed(), window.predicted());
    }

    #[test]
    fn mismatched_grant_restores_and_replays_guesses_with_canonical_roster() {
        let mut window = begin();
        for tick in 1..=3 {
            window.predict(TickId(tick), guess(tick as i32, 90), step).unwrap();
        }
        assert_eq!(window.predicted().history, [91, 92, 93]);
        let canonical = Batch { local: 1, remote: 0, remote_active: false };
        assert_eq!(window.confirm(TickId(1), canonical, Clone::clone, step, rebase),
            Ok(Reconcile::Corrected { replayed: 2 }));
        assert_eq!(window.confirmed().history, [1]);
        assert_eq!(window.predicted().history, [1, 2, 3]);
        assert_eq!(window.predicted().total, (1*3 + 2)*3 + 3);
        assert_eq!(window.confirmed_tick(), TickId(1));
        assert_eq!(window.predicted_tick(), TickId(3));
        for tick in 2..=3 {
            assert_eq!(window.confirm(TickId(tick), Batch { local: tick as i32, remote: 0, remote_active: false },
                Clone::clone, step, rebase), Ok(Reconcile::Matched));
        }
        assert_eq!(window.confirmed(), window.predicted());
    }

    #[test]
    fn bounded_out_of_order_stale_and_disconnect_leave_no_speculative_checkpoint() {
        let mut window = begin();
        assert_eq!(window.predict(TickId(2), guess(1, 0), step),
            Err(PredictionFault::OutOfOrder { expected: TickId(1), got: TickId(2) }));
        for tick in 1..=MAX_PREDICTED_ROUNDS as u64 {
            window.predict(TickId(tick), guess(tick as i32, 1), step).unwrap();
        }
        assert!(!window.can_predict());
        assert_eq!(window.predict(TickId(MAX_PREDICTED_ROUNDS as u64 + 1), guess(1, 1), step),
            Err(PredictionFault::WindowFull));
        let predicted = window.predicted().clone();
        assert_eq!(window.confirm(TickId(3), guess(3, 1), Clone::clone, step, rebase),
            Err(PredictionFault::OutOfOrder { expected: TickId(1), got: TickId(3) }));
        assert_eq!(window.predicted(), &predicted);
        window.confirm(TickId(1), guess(1, 1), Clone::clone, step, rebase).unwrap();
        assert_eq!(window.confirm(TickId(1), guess(123, 123), Clone::clone, step, rebase), Ok(Reconcile::Stale));
        assert_eq!(window.discard_pending(Clone::clone), MAX_PREDICTED_ROUNDS - 1);
        assert_eq!(window.confirmed(), window.predicted());
        assert_eq!(window.confirmed().history, [2]);
        assert_eq!(window.confirm(TickId(2), guess(2, 4), Clone::clone, step, rebase), Ok(Reconcile::Unpredicted));
        assert_eq!(window.predicted().history, [2, 6]);
    }

    #[test]
    fn tick_overflow_is_rejected_without_state_change() {
        let mut window = PredictionWindow::new(World::default(), TickId(u64::MAX), Clone::clone);
        assert!(!window.can_predict());
        assert_eq!(window.predict(TickId(0), guess(1, 0), step), Err(PredictionFault::TickOverflow));
        assert!(window.confirmed().history.is_empty());
        assert!(window.predicted().history.is_empty());
    }
}
