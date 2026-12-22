//! Tick barrier for a fixed roster agreed by all players before the game starts.

use std::collections::{BTreeMap, BTreeSet};

use crate::determinism::TickId;

pub const MAX_PLAYERS: usize = 4;

const FUTURE_TICKS: u64 = 120;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input<C> {
    /// Hash of the simulation immediately before this tick.
    pub previous_hash: u64,
    /// Commands in the sender's sequence order. An empty vector is a valid input.
    pub commands: Vec<C>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    UnknownActor(u32),
    AheadOfWindow(TickId),
    ConflictingInput {
        tick: TickId,
        actor: u32,
    },
    Desync {
        tick: TickId,
        actor: u32,
        local: u64,
        remote: u64,
    },
}

pub struct Lockstep<C> {
    roster: BTreeSet<u32>,
    next: TickId,
    pending: BTreeMap<TickId, BTreeMap<u32, Input<C>>>,
    fault: Option<Fault>,
}

impl<C: PartialEq> Lockstep<C> {
    pub fn new(actors: impl IntoIterator<Item = u32>, completed: TickId) -> Option<Self> {
        let roster: BTreeSet<_> = actors.into_iter().collect();
        (1..=MAX_PLAYERS).contains(&roster.len()).then(|| Self {
            roster,
            next: completed.next(),
            pending: BTreeMap::new(),
            fault: None,
        })
    }

    pub fn next_tick(&self) -> TickId {
        self.next
    }

    /// The session authority can shrink the roster at a round boundary. Actor
    /// IDs are stable; retired actors cannot be reinserted into this barrier.
    /// No pending command or latched fault from the retired actor survives.
    pub fn retire_actor(&mut self, actor: u32) -> bool {
        if self.roster.len() <= 1 || !self.roster.remove(&actor) {
            return false;
        }
        for inputs in self.pending.values_mut() {
            inputs.remove(&actor);
        }
        if matches!(&self.fault, Some(Fault::ConflictingInput { actor: faulty, .. } |
                                      Fault::Desync { actor: faulty, .. }) if *faulty == actor) {
            self.fault = None;
        }
        true
    }

    pub fn missing_actors(&self) -> Vec<u32> {
        let inputs = self.pending.get(&self.next);
        self.roster.iter().copied().filter(|actor| !inputs.is_some_and(|inputs| inputs.contains_key(actor))).collect()
    }

    /// Inputs already received for a future round are immutable and may be
    /// used in the local forecast before the complete roster is ready.
    pub fn inputs_at(&self, tick: TickId) -> Option<&BTreeMap<u32,Input<C>>> { self.pending.get(&tick) }

    /// The caller resolves the actor from the authenticated transport identity.
    pub fn submit(&mut self, tick: TickId, actor: u32, input: Input<C>) -> Result<(), Fault> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if !self.roster.contains(&actor) {
            return Err(Fault::UnknownActor(actor));
        }
        if tick < self.next {
            return Ok(());
        }
        if tick.0 - self.next.0 > FUTURE_TICKS {
            return Err(Fault::AheadOfWindow(tick));
        }
        let inputs = self.pending.entry(tick).or_default();
        if let Some(previous) = inputs.get(&actor) {
            if previous == &input {
                return Ok(());
            }
            let fault = Fault::ConflictingInput { tick, actor };
            self.fault = Some(fault.clone());
            return Err(fault);
        }
        inputs.insert(actor, input);
        Ok(())
    }

    /// Call once per simulation step with the local hash for the previous completed tick.
    /// Returned inputs are sorted by actor; the simulation still resolves edits by CommandKey.
    pub fn take_ready(
        &mut self,
        local_hash: u64,
    ) -> Result<Option<BTreeMap<u32, Input<C>>>, Fault> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        let Some(inputs) = self.pending.get(&self.next) else {
            return Ok(None);
        };
        if let Some((&actor, input)) = inputs
            .iter()
            .find(|(_, input)| input.previous_hash != local_hash)
        {
            let fault = Fault::Desync {
                tick: TickId(self.next.0 - 1),
                actor,
                local: local_hash,
                remote: input.previous_hash,
            };
            self.fault = Some(fault.clone());
            return Err(fault);
        }
        if inputs.len() != self.roster.len() {
            return Ok(None);
        }
        let ready = self.pending.remove(&self.next);
        self.next = self.next.next();
        Ok(ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(hash: u64, command: u8) -> Input<u8> {
        Input {
            previous_hash: hash,
            commands: vec![command],
        }
    }

    #[test]
    fn solo_lobby_advances_without_remote_input() {
        assert!(Lockstep::<u8>::new([], TickId::ZERO).is_none());
        let mut solo = Lockstep::new([0], TickId::ZERO).unwrap();
        assert_eq!(solo.take_ready(10), Ok(None));
        solo.submit(TickId(1), 0, input(10, 7)).unwrap();
        let ready = solo.take_ready(10).unwrap().unwrap();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[&0].commands, vec![7]);
        assert_eq!(solo.next_tick(), TickId(2));
    }

    #[test]
    fn four_players_fill_the_tick_and_a_fifth_cannot_submit() {
        assert!(Lockstep::<u8>::new(1..=5, TickId::ZERO).is_none());
        let mut peer = Lockstep::new(1..=4, TickId::ZERO).unwrap();
        for actor in 1..=3 {
            peer.submit(TickId(1), actor, input(10, 0)).unwrap();
        }
        assert_eq!(
            peer.submit(TickId(1), 5, input(10, 0)),
            Err(Fault::UnknownActor(5))
        );
        assert_eq!(peer.take_ready(10), Ok(None));
        peer.submit(TickId(1), 4, input(10, 0)).unwrap();
        assert_eq!(peer.take_ready(10).unwrap().unwrap().len(), MAX_PLAYERS);
    }

    #[test]
    fn peers_wait_and_take_identical_inputs_despite_reordering_and_duplicates() {
        let mut a = Lockstep::new([2, 1], TickId::ZERO).unwrap();
        let mut b = Lockstep::new([1, 2], TickId::ZERO).unwrap();
        a.submit(TickId(2), 1, input(11, 3)).unwrap();
        a.submit(TickId(1), 2, input(10, 2)).unwrap();
        assert_eq!(a.take_ready(10), Ok(None));
        a.submit(TickId(1), 2, input(10, 2)).unwrap();
        a.submit(TickId(1), 1, input(10, 1)).unwrap();
        b.submit(TickId(1), 1, input(10, 1)).unwrap();
        b.submit(TickId(1), 2, input(10, 2)).unwrap();
        let first = a.take_ready(10).unwrap().unwrap();
        assert_eq!(Some(first.clone()), b.take_ready(10).unwrap());
        assert_eq!(first.into_keys().collect::<Vec<_>>(), [1, 2]);
        a.submit(TickId(1), 2, input(10, 2)).unwrap();
        assert_eq!(a.take_ready(11), Ok(None));
        a.submit(TickId(2), 2, input(11, 4)).unwrap();
        assert!(a.take_ready(11).unwrap().is_some());
        assert_eq!(a.next_tick(), TickId(3));
    }

    #[test]
    fn mismatch_reports_divergent_state_and_stops() {
        let mut peer = Lockstep::new([1, 2], TickId(8)).unwrap();
        peer.submit(TickId(9), 2, input(33, 1)).unwrap();
        let fault = Fault::Desync {
            tick: TickId(8),
            actor: 2,
            local: 32,
            remote: 33,
        };
        assert_eq!(peer.take_ready(32), Err(fault.clone()));
        assert_eq!(peer.take_ready(33), Err(fault));
        assert_eq!(peer.next_tick(), TickId(9));
    }

    #[test]
    fn authority_can_retire_divergent_or_missing_actor_without_renumbering() {
        let mut host = Lockstep::new([0, 1, 2, 3], TickId(8)).unwrap();
        host.submit(TickId(9), 0, input(32, 4)).unwrap();
        host.submit(TickId(9), 1, input(33, 1)).unwrap();
        host.submit(TickId(9), 3, input(32, 9)).unwrap();
        host.submit(TickId(10), 1, input(34, 1)).unwrap();
        assert_eq!(host.missing_actors(), vec![2]);
        assert!(matches!(host.take_ready(32), Err(Fault::Desync { actor: 1, .. })));
        assert!(host.retire_actor(1));
        assert!(host.retire_actor(2));
        let batch = host.take_ready(32).unwrap().unwrap();
        assert_eq!(batch.into_keys().collect::<Vec<_>>(), vec![0, 3]);
        assert_eq!(host.submit(TickId(10), 1, input(34, 1)), Err(Fault::UnknownActor(1)));
        assert_eq!(host.missing_actors(), vec![0, 3]);
        assert!(host.retire_actor(3));
        assert!(!host.retire_actor(0));
    }

    #[test]
    fn competing_inputs_for_one_actor_and_tick_stop_the_session() {
        let mut peer = Lockstep::new([1, 2], TickId::ZERO).unwrap();
        peer.submit(TickId(1), 1, input(10, 0)).unwrap();
        let fault = Fault::ConflictingInput {
            tick: TickId(1),
            actor: 1,
        };
        assert_eq!(peer.submit(TickId(1), 1, input(10, 1)), Err(fault.clone()));
        assert_eq!(peer.take_ready(10), Err(fault));
    }
}
