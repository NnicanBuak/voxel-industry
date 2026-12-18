//! Primitives for a reproducible simulation: tick identity, canonical command order, event
//! seeds and a state hash that does not depend on memory layout or iteration order.
//!
//! Nothing here reads a clock. Game time is the tick counter; wall-clock time is allowed only
//! in profiling counters.
//!
//! Rules for authoritative code, the new-object checklist and the source lint are in
//! `docs/determinism.md`.

use std::cmp::Ordering;

/// Version of the rules that decide how a tick evolves the world. Bump it whenever a change
/// alters the state reached from the same start and the same commands; saves record it so an
/// old file is never replayed under different rules without a migration.
pub const SIMULATION_RULES_VERSION: u32 = 10;

/// Shared-world network rules: one canonical tick applies all actors' commands,
/// including production counters, meteor deposits and hand-tool recovery/ejection.
pub const NETWORK_SIMULATION_RULES_VERSION: u32 = 12;

/// Authoritative world and machine rate, ticks per second.
pub const TICKS_PER_SECOND: u32 = 30;
/// Player physics steps inside one tick; each lasts `1 / (TICKS_PER_SECOND * PHYSICS_SUBSTEPS)` s.
pub const PHYSICS_SUBSTEPS: u32 = 2;

/// Index of an authoritative simulation tick; tick 0 is the state before any tick ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TickId(pub u64);

impl TickId {
    pub const ZERO: Self = Self(0);

    pub fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Game time at the start of this tick, seconds.
    pub fn seconds(self) -> f64 {
        self.0 as f64 / TICKS_PER_SECOND as f64
    }
}

/// Resolution phases of one tick, in execution order. The order is part of the rules version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Phase {
    Commands = 0,
    Player = 1,
    Tools = 2,
    Machines = 3,
    World = 4,
    Granular = 5,
    Debris = 6,
    Moon = 7,
}

/// Total order for competing world changes: `(tick, phase, priority, actor, command, voxel)`.
/// Two distinct changes never compare equal because `command` is unique per actor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CommandKey {
    pub tick: TickId,
    pub phase: Phase,
    /// Lower value wins a conflict.
    pub priority: u8,
    pub actor: u32,
    pub command: u64,
    pub voxel: [i32; 3],
}

impl CommandKey {
    fn sort_key(&self) -> (TickId, u8, u8, u32, u64, [i32; 3]) {
        (self.tick, self.phase as u8, self.priority, self.actor, self.command, self.voxel)
    }
}

impl PartialOrd for CommandKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CommandKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

/// SplitMix64 finalizer: a bijection with full avalanche.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Seed of one random event. It depends only on its arguments, never on how many numbers some
/// other event drew earlier, so skipped or reordered events cannot shift later ones.
pub fn event_seed(world_seed: u64, tick: TickId, stream: u32, event: u64) -> u64 {
    let a = mix64(world_seed ^ 0x9E37_79B9_7F4A_7C15);
    let b = mix64(a ^ tick.0);
    let c = mix64(b ^ ((stream as u64) << 32 | 0x5851_F42D));
    mix64(c ^ event)
}

/// Small counter-free generator seeded by [`event_seed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventRng(u64);

impl EventRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn for_event(world_seed: u64, tick: TickId, stream: u32, event: u64) -> Self {
        Self(event_seed(world_seed, tick, stream, event))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.0)
    }

    /// Uniform in [0, 1) with 24 significant bits, exactly representable in `f32`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Streaming 64-bit hash of authoritative state. Values are absorbed in call order, so callers
/// must feed collections in a canonical order (sorted keys, indices, ids).
#[derive(Clone, Debug)]
pub struct StateHasher {
    state: u64,
    length: u64,
}

impl Default for StateHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl StateHasher {
    pub fn new() -> Self {
        Self { state: 0x243F_6A88_85A3_08D3, length: 0 }
    }

    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        self.state = mix64(self.state.rotate_left(23) ^ value ^ self.length);
        self.length += 1;
    }

    pub fn write_u8(&mut self, value: u8) {
        self.write_u64(value as u64);
    }

    pub fn write_u32(&mut self, value: u32) {
        self.write_u64(value as u64);
    }

    pub fn write_i32(&mut self, value: i32) {
        self.write_u64(value as u32 as u64);
    }

    pub fn write_bool(&mut self, value: bool) {
        self.write_u64(value as u64);
    }

    /// Exact bit pattern; every NaN hashes alike and `-0.0` differs from `0.0` on purpose,
    /// since a different sign bit is a different state.
    pub fn write_f32(&mut self, value: f32) {
        self.write_u64(if value.is_nan() { 0x7FC0_0000 } else { value.to_bits() as u64 });
    }

    pub fn write_f64(&mut self, value: f64) {
        self.write_u64(if value.is_nan() { 0x7FF8_0000_0000_0000 } else { value.to_bits() });
    }

    pub fn write_f32s(&mut self, values: &[f32]) {
        for &v in values {
            self.write_f32(v);
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let mut words = bytes.chunks_exact(8);
        for word in &mut words {
            self.write_u64(u64::from_le_bytes(word.try_into().expect("eight bytes")));
        }
        let tail = words.remainder();
        if !tail.is_empty() {
            let mut last = [0u8; 8];
            last[..tail.len()].copy_from_slice(tail);
            self.write_u64(u64::from_le_bytes(last));
        }
    }

    pub fn finish(&self) -> u64 {
        mix64(self.state ^ self.length.rotate_left(32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_keys_order_by_tick_phase_priority_actor_command_voxel() {
        let key = |tick, phase, priority, actor, command, voxel| CommandKey {
            tick: TickId(tick), phase, priority, actor, command, voxel,
        };
        let mut keys = vec![
            key(2, Phase::Commands, 0, 0, 0, [0, 0, 0]),
            key(1, Phase::Machines, 0, 0, 0, [0, 0, 0]),
            key(1, Phase::Tools, 1, 0, 0, [0, 0, 0]),
            key(1, Phase::Tools, 0, 7, 0, [0, 0, 0]),
            key(1, Phase::Tools, 0, 3, 9, [0, 0, 1]),
            key(1, Phase::Tools, 0, 3, 9, [0, 0, 0]),
        ];
        keys.sort();
        let order: Vec<_> = keys.iter().map(|k| (k.tick.0, k.phase, k.priority, k.actor, k.voxel)).collect();
        assert_eq!(order, vec![
            (1, Phase::Tools, 0, 3, [0, 0, 0]),
            (1, Phase::Tools, 0, 3, [0, 0, 1]),
            (1, Phase::Tools, 0, 7, [0, 0, 0]),
            (1, Phase::Tools, 1, 0, [0, 0, 0]),
            (1, Phase::Machines, 0, 0, [0, 0, 0]),
            (2, Phase::Commands, 0, 0, [0, 0, 0]),
        ]);
    }

    #[test]
    fn event_seeds_are_independent_of_each_other() {
        let a = event_seed(7, TickId(10), 1, 0);
        assert_eq!(a, event_seed(7, TickId(10), 1, 0));
        for other in [event_seed(8, TickId(10), 1, 0), event_seed(7, TickId(11), 1, 0),
            event_seed(7, TickId(10), 2, 0), event_seed(7, TickId(10), 1, 1)] {
            assert_ne!(a, other);
        }
        let mut rng = EventRng::for_event(7, TickId(10), 1, 0);
        for _ in 0..1000 {
            let u = rng.unit();
            assert!((0.0..1.0).contains(&u));
        }
    }

    #[test]
    fn hash_depends_on_value_order_and_length() {
        let hash = |values: &[u64]| {
            let mut h = StateHasher::new();
            values.iter().for_each(|&v| h.write_u64(v));
            h.finish()
        };
        assert_eq!(hash(&[1, 2, 3]), hash(&[1, 2, 3]));
        assert_ne!(hash(&[1, 2, 3]), hash(&[3, 2, 1]));
        assert_ne!(hash(&[1, 2, 0]), hash(&[1, 2]));
        assert_ne!(hash(&[]), hash(&[0]));
        let mut a = StateHasher::new();
        a.write_bytes(b"abcdefghi");
        let mut b = StateHasher::new();
        b.write_bytes(b"abcdefghj");
        assert_ne!(a.finish(), b.finish());
        let mut z = StateHasher::new();
        z.write_f32(0.0);
        let mut n = StateHasher::new();
        n.write_f32(-0.0);
        assert_ne!(z.finish(), n.finish());
    }
}
