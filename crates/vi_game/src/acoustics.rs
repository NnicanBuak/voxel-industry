//! Listener-local acoustic probes. All geometry queries stay on the game thread.
use crate::game::Game;
use glam::Vec3;
use rodio::Source;
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};

/// Sample a bounded number of points, requiring a local cluster to reject isolated fragments.
fn acoustic_voxel_hit(
    world: &vi_world::VoxelWorld,
    origin: glam::Vec3,
    dir: glam::Vec3,
    reach: f32,
) -> Option<f32> {
    let step = 0.5_f32.max(reach / 512.0);
    let mut distance = step;
    while distance < reach {
        let cell = (origin + dir * distance).floor().as_ivec3();
        let occupied = |p| {
            world.in_bounds(p)
                && world.get(p) != vi_core::AIR
                && !world.materials().is_machine(world.get(p))
        };
        if occupied(cell)
            && [
                glam::IVec3::X,
                glam::IVec3::Y,
                glam::IVec3::Z,
                glam::IVec3::NEG_X,
                glam::IVec3::NEG_Y,
                glam::IVec3::NEG_Z,
            ]
            .iter()
            .filter(|&&offset| occupied(cell + offset))
            .take(2)
            .count()
                >= 2
        {
            return Some(distance);
        }
        distance += step;
    }
    None
}

#[cfg(test)]
mod acoustic_tests {
    use super::acoustic_voxel_hit;
    use glam::{IVec3, Vec3};
    use vi_world::test_util::small_world;

    #[test]
    fn isolated_voxel_is_ignored_but_clustered_wall_is_hit() {
        let mut world = small_world(32);
        let stone = world.materials().require("basalt").unwrap();
        let base = world.center().as_ivec3() + IVec3::new(0, 40, 0);
        for x in 0..20 {
            for y in -1..=1 {
                for z in -1..=1 {
                    world.set_quiet(base + IVec3::new(x, y, z), vi_core::AIR);
                }
            }
        }
        let target = base + IVec3::new(6, 0, 0);
        world.set_quiet(target, stone);
        let origin = base.as_vec3() + Vec3::splat(0.5);
        assert!(acoustic_voxel_hit(&world, origin, Vec3::X, 15.0).is_none());
        world.set_quiet(target + IVec3::Y, stone);
        world.set_quiet(target - IVec3::Y, stone);
        assert!(acoustic_voxel_hit(&world, origin, Vec3::X, 15.0).is_some());
    }
}
#[derive(Clone, Copy, Default)]
pub struct Room {
    pub delay: f32,
    pub wet: f32,
}

pub struct Path {
    pub bearing: [f32; 3],
    pub blocked: bool,
    pub gain: f32,
}

impl Default for Path {
    fn default() -> Self {
        Self {
            bearing: [0., 0., -1.],
            blocked: false,
            gain: 1.,
        }
    }
}

fn hit(game: &Game, eye: Vec3, dir: Vec3, reach: f32) -> Option<f32> {
    // The model collision proxies are oriented boxes, independent of render LOD.
    let voxel = acoustic_voxel_hit(&game.world, eye, dir, reach);
    game.machines
        .raycast_model(eye, dir, voxel.unwrap_or(reach))
        .map(|h| h.distance)
        .or(voxel)
}

pub fn path(game: &Game, position: Vec3) -> Path {
    let eye = game.player.eye(&game.world);
    let delta = position - eye;
    let distance = delta.length();
    if distance < 0.1 || !distance.is_finite() {
        return Path::default();
    }
    let scale = game.world.body().voxel_m();
    let dir = delta / distance;
    let forward = game.player.view_dir(&game.world);
    let up = game.player.up(&game.world);
    let right = forward.cross(up).normalize_or_zero();
    let reach = distance - 0.25 / scale;
    let blocked = reach > 0. && distance * scale < 100. && hit(game, eye, dir, reach).is_some();
    Path {
        bearing: [
            dir.dot(right),
            dir.dot(right.cross(forward)),
            -dir.dot(forward),
        ],
        blocked,
        gain: (if blocked { 0.38 } else { 1. }) / (1. + (distance * scale / 7.).powi(2)),
    }
}

pub fn probe(game: &Game) -> Room {
    let eye = game.player.eye(&game.world);
    let scale = game.world.body().voxel_m();
    let up = game.world.up_at(eye);
    let x = up.any_orthonormal_vector();
    let z = up.cross(x);
    let mut count = 0;
    let mut sum = 0.;
    for dir in [
        up,
        -up,
        x,
        -x,
        z,
        -z,
        (x + z).normalize(),
        (x - z).normalize(),
        (-x + z).normalize(),
        (-x - z).normalize(),
    ] {
        if let Some(distance) = hit(game, eye, dir, 20. / scale) {
            count += 1;
            sum += distance * scale;
        }
    }
    if count < 3 {
        return Room::default();
    }
    Room {
        delay: (2. * sum / (343. * count as f32)).clamp(0.013, 0.118),
        wet: (count - 2) as f32 * 0.034,
    }
}

/// Persistent mono low-pass and two damped, unequal reflection paths.
#[derive(Default)]
pub struct Filter {
    history: Vec<f32>,
    cursor: usize,
    low: f32,
    damping: f32,
    mix: f32,
    wet: f32,
}

impl Filter {
    pub fn process(&mut self, samples: &mut [f32], rate: u32, blocked: bool, room: Room) {
        let size = (rate / 4).max(4) as usize;
        self.history.resize(size, 0.);
        self.cursor %= size;
        let tap = ((room.delay * rate as f32) as usize).clamp(1, size / 2);
        let second = tap + tap * 5 / 8;
        let alpha = 1. - (-std::f32::consts::TAU * 1150. / rate as f32).exp();
        let slew = 1. / (rate as f32 * 0.008);
        for sample in samples {
            self.mix += (blocked as u8 as f32 - self.mix) * slew;
            self.wet += (room.wet - self.wet) * slew;
            self.low += (*sample - self.low) * alpha;
            let direct = *sample + self.mix * (self.low - *sample);
            let echo = self.history[(self.cursor + size - tap) % size] * 0.65
                + self.history[(self.cursor + size - second) % size] * 0.35;
            self.damping += (echo - self.damping) * 0.43;
            self.history[self.cursor] = direct + self.damping * 0.56;
            self.cursor = (self.cursor + 1) % size;
            *sample = direct + echo * self.wet;
        }
    }
}

/// One atomic snapshot per block, with no locks or geometry on the mixer thread.
#[derive(Clone, Default)]
pub struct Control(Arc<AtomicU32>);
impl Control {
    pub fn set(&self, blocked: bool, room: Room) {
        self.0.store(
            (blocked as u32)
                | ((room.delay * 10000.) as u32) << 1
                | ((room.wet * 10000.) as u32) << 16,
            Ordering::Relaxed,
        );
    }
    pub fn source<S: Source>(&self, inner: S) -> impl Source + use<S> {
        let mut filter = Filter::default();
        filter.process(&mut [], inner.sample_rate(), false, Room::default());
        Processed {
            inner,
            filter,
            control: self.clone(),
            block: [0.; 128],
            offset: 0,
            valid: 0,
        }
    }
}
struct Processed<S> {
    inner: S,
    filter: Filter,
    control: Control,
    block: [f32; 128],
    offset: usize,
    valid: usize,
}
impl<S: Source> Iterator for Processed<S> {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        if self.offset == self.valid {
            self.valid = 0;
            for x in &mut self.block {
                let Some(sample) = self.inner.next() else { break; };
                *x = sample;
                self.valid += 1;
            }
            if self.valid == 0 { return None; }
            let state = self.control.0.load(Ordering::Relaxed);
            let room = Room {
                delay: ((state >> 1) & 32767) as f32 / 10000.,
                wet: (state >> 16) as f32 / 10000.,
            };
            self.filter.process(
                &mut self.block[..self.valid],
                self.inner.sample_rate(),
                state & 1 != 0,
                room,
            );
            self.offset = 0;
        }
        let x = self.block[self.offset];
        self.offset += 1;
        Some(x)
    }
}
impl<S: Source> Source for Processed<S> {
    fn current_span_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> u16 {
        self.inner.channels()
    }
    fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }
    fn total_duration(&self) -> Option<std::time::Duration> {
        None
    }
}

#[test]
fn obstruction_cuts_treble_and_room_tail_survives_packet_boundary() {
    let mut filter = Filter::default();
    let mut high: Vec<_> = (0..1600)
        .map(|i| if i % 2 == 0 { 1. } else { -1. })
        .collect();
    filter.process(&mut high, 16000, true, Room::default());
    assert!(high[1500].abs() < 0.3);
    let room = Room {
        delay: 0.025,
        wet: 0.25,
    };
    let mut filter = Filter::default();
    let mut packet = [0.; 320];
    packet[0] = 1.;
    filter.process(&mut packet, 16000, false, room);
    packet.fill(0.);
    filter.process(&mut packet, 16000, false, room);
    assert!(packet[80] > 0.1);
}

#[test]
fn processed_finite_clip_keeps_the_final_partial_block() {
    let source = rodio::buffer::SamplesBuffer::new(1, 24000, vec![0.1; 257]);
    let samples: Vec<_> = Control::default().source(source).collect();
    assert_eq!(samples.len(), 257);
    assert!(samples.iter().all(|x| x.is_finite()));
}
