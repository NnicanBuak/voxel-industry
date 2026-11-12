use std::collections::HashMap;
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use vi_world::{CHUNK_SIZE, VoxelWorld};

use crate::voxel_buffers::GpuWorld;

// One byte per region, packed 16 to a vec4u for uniform-buffer alignment.
// The window follows the camera, but each region keeps its world-space address.
const EDGE: i32 = 16;
const PACKED_LEN: usize = (EDGE * EDGE * EDGE / 16) as usize;
const REVEAL_TIME: Duration = Duration::from_millis(550);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct CaveFogUniform {
    /// Inclusive minimum and exclusive maximum, in region coordinates. min.w enables the fog.
    min: [i32; 4],
    max: [i32; 4],
    opacity: [[u32; 4]; PACKED_LEN],
}

enum RegionPhase {
    Waiting,
    Revealing(Instant),
}

#[derive(Default)]
pub(crate) struct CaveStreamFog {
    center: Option<IVec3>,
    candidates: Vec<(IVec3, usize)>,
    active: HashMap<IVec3, RegionPhase>,
}

impl CaveStreamFog {
    pub(crate) fn clear(&mut self) {
        self.active.clear();
    }

    pub(crate) fn sync(&mut self, world: &VoxelWorld, gpu: &GpuWorld, camera: Vec3, now: Instant) {
        let radial = camera - world.center();
        if radial.length() >= world.generator().surface_radius(radial) {
            self.clear();
            return;
        }
        let center = (camera / CHUNK_SIZE as f32).floor().as_ivec3();
        let min = center - IVec3::splat(EDGE / 2);
        let max = min + IVec3::splat(EDGE);
        let in_window = |c: IVec3| c.cmpge(min).all() && c.cmplt(max).all();
        if self.center != Some(center) {
            self.center = Some(center);
            self.candidates.clear();
            self.candidates.extend(
                world
                    .cave_regions_near(center, EDGE / 2)
                    .filter_map(|index| {
                        let coord = world.chunk_coord(index);
                        in_window(coord).then_some((coord, index))
                    }),
            );
        }
        self.active.retain(|&coord, phase| {
            in_window(coord)
                && !matches!(phase, RegionPhase::Revealing(start) if now - *start >= REVEAL_TIME)
        });
        for &(coord, index) in &self.candidates {
            Self::track(&mut self.active, coord, gpu.cave_region_waiting(index), now);
        }
    }

    fn track(active: &mut HashMap<IVec3, RegionPhase>, coord: IVec3, waiting: bool, now: Instant) {
        if waiting {
            active.insert(coord, RegionPhase::Waiting);
        } else if let Some(phase @ RegionPhase::Waiting) = active.get_mut(&coord) {
            *phase = RegionPhase::Revealing(now);
        }
    }

    pub(crate) fn uniform(&self, now: Instant) -> CaveFogUniform {
        let mut out = CaveFogUniform::zeroed();
        let mut min = IVec3::splat(i32::MAX);
        let mut max = IVec3::splat(i32::MIN);
        for (&coord, phase) in &self.active {
            let opacity = match phase {
                RegionPhase::Waiting => 255,
                RegionPhase::Revealing(start) => {
                    let t = ((now - *start).as_secs_f32() / REVEAL_TIME.as_secs_f32()).min(1.0);
                    ((1.0 - t * t * (3.0 - 2.0 * t)) * 255.0).round() as u32
                }
            };
            if opacity == 0 {
                continue;
            }
            min = min.min(coord);
            max = max.max(coord);
            let c = coord & IVec3::splat(EDGE - 1);
            let i = (c.x + EDGE * (c.y + EDGE * c.z)) as usize;
            out.opacity[i / 16][(i / 4) % 4] |= opacity << ((i % 4) * 8);
        }
        if min.x <= max.x {
            out.min = [min.x, min.y, min.z, 1];
            out.max = (max + IVec3::ONE).extend(0).to_array();
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cave_fog_reveals_only_after_upload_and_never_restarts_the_fade() {
        let now = Instant::now();
        let coord = IVec3::new(17, 0, 0);
        let mut fog = CaveStreamFog::default();
        let opacity = |fog: &CaveStreamFog, time| (fog.uniform(time).opacity[0][0] >> 8) & 255;

        CaveStreamFog::track(&mut fog.active, coord, false, now);
        assert_eq!(fog.uniform(now).min[3], 0);
        CaveStreamFog::track(&mut fog.active, coord, true, now);
        let uploaded = now + Duration::from_secs(4);
        assert_eq!(opacity(&fog, uploaded), 255);
        CaveStreamFog::track(&mut fog.active, coord, false, uploaded);
        assert_eq!(opacity(&fog, uploaded), 255);
        let halfway = uploaded + REVEAL_TIME / 2;
        CaveStreamFog::track(&mut fog.active, coord, false, halfway);
        assert_eq!(opacity(&fog, halfway), 128);
        assert_eq!(fog.uniform(uploaded + REVEAL_TIME).min[3], 0);

        CaveStreamFog::track(&mut fog.active, coord, true, halfway);
        assert_eq!(opacity(&fog, halfway), 255);
        assert_eq!(fog.uniform(halfway).min, [17, 0, 0, 1]);
    }
}
