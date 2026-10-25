use glam::Vec3;
use vi_world::World;

/// Fixed sky layout derived from the spawn point so the first view resembles the reference
/// shot: Earth hanging above the horizon ahead, low sun from the side for long shadows.
#[derive(Clone, Copy, Debug)]
pub struct SkyLayout {
    pub sun_dir: Vec3,
    pub earth_dir: Vec3,
    /// Earth angular radius, radians.
    pub earth_radius: f32,
}

/// Local tangent frame at a point on the moon.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceFrame {
    pub up: Vec3,
    pub east: Vec3,
    pub north: Vec3,
}

impl SurfaceFrame {
    pub fn at(up: Vec3) -> Self {
        let up = up.normalize();
        let reference = if up.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
        let east = reference.cross(up).normalize();
        let north = up.cross(east);
        Self { up, east, north }
    }
}

/// Spawn data: where the player stands and how the sky is arranged.
#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    /// Feet position, world voxel coordinates.
    pub feet: Vec3,
    pub frame: SurfaceFrame,
    pub sky: SkyLayout,
}

impl Spawn {
    pub fn new(world: &World, direction: Vec3) -> Self {
        let dir = direction.normalize();
        let frame = SurfaceFrame::at(dir);
        let surface = top_solid_radius(world, dir);
        let feet = world.center() + dir * (surface + 0.05);
        let sky = SkyLayout {
            sun_dir: (frame.up * 0.32 + frame.east * 0.85 - frame.north * 0.30).normalize(),
            earth_dir: (frame.up * 0.30 + frame.north * 0.90 - frame.east * 0.38).normalize(),
            earth_radius: 0.075,
        };
        Self { feet, frame, sky }
    }
}

/// Radius just above the highest solid voxel along `dir`, scanning down from the height field
/// (boulders can stick out above it).
pub fn top_solid_radius(world: &World, dir: Vec3) -> f32 {
    let center = world.center();
    let mut r = world.generator().surface_radius(dir) + 8.0;
    while r > 0.0 {
        let p = (center + dir * r).floor().as_ivec3();
        if world.get(p) != vi_core::AIR {
            return r.floor() + 1.0;
        }
        r -= 0.5;
    }
    0.0
}
