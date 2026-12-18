//! Boxes of the object pass expressed as glTF models, so one pass draws every model.
//!
//! One unit cube per material, written as an embedded GLB; an instance scales it to the box.
//! NOTE: temporary bridge until building and tool boxes are authored as real models.
use std::sync::Arc;

use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use vi_core::MaterialRegistry;

use crate::{ModelAsset, ModelInstance, ObjectInstance};

/// Materials the object shader draws with emission.
fn is_emissive(name: &str) -> bool {
    matches!(name, "glow" | "spark" | "tool_marker" | "rail_error" | "light_cube_green" | "light_cube_green_dim" | "light_cube_white")
}

/// GLB of a cube spanning -0.5..0.5 with flat normals and one PBR material.
pub fn unit_box_glb(color: [f32; 3], emissive: bool) -> Vec<u8> {
    named_unit_box_glb(color, emissive, false)
}

fn named_unit_box_glb(color: [f32; 3], emissive: bool, beacon: bool) -> Vec<u8> {
    const FACES: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let (mut bin, mut indices) = (Vec::<u8>::new(), Vec::<u16>::new());
    for (face, (n, u, v)) in FACES.iter().enumerate() {
        let (n, u, v) = (Vec3::from_array(*n), Vec3::from_array(*u), Vec3::from_array(*v));
        let base = (face * 4) as u16;
        for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = (n + u * a + v * b) * 0.5;
            for c in p.to_array().into_iter().chain(n.to_array()) { bin.extend(c.to_le_bytes()); }
        }
        // Wound counter-clockwise seen from outside whichever way (u, v) are handed.
        let flip = n.cross(u).dot(v) < 0.0;
        let quad: [u16; 6] = if flip { [0, 2, 1, 0, 3, 2] } else { [0, 1, 2, 0, 2, 3] };
        indices.extend(quad.iter().map(|i| base + i));
    }
    let vertex_bytes = bin.len();
    for i in &indices { bin.extend(i.to_le_bytes()); }
    while bin.len() % 4 != 0 { bin.push(0); }
    let emission = if emissive { format!(r#","emissiveFactor":[{},{},{}]"#, color[0], color[1], color[2]) } else { String::new() };
    let material_name = if beacon { "vi_beacon" } else { "vi_box" };
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0,"name":"Box"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":0}}]}}],"materials":[{{"name":"{material_name}","pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},1],"metallicFactor":0,"roughnessFactor":1}}{emission}}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{vertex_bytes},"byteStride":24,"target":34962}},{{"buffer":0,"byteOffset":{vertex_bytes},"byteLength":{},"target":34963}}],"accessors":[{{"bufferView":0,"byteOffset":0,"componentType":5126,"count":24,"type":"VEC3","min":[-0.5,-0.5,-0.5],"max":[0.5,0.5,0.5]}},{{"bufferView":0,"byteOffset":12,"componentType":5126,"count":24,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}}]}}"#,
        color[0], color[1], color[2], bin.len(), indices.len() * 2,
    );
    let mut json = json.into_bytes();
    while json.len() % 4 != 0 { json.push(b' '); }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend(b"glTF"); out.extend(2u32.to_le_bytes()); out.extend((total as u32).to_le_bytes());
    out.extend((json.len() as u32).to_le_bytes()); out.extend(b"JSON"); out.extend(&json);
    out.extend((bin.len() as u32).to_le_bytes()); out.extend(b"BIN\0"); out.extend(&bin);
    out
}

/// Cube models by material id, built once for the whole registry.
pub struct BoxModels {
    cubes: Vec<Option<Arc<ModelAsset>>>,
}

impl BoxModels {
    pub fn new(materials: &MaterialRegistry) -> Result<Self> {
        let mut cubes = vec![None; 256];
        for m in materials.iter().filter(|m| m.id != vi_core::AIR && !m.invisible) {
            let glb = named_unit_box_glb(m.color, is_emissive(&m.name), m.name == "light_cube_green" || m.name == "light_cube_green_dim");
            cubes[m.id as usize] = Some(Arc::new(ModelAsset::from_slice(&glb)?));
        }
        Ok(Self { cubes })
    }

    /// Model instances for `boxes`; the transform maps the unit cube to the box in world voxels.
    pub fn instances(&self, boxes: impl IntoIterator<Item = ObjectInstance>) -> Vec<ModelInstance> {
        boxes.into_iter().filter_map(|b| {
            let asset = self.cubes.get(b.material as usize & 255)?.clone()?;
            let transform = Mat4::from_scale_rotation_translation(
                Vec3::from_array(b.half_extents) * 2.0, Quat::from_array(b.rotation), Vec3::from_array(b.center));
            Some(ModelInstance { asset, transform, animation: None, time: 0.0, looping: false, shadow_only: false, layer: crate::ModelLayer::World, build: None, pose_tweak: None })
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_box_is_a_valid_glb_with_twelve_triangles() {
        let asset = ModelAsset::from_slice(&unit_box_glb([0.2, 0.4, 0.6], true)).unwrap();
        assert_eq!(asset.triangle_count(), 12);
        let (min, max) = asset.bounds().unwrap();
        assert!((min + Vec3::splat(0.5)).length() < 1e-5 && (max - Vec3::splat(0.5)).length() < 1e-5);
    }
}

#[cfg(test)]
mod beacon_tests {
    #[test]
    fn white_beacon_material_is_emissive() {
        assert!(super::is_emissive("light_cube_white"));
        assert!(!super::is_emissive("machine_light"));
    }
}
