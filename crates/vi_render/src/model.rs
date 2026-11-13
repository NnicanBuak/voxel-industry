//! glTF 2.0 assets. Geometry stays polygonal; distances in the asset are metres.
use anyhow::{bail, ensure, Context, Result};
use glam::{Mat4, Quat, Vec3, Vec4};
use gltf::animation::{util::ReadOutputs, Interpolation, Property};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub color: [f32; 4],
    pub tangent: [f32; 4],
}
#[derive(Clone, Default)]
pub(crate) struct Primitive {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub material: usize,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Index into `ModelAsset::udim_sources` when this primitive is one UDIM tile of a split.
    pub udim_source: Option<usize>,
}
/// Unsplit primitive with its original UVs, kept so virtualized materials can draw it whole.
pub(crate) struct UdimSource {
    pub primitive: Primitive,
    /// `(UDIM number, material)` of every tile the primitive touches.
    pub tiles: Vec<(u32, usize)>,
}
pub(crate) struct Node {
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
    pub matrix: Mat4,
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}
pub(crate) struct Skin {
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
}
#[derive(Clone)]
pub(crate) struct Track {
    pub node: usize,
    pub property: Property,
    pub interpolation: Interpolation,
    pub times: Vec<f32>,
    pub values: Vec<Vec4>,
    loop_duration: Option<f32>,
}
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    tracks: Vec<Track>,
}

const UDIM_FIRST_TILE: u32 = 1001;

/// Tile of a glTF UV point as `[column, row]`; `None` outside the 10-column UDIM grid or for non-finite UVs.
/// glTF's V axis points down while UDIM rows count up, so row = floor(1 - v).
fn udim_cell(uv: [f32; 2]) -> Option<[u32; 2]> {
    let (u, v) = (uv[0].floor(), (1.0 - uv[1]).floor());
    ((0.0..10.0).contains(&u) && (0.0..100.0).contains(&v)).then(|| [u as u32, v as u32])
}

/// Material holding tile `tile` of `base`. glTF has no UDIM, so tiles are separate materials named
/// `<stem>.<tile>` (`_` and `-` also accepted); `base` itself is tile 1001 and may carry that suffix.
fn udim_material(names: &HashMap<&str, usize>, base: &str, tile: u32) -> Option<usize> {
    let stem = base
        .strip_suffix("1001")
        .and_then(|s| s.strip_suffix(['.', '_', '-']))
        .unwrap_or(base);
    ['.', '_', '-']
        .iter()
        .find_map(|sep| names.get(format!("{stem}{sep}{tile}").as_str()).copied())
}

/// Splits a primitive whose `uv_set` spans several UDIM tiles into one primitive per tile, with UVs
/// shifted into 0..1. A triangle belongs to the tile of its UV centroid, so edges on a tile border stay
/// put. `tile_material` maps a tile number (1001 = first) to a material index; tile 1001 keeps the
/// primitive's own material. Primitives confined to tile 1001 are returned untouched.
/// Returns each part with its UDIM number.
fn split_udim(p: &Primitive, uv_set: usize, tile_material: impl Fn(u32) -> usize) -> Vec<(u32, Primitive)> {
    let uv = |v: &Vertex| if uv_set == 0 { v.uv0 } else { v.uv1 };
    let cells: Vec<[u32; 2]> = p
        .indices
        .chunks_exact(3)
        .map(|t| {
            let sum = t.iter().fold([0.0f32; 2], |s, &i| {
                let c = uv(&p.vertices[i as usize]);
                [s[0] + c[0], s[1] + c[1]]
            });
            udim_cell([sum[0] / 3.0, sum[1] / 3.0]).unwrap_or([0, 0])
        })
        .collect();
    if cells.iter().all(|&c| c == [0, 0]) {
        return vec![(UDIM_FIRST_TILE, p.clone())];
    }
    #[derive(Default)]
    struct Group {
        remap: HashMap<u32, u32>,
        out: Primitive,
    }
    let skinned = !p.joints.is_empty();
    let mut groups: BTreeMap<u32, Group> = BTreeMap::new();
    for (t, &[col, row]) in p.indices.chunks_exact(3).zip(&cells) {
        let offset = col + 10 * row;
        let group = groups.entry(offset).or_insert_with(|| Group {
            out: Primitive {
                material: if offset == 0 { p.material } else { tile_material(UDIM_FIRST_TILE + offset) },
                ..Primitive::default()
            },
            ..Group::default()
        });
        for &i in t {
            let next = group.out.vertices.len() as u32;
            let index = *group.remap.entry(i).or_insert(next);
            if index == next {
                let mut vertex = p.vertices[i as usize];
                let target = if uv_set == 0 { &mut vertex.uv0 } else { &mut vertex.uv1 };
                *target = [target[0] - col as f32, target[1] + row as f32];
                group.out.vertices.push(vertex);
                if skinned {
                    group.out.joints.push(p.joints[i as usize]);
                    group.out.weights.push(p.weights[i as usize]);
                }
            }
            group.out.indices.push(index);
        }
    }
    groups.into_iter().map(|(offset, g)| (UDIM_FIRST_TILE + offset, g.out)).collect()
}

/// CPU asset shared by independently animated instances. Supports glTF JSON and binary GLB.
pub struct ModelAsset {
    pub(crate) impostor: Option<Arc<crate::ImpostorAsset>>,
    pub(crate) meshes: Vec<Vec<Primitive>>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) roots: Vec<usize>,
    pub(crate) skins: Vec<Skin>,
    // Materials borrow the document, so we instead retain it and access materials by index.
    pub(crate) document: gltf::Document,
    pub(crate) images: Vec<gltf::image::Data>,
    pub animations: Vec<AnimationClip>,
    pub(crate) udim_sources: Vec<UdimSource>,
    pub(crate) vt: Option<Arc<crate::vt::VirtualTextureSet>>,
    /// Hash of the asset as loaded; frozen before virtual textures rewrite meshes and images.
    source_hash: Option<[u8; 32]>,
}

impl ModelAsset {
    pub fn content_hash(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        if let Some(hash) = self.source_hash {
            return hash;
        }
        let mut h = Sha256::new();
        h.update(format!("{:?}", self.document.as_json()).as_bytes());
        for root in &self.roots { h.update((*root as u64).to_le_bytes()); }
        for node in &self.nodes { h.update(bytemuck::bytes_of(&node.matrix)); }
        for mesh in &self.meshes { for p in mesh { h.update(bytemuck::cast_slice(&p.vertices)); h.update(bytemuck::cast_slice(&p.indices)); } }
        for image in &self.images { h.update(&image.pixels); }
        h.finalize().into()
    }
    pub fn impostor(&self) -> Option<&Arc<crate::ImpostorAsset>> { self.impostor.as_ref() }
    pub fn attach_impostor(&mut self, bytes: &[u8]) -> Result<()> {
        let data = crate::ImpostorAsset::from_bytes(bytes)?;
        ensure!(self.animations.is_empty() && self.skins.is_empty(), "animated models cannot use static impostors");
        ensure!(self.document.materials().all(|m| m.alpha_mode() != gltf::material::AlphaMode::Blend), "blended models cannot use static impostors");
        let (min,max) = self.bounds().context("empty impostor model")?;
        ensure!(min.abs_diff_eq(data.bounds_min,1e-4) && max.abs_diff_eq(data.bounds_max,1e-4), "impostor bounds do not match model");
        ensure!(self.content_hash() == data.source_hash, "impostor source does not match model");
        self.impostor = Some(Arc::new(data));
        Ok(())
    }

    /// Virtual textures attached by [`Self::attach_virtual_textures`].
    pub fn virtual_textures(&self) -> Option<&Arc<crate::vt::VirtualTextureSet>> { self.vt.as_ref() }

    /// Switches the materials baked into `set` to streamed virtual textures. UDIM primitives of
    /// those materials are drawn whole again with their original UVs (one draw instead of one per
    /// tile), and source images used only by them are freed from CPU memory. Loading the asset
    /// without this call keeps regular textures, which is how SVT is turned off.
    pub fn attach_virtual_textures(&mut self, set: Arc<crate::vt::VirtualTextureSet>) -> Result<()> {
        ensure!(self.vt.is_none(), "virtual textures already attached");
        let hash = self.content_hash();
        ensure!(set.meta.source_hash == hash, "virtual texture pack was baked from a different model; re-bake");
        let material_count = self.document.materials().len();
        ensure!(set.meta.stacks.iter().all(|s| (s.material as usize) < material_count),
            "virtual texture stack names a missing material");
        self.source_hash = Some(hash);
        let virtual_material = |m: usize| set.stack_for_material(m).is_some();
        let mut restored = vec![false; self.udim_sources.len()];
        for mesh in &mut self.meshes {
            let mut out = Vec::with_capacity(mesh.len());
            for p in mesh.drain(..) {
                match p.udim_source {
                    Some(s) if virtual_material(self.udim_sources[s].primitive.material) => {
                        if !std::mem::replace(&mut restored[s], true) {
                            out.push(self.udim_sources[s].primitive.clone());
                        }
                    }
                    _ => out.push(p),
                }
            }
            *mesh = out;
        }
        // Images still sampled by a material drawn without SVT stay; the rest are freed.
        let used: std::collections::HashSet<usize> = self.meshes.iter().flatten().map(|p| p.material).collect();
        let mut keep = vec![false; self.images.len()];
        for m in self.document.materials() {
            let Some(index) = m.index() else { continue };
            if !used.contains(&index) || virtual_material(index) {
                continue;
            }
            let pbr = m.pbr_metallic_roughness();
            for texture in [pbr.base_color_texture().map(|t| t.texture()), pbr.metallic_roughness_texture().map(|t| t.texture()),
                m.normal_texture().map(|t| t.texture()), m.occlusion_texture().map(|t| t.texture()), m.emissive_texture().map(|t| t.texture())]
                .into_iter()
                .flatten()
            {
                keep[texture.source().index()] = true;
            }
        }
        for (image, keep) in self.images.iter_mut().zip(keep) {
            if !keep {
                image.pixels = Vec::new();
            }
        }
        self.vt = Some(set);
        Ok(())
    }

    /// Builds a rigid, vertex-colored triangle mesh in caller-defined local units.
    pub fn colored_triangles(positions: &[[f32; 3]], colors: &[[f32; 4]], emissive: bool) -> Result<Self> {
        ensure!(!positions.is_empty() && positions.len() % 3 == 0 && positions.len() == colors.len(),
            "colored mesh needs complete triangles and one color per vertex");
        ensure!(positions.iter().flatten().chain(colors.iter().flatten()).all(|v| v.is_finite()),
            "colored mesh contains non-finite values");
        let json = if emissive {
            br#"{"asset":{"version":"2.0"},"materials":[{"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1},"emissiveFactor":[1,0.3,0.04]}]}"#.as_slice()
        } else {
            br#"{"asset":{"version":"2.0"},"materials":[{"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1}}]}"#.as_slice()
        };
        let document = gltf::Gltf::from_slice(json)?.document;
        let mut vertices = Vec::with_capacity(positions.len());
        for (triangle, color) in positions.chunks_exact(3).zip(colors.chunks_exact(3)) {
            let a = Vec3::from_array(triangle[0]);
            let normal = (Vec3::from_array(triangle[1]) - a)
                .cross(Vec3::from_array(triangle[2]) - a).normalize_or(Vec3::Y).to_array();
            for i in 0..3 {
                vertices.push(Vertex { position: triangle[i], normal, color: color[i],
                    uv0: [0.0; 2], uv1: [0.0; 2], tangent: [0.0; 4] });
            }
        }
        Ok(Self {
            impostor: None,
            meshes: vec![vec![Primitive { vertices, indices: (0..positions.len() as u32).collect(),
                material: 0, joints: Vec::new(), weights: Vec::new(), udim_source: None }]],
            nodes: vec![Node { children: Vec::new(), mesh: Some(0), skin: None, matrix: Mat4::IDENTITY,
                translation: Vec3::ZERO, rotation: Quat::IDENTITY, scale: Vec3::ONE }],
            roots: vec![0], skins: Vec::new(), document, images: Vec::new(), animations: Vec::new(),
            udim_sources: Vec::new(), vt: None, source_hash: None,
        })
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (document, buffers, images) =
            gltf::import(path).with_context(|| format!("loading glTF {}", path.display()))?;
        Self::decode(document, buffers, images)
    }

    /// Embedded GLB or self-contained glTF; external resources need `load` with a base path.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let gltf::Gltf { document, blob } = gltf::Gltf::from_slice(bytes)?;
        // gltf 1.4's import_slice rejects image data URIs as well as external paths.
        // Validate that everything is embedded, then enable its data-URI image decoder.
        for b in document.buffers() {
            if let gltf::buffer::Source::Uri(uri) = b.source() {
                ensure!(
                    uri.starts_with("data:"),
                    "external buffer requires ModelAsset::load with a file path"
                );
            }
        }
        for image in document.images() {
            if let gltf::image::Source::Uri { uri, .. } = image.source() {
                ensure!(
                    uri.starts_with("data:"),
                    "external image requires ModelAsset::load with a file path"
                );
            }
        }
        let buffers = gltf::import_buffers(&document, None, blob)?;
        let images = gltf::import_images(&document, Some(Path::new(".")), &buffers)?;
        Self::decode(document, buffers, images)
    }

    fn decode(
        document: gltf::Document,
        buffers: Vec<gltf::buffer::Data>,
        images: Vec<gltf::image::Data>,
    ) -> Result<Self> {
        for extension in document.extensions_required() {
            ensure!(
                matches!(
                    extension,
                    "KHR_materials_unlit" | "KHR_materials_emissive_strength"
                ),
                "unsupported required glTF extension: {extension}"
            );
        }
        for extension in document.extensions_used() {
            if !matches!(
                extension,
                "KHR_materials_unlit" | "KHR_materials_emissive_strength"
            ) {
                log::warn!("optional glTF extension {extension} is not supported; using core material/geometry fallback");
            }
        }
        let data = |b: gltf::Buffer<'_>| Some(buffers[b.index()].0.as_slice());
        let material_names: HashMap<&str, usize> = document
            .materials()
            .filter_map(|m| Some((m.name()?, m.index()?)))
            .collect();
        let mut meshes = Vec::new();
        let mut udim_sources = Vec::new();
        for mesh in document.meshes() {
            let mut primitives = Vec::new();
            for p in mesh.primitives() {
                ensure!(
                    p.mode() == gltf::mesh::Mode::Triangles,
                    "only triangle primitives are supported"
                );
                ensure!(
                    p.morph_targets().len() == 0,
                    "morph targets are not supported; export rigid nodes or a skin"
                );
                let r = p.reader(data);
                let positions: Vec<_> = r
                    .read_positions()
                    .context("mesh has no POSITION")?
                    .collect();
                ensure!(!positions.is_empty(), "empty glTF primitive");
                let indices: Vec<_> = r
                    .read_indices()
                    .map(|v| v.into_u32().collect())
                    .unwrap_or_else(|| (0..positions.len() as u32).collect());
                ensure!(
                    indices.len() % 3 == 0
                        && indices.iter().all(|&i| (i as usize) < positions.len()),
                    "invalid triangle indices"
                );
                let normals: Vec<_> = if let Some(n) = r.read_normals() {
                    n.collect()
                } else {
                    let mut n = vec![Vec3::ZERO; positions.len()];
                    for t in indices.chunks_exact(3) {
                        let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
                        let face = (Vec3::from(positions[b]) - Vec3::from(positions[a]))
                            .cross(Vec3::from(positions[c]) - Vec3::from(positions[a]));
                        for i in [a, b, c] {
                            n[i] += face;
                        }
                    }
                    n.into_iter()
                        .map(|n| n.normalize_or(Vec3::Y).to_array())
                        .collect()
                };
                let uv = |set| {
                    r.read_tex_coords(set)
                        .map(|v| v.into_f32().collect::<Vec<_>>())
                        .unwrap_or_else(|| vec![[0.0; 2]; positions.len()])
                };
                let (uv0, uv1) = (uv(0), uv(1));
                let colors = r
                    .read_colors(0)
                    .map(|v| v.into_rgba_f32().collect::<Vec<_>>())
                    .unwrap_or_else(|| vec![[1.0; 4]; positions.len()]);
                let tangents = r
                    .read_tangents()
                    .map(|v| v.collect::<Vec<_>>())
                    .unwrap_or_else(|| vec![[0.0; 4]; positions.len()]);
                ensure!(
                    [
                        normals.len(),
                        uv0.len(),
                        uv1.len(),
                        colors.len(),
                        tangents.len()
                    ]
                    .iter()
                    .all(|&n| n == positions.len()),
                    "mismatched vertex attribute counts"
                );
                let vertices = positions
                    .iter()
                    .enumerate()
                    .map(|(i, &position)| Vertex {
                        position,
                        normal: normals[i],
                        uv0: uv0[i],
                        uv1: uv1[i],
                        color: colors[i],
                        tangent: tangents[i],
                    })
                    .collect();
                let joints = r
                    .read_joints(0)
                    .map(|v| v.into_u16().collect::<Vec<_>>())
                    .unwrap_or_default();
                let weights = r
                    .read_weights(0)
                    .map(|v| v.into_f32().collect::<Vec<_>>())
                    .unwrap_or_default();
                ensure!(
                    joints.len() == weights.len()
                        && (joints.is_empty() || joints.len() == positions.len()),
                    "invalid skin attributes"
                );
                ensure!(
                    r.read_joints(1).is_none(),
                    "more than four skin influences per vertex are not supported"
                );
                let material = p.material();
                let base_material = material.index().unwrap_or(document.materials().len());
                let uv_set = material
                    .pbr_metallic_roughness()
                    .base_color_texture()
                    .map_or(0, |t| t.tex_coord() as usize);
                let primitive = Primitive {
                    vertices,
                    indices,
                    joints,
                    weights,
                    material: base_material,
                    udim_source: None,
                };
                let base_name = material.name();
                let parts = split_udim(&primitive, uv_set, |tile| {
                    base_name
                        .and_then(|name| udim_material(&material_names, name, tile))
                        .unwrap_or_else(|| {
                            log::warn!(
                                "UDIM tile {tile} has no material named after {base_name:?}; reusing the base material"
                            );
                            base_material
                        })
                });
                if parts.len() == 1 && parts[0].0 == UDIM_FIRST_TILE {
                    primitives.extend(parts.into_iter().map(|(_, p)| p));
                } else {
                    // Regular rendering draws one part per tile material; virtual textures restore
                    // the source and its UVs (see `attach_virtual_textures`).
                    let source = udim_sources.len();
                    let tiles = parts.iter().map(|(tile, p)| (*tile, p.material)).collect();
                    primitives.extend(parts.into_iter().map(|(_, p)| Primitive { udim_source: Some(source), ..p }));
                    udim_sources.push(UdimSource { primitive, tiles });
                }
            }
            meshes.push(primitives);
        }
        let roots = document
            .default_scene()
            .or_else(|| document.scenes().next())
            .context("glTF has no scene")?
            .nodes()
            .map(|n| n.index())
            .collect();
        let nodes: Vec<_> = document
            .nodes()
            .map(|n| {
                let (t, r, s) = n.transform().decomposed();
                Node {
                    children: n.children().map(|c| c.index()).collect(),
                    mesh: n.mesh().map(|m| m.index()),
                    skin: n.skin().map(|s| s.index()),
                    matrix: Mat4::from_cols_array_2d(&n.transform().matrix()),
                    translation: t.into(),
                    rotation: Quat::from_array(r),
                    scale: s.into(),
                }
            })
            .collect();
        // Validate trees before pose traversal; malformed cycles must never recurse forever.
        fn visit(i: usize, nodes: &[Node], state: &mut [u8]) -> Result<()> {
            ensure!(
                state[i] == 0,
                "glTF node hierarchy contains a cycle or multiple parents"
            );
            state[i] = 1;
            for &c in &nodes[i].children {
                visit(c, nodes, state)?;
            }
            state[i] = 2;
            Ok(())
        }
        let mut parents = vec![0; nodes.len()];
        for n in &nodes {
            for &c in &n.children {
                parents[c] += 1;
                ensure!(parents[c] == 1, "glTF node has multiple parents");
            }
        }
        let mut state = vec![0; nodes.len()];
        for i in 0..nodes.len() {
            if parents[i] == 0 {
                visit(i, &nodes, &mut state)?;
            }
        }
        ensure!(
            state.iter().all(|&s| s == 2),
            "glTF node hierarchy contains a cycle"
        );
        let mut skins = Vec::new();
        for s in document.skins() {
            let joints: Vec<_> = s.joints().map(|n| n.index()).collect();
            let inverse_bind = s
                .reader(data)
                .read_inverse_bind_matrices()
                .map(|m| m.map(|v| Mat4::from_cols_array_2d(&v)).collect::<Vec<_>>())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; joints.len()]);
            ensure!(
                joints.len() == inverse_bind.len(),
                "invalid inverse bind matrix count"
            );
            skins.push(Skin {
                joints,
                inverse_bind,
            });
        }
        for n in &nodes {
            if let (Some(mesh), Some(skin)) = (n.mesh, n.skin) {
                for p in &meshes[mesh] {
                    ensure!(
                        !p.joints.is_empty(),
                        "skinned primitive has no joint weights"
                    );
                    ensure!(
                        p.joints
                            .iter()
                            .flatten()
                            .all(|&j| (j as usize) < skins[skin].joints.len()),
                        "joint index outside skin"
                    );
                }
            }
        }
        let mut animations = Vec::new();
        for a in document.animations() {
            let mut tracks = Vec::new();
            let mut duration: f32 = 0.0;
            for c in a.channels() {
                let r = c.reader(data);
                let times: Vec<_> = r
                    .read_inputs()
                    .context("animation has no key times")?
                    .collect();
                ensure!(
                    !times.is_empty()
                        && times.iter().all(|t| t.is_finite() && *t >= 0.0)
                        && times.windows(2).all(|w| w[0] < w[1]),
                    "invalid animation key times"
                );
                let values: Vec<Vec4> = match r.read_outputs().context("animation has no values")? {
                    ReadOutputs::Translations(v) | ReadOutputs::Scales(v) => {
                        v.map(|v| Vec3::from(v).extend(0.0)).collect()
                    }
                    ReadOutputs::Rotations(v) => v.into_f32().map(Vec4::from).collect(),
                    ReadOutputs::MorphTargetWeights(_) => {
                        bail!("morph animations are not supported")
                    }
                };
                let interpolation = c.sampler().interpolation();
                let count = if interpolation == Interpolation::CubicSpline {
                    3
                } else {
                    1
                };
                ensure!(
                    values.len() == times.len() * count && values.iter().all(|v| v.is_finite()),
                    "invalid animation values"
                );
                duration = duration.max(*times.last().unwrap());
                tracks.push(Track {
                    node: c.target().node().index(),
                    property: c.target().property(),
                    interpolation,
                    times,
                    values,
                    loop_duration: None,
                });
            }
            animations.push(AnimationClip {
                name: a
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("animation_{}", a.index())),
                duration,
                tracks,
            });
        }
        Ok(Self {
            impostor: None,
            meshes,
            nodes,
            roots,
            skins,
            document,
            images,
            animations,
            udim_sources,
            vt: None,
            source_hash: None,
        })
    }

    /// Bounds of the selected scene in its bind pose, in metres.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.bounds_at(None, 0.0, false, None)
    }

    /// Bounds of the selected scene in the given clip pose, in metres. Unskinned meshes only
    /// (props and tools); skinned vertices are taken as authored.
    pub fn bounds_at(&self, animation: Option<usize>, time: f32, looping: bool, tweak: Option<&PoseTweak>) -> Option<(Vec3, Vec3)> {
        let pose = self.pose_with(animation, time, looping, tweak);
        fn visit(i: usize, asset: &ModelAsset, pose: &[Mat4], min: &mut Vec3, max: &mut Vec3) {
            if let Some(mesh) = asset.nodes[i].mesh {
                for p in &asset.meshes[mesh] {
                    for v in &p.vertices {
                        let point = pose[i].transform_point3(v.position.into());
                        *min = min.min(point);
                        *max = max.max(point);
                    }
                }
            }
            for &child in &asset.nodes[i].children {
                visit(child, asset, pose, min, max);
            }
        }
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for &root in &self.roots {
            visit(root, self, &pose, &mut min, &mut max);
        }
        (min.is_finite() && max.is_finite()).then_some((min, max))
    }

    /// Vertices of the drawn meshes in the given pose, skinned on the CPU the way the GPU path
    /// does it, in model space. Meshes the tweak hides are left out. For measurements and tests.
    pub fn posed_points(&self, animation: Option<usize>, time: f32, looping: bool, tweak: Option<&PoseTweak>) -> Vec<Vec3> {
        let pose = self.pose_with(animation, time, looping, tweak);
        let hidden = tweak.map(|t| t.hidden_meshes.as_slice()).unwrap_or(&[]);
        let mut points = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let Some(mesh) = node.mesh else { continue };
            if hidden.contains(&i) || pose[i].determinant().abs() < 1e-12 {
                continue;
            }
            let matrices: Option<Vec<Mat4>> = node.skin.map(|skin| {
                let skin = &self.skins[skin];
                skin.joints.iter().zip(&skin.inverse_bind).map(|(&j, &bind)| pose[i].inverse() * pose[j] * bind).collect()
            });
            for p in &self.meshes[mesh] {
                for (k, v) in p.vertices.iter().enumerate() {
                    let local = Vec3::from(v.position);
                    let total: f32 = p.weights.get(k).map_or(0.0, |w| w.iter().sum());
                    let local = match (&matrices, total > 0.0) {
                        (Some(m), true) => {
                            let mut blended = Mat4::ZERO;
                            for c in 0..4 {
                                blended += m[p.joints[k][c] as usize] * (p.weights[k][c] / total);
                            }
                            blended.transform_point3(local)
                        }
                        _ => local,
                    };
                    points.push(pose[i].transform_point3(local));
                }
            }
        }
        points
    }

    /// Multiplies every vertex colour by `rgb` (linear). For models authored without colour.
    pub fn tint(&mut self, rgb: [f32; 3]) {
        for p in self.meshes.iter_mut().flatten() {
            for v in &mut p.vertices {
                for (c, t) in v.color.iter_mut().zip(rgb) { *c *= t; }
            }
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.meshes
            .iter()
            .flatten()
            .map(|p| p.indices.len() / 3)
            .sum()
    }

    pub fn animation_index(&self, name: &str) -> Option<usize> {
        self.animations.iter().position(|a| a.name == name)
    }

    /// Limit the rendered scene to named root nodes while retaining the shared node hierarchy.
    pub fn select_roots(&mut self, names: &[&str]) -> Result<()> {
        self.impostor = None;
        let mut roots = Vec::with_capacity(names.len());
        for name in names {
            let index = self.document.nodes().find(|node| node.name() == Some(*name))
                .with_context(|| format!("model node '{name}' not found"))?.index();
            ensure!(self.roots.contains(&index), "model node '{name}' is not a scene root");
            roots.push(index);
        }
        self.roots = roots;
        Ok(())
    }

    /// Combine independent clips into one, retaining the loop period of each source clip.
    pub fn combine_animations(&mut self, name: &str) -> Result<usize> {
        let mut tracks = Vec::new();
        let mut duration = 0.0_f32;
        for clip in &self.animations {
            duration = duration.max(clip.duration);
            for track in &clip.tracks {
                ensure!(!tracks.iter().any(|other: &Track| other.node == track.node && other.property == track.property),
                    "animation clips contain conflicting tracks");
                let mut track = track.clone();
                track.loop_duration = (clip.duration > 0.0).then_some(clip.duration);
                tracks.push(track);
            }
        }
        ensure!(!tracks.is_empty(), "model has no animation tracks");
        let index = self.animations.len();
        self.animations.push(AnimationClip { name: name.to_owned(), duration, tracks });
        Ok(index)
    }

    pub fn pose(&self, animation: Option<usize>, time: f32, looping: bool) -> Vec<Mat4> {
        self.pose_with(animation, time, looping, None)
    }

    /// Matrix taking the bind-pose mesh space of a skin to model space for the vertices that
    /// follow joint `slot` of skin `skin` (`pose` is a posed hierarchy of this asset).
    pub fn skin_joint_matrix(&self, pose: &[Mat4], skin: usize, slot: usize) -> Option<Mat4> {
        let skin = self.skins.get(skin)?;
        Some(*pose.get(*skin.joints.get(slot)?)? * *skin.inverse_bind.get(slot)?)
    }

    /// Samples one clip into per-node (translation, rotation, scale, animated).
    fn sample_clip(&self, clip: &AnimationClip, time: f32, looping: bool) -> Vec<(Vec3, Quat, Vec3, bool)> {
        let time = if !time.is_finite() {
            0.0
        } else if looping && clip.duration > 0.0 {
            time.rem_euclid(clip.duration)
        } else {
            time.clamp(0.0, clip.duration)
        };
        let mut trs: Vec<_> = self.nodes.iter().map(|n| (n.translation, n.rotation, n.scale, false)).collect();
        for track in &clip.tracks {
            let sample_time = match (looping, track.loop_duration) {
                (true, Some(duration)) => time.rem_euclid(duration),
                _ => time,
            };
            let v = track.sample(sample_time);
            let (t, r, s, changed) = &mut trs[track.node];
            match track.property {
                Property::Translation => *t = v.truncate(),
                Property::Rotation => *r = Quat::from_array(v.to_array()).normalize(),
                Property::Scale => *s = v.truncate(),
                _ => {}
            }
            *changed = true;
        }
        trs
    }

    /// The Default pose: every node at its authored rest transform.
    fn sample_bind(&self) -> Vec<(Vec3, Quat, Vec3, bool)> {
        self.nodes.iter().map(|n| (n.translation, n.rotation, n.scale, true)).collect()
    }

    /// Clip by index, or the Default pose for `BIND_POSE`; `None` for an unknown index.
    fn sample_or_bind(&self, index: usize, time: f32) -> Option<Vec<(Vec3, Quat, Vec3, bool)>> {
        if index == BIND_POSE {
            return Some(self.sample_bind());
        }
        self.animations.get(index).map(|clip| self.sample_clip(clip, time, true))
    }

    /// Pose with an optional cross-fade to a second clip and model-space bone turns, mirrored
    /// when the tweak asks for it.
    pub fn pose_with(&self, animation: Option<usize>, time: f32, looping: bool, tweak: Option<&PoseTweak>) -> Vec<Mat4> {
        match tweak {
            Some(t) if t.mirror != PoseMirror::None => self.pose_mirrored(animation, time, looping, t),
            _ => self.pose_plain(animation, time, looping, tweak),
        }
    }

    /// The pose reflected across the sagittal plane (`Sides`: left and right bones trade places)
    /// or the coronal plane (`FrontBack`: every limb swings the other way). Each bone's world
    /// matrix is conjugated by the reflection, so it stays a pure rotation. Tweak entries name
    /// the bones of the *result* and are mapped onto the bones they come from.
    fn pose_mirrored(&self, animation: Option<usize>, time: f32, looping: bool, tweak: &PoseTweak) -> Vec<Mat4> {
        let flip = match tweak.mirror {
            PoseMirror::Sides => Vec3::new(-1.0, 1.0, 1.0),
            _ => Vec3::new(1.0, 1.0, -1.0),
        };
        let partner = if tweak.mirror == PoseMirror::Sides { self.mirror_partners() } else { (0..self.nodes.len()).collect() };
        let m3 = glam::Mat3::from_diagonal(flip);
        let reflect = Mat4::from_scale(flip);
        let at = |n: usize| partner.get(n).copied().unwrap_or(n);
        let mut inner = PoseTweak { mirror: PoseMirror::None, ..tweak.clone() };
        inner.turns = tweak.turns.iter().map(|&(n, q)| (at(n), Quat::from_mat3(&(m3 * glam::Mat3::from_quat(q) * m3)))).collect();
        inner.shifts = tweak.shifts.iter().map(|&(n, v)| (at(n), v * flip)).collect();
        inner.hidden = tweak.hidden.iter().map(|&n| at(n)).collect();
        inner.pinned = tweak.pinned.iter().map(|&n| at(n)).collect();
        for layer in inner.lower.iter_mut().chain(inner.layers.iter_mut()) {
            for root in &mut layer.roots {
                *root = at(*root);
            }
        }
        let world = self.pose_plain(animation, time, looping, Some(&inner));
        (0..world.len()).map(|i| reflect * world[at(i)] * reflect).collect()
    }

    /// For each node the node of the opposite side (`.l` <-> `.r`), itself when it has none.
    fn mirror_partners(&self) -> Vec<usize> {
        let names: Vec<&str> = (0..self.nodes.len()).map(|i| self.node_name(i)).collect();
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let other = match (name.strip_suffix(".l"), name.strip_suffix(".r")) {
                    (Some(base), _) => format!("{base}.r"),
                    (_, Some(base)) => format!("{base}.l"),
                    _ => return i,
                };
                names.iter().position(|n| *n == other).unwrap_or(i)
            })
            .collect()
    }

    fn pose_plain(&self, animation: Option<usize>, time: f32, looping: bool, tweak: Option<&PoseTweak>) -> Vec<Mat4> {
        let mut local: Vec<_> = self.nodes.iter().map(|n| n.matrix).collect();
        let first = animation.and_then(|i| self.animations.get(i)).map(|clip| self.sample_clip(clip, time, looping));
        let blend = tweak.and_then(|t| t.blend).filter(|b| b.weight > 0.0);
        let second = blend.and_then(|b| self.sample_or_bind(b.clip, b.time).map(|t| (t, b.weight.clamp(0.0, 1.0))));
        // Cross-fading from the rest pose (no main clip) still blends by weight.
        let first = first.or_else(|| second.as_ref().map(|_| self.sample_bind()));
        let trs = match (first, second) {
            (Some(mut a), Some((b, w))) => {
                for (x, y) in a.iter_mut().zip(b) {
                    if y.3 {
                        *x = (x.0.lerp(y.0, w), x.1.slerp(y.1, w), x.2.lerp(y.2, w), true);
                    }
                }
                Some(a)
            }
            (None, Some((b, _))) => Some(b),
            (a, None) => a,
        };
        // Masked layer: the listed nodes take their animated pose from a separate clip (with its
        // own cross-fade) instead of the main one.
        let mut trs = trs;
        for lower in tweak.into_iter().flat_map(|t| t.lower.iter().chain(&t.layers)).filter(|l| l.clip == BIND_POSE || self.animations.get(l.clip).is_some()) {
            let mut b = self.sample_or_bind(lower.clip, lower.time).unwrap_or_else(|| self.sample_bind());
            if let Some(f) = lower.blend.filter(|f| f.weight > 0.0) {
                if let Some(other) = self.sample_or_bind(f.clip, f.time) {
                    let w = f.weight.clamp(0.0, 1.0);
                    for (x, y) in b.iter_mut().zip(other) {
                        if y.3 {
                            *x = (x.0.lerp(y.0, w), x.1.slerp(y.1, w), x.2.lerp(y.2, w), true);
                        }
                    }
                }
            }
            let mut a = trs.take().unwrap_or_else(|| self.nodes.iter().map(|n| (n.translation, n.rotation, n.scale, false)).collect());
            for &root in &lower.roots {
                for n in self.subtree(root) {
                    if b[n].3 {
                        a[n] = b[n];
                    }
                }
            }
            trs = Some(a);
        }
        if let Some(trs) = trs {
            for (i, (t, r, s, changed)) in trs.into_iter().enumerate() {
                if changed {
                    local[i] = Mat4::from_scale_rotation_translation(s, r, t);
                }
            }
        }
        if let Some(tweak) = tweak {
            for &i in &tweak.pinned {
                if let Some(n) = self.nodes.get(i) {
                    local[i] = n.matrix;
                }
            }
        }
        fn walk(i: usize, parent: Mat4, nodes: &[Node], local: &[Mat4], turns: &[(usize, Quat)], shifts: &[(usize, Vec3)], hidden: &[usize], world: &mut [Mat4]) {
            let mut l = local[i];
            if hidden.contains(&i) {
                l = Mat4::from_scale(Vec3::splat(1e-4));
            }
            world[i] = parent * l;
            if let Some(&(_, turn)) = turns.iter().find(|(n, _)| *n == i) {
                // Rotate the bone about its own pivot by a model-space turn. Done on the world
                // matrix: skeleton roots carry scale, so the parent rotation cannot be extracted.
                let pivot = world[i].w_axis.truncate();
                world[i] = Mat4::from_translation(pivot) * Mat4::from_quat(turn) * Mat4::from_translation(-pivot) * world[i];
            }
            if let Some(&(_, shift)) = shifts.iter().find(|(n, _)| *n == i) {
                world[i].w_axis += shift.extend(0.0);
            }
            for &c in &nodes[i].children {
                walk(c, world[i], nodes, local, turns, shifts, hidden, world);
            }
        }
        let turns: &[(usize, Quat)] = tweak.map_or(&[], |t| &t.turns);
        let hidden: &[usize] = tweak.map_or(&[], |t| &t.hidden);
        let shifts: &[(usize, Vec3)] = tweak.map_or(&[], |t| &t.shifts);
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        let mut children = vec![false; self.nodes.len()];
        for n in &self.nodes {
            for &c in &n.children {
                children[c] = true;
            }
        }
        for (i, child) in children.into_iter().enumerate() {
            if !child {
                walk(i, Mat4::IDENTITY, &self.nodes, &local, turns, shifts, hidden, &mut world);
            }
        }
        world
    }

    /// Nodes carrying a mesh.
    pub fn mesh_nodes(&self) -> Vec<usize> {
        (0..self.nodes.len()).filter(|&i| self.nodes[i].mesh.is_some()).collect()
    }

    /// Mesh nodes whose skinned vertices mostly follow one of `joints` (node indices): each
    /// vertex counts for its strongest joint. Used to pick body parts such as arms and hands.
    pub fn meshes_following(&self, joints: &[usize]) -> Vec<usize> {
        self.mesh_nodes()
            .into_iter()
            .filter(|&i| {
                let (Some(mesh), Some(skin)) = (self.nodes[i].mesh, self.nodes[i].skin) else { return false };
                let skin = &self.skins[skin];
                let (mut inside, mut total) = (0usize, 0usize);
                for p in &self.meshes[mesh] {
                    for (j, w) in p.joints.iter().zip(&p.weights) {
                        let strongest = (0..4).max_by(|&a, &b| w[a].total_cmp(&w[b])).unwrap_or(0);
                        total += 1;
                        inside += usize::from(skin.joints.get(j[strongest] as usize).is_some_and(|n| joints.contains(n)));
                    }
                }
                total > 0 && inside * 2 > total
            })
            .collect()
    }

    /// Bounds of the mesh carried by `node` alone in the bind pose, in metres.
    pub fn node_bounds(&self, node: usize) -> Option<(Vec3, Vec3)> {
        let mesh = self.nodes.get(node)?.mesh?;
        let pose = self.pose(None, 0.0, false);
        let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for p in &self.meshes[mesh] {
            for v in &p.vertices {
                let point = pose[node].transform_point3(v.position.into());
                min = min.min(point);
                max = max.max(point);
            }
        }
        (min.is_finite() && max.is_finite()).then_some((min, max))
    }

    /// `node` and every node below it.
    pub fn subtree(&self, node: usize) -> Vec<usize> {
        let mut out = vec![node];
        let mut i = 0;
        while i < out.len() {
            out.extend(self.nodes[out[i]].children.iter().copied());
            i += 1;
        }
        out
    }

    /// Direct children of `node`.
    pub fn node_children(&self, node: usize) -> &[usize] {
        &self.nodes[node].children
    }

    /// Name of the node, empty when it has none.
    pub fn node_name(&self, node: usize) -> &str {
        self.document.nodes().nth(node).and_then(|n| n.name()).unwrap_or("")
    }

    /// Index of the node with this name.
    pub fn node_index(&self, name: &str) -> Option<usize> {
        self.document.nodes().position(|n| n.name() == Some(name))
    }
}

/// Per-instance deviations from the plain clip pose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoseTweak {
    /// Second clip mixed over the main one.
    pub blend: Option<ClipBlend>,
    /// Model-space rotations applied to bones after animation, as (node index, turn).
    pub turns: Vec<(usize, Quat)>,
    /// Model-space translations of whole subtrees, applied after the turns, as (node index, offset).
    pub shifts: Vec<(usize, Vec3)>,
    /// Node subtrees collapsed to nothing, for parts of a shared asset that should not show.
    pub hidden: Vec<usize>,
    /// Nodes held at their authored (bind) transform whatever the clip says, so that a clip
    /// authored in the rig's space cannot carry a prop away from its own origin. Their
    /// children keep the clip's motion relative to them.
    pub pinned: Vec<usize>,
    /// Mesh nodes not drawn at all. Unlike `hidden` the skeleton is untouched, so skinned parts
    /// can be shown one by one while the pose still drives the rest of the body.
    pub hidden_meshes: Vec<usize>,
    /// Subtrees animated by their own clip instead of the main one (legs under tool clips).
    pub lower: Option<LowerClip>,
    /// More masked layers, applied after `lower` in order (arms holding a grip under an idle clip).
    pub layers: Vec<LowerClip>,
    /// Reflect the whole pose (see `ModelAsset::pose_with`).
    pub mirror: PoseMirror,
}

/// Reflection applied to a finished pose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PoseMirror {
    #[default]
    None,
    /// Left <-> right: a clip authored for one side plays for the other.
    Sides,
    /// Front <-> back: limbs and body trail the opposite way.
    FrontBack,
}

/// Clip index meaning "no animation": the authored Default (rest) pose, usable as a blend or
/// lower-body clip.
pub const BIND_POSE: usize = usize::MAX;

/// Clip driving the subtrees of `roots` regardless of the instance's main clip.
#[derive(Clone, Debug, PartialEq)]
pub struct LowerClip {
    pub roots: Vec<usize>,
    pub clip: usize,
    /// Seconds, looped; may be negative for reversed playback.
    pub time: f32,
    pub blend: Option<ClipBlend>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipBlend {
    pub clip: usize,
    /// Seconds, looped.
    pub time: f32,
    /// 0 = main clip only, 1 = this clip only.
    pub weight: f32,
}

impl Track {
    fn sample(&self, time: f32) -> Vec4 {
        let cubic = self.interpolation == Interpolation::CubicSpline;
        let value = |i| self.values[if cubic { i * 3 + 1 } else { i }];
        let hi = self.times.partition_point(|&t| t <= time);
        if hi == 0 {
            return value(0);
        }
        if hi == self.times.len() {
            return value(hi - 1);
        }
        let lo = hi - 1;
        let dt = self.times[hi] - self.times[lo];
        let t = (time - self.times[lo]) / dt;
        let (a, b) = (value(lo), value(hi));
        match self.interpolation {
            Interpolation::Step => a,
            Interpolation::Linear if self.property == Property::Rotation => Vec4::from(
                Quat::from_array(a.to_array())
                    .slerp(Quat::from_array(b.to_array()), t)
                    .to_array(),
            ),
            Interpolation::Linear => a.lerp(b, t),
            Interpolation::CubicSpline => {
                let (t2, t3) = (t * t, t * t * t);
                a * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + self.values[lo * 3 + 2] * dt * (t3 - 2.0 * t2 + t)
                    + b * (-2.0 * t3 + 3.0 * t2)
                    + self.values[hi * 3] * dt * (t3 - t2)
            }
        }
    }
}

/// Runtime controls for inspecting glTF PBR without rewriting an asset's materials.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelPbrSettings {
    pub metallic_override: Option<f32>,
    pub roughness_override: Option<f32>,
    pub normal_scale: f32,
    pub emission_strength: f32,
    pub ambient: f32,
    pub exposure: f32,
    /// Base color, metallic/roughness, normal, occlusion, emissive textures.
    pub maps: [bool; 5],
    /// 0 PBR, 1 albedo, 2 normals, 3 metallic, 4 roughness, 5 emission.
    pub debug_view: u32,
}
impl Default for ModelPbrSettings {
    fn default() -> Self {
        Self {
            metallic_override: None,
            roughness_override: None,
            normal_scale: 1.0,
            emission_strength: 1.0,
            ambient: 0.025,
            exposure: 1.0,
            maps: [true; 5],
            debug_view: 0,
        }
    }
}

/// Rendering and shadow role of a model, independent of camera visibility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModelLayer {
    #[default]
    World,
    Player,
    Viewmodel,
}

/// Transform maps model metres to world voxels; animation time is in seconds.
#[derive(Clone)]
pub struct ModelInstance {
    pub asset: Arc<ModelAsset>,
    pub transform: Mat4,
    pub animation: Option<usize>,
    pub time: f32,
    pub looping: bool,
    /// Casts sun shadows but is skipped by the camera pass, like a body seen from its own eyes.
    pub shadow_only: bool,
    pub layer: ModelLayer,
    pub lod: crate::ModelLodPolicy,
    /// Cross-fade and bone turns on top of the clip; `None` plays the clip as authored.
    pub pose_tweak: Option<std::sync::Arc<PoseTweak>>,
    /// Materialisation effect of a building under construction; `None` draws the finished model.
    pub build: Option<BuildFx>,
}

/// Scan plane of a building under construction. Every model of one building shares the same
/// values, so all its nodes are cut by one plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BuildFx {
    /// Construction progress, 0..1.
    pub progress: f32,
    /// Bottom centre of the building, world voxels.
    pub base: Vec3,
    /// Unit "up" of the building: the scan plane climbs along it.
    pub up: Vec3,
    /// Building height along `up`, voxels.
    pub height: f32,
}

impl BuildFx {
    /// Progress at which the scan plane reaches the top (`BUILD_SCAN_END` in `model_build.wgsl`);
    /// the rest is the finish flash.
    pub const SCAN_END: f32 = 0.9;

    /// Layout of `ModelTransform::build` and `build_plane` in `model_build.wgsl`.
    pub fn uniform(&self) -> [[f32; 4]; 2] {
        let up = self.up.normalize_or(Vec3::Y);
        [[self.progress.clamp(0.0, 1.0), self.height.max(1.0), 0.0, 1.0], [up.x, up.y, up.z, up.dot(self.base)]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE: &[u8] = include_bytes!("../../../assets/models/animated_cube.gltf");

    #[test]
    fn compressor_glb_keeps_body_and_mechanism_but_contains_no_platform() {
        let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/compressor.glb")).unwrap();
        let names: Vec<_> = asset.document.nodes().map(|node| node.name().unwrap_or("").to_string()).collect();
        assert_eq!(names, ["Compressor_Osnova", "Compressor_Dolbit"]);
        assert_eq!(asset.meshes.len(), 2);
        assert_eq!(asset.meshes[0][0].vertices.len(), 16_993);
        assert_eq!(asset.meshes[1][0].vertices.len(), 1_323);
        assert_eq!(asset.triangle_count(), (34_392 + 2_976) / 3);
        assert_eq!(asset.images.len(), 1);
        assert!(!asset.images[0].pixels.is_empty());
        assert!(asset.document.materials().next().unwrap().pbr_metallic_roughness().base_color_texture().is_some());
        let (min, max) = asset.bounds().unwrap();
        assert!(min.y > -0.01 && max.y > 2.9, "remaining body bounds: {min:?} .. {max:?}");
    }

    #[test]
    fn human_glb_is_a_skinned_textured_body_with_tool_and_movement_clips() {
        let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/human.glb")).unwrap();
        let names: Vec<_> = asset.animations.iter().map(|a| a.name.as_str()).collect();
        for clip in [
            "Anim_Idle", "Anim_Walking", "Anim_Run_Full", "Anim_Fly", "Anim_Fly_Falling", "Anim_Fly_Left", "Anim_Fly_Fall", "Anim_Walking_Down",
            "Anim_Lopata_Idle", "Anim_Lopata_Run", "Anim_Lopata_Kopka", "Anim_Drill_Work",
        ] {
            assert!(names.contains(&clip), "missing clip {clip} in {names:?}");
        }
        assert_eq!(asset.skins.len(), 1);
        assert_eq!(asset.images.len(), 2);
        let (min, max) = asset.bounds().unwrap();
        // Feet on the origin, facing +Z, close to 1.85 m tall.
        assert!(min.y.abs() < 0.05 && (max.y - 1.85).abs() < 0.05, "bounds {min:?} .. {max:?}");
        let idle = asset.animation_index("Anim_Idle");
        let pose = asset.pose(idle, 0.1, true);
        let named = |name: &str| asset.node_index(name).unwrap();
        assert!(pose[named("toes_01.l")].transform_point3(Vec3::ZERO).z > pose[named("foot.l")].transform_point3(Vec3::ZERO).z);
    }

    #[test]
    fn tool_glbs_carry_the_clips_the_game_looks_up() {
        let shovel = ModelAsset::from_slice(include_bytes!("../../../assets/models/shovel.glb")).unwrap();
        for clip in ["Idle_Lopata", "Idle_Lopata_Run", "Lopata_Kopka"] {
            assert!(shovel.animation_index(clip).is_some(), "shovel.glb has no clip {clip}");
        }
        // "Drill_Work" moves the bit; the same-named "Anim_Drill_Work" there is a static pose.
        let drill = ModelAsset::from_slice(include_bytes!("../../../assets/models/hand_drill.glb")).unwrap();
        let clip = drill.animation_index("Drill_Work").expect("hand_drill.glb has no clip Drill_Work");
        assert!(drill.animation_index("Anim_Drill_Work").is_some());
        let (a, b) = (drill.pose(Some(clip), 0.0, true), drill.pose(Some(clip), 0.05, true));
        assert!(a.iter().zip(&b).any(|(x, y)| !x.abs_diff_eq(*y, 1e-4)), "the drill clip does not move");
    }

    #[test]
    fn drill_uses_its_embedded_base_color_texture() {
        let asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/drill.glb")).unwrap();
        let drill = asset.document.materials().find(|m| m.name() == Some("M_Drill")).unwrap();
        let pbr = drill.pbr_metallic_roughness();
        let texture = pbr.base_color_texture().unwrap().texture();
        let image = &asset.images[texture.source().index()];
        assert!(image.width > 0 && image.height > 0 && !image.pixels.is_empty());
        assert!(pbr.roughness_factor() > 0.0);
    }

    #[test]
    fn drill_clips_play_together_and_repeat() {
        let mut asset = ModelAsset::from_slice(include_bytes!("../../../assets/models/drill.glb")).unwrap();
        assert_eq!(asset.animations.len(), 5);
        let combined = asset.combine_animations("drill_loop").unwrap();
        let first = asset.pose(Some(combined), 0.1, true);
        let later = asset.pose(Some(combined), 0.2, true);
        let repeated = asset.pose(Some(combined), asset.animations[combined].duration + 0.1, true);
        assert!(first.iter().zip(&later).filter(|(a, b)| !a.abs_diff_eq(**b, 1e-4)).count() >= 2);
        assert!(first.iter().zip(&repeated).all(|(a, b)| a.abs_diff_eq(*b, 1e-4)));
        let mut body = ModelAsset::from_slice(include_bytes!("../../../assets/models/drill.glb")).unwrap();
        body.select_roots(&["Drill_Top", "Drill_Own", "Drill_Middle", "Куб.003", "Куб.004", "Куб.005"]).unwrap();
        asset.select_roots(&["Drill_Segment"]).unwrap();
        let (lo, hi) = asset.bounds().unwrap();
        assert!(hi.y - lo.y < 0.4 && hi.y - lo.y > 0.3);
        assert!(asset.select_roots(&["Drill_Down"]).is_err());
    }

    #[test]
    fn json_and_glb_preserve_geometry_textures_and_named_animation() {
        for bytes in [
            FIXTURE,
            include_bytes!("../../../assets/models/animated_cube.glb").as_slice(),
        ] {
            let asset = ModelAsset::from_slice(bytes).unwrap();
            assert_eq!(asset.meshes[0][0].indices.len(), 36);
            assert_eq!(asset.images.len(), 5);
            assert_eq!(asset.animation_index("demo"), Some(0));
            let pose = asset.pose(Some(0), 0.5, false);
            assert!(pose[1]
                .transform_point3(Vec3::ZERO)
                .abs_diff_eq(Vec3::new(0.75, 0.0, 0.0), 1e-5));
            assert!((pose[1].transform_vector3(Vec3::Y).length() - 1.25).abs() < 1e-5);
            assert!(pose[1]
                .transform_vector3(Vec3::Z)
                .normalize()
                .abs_diff_eq(Vec3::new(0.5f32.sqrt(), 0.0, 0.5f32.sqrt()), 1e-5));
            assert!(asset.pose(Some(0), 2.5, true)[1].abs_diff_eq(pose[1], 1e-5));
            assert!(asset.pose(Some(0), 100.0, false)[1]
                .abs_diff_eq(asset.pose(Some(0), 2.0, false)[1], 1e-5));
        }
    }

    #[test]
    fn step_cubic_and_shortest_quaternion_path() {
        let mut t = Track {
            node: 0,
            property: Property::Translation,
            interpolation: Interpolation::Step,
            times: vec![0.0, 2.0],
            values: vec![Vec4::ZERO, Vec4::ONE],
            loop_duration: None,
        };
        assert_eq!(t.sample(1.9), Vec4::ZERO);
        assert_eq!(t.sample(2.0), Vec4::ONE);
        t.interpolation = Interpolation::CubicSpline;
        // Tangents are derivatives per second, so a two-second segment must scale them.
        t.values = vec![
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::ONE,
            Vec4::ZERO,
            Vec4::ONE,
            Vec4::ZERO,
        ];
        assert!(t.sample(1.0).abs_diff_eq(Vec4::splat(0.75), 1e-6));
        t.property = Property::Rotation;
        t.interpolation = Interpolation::Linear;
        t.values = vec![Vec4::W, -Vec4::W];
        assert!(t.sample(1.0).abs_diff_eq(Vec4::W, 1e-6));
    }

    #[test]
    fn skin_inverse_bind_and_animation_are_in_the_same_space() {
        let asset =
            ModelAsset::from_slice(include_bytes!("../../../assets/models/skinned_cube.gltf"))
                .unwrap();
        let skin = &asset.skins[0];
        let bind_pose = asset.pose(None, 0.0, false);
        for (&joint, &inverse_bind) in skin.joints.iter().zip(&skin.inverse_bind) {
            assert!((bind_pose[1].inverse() * bind_pose[joint] * inverse_bind)
                .abs_diff_eq(Mat4::IDENTITY, 1e-6));
        }
        let animated = asset.pose(Some(0), 1.0, false);
        let top = Vec3::new(0.0, 1.0, 0.0);
        let deformed =
            (animated[1].inverse() * animated[3] * skin.inverse_bind[1]).transform_point3(top);
        assert!(deformed.abs_diff_eq(
            Vec3::new(0.3 - 0.5 * 0.5f32.sqrt(), 0.7 + 0.5 * 0.5f32.sqrt(), 0.0),
            1e-5
        ));
    }

    fn vertex(u: f32, v: f32) -> Vertex {
        Vertex { position: [u, v, 0.0], normal: [0.0, 0.0, 1.0], uv0: [u, v], uv1: [0.0; 2],
            color: [1.0; 4], tangent: [0.0; 4] }
    }

    #[test]
    fn udim_primitive_splits_per_tile_and_shifts_uvs() {
        // Triangle in tile 1001 (touching u = 1.0), triangle in 1002 sharing no vertex, one in 1012.
        let vertices = vec![
            vertex(0.1, 0.1), vertex(1.0, 0.1), vertex(0.1, 0.9),
            vertex(1.2, 0.2), vertex(1.8, 0.2), vertex(1.2, 0.8),
            // glTF V is inverted: UDIM row 1 sits at v in -1..0.
            vertex(0.2, -0.2), vertex(0.8, -0.2), vertex(0.2, -0.8),
        ];
        let weights = vec![[1.0, 0.0, 0.0, 0.0]; 9];
        let joints = (0..9).map(|i| [i as u16, 0, 0, 0]).collect();
        let p = Primitive { vertices, indices: (0..9).collect(), material: 3, joints, weights, udim_source: None };
        let parts = split_udim(&p, 0, |tile| tile as usize);
        assert_eq!(parts.iter().map(|(tile, _)| *tile).collect::<Vec<_>>(), [1001, 1002, 1011]);
        let parts: Vec<_> = parts.into_iter().map(|(_, p)| p).collect();
        let materials: Vec<_> = parts.iter().map(|p| p.material).collect();
        assert_eq!(materials, [3, 1002, 1011]);
        for part in &parts {
            assert_eq!(part.indices.len(), 3);
            assert!(part.vertices.iter().all(|v| v.uv0.iter().all(|c| (0.0..=1.0).contains(c))));
            assert_eq!(part.joints.len(), part.vertices.len());
        }
        assert_eq!(parts[0].vertices[1].uv0, [1.0, 0.1]);
        assert!((parts[1].vertices[0].uv0[0] - 0.2).abs() < 1e-6);
        assert_eq!(parts[2].joints[0][0], 6);
    }

    #[test]
    fn single_tile_primitive_is_left_alone() {
        let p = Primitive { vertices: vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)],
            indices: vec![0, 1, 2], material: 7, ..Primitive::default() };
        let parts = split_udim(&p, 0, |_| unreachable!());
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].0, 1001);
        assert_eq!(parts[0].1.material, 7);
        assert_eq!(parts[0].1.vertices[1].uv0, [1.0, 0.0]);
    }

    #[test]
    fn udim_tile_materials_resolve_by_name() {
        let names: HashMap<&str, usize> =
            [("Body", 0), ("Body.1002", 1), ("Head_1001", 2), ("Head_1003", 3)].into();
        assert_eq!(udim_material(&names, "Body", 1002), Some(1));
        assert_eq!(udim_material(&names, "Head_1001", 1003), Some(3));
        assert_eq!(udim_material(&names, "Head_1001", 1002), None);
        assert_eq!(udim_material(&names, "Body", 1003), None);
    }

    #[test]
    fn in_memory_loader_requires_embedded_resources() {
        let text = br#"{"asset":{"version":"2.0"},"scenes":[{"nodes":[]}],"buffers":[{"byteLength":4,"uri":"external.bin"}]}"#;
        assert!(ModelAsset::from_slice(text)
            .err()
            .unwrap()
            .to_string()
            .contains("external buffer"));
    }
}
