//! SVT tests: page geometry, residency invariants, cache policy, baking round trips, UDIM models,
//! and (ignored, needs a GPU) image comparison against regular PBR textures.
use super::asset::{mip_size, read_record, VirtualTextureSet};
use super::baker::{downsample, extract_page, level_count, LayerKind, LAYER_KINDS};
use super::page_table::{best_entry, decode_entry, map_page, unmap_page, PageTable, TileLayout};
use super::physical_cache::{PhysicalCache, SlotOwner};
use super::residency::EntryOwners;
use super::*;
use crate::model::ModelAsset;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("voxel-industry").join("svt-tests").join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Deterministic generator; tests must not depend on a random seed.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

fn layout(width: u32, height: u32) -> (PageTable, TileLayout) {
    let mut table = PageTable::new();
    let desc = table.alloc(1);
    let tile = TileLayout::new(width, height, level_count(width, height), desc);
    table.alloc(tile.words() - 1);
    (table, tile)
}

#[test]
fn tile_layout_locates_every_entry() {
    for (w, h) in [(128, 128), (1000, 300), (4096, 2048), (129, 1), (8192, 8192)] {
        let (_, tile) = layout(w, h);
        assert!(mip_size(w, tile.levels - 1).max(mip_size(h, tile.levels - 1)) <= PAGE_TEXELS);
        assert_eq!(tile.grid(tile.levels - 1), (1, 1), "{w}Г—{h}: tail must be one page");
        for entry in tile.entries() {
            let (level, x, y) = tile.locate(entry).unwrap();
            assert_eq!(tile.entry(level, x, y), entry);
        }
        assert_eq!(tile.locate(tile.entries().end), None);
    }
    let (_, tile) = layout(8192, 8192);
    assert_eq!(tile.levels, 7, "8K: 64Г—64 pages down to one");
    assert_eq!(tile.page_count(), 4096 + 1024 + 256 + 64 + 16 + 4 + 1);
}

#[test]
fn footprints_partition_finer_levels() {
    for (w, h) in [(1000, 600), (4096, 300), (520, 520)] {
        let (_, tile) = layout(w, h);
        for level in 1..tile.levels {
            for to in 0..level {
                let (gx, gy) = tile.grid(to);
                let mut covered = vec![0u32; (gx * gy) as usize];
                let (px, py) = tile.grid(level);
                for y in 0..py {
                    for x in 0..px {
                        let (xs, ys) = tile.footprint(level, x, y, to);
                        for cy in ys {
                            for cx in xs.clone() {
                                assert_eq!(tile.ancestor(to, cx, cy, level), (x, y), "{w}Г—{h} level {level}в†’{to}");
                                covered[(cy * gx + cx) as usize] += 1;
                            }
                        }
                    }
                }
                assert!(covered.iter().all(|&c| c == 1), "{w}Г—{h}: footprints must cover each page once");
            }
        }
    }
}

#[test]
fn residency_updates_match_brute_force() {
    for (w, h) in [(1000, 600), (2048, 2048), (300, 4000)] {
        let (mut table, tile) = layout(w, h);
        let mut resident = vec![0u32; tile.page_count() as usize];
        let tail = tile.entry(tile.levels - 1, 0, 0);
        resident[tile.local(tail)] = 1;
        map_page(&mut table, &tile, tile.levels - 1, 0, 0, PhysicalPageId(0));
        let mut rng = Lcg(w as u64 * 31 + h as u64);
        let mut next_slot = 1;
        for step in 0..400 {
            let entry = tile.entries().start + rng.next(tile.page_count());
            let (level, x, y) = tile.locate(entry).unwrap();
            let local = tile.local(entry);
            if entry == tail {
                continue;
            }
            if resident[local] == 0 {
                resident[local] = next_slot + 1;
                map_page(&mut table, &tile, level, x, y, PhysicalPageId(next_slot));
                next_slot += 1;
            } else {
                resident[local] = 0;
                unmap_page(&mut table, &tile, &resident, level, x, y);
            }
            for e in tile.entries() {
                let (l, ex, ey) = tile.locate(e).unwrap();
                assert_eq!(table.get(e), best_entry(&tile, &resident, l, ex, ey), "{w}Г—{h} step {step} entry {e}");
                assert!(decode_entry(table.get(e)).is_some(), "the pinned tail keeps every entry valid");
            }
        }
    }
}

#[test]
fn page_table_tracks_dirty_ranges_and_reuses_space() {
    let mut table = PageTable::new();
    table.take_dirty();
    let a = table.alloc(10);
    let b = table.alloc(5);
    assert_eq!((a, b), (1, 11));
    assert_eq!(table.take_dirty(), Some(1..16));
    table.set(12, 7);
    table.set(3, 1);
    assert_eq!(table.take_dirty(), Some(3..13));
    table.set(3, 1);
    assert_eq!(table.take_dirty(), None, "unchanged words are not uploaded");
    table.release(a..a + 10);
    assert_eq!(table.get(3), 0);
    assert_eq!(table.alloc(4), 1, "released ranges are reused first-fit");
    assert_eq!(table.alloc(8), 16, "a range too small is skipped");
}

#[test]
fn physical_cache_evicts_least_recent_unpinned_slots() {
    let owner = |entry| SlotOwner { registration: 1, entry };
    let mut cache = PhysicalCache::new(3);
    let (tail, _) = cache.allocate(owner(1), true, 1, 0).unwrap();
    let (b, _) = cache.allocate(owner(2), false, 1, 0).unwrap();
    let (c, _) = cache.allocate(owner(3), false, 2, 0).unwrap();
    cache.touch(b, 5);
    let (d, evicted) = cache.allocate(owner(4), false, 10, 8).unwrap();
    assert_eq!((d, evicted), (c, Some(owner(3))), "oldest unpinned page goes first");
    assert_eq!((cache.available(4), cache.available(6)), (0, 1));
    assert!(cache.allocate(owner(5), false, 11, 4).is_none(), "pages used since `protect_from` stay");
    let (e, evicted) = cache.allocate(owner(5), false, 11, 6).unwrap();
    assert_eq!((e, evicted), (b, Some(owner(2))));
    assert_eq!(cache.owner(tail), Some(owner(1)), "pinned tails are never evicted");
    assert_eq!((cache.occupied(), cache.pinned()), (3, 1));
    cache.release(e);
    assert_eq!(cache.allocate(owner(6), false, 12, 12).unwrap(), (e, None));
}

#[test]
fn mips_filter_in_linear_light_and_renormalize_normals() {
    let black_white = LayerImage { width: 2, height: 2, rgba: [[0, 0, 0, 0], [255, 255, 255, 255], [0, 0, 0, 0], [255, 255, 255, 255]].concat() };
    let color = downsample(LayerKind::Color, &black_white);
    assert_eq!((color.width, color.height), (1, 1));
    assert_eq!(color.rgba, [188, 188, 188, 128], "sRGB averages in linear light; alpha is linear");
    assert_eq!(downsample(LayerKind::Linear, &black_white).rgba, [128, 128, 128, 128]);
    let normals = LayerImage { width: 2, height: 1, rgba: [[255, 128, 128, 255], [128, 128, 255, 255]].concat() };
    let n = downsample(LayerKind::Normal, &normals).rgba;
    let v = glam::Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32) / 127.5 - 1.0;
    assert!((v.length() - 1.0).abs() < 0.02 && v.x > 0.6 && v.z > 0.6, "averaged normal {v:?} must stay unit length");
}

fn coordinate_image(width: u32, height: u32) -> LayerImage {
    let rgba = (0..height).flat_map(|y| (0..width).flat_map(move |x| [x as u8, y as u8, (x / 256) as u8, 255])).collect();
    LayerImage { width, height, rgba }
}

#[test]
fn pages_carry_wrapped_or_clamped_borders() {
    let image = coordinate_image(200, 100);
    let texel = |page: &[u8], i: usize, j: usize| page[(j * SLOT_TEXELS as usize + i) * 4..][..2].to_vec();
    let clamped = extract_page(&image, 0, 0, false);
    assert_eq!(texel(&clamped, 0, 0), [0, 0]);
    assert_eq!(texel(&clamped, PAGE_BORDER as usize, PAGE_BORDER as usize), [0, 0]);
    assert_eq!(texel(&clamped, PAGE_BORDER as usize + 5, PAGE_BORDER as usize + 7), [5, 7]);
    let wrapped = extract_page(&image, 0, 0, true);
    assert_eq!(texel(&wrapped, 0, 0), [196, 96], "repeat wraps to the opposite edge");
    let right = extract_page(&image, 1, 0, false);
    // Page 1 starts at x = 128; texels past the 200 px edge clamp to x = 199.
    assert_eq!(texel(&right, PAGE_BORDER as usize, PAGE_BORDER as usize), [128, 0]);
    assert_eq!(texel(&right, SLOT_TEXELS as usize - 1, PAGE_BORDER as usize), [199, 0]);
    assert_eq!(texel(&right, 0, PAGE_BORDER as usize), [124, 0], "left border comes from the neighbour page");
}

fn gradient(width: u32, height: u32, tint: [u8; 3]) -> LayerImage {
    let rgba = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let checker = ((x / 64 + y / 64) % 2) as u8;
                [tint[0] / 2 + checker * 60, tint[1] / 2 + (y * 100 / height) as u8, tint[2] / 2 + (x * 100 / width) as u8, 255]
            })
        })
        .collect();
    LayerImage { width, height, rgba }
}

fn flat_normals(width: u32, height: u32) -> LayerImage {
    LayerImage { width, height, rgba: [128u8, 128, 255, 255].repeat((width * height) as usize) }
}

fn bake_to(dir: &std::path::Path, sources: &[StackSource]) -> (PathBuf, BakeReport) {
    let meta_path = dir.join("model.vtmeta");
    let mut pack = std::fs::File::create(meta_path.with_extension("vtpack")).unwrap();
    let (meta, report) = bake_stacks(sources, [7; 32], &mut pack, BakeOptions::default()).unwrap();
    std::fs::write(&meta_path, bincode::serialize(&meta).unwrap()).unwrap();
    (meta_path, report)
}

#[test]
fn bake_round_trip_reads_single_pages() {
    let dir = scratch("round-trip");
    let base = gradient(300, 260, [200, 40, 40]);
    let sources = [StackSource {
        material: 0,
        uv_set: 0,
        repeat: false,
        tiles: vec![
            TileSource { udim: 1001, layers: [Some(base.clone()), None, Some(flat_normals(150, 130)), None, None] },
            TileSource { udim: 1012, layers: [Some(gradient(64, 64, [40, 40, 200])), None, None, None, None] },
        ],
    }];
    let (meta_path, report) = bake_to(&dir, &sources);
    let set = VirtualTextureSet::open(&meta_path).unwrap();
    let stack = &set.meta.stacks[0];
    assert_eq!((stack.cols, stack.rows, stack.layers), (2, 2, 0b101));
    assert_eq!(stack.tiles[0].levels.len(), 3, "300Г—260 в†’ 150Г—130 в†’ 75Г—65 tail");
    assert_eq!((stack.tiles[0].levels[0].pages_x, stack.tiles[0].levels[0].pages_y), (3, 3));
    assert_eq!(stack.tiles[1].levels.len(), 1);
    assert_eq!(report.pages, (9 + 4 + 1) * 2 + 1, "base and upscaled normals per page, one layer on 1012");
    assert!(report.pack_bytes < report.raw_bytes);
    // Page (1, 2) of level 0 is exactly the bordered crop of the source.
    let record = stack.tiles[0].levels[0].records[(2 * 3 + 1) * LAYERS];
    let mut file = std::fs::File::open(meta_path.with_extension("vtpack")).unwrap();
    assert_eq!(read_record(&mut file, record).unwrap(), extract_page(&base, 1, 2, false));
    // The tail page is the box-filtered mip, and was loaded with the set.
    assert_eq!(set.tails[0][0][0], extract_page(&downsample(LAYER_KINDS[0], &downsample(LAYER_KINDS[0], &base)), 0, 0, false));
    assert!(set.tails[0][0][1].is_empty(), "absent layers have no tail");
    assert_eq!(set.tails[0][0][2].len(), SLOT_BYTES, "smaller layers are upscaled into the same grid");
    // A pack from a different bake must not be paired with this index.
    let mut stale = set.meta.clone();
    stale.pack_id ^= 1;
    assert!(VirtualTextureSet::from_meta(stale, meta_path.with_extension("vtpack")).is_err());
    let mut broken = set.meta.clone();
    broken.stacks[0].tiles[0].levels[0].pages_x = 2;
    assert!(broken.validate().is_err());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn streamer_loads_pages_off_thread() {
    let dir = scratch("streamer");
    let sources = [StackSource { material: 0, uv_set: 0, repeat: true, tiles: vec![TileSource { udim: 1001, layers: [Some(gradient(256, 256, [90, 90, 90])), None, None, None, None] }] }];
    let (meta_path, _) = bake_to(&dir, &sources);
    let set = VirtualTextureSet::open(&meta_path).unwrap();
    let mut streamer = streamer::Streamer::new(2);
    let level = &set.meta.stacks[0].tiles[0].levels[0];
    for page in 0..4u32 {
        let records = level.records[page as usize * LAYERS..][..LAYERS].try_into().unwrap();
        streamer.submit(streamer::Job { key: (1, page), pack: set.pack.clone(), records, compressed: false });
        streamer.submit(streamer::Job { key: (1, page), pack: set.pack.clone(), records, compressed: false });
    }
    assert_eq!(streamer.in_flight(), 4, "duplicate requests are merged");
    let mut loaded = Vec::new();
    let start = std::time::Instant::now();
    while loaded.len() < 4 && start.elapsed().as_secs() < 30 {
        match streamer.try_recv() {
            Some(page) => loaded.push(page),
            None => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }
    assert_eq!(loaded.len(), 4);
    for page in loaded {
        let layers = page.layers.unwrap();
        let mips = layers[0].as_ref().unwrap();
        assert_eq!(mips.iter().map(Vec::len).collect::<Vec<_>>(), [SLOT_BYTES, SLOT_BYTES / 4, SLOT_BYTES / 16]);
        assert!(layers[1..].iter().all(Option::is_none));
    }
    assert_eq!(streamer.in_flight(), 0);
    drop(streamer);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn feedback_bits_and_owners_route_entries() {
    assert_eq!(feedback::set_bits(&[0b1001, 0, 1 << 31]), [0, 3, 95]);
    let mut owners = EntryOwners::default();
    owners.insert(10..20, 1, 0, 0);
    owners.insert(20..25, 1, 0, 1);
    owners.insert(40..50, 2, 3, 0);
    assert_eq!(owners.find(9), None);
    assert_eq!(owners.find(10), Some((1, 0, 0)));
    assert_eq!(owners.find(24), Some((1, 0, 1)));
    assert_eq!(owners.find(30), None, "gaps between registrations belong to nobody");
    assert_eq!(owners.find(45), Some((2, 3, 0)));
    owners.remove_registration(1);
    assert_eq!(owners.find(15), None);
}

/// glTF with one primitive spanning `tiles` (UDIM number, texture size). Tile 1001 is material
/// "Body", others "Body.<tile>", each with its own base color and normal map.
pub(crate) fn udim_gltf(tiles: &[(u32, u32, u32)]) -> Vec<u8> {
    use std::fmt::Write;
    let mut bytes: Vec<u8> = Vec::new();
    let (mut positions, mut normals, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &(udim, _, _) in tiles {
        let (col, row) = asset::udim_cell(udim).unwrap();
        let base = positions.len() as u32;
        for (a, b) in [(0.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            positions.push([col as f32 * 1.02 + a - 1.0, row as f32 * 1.02 + b - 0.5, 0.0]);
            normals.push([0.0f32, 0.0, 1.0]);
            uvs.push([col as f32 + a, 1.0 - b - row as f32]);
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut views = String::new();
    for (i, data) in [bytemuck::cast_slice::<_, u8>(&positions), bytemuck::cast_slice(&normals), bytemuck::cast_slice(&uvs), bytemuck::cast_slice(&indices)]
        .into_iter()
        .enumerate()
    {
        write!(views, "{}{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{}}}", if i > 0 { "," } else { "" }, bytes.len(), data.len()).unwrap();
        bytes.extend_from_slice(data);
    }
    let (min_x, max_x) = positions.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[0]), hi.max(p[0])));
    let (min_y, max_y) = positions.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])));
    let png = |image: &LayerImage| {
        let mut out = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_raw(image.width, image.height, image.rgba.clone()).unwrap().write_to(&mut out, image::ImageFormat::Png).unwrap();
        format!("{{\"uri\":\"data:image/png;base64,{}\"}}", base64(&out.into_inner()))
    };
    let (mut images, mut textures, mut materials) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &(udim, w, h)) in tiles.iter().enumerate() {
        let tint = [[220, 60, 40], [40, 200, 60], [50, 80, 230], [220, 200, 40]][i % 4];
        images.push(png(&gradient(w, h, tint)));
        // Gentle ripples: visible in shading, but low frequency so mips barely change them.
        let rgba = (0..h).flat_map(|y| (0..w).flat_map(move |x| {
            let t = ((x as f32 / w as f32) * std::f32::consts::TAU * 2.0).sin() * 0.3;
            let _ = y;
            [((t * 0.5 + 0.5) * 255.0) as u8, 128, ((1.0 - t * t).sqrt() * 0.5 * 255.0 + 127.5) as u8, 255]
        })).collect();
        images.push(png(&LayerImage { width: w, height: h, rgba }));
        textures.push(format!("{{\"source\":{}}}", i * 2));
        textures.push(format!("{{\"source\":{}}}", i * 2 + 1));
        let name = if udim == 1001 { "Body".to_owned() } else { format!("Body.{udim}") };
        materials.push(format!(
            "{{\"name\":\"{name}\",\"pbrMetallicRoughness\":{{\"baseColorTexture\":{{\"index\":{}}},\"metallicFactor\":0,\"roughnessFactor\":0.8}},\"normalTexture\":{{\"index\":{}}}}}",
            i * 2, i * 2 + 1));
    }
    let n = positions.len();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0}}]}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":{n},"type":"VEC3","min":[{min_x},{min_y},0],"max":[{max_x},{max_y},0]}},
{{"bufferView":1,"componentType":5126,"count":{n},"type":"VEC3"}},{{"bufferView":2,"componentType":5126,"count":{n},"type":"VEC2"}},
{{"bufferView":3,"componentType":5125,"count":{},"type":"SCALAR"}}],
"bufferViews":[{views}],"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],
"images":[{}],"textures":[{}],"materials":[{}]}}"#,
        indices.len(), bytes.len(), base64(&bytes), images.join(","), textures.join(","), materials.join(",")
    );
    json.into_bytes()
}

fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let v = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            out.push(if i <= chunk.len() { ALPHABET[(v >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

#[test]
fn udim_model_draws_whole_with_original_uvs_once_virtualized() {
    let dir = scratch("udim-model");
    let bytes = udim_gltf(&[(1001, 512, 512), (1002, 300, 200), (1011, 128, 128)]);
    let mut asset = ModelAsset::from_slice(&bytes).unwrap();
    assert_eq!(asset.meshes[0].len(), 3, "regular rendering splits the primitive per UDIM tile");
    let hash = asset.content_hash();
    let sources = stack_sources(&asset).unwrap();
    assert_eq!(sources.len(), 1, "tile materials join the base material's stack");
    assert_eq!(sources[0].tiles.iter().map(|t| t.udim).collect::<Vec<_>>(), [1001, 1002, 1011]);
    let meta = dir.join("udim.vtmeta");
    let report = bake_model(&asset, &meta, BakeOptions::default()).unwrap();
    assert_eq!(report.tiles, 3);
    let set = Arc::new(VirtualTextureSet::open(&meta).unwrap());
    let stack = &set.meta.stacks[0];
    assert_eq!((stack.cols, stack.rows, stack.layers), (2, 2, 0b101));
    assert_eq!(stack.tiles.iter().map(|t| (t.width, t.height)).collect::<Vec<_>>(), [(512, 512), (300, 200), (128, 128)]);
    let gltf = gltf::Gltf::from_slice(&bytes).unwrap();
    let blob = gltf::import_buffers(&gltf.document, None, None).unwrap();
    let original: Vec<[f32; 2]> = gltf.document.meshes().next().unwrap().primitives().next().unwrap()
        .reader(|b| Some(&blob[b.index()].0)).read_tex_coords(0).unwrap().into_f32().collect();
    asset.attach_virtual_textures(set.clone()).unwrap();
    assert_eq!(asset.meshes[0].len(), 1, "one draw instead of one per tile");
    let uvs: Vec<_> = asset.meshes[0][0].vertices.iter().map(|v| v.uv0).collect();
    assert_eq!(uvs, original, "virtualized UDIM keeps the exported UVs");
    assert_eq!(asset.content_hash(), hash, "the source hash survives the rewrite");
    assert!(asset.images.iter().all(|i| i.pixels.is_empty()), "virtualized maps leave CPU memory");
    assert!(asset.attach_virtual_textures(set).is_err(), "attaching twice is rejected");
    // A pack baked from another model is refused and leaves the asset untouched.
    let mut other = ModelAsset::from_slice(&udim_gltf(&[(1001, 256, 256)])).unwrap();
    assert!(other.attach_virtual_textures(Arc::new(VirtualTextureSet::open(&meta).unwrap())).is_err());
    assert!(other.virtual_textures().is_none());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn file_and_embedded_loads_share_the_pack_hash() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/drill.glb");
    let file = ModelAsset::load(path).unwrap();
    let embedded = ModelAsset::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(file.content_hash(), embedded.content_hash(), "vt-bake loads files, the game embeds bytes");
}

#[test]
fn every_pbr_map_of_the_fixture_is_stacked() {
    let asset = ModelAsset::from_slice(include_bytes!("../../../../assets/models/animated_cube.glb")).unwrap();
    let sources = stack_sources(&asset).unwrap();
    assert_eq!(sources.len(), 1);
    assert!(sources[0].tiles[0].layers.iter().all(Option::is_some), "base, metallic/roughness, normal, occlusion and emission");
}

/// Renders a UDIM model with regular textures and with SVT after streaming settles, and checks
/// they agree; then overflows a tiny cache and exercises the debug views.
#[test]
#[ignore = "requires a native GPU; SVT against regular PBR, streaming and eviction"]
fn svt_matches_regular_pbr_after_streaming() {
    use crate::{wgpu, Camera, GraphicsBackend, ModelInstance, SceneParams, ShadowMode, VoxelRenderer};
    use glam::{Mat4, Vec3};
    let dir = scratch("gpu");
    let bytes = udim_gltf(&[(1001, 2048, 2048), (1002, 1024, 1024), (1011, 512, 512)]);
    let regular = Arc::new(ModelAsset::from_slice(&bytes).unwrap());
    let meta = dir.join("udim.vtmeta");
    bake_model(&regular, &meta, BakeOptions::default()).unwrap();
    let mut virtualized = ModelAsset::from_slice(&bytes).unwrap();
    virtualized.attach_virtual_textures(Arc::new(VirtualTextureSet::open(&meta).unwrap())).unwrap();
    let virtualized = Arc::new(virtualized);

    let gpu = pollster::block_on(crate::Gpu::new(GraphicsBackend::Vulkan.instance(), None)).unwrap();
    let mut world = vi_world::test_util::small_world(32);
    let mut renderer = VoxelRenderer::new(&gpu.device, &gpu.queue, wgpu::TextureFormat::Rgba8UnormSrgb, &world);
    renderer.fog_density = 0.0;
    renderer.shadows = ShadowMode::Off;
    renderer.wait_for_active_pipelines(&gpu.device);
    let size = 512;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("SVT regression"),
        size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = texture.create_view(&Default::default());
    let aim = world.center() + Vec3::Y * (world.generator().surface_radius(Vec3::Y) + 12.0);
    let camera = Camera { position: aim + Vec3::new(0.0, 0.0, 14.0), forward: -Vec3::Z, up: Vec3::Y, fov_y: 55f32.to_radians() };
    let scene = SceneParams {
        helmet_visible: false, flashlight: false,
        sun_dir: Vec3::new(0.2, 0.5, 1.0).normalize(), sun_intensity: 3.0, exposure: 1.0, sun_visibility: 0.0,
        earth_dir: Vec3::Z, earth_radius: 0.01, earth_rotation: 0.0,
        voxel_highlight: None, highlight: None, preview: None, show_flagged_chunks: false, time: 0.0, tick_alpha: 0.0,
    };
    let frame = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld| {
        renderer.set_focus(camera.position);
        renderer.sync(&gpu.device, &gpu.queue, world);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(&gpu.device, &gpu.queue, &mut encoder, &target, (size, size), &camera, &scene);
        gpu.queue.submit([encoder.finish()]);
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    let scaled = |asset: &Arc<ModelAsset>, scale: f32| ModelInstance {
        asset: asset.clone(),
        transform: Mat4::from_translation(aim) * Mat4::from_scale(Vec3::splat(scale)),
        animation: None, time: 0.0, looping: false, shadow_only: false,
        layer: crate::ModelLayer::World, lod: crate::ModelLodPolicy::MeshOnly, build: None, pose_tweak: None,
    };
    let instance = |asset: &Arc<ModelAsset>| scaled(asset, 6.0);
    // Streams until the feedback finds nothing missing for several frames.
    let settle = |renderer: &mut VoxelRenderer, world: &mut vi_world::VoxelWorld| {
        let mut quiet = 0;
        for _ in 0..400 {
            frame(renderer, world);
            let s = renderer.svt_stats();
            quiet = if s.queued == 0 && s.in_flight == 0 && s.uploads_frame == 0 && s.requested_pages > 0 { quiet + 1 } else { 0 };
            if quiet >= 8 {
                break;
            }
        }
        crate::read_texture_rgba8(&gpu, &texture).unwrap()
    };
    let diff = |a: &[u8], b: &[u8], threshold: u8| {
        a.chunks_exact(4).zip(b.chunks_exact(4)).filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(&x, &y)| x.abs_diff(y) > threshold)).count()
    };
    for _ in 0..16 {
        frame(&mut renderer, &mut world);
    }
    let empty = crate::read_texture_rgba8(&gpu, &texture).unwrap();
    renderer.set_models(&gpu.device, &gpu.queue, &[instance(&regular)]).unwrap();
    let reference = settle(&mut renderer, &mut world);
    let regular_calls = renderer.frame_stats().model_draw_calls;
    let model_pixels = diff(&reference, &empty, 8);
    assert!(model_pixels > 20_000, "model not visible: {model_pixels} px");

    renderer.set_models(&gpu.device, &gpu.queue, &[instance(&virtualized)]).unwrap();
    frame(&mut renderer, &mut world);
    assert_eq!(renderer.svt_stats().resident_pages, 3, "the first frame has only the pinned tails");
    let first = crate::read_texture_rgba8(&gpu, &texture).unwrap();
    let streamed = settle(&mut renderer, &mut world);
    let stats = renderer.svt_stats();
    assert_eq!((stats.registrations, stats.pinned_pages), (1, 3), "one registration, one pinned tail per tile");
    assert!(stats.uploads_total > 3, "pages beyond the tails streamed in: {stats:?}");
    assert_eq!(renderer.frame_stats().model_draw_calls, 1);
    assert_eq!(regular_calls, 3, "regular UDIM rendering draws each tile");
    let far = diff(&streamed, &reference, 40);
    assert!(far * 100 < model_pixels, "SVT differs from regular PBR on {far} of {model_pixels} px");
    for (name, image) in [("regular", &reference), ("svt", &streamed), ("svt-first-frame", &first)] {
        image::save_buffer(dir.join(format!("{name}.png")), image, size, size, image::ColorType::Rgba8).unwrap();
    }
    eprintln!("SVT captures in {}; {stats:?}", dir.display());

    // Close-up: the 2048ВІ tile now needs its finest pages.
    renderer.set_models(&gpu.device, &gpu.queue, &[scaled(&regular, 20.0)]).unwrap();
    let close_reference = settle(&mut renderer, &mut world);
    renderer.set_models(&gpu.device, &gpu.queue, &[scaled(&virtualized, 20.0)]).unwrap();
    let close = settle(&mut renderer, &mut world);
    let close_stats = renderer.svt_stats();
    assert!(close_stats.uploads_total > stats.uploads_total + 16, "mip 0 pages streamed: {close_stats:?}");
    let close_pixels = diff(&close_reference, &empty, 8);
    let far = diff(&close, &close_reference, 40);
    assert!(far * 100 < close_pixels, "close-up differs on {far} of {close_pixels} px");
    image::save_buffer(dir.join("svt-close.png"), &close, size, size, image::ColorType::Rgba8).unwrap();
    image::save_buffer(dir.join("regular-close.png"), &close_reference, size, size, image::ColorType::Rgba8).unwrap();
    renderer.set_models(&gpu.device, &gpu.queue, &[instance(&virtualized)]).unwrap();
    settle(&mut renderer, &mut world);
    let mean = streamed.iter().zip(&reference).map(|(&a, &b)| a.abs_diff(b) as u64).sum::<u64>() as f64 / reference.len() as f64;
    assert!(mean < 2.0, "mean channel difference {mean:.2}");

    for view in [SvtDebugView::Residency, SvtDebugView::MipLevel, SvtDebugView::PhysicalPages] {
        renderer.svt.debug_view = view;
        frame(&mut renderer, &mut world);
        let image = crate::read_texture_rgba8(&gpu, &texture).unwrap();
        assert!(diff(&image, &streamed, 24) * 4 > model_pixels, "{view:?} must recolor the model");
    }
    renderer.svt.debug_view = SvtDebugView::Off;

    // 8 MiB holds 16 RGBA8 pages (64 as BC7): the view needs more, so pages are evicted, nothing breaks and the
    // image stays close (coarser mips at worst).
    renderer.svt.budget_mib = 8;
    settle(&mut renderer, &mut world);
    renderer.set_models(&gpu.device, &gpu.queue, &[scaled(&virtualized, 20.0)]).unwrap();
    let small = settle(&mut renderer, &mut world);
    let stats = renderer.svt_stats();
    assert!(stats.capacity_pages <= 64 && stats.evictions_total > 0, "{stats:?}");
    assert!(stats.vram_bytes <= 9 * 1024 * 1024, "{stats:?}");
    assert!(stats.in_flight as u32 <= stats.capacity_pages, "loads are bounded by evictable slots: {stats:?}");
    assert!(diff(&small, &close_reference, 60) * 20 < close_pixels, "tiny cache broke the image");

    image::save_buffer(dir.join("svt-8mib.png"), &small, size, size, image::ColorType::Rgba8).unwrap();
}
