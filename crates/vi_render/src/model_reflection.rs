//! Triangle visibility for reflections on glTF surfaces. A compact, stackless CPU-built
//! BVH, uploaded only when the nearby model poses change. The reflected surface radiance
//! is a cheap single-bounce approximation, not recursive PBR.
use glam::Vec3;
use wgpu::util::DeviceExt;

const MAX_TRIANGLES: usize = 200_000;
const LEAF_TRIANGLES: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct Triangle {
    pub points: [Vec3; 3],
    pub base: Vec3,
    pub emission: [f32; 4],
    pub build_level: f32,
    pub build_plane: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Record {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    base: [f32; 4],
    emission: [f32; 4],
    plane: [f32; 4],
}

impl Record {
    fn empty() -> Self {
        bytemuck::Zeroable::zeroed()
    }

    fn header(count: usize, complete: bool) -> Self {
        let mut r = Self::empty();
        r.a[0] = count as f32;
        r.a[1] = complete as u32 as f32;
        r
    }

    fn triangle(t: &Triangle) -> Self {
        Self {
            a: t.points[0].extend(1.0).to_array(),
            b: t.points[1].extend(0.0).to_array(),
            c: t.points[2].extend(t.build_level).to_array(),
            base: t.base.extend(0.0).to_array(),
            emission: t.emission,
            plane: t.build_plane,
        }
    }
}

fn encode(triangles: &mut [Triangle]) -> Vec<Record> {
    fn centroid(t: &Triangle) -> Vec3 { (t.points[0] + t.points[1] + t.points[2]) / 3.0 }
    fn node(tris: &mut [Triangle], records: &mut Vec<Record>) {
        let at = records.len();
        records.push(Record::empty());
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut cmin = lo;
        let mut cmax = hi;
        for t in tris.iter() {
            for p in t.points { lo = lo.min(p); hi = hi.max(p); }
            cmin = cmin.min(centroid(t));
            cmax = cmax.max(centroid(t));
        }
        if tris.len() <= LEAF_TRIANGLES {
            records.extend(tris.iter().map(Record::triangle));
        } else {
            let extent = cmax - cmin;
            let axis = if extent.x >= extent.y && extent.x >= extent.z { 0 }
                else if extent.y >= extent.z { 1 } else { 2 };
            let mid = tris.len() / 2;
            tris.select_nth_unstable_by(mid, |a, b| centroid(a)[axis].total_cmp(&centroid(b)[axis]));
            let (left, right) = tris.split_at_mut(mid);
            node(left, records);
            node(right, records);
        }
        let next = records.len() as f32;
        records[at].a = lo.extend(0.0).to_array();
        records[at].b = hi.extend(next).to_array();
    }
    let mut records = vec![Record::header(1, true)];
    if !triangles.is_empty() { node(triangles, &mut records); }
    records[0] = Record::header(records.len(), true);
    records
}

pub(crate) struct ReflectionScene {
    layout: wgpu::BindGroupLayout,
    buffer: wgpu::Buffer,
    pub group: wgpu::BindGroup,
    capacity: u64,
    pub max_triangles: usize,
}

impl ReflectionScene {
    pub fn new(device: &wgpu::Device, layout: wgpu::BindGroupLayout) -> Self {
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model reflection BVH"),
            contents: bytemuck::bytes_of(&Record::header(1, false)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let group = Self::group(device, &layout, &buffer);
        let limit = (device.limits().max_storage_buffer_binding_size as u64).min(device.limits().max_buffer_size);
        // Fewer than two records per triangle, plus the header.
        let max_triangles = MAX_TRIANGLES.min(((limit / std::mem::size_of::<Record>() as u64).saturating_sub(1) / 2) as usize);
        Self { layout, buffer, group, capacity: std::mem::size_of::<Record>() as u64, max_triangles }
    }

    fn group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model reflection BVH"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        })
    }

    /// An incomplete BVH must not pretend that omitted models are transparent.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, triangles: Option<Vec<Triangle>>) {
        let records = match triangles {
            Some(mut tris) if tris.len() <= self.max_triangles => encode(&mut tris),
            _ => vec![Record::header(1, false)],
        };
        let bytes = bytemuck::cast_slice(&records);
        let size = bytes.len() as u64;
        if size > self.capacity {
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("model reflection BVH"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.group = Self::group(device, &self.layout, &self.buffer);
            self.capacity = size;
        }
        queue.write_buffer(&self.buffer, 0, bytes);
        crate::renderer::note_upload(bytes.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bvh_skip_links_cover_all_triangles_and_empty_scene_is_valid() {
        let make = |x: f32| Triangle {
            points: [Vec3::new(x,0.0,0.0), Vec3::new(x,1.0,0.0), Vec3::new(x,0.0,1.0)],
            base: Vec3::ONE, emission: [0.0; 4], build_level: 1e9, build_plane: [0.0;4],
        };
        let mut tris: Vec<_> = (0..17).map(|i| make(i as f32)).collect();
        let data = encode(&mut tris);
        assert_eq!(data[0].a[0] as usize, data.len());
        assert_eq!(data[1].b[3] as usize, data.len());
        assert_eq!(data.iter().skip(1).filter(|r| r.a[3] == 1.0).count(), 17);
        for (i,r) in data.iter().enumerate().skip(1).filter(|(_,r)| r.a[3] == 0.0) {
            assert!(r.b[3] as usize > i && r.b[3] as usize <= data.len());
        }
        assert_eq!(encode(&mut [])[0].a, [1.0,1.0,0.0,0.0]);
    }
}
