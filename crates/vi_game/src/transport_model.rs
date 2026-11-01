//! Shared low-poly transport meshes in local metres.
use std::sync::Arc;
use anyhow::Result;
use glam::{Mat4, Vec3};
use vi_machines::{MachineKind, Placement, BLOCK_M, BELT_HEIGHT_M};
use vi_render::{ModelAsset, ModelInstance};

const YELLOW: [f32; 4] = [0.92, 0.55, 0.08, 1.0];
const STEEL: [f32; 4] = [0.24, 0.28, 0.31, 1.0];
const DARK: [f32; 4] = [0.045, 0.055, 0.065, 1.0];
#[derive(Default, Clone)]
struct Mesh { positions: Vec<[f32; 3]>, colors: Vec<[f32; 4]> }
impl Mesh {
    fn quad(&mut self, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: [f32; 4]) {
        for [a,b,c] in [[a,b,c],[a,c,d]] {
            if (b-a).cross(c-a).length_squared() < 1e-14 { continue; }
            for v in [a,b,c] { self.positions.push(v.to_array()); self.colors.push(color); }
        }
    }
    // Eight-sided cross section: clipped corners give the housings a manufactured silhouette.
    fn housing(&mut self, center: Vec3, half: Vec3, bevel: f32, color: [f32; 4]) {
        let (x,y,z) = (half.x,half.y,half.z);
        let k = bevel.min(x * 0.45).min(y * 0.45);
        let ring = [(-x+k,-y),(x-k,-y),(x,-y+k),(x,y-k),(x-k,y),(-x+k,y),(-x,y-k),(-x,-y+k)];
        for i in 0..8 {
            let j=(i+1)%8;
            let a = center+Vec3::new(ring[i].0,ring[i].1,-z);
            let b = center+Vec3::new(ring[j].0,ring[j].1,-z);
            let c = center+Vec3::new(ring[j].0,ring[j].1,z);
            let d = center+Vec3::new(ring[i].0,ring[i].1,z);
            self.quad(a,b,c,d,color);
            self.quad(center-Vec3::Z*z,b,a,a,color);
            self.quad(center+Vec3::Z*z,d,c,c,color);
        }
    }
    fn roller(&mut self, center: Vec3, radius: f32, half_width: f32) {
        for i in 0..8 {
            let a = i as f32 * std::f32::consts::TAU/8.0;
            let b = (i+1) as f32 * std::f32::consts::TAU/8.0;
            let p = center + Vec3::new(0.0,a.cos()*radius,a.sin()*radius);
            let q = center + Vec3::new(0.0,b.cos()*radius,b.sin()*radius);
            self.quad(p-Vec3::X*half_width,q-Vec3::X*half_width,q+Vec3::X*half_width,p+Vec3::X*half_width,STEEL);
            self.quad(center-Vec3::X*half_width,q-Vec3::X*half_width,p-Vec3::X*half_width,p-Vec3::X*half_width,YELLOW);
            self.quad(center+Vec3::X*half_width,p+Vec3::X*half_width,q+Vec3::X*half_width,q+Vec3::X*half_width,YELLOW);
        }
    }
    fn finish(self) -> Result<Arc<ModelAsset>> { Ok(Arc::new(ModelAsset::colored_triangles(&self.positions,&self.colors,false)?)) }
}

pub struct TransportModels { belt: Vec<Arc<ModelAsset>>, head: Arc<ModelAsset>, shaft: Arc<ModelAsset> }
impl TransportModels {
    pub fn new() -> Result<Self> {
        let h=BLOCK_M*0.5;
        // NOTE: placeholder monorail segment until the final rail model arrives: pedestal, column,
        // an I-beam along the segment and the carriage hanger. Every wall mask shares it.
        let mut rail=Mesh::default();
        // Dimensions below were drawn for a 0.5 m cell; `k` carries them to the current one.
        let k=BLOCK_M/0.5;
        rail.housing(Vec3::new(0.0,0.03*k,0.0),Vec3::new(h*0.45,0.03*k,h*0.45),0.02*k,STEEL);
        rail.housing(Vec3::new(0.0,0.15*k,0.0),Vec3::new(0.04*k,0.09*k,0.04*k),0.01*k,STEEL);
        rail.housing(Vec3::new(0.0,0.255*k,0.0),Vec3::new(h*0.3,0.03*k,h*0.3),0.015*k,YELLOW);
        rail.housing(Vec3::new(0.0,0.376*k,0.0),Vec3::new(h*0.36,0.012*k,h),0.004*k,STEEL);
        rail.housing(Vec3::new(0.0,0.422*k,0.0),Vec3::new(0.012*k,0.034*k,h),0.004*k,STEEL);
        rail.housing(Vec3::new(0.0,0.466*k,0.0),Vec3::new(h*0.36,0.012*k,h),0.004*k,STEEL);
        for side in [-1.0,1.0] {
            rail.housing(Vec3::new(side*h*0.44,0.39*k,0.0),Vec3::new(0.01*k,0.075*k,0.03*k),0.004*k,YELLOW);
        }
        rail.housing(Vec3::new(0.0,0.31*k,0.0),Vec3::new(h*0.44,0.012*k,0.03*k),0.004*k,YELLOW);
        let mut belts=Vec::new();
        for _ in 0..4 { belts.push(rail.clone().finish()?); }
        let mut head=Mesh::default();
        head.housing(Vec3::new(0.0,BLOCK_M*0.5,0.0),Vec3::new(h,BLOCK_M*0.5,h*0.82),0.07,YELLOW);
        // Recessed belt socket and its metal lip, facing the transport direction.
        head.housing(Vec3::new(0.0,BELT_HEIGHT_M+0.06,h*0.84),Vec3::new(h*0.73,0.10,0.03),0.025,DARK);
        head.housing(Vec3::new(0.0,0.025,h*0.91),Vec3::new(h*0.85,0.025,0.06),0.01,STEEL);
        for side in [-1.0,1.0] {
            head.roller(Vec3::new(0.0,h,side*h*0.4),h*0.55,h*1.01);
        }
        let mut shaft=Mesh::default();
        // Unit-height shaft stretches only between the two fixed-size heads.
        for side in [-1.0,1.0] {
            shaft.housing(Vec3::new(side*h*0.83,0.5,0.0),Vec3::new(0.035,0.5,h*0.60),0.012,YELLOW);
            shaft.housing(Vec3::new(side*h*0.60,0.5,-h*0.63),Vec3::new(0.022,0.5,0.022),0.008,STEEL);
        }
        shaft.housing(Vec3::new(0.0,0.5,-h*0.65),Vec3::new(h*0.62,0.5,0.018),0.008,DARK);
        Ok(Self { belt: belts, head: head.finish()?, shaft: shaft.finish()? })
    }
    pub fn instances(&self, placements: impl Iterator<Item=(Placement, usize)>) -> Vec<ModelInstance> {
        let mut out=Vec::new();
        for (p, mask) in placements {
            let mut add=|asset: &Arc<ModelAsset>, y: f32, height: f32| {
                out.push(ModelInstance { asset: asset.clone(), transform: Mat4::from_scale_rotation_translation(
                    Vec3::new(1.0,height,1.0)*vi_core::units::VOXELS_PER_METRE,p.rotation,
                    p.origin+p.rotation*Vec3::Y*(y*vi_core::units::VOXELS_PER_METRE)), animation: None,time:0.0,looping:false });
            };
            if p.kind==MachineKind::Conveyor { add(&self.belt[mask],0.0,1.0); }
            else {
                let height=p.length_m.max(BLOCK_M*3.0);
                add(&self.head,0.0,1.0);
                add(&self.head,height-BLOCK_M,1.0);
                add(&self.shaft,BLOCK_M,height-2.0*BLOCK_M);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transport_has_shared_meshes_and_fixed_size_heads() {
        let models=TransportModels::new().unwrap();
        let mut lift=Placement::new(MachineKind::Elevator,Vec3::ZERO,glam::Quat::IDENTITY);
        lift.length_m=4.0;
        let instances=models.instances([(lift,0)].into_iter());
        assert_eq!(instances.len(),3);
        let v=vi_core::units::VOXELS_PER_METRE;
        assert!((instances[1].transform.transform_point3(Vec3::ZERO).y-(4.0-BLOCK_M)*v).abs()<1e-4);
        assert_eq!(instances[0].transform.transform_vector3(Vec3::Y),Vec3::Y*v);
        for mask in 0..4 {
            let belt=Placement::new(MachineKind::Conveyor,Vec3::ZERO,glam::Quat::IDENTITY);
            let a=models.instances([(belt,mask),(belt,mask)].into_iter());
            assert!(Arc::ptr_eq(&a[0].asset,&a[1].asset));
        }
    }
}
