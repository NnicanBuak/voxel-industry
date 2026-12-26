//! Render-only timeline: a worker submission cannot rewind the displayed tick.
//! Cart poses are compact snapshots keyed by cart id, not vector position.
use glam::Vec3;
#[cfg(test)]
use glam::Quat;
use vi_machines::{MachineSystem, rail::{RailCart, RailCartPhase, RailLane}, rail_geometry::RailPose};

const TICK_S: f32 = 1.0 / crate::game::SIM_HZ;
const MAX_SAMPLE_S: f32 = 0.20;
// A cart moves 0.067 m/tick. Discontinuous corrections or recreated tracks
// must snap, rather than visibly fly through terrain to the new rail.
const CART_SNAP_VOXELS: f32 = 2.0 * vi_core::units::VOXELS_PER_METRE;
const DRONE_SNAP_VOXELS: f32 = 3.0 * vi_core::units::VOXELS_PER_METRE;

#[derive(Debug)]
pub(crate) struct SnapshotClock {
    elapsed: f32,
    interval: f32,
    published: bool,
}
impl Default for SnapshotClock {
    fn default() -> Self { Self { elapsed: 0.0, interval: TICK_S, published: false } }
}
impl SnapshotClock {
    pub(crate) fn advance(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 { self.elapsed = (self.elapsed + dt).min(MAX_SAMPLE_S*2.0); }
    }
    pub(crate) fn alpha(&self) -> f32 { (self.elapsed / self.interval).clamp(0.0, 1.0) }
    pub(crate) fn publish(&mut self) {
        // Multiple results can be drained in one frame. Their zero display
        // interval is not a measurement and must not collapse our clock.
        if self.published && self.elapsed > 0.0 {
            let measured = self.elapsed.clamp(TICK_S*0.5, MAX_SAMPLE_S);
            self.interval += (measured - self.interval)*0.45;
        }
        self.published = true;
        self.elapsed = 0.0;
    }
}

#[derive(Clone, Copy, Debug)]
struct CartMotion {
    id: u32,
    section: u32,
    distance_m: f32,
    lane: RailLane,
    start: RailPose,
    end: RailPose,
}
impl CartMotion {
    fn at(&self, alpha: f32) -> RailPose {
        let t=alpha.clamp(0.0,1.0);
        RailPose { position: self.start.position.lerp(self.end.position,t), rotation: self.start.rotation.slerp(self.end.rotation,t) }
    }
    fn target_matches(&self, cart: &RailCart) -> bool {
        self.id == cart.id && self.section == cart.section && self.distance_m == cart.distance_m && self.lane == cart.lane
    }
}

#[derive(Default)]
pub(crate) struct Presentation {
    pub clock: SnapshotClock,
    // Two reusable compact vectors; no MachineSystem clone or per-frame route search.
    carts: Vec<CartMotion>,
    previous_carts: Vec<CartMotion>,
    drone: Option<(Vec3,Vec3)>,
    seeded: bool,
}
impl Presentation {
    pub(crate) fn seed(&mut self, machines: &MachineSystem, drone: Option<Vec3>) {
        if !self.seeded { self.update(machines, drone, 1.0); }
    }
    pub(crate) fn update(&mut self, machines: &MachineSystem, drone: Option<Vec3>, displayed_alpha: f32) {
        self.seeded = true;
        std::mem::swap(&mut self.carts,&mut self.previous_carts);
        self.carts.clear();
        for cart in machines.rails().carts().iter().filter(|c| !matches!(c.phase,RailCartPhase::Parked{..})) {
            let Some(end)=machines.rail_cart_pose(cart) else { continue };
            let old = self.previous_carts.binary_search_by_key(&cart.id, |c| c.id).ok().map(|i|self.previous_carts[i]);
            self.carts.push(new_cart_motion(cart, end, old, displayed_alpha));
        }
        self.carts.sort_unstable_by_key(|c|c.id);
        self.drone = drone.map(|end| {
            let start = self.drone.filter(|(_, old_end)| old_end.distance(end) <= DRONE_SNAP_VOXELS)
                .map_or(end, |(a,b)| a.lerp(b, displayed_alpha.clamp(0.0,1.0)));
            (start,end)
        });
    }
    pub(crate) fn cart_pose(&self, machines:&MachineSystem, cart:&RailCart, alpha:f32) -> Option<RailPose> {
        // Direct scenario/editor edits outside a simulation tick have no
        // current sample. Use their exact pose; never interpolate stale data.
        self.carts.binary_search_by_key(&cart.id,|c|c.id).ok().map(|i|&self.carts[i])
            .filter(|m| m.target_matches(cart)).map(|m|m.at(alpha)).or_else(|| machines.rail_cart_pose(cart))
    }
    pub(crate) fn drone_position(&self, current:Vec3, alpha:f32) -> Vec3 {
        self.drone.filter(|(_,end)| *end == current)
            .map_or(current, |(a,b)|a.lerp(b,alpha.clamp(0.0,1.0)))
    }
}

fn new_cart_motion(cart: &RailCart, end: RailPose, old: Option<CartMotion>, displayed_alpha: f32) -> CartMotion {
    let start = old.filter(|m| m.id == cart.id && m.lane == cart.lane &&
        m.end.position.distance(end.position) <= CART_SNAP_VOXELS)
        // Continue from the actually evaluated previous pose if publication
        // arrives early, instead of skipping to the previous endpoint.
        .map_or(end, |m|m.at(displayed_alpha));
    CartMotion { id:cart.id, section:cart.section, distance_m:cart.distance_m, lane:cart.lane, start, end }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vi_machines::rail::RailCartPhase;
    fn pose(x:f32, angle:f32)->RailPose { RailPose{position:Vec3::X*x,rotation:Quat::from_rotation_y(angle)} }
    fn cart(id:u32,distance_m:f32,lane:RailLane)->RailCart {
        RailCart{id,section:1,distance_m,lane,cargo:Default::default(),phase:RailCartPhase::Travelling}
    }
    #[test]
    fn snapshot_clock_is_monotonic_between_publications_at_high_and_low_fps() {
        for fps in [15.0,30.0,60.0,144.0,240.0] {
            let mut clock=SnapshotClock::default(); clock.publish();
            let mut last=0.0;
            for _ in 0..(fps as usize*2) {
                clock.advance(1.0/fps);
                let a=clock.alpha(); assert!(a>=last && a<=1.0); last=a;
            }
            assert_eq!(last,1.0);
            clock.publish(); assert_eq!(clock.alpha(),0.0);
        }
    }
    #[test]
    fn publication_only_restarts_phase_and_learns_irregular_cadence() {
        let mut clock=SnapshotClock::default(); clock.publish();
        for dt in [0.010,0.012,0.018,0.066,0.100] { clock.advance(dt); }
        let a=clock.alpha(); assert_eq!(a,1.0);
        clock.publish();
        let slow=clock.interval; assert!(slow>TICK_S);
        clock.publish(); assert_eq!(clock.interval,slow,"same-frame queued result is not a new cadence sample");
        clock.advance(0.010); assert!(clock.alpha()>0.0 && clock.alpha()<0.3);
        let a=clock.alpha(); clock.advance(0.010); assert!(clock.alpha()>a);
        for _ in 0..16 { clock.advance(TICK_S); clock.publish(); }
        assert!((clock.interval-TICK_S).abs()<0.0001);
    }
    #[test]
    fn one_tick_flight_segments_never_rewind_across_jittered_publications() {
        // Flight position is intrinsically from -> to; contiguous segments
        // do not need an index match or a second per-grain snapshot. Results
        // can arrive irregularly and occasionally be drained in a burst.
        for fps in [15.0,60.0,144.0] {
            let cadence=[0.033,0.070,0.017,0.100,0.016,0.034];
            let mut clock=SnapshotClock::default();clock.publish();
            let mut now=0.0;let mut next=cadence[0];let mut tick=0usize;let mut previous=0.0;
            let mut interior=0;
            for _ in 0..(fps as usize*3) {
                let dt=1.0/fps;now+=dt;clock.advance(dt);
                while now>=next { tick+=1;clock.publish();next+=cadence[tick%cadence.len()]; }
                let alpha=clock.alpha();
                // Same math the GPU uses for a one-tick flight between its
                // authoritative start and end; no physics extrapolation.
                let position=tick as f32+alpha;
                assert!(position>=previous-1e-6 && position<=tick as f32+1.0);
                if alpha>0.0 && alpha<1.0 {interior+=1;}
                previous=position;
            }
            if fps>=60.0 {assert!(interior>fps as usize/2,"{fps} FPS lacked intermediate flight samples");}
        }
    }

    #[test]
    fn cart_motion_keeps_identity_across_early_arrival_and_reordering() {
        let a=cart(7,0.0,RailLane::Upper); let b=cart(1,0.0,RailLane::Upper);
        let old_a=new_cart_motion(&a,pose(0.0,0.0),None,1.0);
        let old_b=new_cart_motion(&b,pose(8.0,0.0),None,1.0);
        let a=cart(7,0.06,RailLane::Upper); let b=cart(1,0.06,RailLane::Upper);
        let m=new_cart_motion(&a,pose(0.6,0.3),Some(old_a),1.0);
        let n=new_cart_motion(&b,pose(8.6,0.1),Some(old_b),1.0);
        let visible=m.at(0.4);
        let a=cart(7,0.12,RailLane::Upper);
        let next=new_cart_motion(&a,pose(1.2,0.6),Some(m),0.4);
        assert!(next.at(0.0).position.abs_diff_eq(visible.position,1e-6));
        assert!(next.at(0.0).rotation.abs_diff_eq(visible.rotation,1e-6));
        assert_eq!(next.at(1.0).position,Vec3::X*1.2);
        // If a deleted/reordered cart would have occupied an old array index,
        // the id check prevents the new cart from inheriting that trajectory.
        let wrong=new_cart_motion(&a,pose(1.2,0.6),Some(n),0.4);
        assert_eq!(wrong.start.position,wrong.end.position);
        let teleported=new_cart_motion(&a,pose(200.0,0.0),Some(m),0.4);
        assert_eq!(teleported.start.position,teleported.end.position);
        let flipped=cart(7,0.12,RailLane::Lower);
        let flipped=new_cart_motion(&flipped,pose(1.2,3.14),Some(m),0.4);
        assert_eq!(flipped.start.rotation,flipped.end.rotation);
    }
}
