//! Point-to-point belt routing on the lattice of the first belt cell.
//!
//! A route is a chain of belt cells. Each cell runs towards the next one, so material spilling
//! off the end of a cell lands on its successor; the last cell keeps the direction the
//! destination asks for. Cells sit one belt block apart on the plane of the start; when the
//! ends differ in height the rise is spread evenly over the chain as a gentle slope.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::f32::consts::FRAC_PI_2;

use glam::{Quat, Vec3};

/// Longest route, in belt cells.
pub const MAX_ROUTE_CELLS: usize = 64;
/// Steepest slope a belt may climb or descend, degrees. Tilted cells leave a gap of
/// `0.5 (1 - cos)` at each joint, still under a voxel here.
pub const MAX_SLOPE_DEG: f32 = 30.0;
/// Slopes gentler than this are laid flat, degrees.
const FLAT_SLOPE_DEG: f32 = 3.0;
/// Extra lattice room around the start and goal cells searched for a detour.
const DETOUR_CELLS: i32 = 6;
/// Cost of a turn in cells: straight runs are preferred over zig-zags.
const TURN_COST: i32 = 2;

/// Base centre of a belt cell (world voxels) and the way its belt runs (local +z).
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub origin: Vec3,
    pub rotation: Quat,
}

/// Why no route was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteError {
    /// Too far for one route.
    TooFar,
    /// Another building stands in the way, or the end is walled in.
    Blocked,
    /// The ends are further apart in height than a belt of this length can climb.
    TooSteep,
}

impl RouteError {
    pub fn describe(self) -> &'static str {
        match self {
            Self::TooFar => "the destination is too far",
            Self::Blocked => "the way is blocked",
            Self::TooSteep => "too steep: move the end farther away or use a lift",
        }
    }
}

/// Headings on the lattice as (x, z) cell steps; heading `k` is the start frame turned `k` × 90° about up.
const HEADINGS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];

fn heading_of(local_forward: Vec3) -> usize {
    (0..4)
        .max_by(|&a, &b| {
            let score = |k: usize| local_forward.x * HEADINGS[k].0 as f32 + local_forward.z * HEADINGS[k].1 as f32;
            score(a).total_cmp(&score(b))
        })
        .unwrap_or(0)
}

/// Cheapest chain of belt cells from `start` to `end`, one `cell_voxels` apart. `blocked` says
/// whether a belt may not stand at a pose; the start and goal cells are never asked.
///
/// With `end_fixed` the last cell sits exactly on `end`, runs the way `end` does and stays
/// level, and the route never arrives from the far side of it; `start_fixed` keeps the first
/// cell level likewise. A rise between the ends is spread evenly over the chain.
pub fn plan(
    start: Pose,
    end: Pose,
    start_fixed: bool,
    end_fixed: bool,
    cell_voxels: f32,
    blocked: &mut dyn FnMut(Pose) -> bool,
) -> Result<Vec<Pose>, RouteError> {
    let inverse = start.rotation.inverse();
    let local = inverse * (end.origin - start.origin) / cell_voxels;
    let goal = (local.x.round() as i32, local.z.round() as i32);
    if goal.0.unsigned_abs() as usize >= MAX_ROUTE_CELLS || goal.1.unsigned_abs() as usize >= MAX_ROUTE_CELLS {
        return Err(RouteError::TooFar);
    }
    let end_heading = heading_of(inverse * end.rotation * Vec3::Z);
    let reach = goal.0.abs().max(goal.1.abs()) + DETOUR_CELLS;
    let lattice = |i: i32, j: i32, heading: usize| Pose {
        origin: start.origin + start.rotation * Vec3::new(i as f32, 0.0, j as f32) * cell_voxels,
        rotation: start.rotation * Quat::from_rotation_y(heading as f32 * FRAC_PI_2),
    };
    let distance = |i: i32, j: i32| (goal.0 - i).abs() + (goal.1 - j).abs();

    type Node = (i32, i32, usize);
    let mut best: HashMap<Node, i32> = HashMap::new();
    let mut parent: HashMap<Node, Node> = HashMap::new();
    let mut open = BinaryHeap::new();
    let mut free: HashMap<(i32, i32), bool> = HashMap::new();
    let origin: Node = (0, 0, 0);
    best.insert(origin, 0);
    open.push(Reverse((distance(0, 0), 0, origin)));
    let mut found = None;
    while let Some(Reverse((_, cost, node))) = open.pop() {
        if best.get(&node).is_some_and(|&known| known < cost) {
            continue;
        }
        let (i, j, heading) = node;
        if (i, j) == goal {
            found = Some(node);
            break;
        }
        for turn in [0usize, 1, 3] {
            let next_heading = (heading + turn) % 4;
            let (ni, nj) = (i + HEADINGS[next_heading].0, j + HEADINGS[next_heading].1);
            if ni.abs() > reach || nj.abs() > reach {
                continue;
            }
            let arriving = (ni, nj) == goal;
            // Arriving against the end's heading would mean crossing the building it feeds.
            if arriving && end_fixed && next_heading == (end_heading + 2) % 4 {
                continue;
            }
            if !arriving && !*free.entry((ni, nj)).or_insert_with(|| !blocked(lattice(ni, nj, next_heading))) {
                continue;
            }
            let next_cost = cost + 1 + if turn == 0 { 0 } else { TURN_COST };
            let next: Node = (ni, nj, next_heading);
            if best.get(&next).is_none_or(|&known| next_cost < known) {
                best.insert(next, next_cost);
                parent.insert(next, node);
                open.push(Reverse((next_cost + distance(ni, nj), next_cost, next)));
            }
        }
    }
    let mut chain = vec![found.ok_or(RouteError::Blocked)?];
    while let Some(&previous) = parent.get(chain.last().ok_or(RouteError::Blocked)?) {
        chain.push(previous);
    }
    chain.reverse();
    if chain.len() > MAX_ROUTE_CELLS {
        return Err(RouteError::TooFar);
    }

    // Spread the rise evenly; each step of the chain advances one cell on the plane.
    let rise = local.y * cell_voxels;
    let steps = chain.len().saturating_sub(1);
    let mut per_step = if steps == 0 { 0.0 } else { rise / steps as f32 };
    let tilt = (per_step / cell_voxels).atan();
    if steps == 0 && rise.abs() > cell_voxels * FLAT_SLOPE_DEG.to_radians().tan() {
        return Err(RouteError::TooSteep);
    }
    if tilt.abs() > MAX_SLOPE_DEG.to_radians() {
        return Err(RouteError::TooSteep);
    }
    let level = tilt.abs() < FLAT_SLOPE_DEG.to_radians();
    if level {
        per_step = 0.0;
    }
    let up = start.rotation * Vec3::Y;
    let mut cells: Vec<Pose> = Vec::with_capacity(chain.len());
    for (index, &(i, j, _)) in chain.iter().enumerate() {
        // A cell runs towards its successor; the last one keeps the end's heading.
        let heading = match chain.get(index + 1) {
            Some(&(_, _, next)) => next,
            None if end_fixed || chain.len() == 1 => end_heading,
            None => chain[index].2,
        };
        let mut cell = lattice(i, j, heading);
        cell.origin += up * (per_step * index as f32);
        let kept_level = level || (index == 0 && start_fixed) || (index == steps && end_fixed);
        if !kept_level {
            // Rotating about local x by -tilt lifts the forward direction by `tilt`.
            cell.rotation *= Quat::from_rotation_x(-tilt);
        }
        cells.push(cell);
    }
    if let (true, Some(last)) = (end_fixed, cells.last_mut()) {
        last.origin = end.origin;
    }
    // The search only knew the flat plane of the start: recheck the cells where they stand.
    let last = cells.len().saturating_sub(1);
    for (index, cell) in cells.iter().enumerate() {
        let sloped = !level && index != 0 && index != last;
        if sloped && blocked(*cell) {
            return Err(RouteError::Blocked);
        }
    }
    Ok(cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(x: f32, z: f32, heading: usize) -> Pose {
        Pose { origin: Vec3::new(x, 0.0, z), rotation: Quat::from_rotation_y(heading as f32 * FRAC_PI_2) }
    }

    fn forward(p: &Pose) -> Vec3 {
        p.rotation * Vec3::Z
    }

    fn straight(start: Pose, end: Pose, end_fixed: bool, blocked: &mut dyn FnMut(Pose) -> bool) -> Result<Vec<Pose>, RouteError> {
        plan(start, end, false, end_fixed, 5.0, blocked)
    }

    #[test]
    fn a_straight_route_runs_along_its_start_and_ends_on_the_end_cell() {
        let cells = straight(pose(0.0, 0.0, 0), pose(0.0, 25.0, 0), true, &mut |_| false).unwrap();
        assert_eq!(cells.len(), 6);
        assert!(cells.iter().all(|c| forward(c).distance(Vec3::Z) < 1e-5));
        assert!(cells.last().unwrap().origin.distance(Vec3::new(0.0, 0.0, 25.0)) < 1e-4);
    }

    #[test]
    fn every_cell_points_at_its_successor_and_the_last_one_faces_the_end_heading() {
        let end = pose(15.0, 20.0, 1);
        let cells = straight(pose(0.0, 0.0, 0), end, true, &mut |_| false).unwrap();
        for pair in cells.windows(2) {
            let step = (pair[1].origin - pair[0].origin).normalize();
            assert!(forward(&pair[0]).distance(step) < 1e-5, "{:?} does not face {:?}", pair[0], pair[1]);
        }
        assert!(forward(cells.last().unwrap()).distance(Vec3::X) < 1e-5);
    }

    #[test]
    fn a_route_prefers_few_turns() {
        let cells = straight(pose(0.0, 0.0, 0), pose(20.0, 20.0, 0), false, &mut |_| false).unwrap();
        let turns = cells.windows(2).filter(|p| forward(&p[0]).distance(forward(&p[1])) > 1e-4).count();
        assert!(turns <= 1, "{turns} turns");
    }

    #[test]
    fn routes_walk_around_blocked_cells_and_never_through_them() {
        // A wall across the straight way, open at one side.
        let mut wall = |p: Pose| (p.origin.z - 10.0).abs() < 1.0 && p.origin.x.abs() < 6.0;
        let cells = straight(pose(0.0, 0.0, 0), pose(0.0, 20.0, 0), true, &mut wall).unwrap();
        assert!(cells.len() > 5);
        for cell in &cells[..cells.len() - 1] {
            assert!(!wall(*cell), "{cell:?} stands in the wall");
        }
    }

    #[test]
    fn walled_in_starts_have_no_route() {
        let mut everything = |_: Pose| true;
        assert_eq!(straight(pose(0.0, 0.0, 0), pose(15.0, 15.0, 0), false, &mut everything).err(), Some(RouteError::Blocked));
    }

    #[test]
    fn a_rise_is_spread_over_the_route_and_a_fixed_end_stays_level() {
        let end = Pose { origin: Vec3::new(0.0, 6.0, 40.0), rotation: Quat::IDENTITY };
        let cells = plan(pose(0.0, 0.0, 0), end, true, true, 5.0, &mut |_| false).unwrap();
        assert_eq!(cells.len(), 9);
        for pair in cells.windows(2) {
            assert!((pair[1].origin.y - pair[0].origin.y - 0.75).abs() < 1e-4, "uneven rise");
        }
        assert!(cells.last().unwrap().origin.distance(end.origin) < 1e-4);
        // Interior cells lean up the slope; the fixed ends lie flat.
        assert!(forward(&cells[0]).y.abs() < 1e-5 && forward(cells.last().unwrap()).y.abs() < 1e-5);
        let lean = forward(&cells[4]).y;
        assert!((lean - (0.75f32 / 5.0).atan().sin()).abs() < 1e-4, "lean {lean}");
        // Descending leans the other way.
        let down = Pose { origin: Vec3::new(0.0, -6.0, 40.0), rotation: Quat::IDENTITY };
        let cells = plan(pose(0.0, 0.0, 0), down, true, true, 5.0, &mut |_| false).unwrap();
        assert!(forward(&cells[4]).y < -0.1);
    }

    #[test]
    fn slopes_steeper_than_a_belt_can_take_are_refused_and_tiny_ones_laid_flat() {
        let high = Pose { origin: Vec3::new(0.0, 12.0, 20.0), rotation: Quat::IDENTITY };
        assert_eq!(plan(pose(0.0, 0.0, 0), high, true, true, 5.0, &mut |_| false).err(), Some(RouteError::TooSteep));
        let barely = Pose { origin: Vec3::new(0.0, 0.2, 40.0), rotation: Quat::IDENTITY };
        let cells = plan(pose(0.0, 0.0, 0), barely, false, false, 5.0, &mut |_| false).unwrap();
        assert!(cells.iter().all(|c| forward(c).y.abs() < 1e-5));
    }

    #[test]
    fn a_fixed_end_is_not_entered_from_its_far_side() {
        // The end runs +z; arriving while heading -z would cross the building behind it.
        let cells = straight(pose(0.0, 0.0, 0), pose(0.0, -10.0, 0), true, &mut |_| false).unwrap();
        let before_last = cells[cells.len() - 2];
        assert!(forward(&before_last).z > -0.5, "arrived against the end heading");
    }
}
