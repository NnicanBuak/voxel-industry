//! Authoritative state for suspended rail transport.
use std::collections::BTreeMap;

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vi_core::units::RAIL_SCALE;
use vi_core::MaterialId;

use crate::machines::PortKind;
use crate::rail_geometry::{RailAnchor, RailMode, RailPath};

pub const CART_CAPACITY: u32 = 64;
pub const CART_SPEED_M_S: f32 = 2.0;
pub const CART_SPACING_M: f32 = 0.35 * RAIL_SCALE;
pub const DEPOT_CAPACITY: usize = 7;
pub const LINE_CART_CAPACITY: usize = 7;
pub const PARKING_PROGRESS_M: f32 = 0.38 * RAIL_SCALE;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RailEndpoint {
    Port { machine: u32, kind: PortKind },
    Free { section: u32, end: u8 },
    Support { id: u32, end: u8 },
    Ground { anchor: RailAnchor },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RailLane { Upper, Lower }

#[derive(Clone, Copy, Debug)]
pub enum RailBuild {
    Section { from: RailEndpoint, to: RailEndpoint, mode: RailMode },
    Support { anchor: RailAnchor },
    Turnaround { port: RailEndpoint },
    Cart { section: u32, distance_m: f32, lane: RailLane },
}

#[derive(Clone, Debug)]
pub struct RailPort {
    pub machine: u32,
    pub kind: PortKind,
    pub anchor: RailAnchor,
    pub connected: bool,
    pub depot: bool,
}

/// Why a cart in a depot is not moving; derived from state, never stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailWait {
    /// Cart at the end of the line; all depot places are taken.
    DepotFull,
    /// Another cart blocks departure onto the single track.
    TrackBusy,
    /// Empty cart at the source waits for cargo.
    NoCargo,
    /// Cargo stays in the cart: the receiver is full or refuses it.
    ReceiverFull,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RailDepotStatus {
    pub capacity: usize,
    pub line_count: usize,
    pub line_capacity: usize,
    pub complete_line: bool,
    pub waiting: usize,
    pub reserved: usize,
    pub blocked_with_cargo: bool,
}

#[derive(Clone, Debug)]
pub struct RailPlan {
    pub command: RailBuild,
    pub path: Option<RailPath>,
    pub auto_supports: Vec<RailSupport>,
    pub(crate) revision: u64,
    pub(crate) anchors: Option<(RailAnchor, RailAnchor)>,
}

/// What a refused section looked like, so the player can see how to fix it.
#[derive(Clone, Debug)]
pub struct RailFailure {
    /// End anchors as routed by the builder, world voxels.
    pub anchors: (RailAnchor, RailAnchor),
    pub diagnosis: crate::rail_geometry::RailDiagnosis,
    /// Centre of the first blocked cell on the route, world voxels.
    pub blocked_at: Option<glam::Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailBuildError {
    InvalidEndpoint, Occupied, InvalidGeometry, Collision, StalePlan,
    IncompleteLine, DepotFull, CartLimit, TooClose, InUse, NotFound,
}

#[derive(Clone, Debug)]
pub struct RailSection {
    pub id: u32,
    pub from: RailEndpoint,
    pub to: RailEndpoint,
    pub path: RailPath,
    pub(crate) anchors: (RailAnchor, RailAnchor),
    pub(crate) mode: RailMode,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RailSupport {
    pub id: u32,
    pub anchor: RailAnchor,
    pub ground: Vec3,
    pub section: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RailCart {
    pub id: u32,
    pub section: u32,
    pub distance_m: f32,
    pub lane: RailLane,
    pub cargo: BTreeMap<MaterialId, u32>,
    pub phase: RailCartPhase,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RailCartPhase { Travelling, Waiting, Entering { progress_m: f32 }, Parked { slot: u8 }, Turnaround { progress_m: f32 } }

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SavedSection { id: u32, from: RailEndpoint, to: RailEndpoint, a: RailAnchor, b: RailAnchor, mode: SavedRailMode }

/// Keep the original three discriminants used in rail save sections.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum SavedRailMode {
    Auto,
    Straight,
    Corner,
    AuthoredAuto,
    AuthoredStraight,
    AuthoredCorner,
}

impl SavedRailMode {
    fn new(mode: RailMode, legacy: bool) -> Self {
        match (mode, legacy) {
            (RailMode::Auto, true) => Self::Auto,
            (RailMode::Straight, true) => Self::Straight,
            (RailMode::Corner, true) => Self::Corner,
            (RailMode::Auto, false) => Self::AuthoredAuto,
            (RailMode::Straight, false) => Self::AuthoredStraight,
            (RailMode::Corner, false) => Self::AuthoredCorner,
        }
    }

    fn geometry(self) -> (RailMode, bool) {
        match self {
            Self::Auto => (RailMode::Auto, true),
            Self::Straight => (RailMode::Straight, true),
            Self::Corner => (RailMode::Corner, true),
            Self::AuthoredAuto => (RailMode::Auto, false),
            Self::AuthoredStraight => (RailMode::Straight, false),
            Self::AuthoredCorner => (RailMode::Corner, false),
        }
    }
}

/// Separate save section; does not alter the legacy machine encoding.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RailSave {
    sections: Vec<SavedSection>,
    supports: Vec<RailSupport>,
    turnarounds: Vec<RailEndpoint>,
    carts: Vec<RailCart>,
    next_id: u32,
}

impl RailSave {
    pub fn is_empty(&self) -> bool {
        self.sections.is_empty() && self.supports.is_empty() && self.turnarounds.is_empty() && self.carts.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct RailSystem {
    pub(crate) sections: Vec<RailSection>,
    pub(crate) supports: Vec<RailSupport>,
    pub(crate) turnarounds: Vec<RailEndpoint>,
    pub(crate) carts: Vec<RailCart>,
    pub(crate) next_id: u32,
    pub(crate) revision: u64,
}

impl RailSystem {
    pub fn sections(&self) -> &[RailSection] { &self.sections }
    pub fn supports(&self) -> &[RailSupport] { &self.supports }
    pub fn carts(&self) -> &[RailCart] { &self.carts }
    pub fn turnarounds(&self) -> &[RailEndpoint] { &self.turnarounds }
    pub(crate) fn allocate_id(&mut self) -> u32 { self.next_id = self.next_id.max(1); let id = self.next_id; self.next_id += 1; id }
    pub(crate) fn save(&self) -> RailSave {
        RailSave {
            sections: self.sections.iter().map(|s| SavedSection { id: s.id, from: s.from, to: s.to, a: s.anchors.0, b: s.anchors.1, mode: SavedRailMode::new(s.mode, s.path.uses_legacy_geometry()) }).collect(),
            supports: self.supports.clone(), turnarounds: self.turnarounds.clone(), carts: self.carts.clone(), next_id: self.next_id,
        }
    }
    pub(crate) fn restore(save: RailSave, voxel_m: f32) -> Result<Self, RailBuildError> {
        let mut sections = Vec::with_capacity(save.sections.len());
        for s in save.sections {
            let (mode, legacy) = s.mode.geometry();
            let path = RailPath::restore(s.a, s.b, mode, voxel_m, legacy).ok_or(RailBuildError::InvalidGeometry)?;
            sections.push(RailSection { id: s.id, from: s.from, to: s.to, path, anchors: (s.a, s.b), mode });
        }
        if save.carts.iter().any(|c| !c.distance_m.is_finite() || !sections.iter().any(|s| s.id == c.section && (0.0..=s.path.len_m()).contains(&c.distance_m)) || c.cargo.values().map(|&n| n as u64).sum::<u64>() > CART_CAPACITY as u64 ||
            match c.phase { RailCartPhase::Parked { slot } => slot as usize >= DEPOT_CAPACITY, RailCartPhase::Entering { progress_m } | RailCartPhase::Turnaround { progress_m } => !progress_m.is_finite() || progress_m < 0.0, _ => false }) { return Err(RailBuildError::InvalidEndpoint); }
        let mut ids: Vec<u32> = sections.iter().map(|s| s.id).chain(save.supports.iter().map(|s| s.id)).chain(save.carts.iter().map(|c| c.id)).collect();
        ids.sort_unstable();
        if ids.contains(&0) || ids.windows(2).any(|p| p[0] == p[1]) || ids.last().is_some_and(|&id| id == u32::MAX) { return Err(RailBuildError::InvalidEndpoint); }
        let next_id = save.next_id.max(ids.last().copied().unwrap_or(0) + 1);
        let result = Self { sections, supports: save.supports, turnarounds: save.turnarounds, carts: save.carts, next_id, revision: 0 };
        for s in &result.sections {
            for endpoint in [s.from, s.to] {
                match endpoint {
                    RailEndpoint::Free { section, end } if end <= 1 && section != s.id && matches!(result.end(section, end), Some(RailEndpoint::Ground { .. })) => {},
                    RailEndpoint::Free { .. } => return Err(RailBuildError::InvalidEndpoint),
                    RailEndpoint::Support { id, end } if end <= 1 && result.supports.iter().any(|p| p.id == id && p.section.is_none()) => {},
                    RailEndpoint::Support { .. } => return Err(RailBuildError::InvalidEndpoint),
                    _ => {},
                }
            }
        }
        if result.carts.iter().any(|c| result.route(c.section).is_none()) { return Err(RailBuildError::IncompleteLine); }
        Ok(result)
    }
    pub(crate) fn section_lengths(&self, route: &[(u32, bool)]) -> Vec<f32> {
        route.iter().map(|(id, _)| self.sections.iter().find(|s| s.id == *id).unwrap().path.len_m()).collect()
    }

    pub(crate) fn route_position(route: &[(u32, bool)], lengths: &[f32], cart: &RailCart) -> Option<f32> {
        let i = route.iter().position(|(id, _)| *id == cart.section)?;
        let offset = if route[i].1 { lengths[i] - cart.distance_m } else { cart.distance_m };
        Some(lengths[..i].iter().sum::<f32>() + offset)
    }

    pub(crate) fn move_cart(route: &[(u32, bool)], lengths: &[f32], cart: &mut RailCart, position: f32) {
        let mut base = 0.0;
        for (index, (&(id, reversed), &length)) in route.iter().zip(lengths).enumerate() {
            if position <= base + length || index + 1 == route.len() {
                cart.section = id;
                let distance = (position - base).clamp(0.0, length);
                cart.distance_m = if reversed { length - distance } else { distance };
                return;
            }
            base += length;
        }
    }

    pub(crate) fn departure_blocked(&self, route: &[(u32, bool)], lengths: &[f32], cart_id: u32, target: RailLane) -> bool {
        let exit = if target == RailLane::Upper { 0.0 } else { lengths.iter().sum() };
        self.carts.iter().any(|other| {
            other.id != cart_id
                && matches!(other.phase, RailCartPhase::Travelling | RailCartPhase::Waiting)
                && Self::route_position(route, lengths, other)
                    .is_some_and(|p| other.lane != target || (p - exit).abs() < CART_SPACING_M)
        })
    }

    pub(crate) fn free_depot_slot(&self, route: &[(u32, bool)], cart: &RailCart) -> Option<u8> {
        let mut occupied = [false; DEPOT_CAPACITY];
        for other in &self.carts {
            if other.id == cart.id || other.lane != cart.lane || !route.iter().any(|(id, _)| *id == other.section) {
                continue;
            }
            if let RailCartPhase::Parked { slot } = other.phase {
                occupied[slot as usize] = true;
            }
        }
        occupied.iter().position(|&taken| !taken).map(|slot| slot as u8)
    }

    /// A broken route cannot host carts, including ones hidden in the depot.
    /// Preflight the entire edit before changing endpoints or retiring empty carts.
    pub(crate) fn clear_empty_carts(&mut self, sections: &[u32]) -> Result<(), RailBuildError> {
        if self.carts.iter().any(|c| sections.contains(&c.section) && c.cargo.values().any(|&v| v > 0)) {
            return Err(RailBuildError::InUse);
        }
        self.carts.retain(|c| !sections.contains(&c.section));
        Ok(())
    }

    pub(crate) fn detach_machine(&mut self, id: u32) -> Result<(), RailBuildError> {
        let owns = |e: RailEndpoint| matches!(e, RailEndpoint::Port { machine, .. } if machine == id);
        if !self.contains_machine(id) { return Ok(()); }
        let affected: Vec<_> = self.sections.iter().filter(|s| owns(s.from) || owns(s.to))
            .flat_map(|s| self.component(s.id)).collect();
        self.clear_empty_carts(&affected)?;
        for section in &mut self.sections {
            if owns(section.from) { section.from = RailEndpoint::Ground { anchor: section.anchors.0 }; }
            if owns(section.to) { section.to = RailEndpoint::Ground { anchor: section.anchors.1 }; }
        }
        self.turnarounds.retain(|&e| !owns(e));
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }

    pub(crate) fn contains_machine(&self, id: u32) -> bool {
        self.sections.iter().any(|s| [s.from, s.to].iter().any(|e| matches!(e, RailEndpoint::Port { machine, .. } if *machine == id))) ||
            self.turnarounds.iter().any(|e| matches!(e, RailEndpoint::Port { machine, .. } if *machine == id))
    }
    pub(crate) fn connected(&self, endpoint: RailEndpoint) -> bool {
        self.sections.iter().any(|s| s.from == endpoint || s.to == endpoint)
    }

    pub(crate) fn connected_anchor(&self, endpoint: RailEndpoint) -> Option<RailAnchor> {
        self.sections.iter().find_map(|section| {
            if section.from == endpoint {
                Some(section.anchors.0)
            } else if section.to == endpoint {
                Some(section.anchors.1)
            } else {
                None
            }
        })
    }

    fn end(&self, id: u32, end: u8) -> Option<RailEndpoint> {
        let s = self.sections.iter().find(|s| s.id == id)?;
        Some(if end == 0 { s.from } else { s.to })
    }

    fn neighbour(&self, id: u32, end: u8) -> Option<(u32, u8)> {
        match self.end(id, end)? {
            RailEndpoint::Free { section, end } => Some((section, end)),
            RailEndpoint::Ground { .. } => self.sections.iter().find_map(|s| {
                [s.from, s.to].iter().enumerate().find_map(|(i, e)|
                    (*e == RailEndpoint::Free { section: id, end }).then_some((s.id, i as u8)))
            }),
            RailEndpoint::Support { id: support, end: support_end } if support_end <= 1 => self.sections.iter().find_map(|s| {
                [s.from, s.to].iter().enumerate().find_map(|(i, e)|
                    (*e == RailEndpoint::Support { id: support, end: 1 - support_end }).then_some((s.id, i as u8)))
            }),
            _ => None,
        }
    }

    pub(crate) fn component(&self, section: u32) -> Vec<u32> {
        let mut found = vec![section];
        let mut i = 0;
        while i < found.len() {
            for end in [0, 1] {
                if let Some((id, _)) = self.neighbour(found[i], end) {
                    if !found.contains(&id) { found.push(id); }
                }
            }
            i += 1;
        }
        found
    }

    pub(crate) fn attached_section(&self, endpoint: RailEndpoint) -> Option<u32> {
        match endpoint {
            RailEndpoint::Free { section, .. } => Some(section),
            RailEndpoint::Support { id, end } if end <= 1 => self.sections.iter().find(|s| [s.from, s.to].contains(&RailEndpoint::Support { id, end: 1 - end })).map(|s| s.id),
            _ => None,
        }
    }

    pub(crate) fn component_ports(&self, section: u32) -> Vec<RailEndpoint> {
        let component = self.component(section);
        self.sections.iter().filter(|s| component.contains(&s.id)).flat_map(|s| [s.from, s.to]).filter(|e| matches!(e, RailEndpoint::Port { .. })).collect()
    }

    /// Complete route in output-to-input order, or a ring starting at its lowest section ID.
    pub(crate) fn route(&self, section: u32) -> Option<Vec<(u32, bool)>> {
        let mut head = (section, 0u8);
        let mut seen = Vec::new();
        loop {
            if seen.contains(&head.0) {
                if head != (section, 0) { return None; }
                head = (*seen.iter().min()?, 0);
                break;
            }
            seen.push(head.0);
            if self.neighbour(head.0, head.1).is_none() { break; }
            let (id, end) = self.neighbour(head.0, head.1)?;
            head = (id, 1 - end);
        }
        let terminal = self.end(head.0, head.1)?;
        let closed = self.neighbour(head.0, head.1).is_some();
        if !closed && !matches!(terminal, RailEndpoint::Port { .. }) { return None; }
        let mut route = Vec::new();
        let mut current = head;
        loop {
            if route.iter().any(|(id, _)| *id == current.0) { return None; }
            route.push((current.0, current.1 == 1));
            let out = 1 - current.1;
            match self.neighbour(current.0, out) {
                Some(next) if closed && next == head => return Some(route),
                Some(next) => current = next,
                None => {
                    let other = self.end(current.0, out)?;
                    match (terminal, other) {
                        (RailEndpoint::Port { kind: PortKind::Output, .. }, RailEndpoint::Port { kind: PortKind::Input, .. }) => return Some(route),
                        (RailEndpoint::Port { kind: PortKind::Input, .. }, RailEndpoint::Port { kind: PortKind::Output, .. }) => {
                            route.reverse(); for (_, reversed) in &mut route { *reversed = !*reversed; } return Some(route);
                        }
                        _ => return None,
                    }
                }
            }
        }
    }
    pub(crate) fn terminals(&self, route: &[(u32, bool)]) -> Option<(u32, u32)> {
        let &(first, reverse) = route.first()?;
        let &(last, last_reverse) = route.last()?;
        match (self.end(first, u8::from(reverse))?, self.end(last, u8::from(!last_reverse))?) {
            (RailEndpoint::Port { machine: a, kind: PortKind::Output }, RailEndpoint::Port { machine: b, kind: PortKind::Input }) => Some((a, b)),
            _ => None,
        }
    }
    pub fn cart_position(&self, cart: &RailCart) -> Option<Vec3> {
        let s = self.sections.iter().find(|s| s.id == cart.section)?;
        Some(s.path.sample(cart.distance_m).position)
    }
}
