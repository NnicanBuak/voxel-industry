//! Which pages of each registered stack are resident, and which registration owns an entry.
use super::asset::VirtualTextureSet;
use super::page_table::TileLayout;
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{Arc, Weak},
};

/// Handle kept by every material using a registered texture set. Dropping the last one frees the
/// table range and the slots on the next update.
pub struct VtRegistration {
    /// Header index of each stack (`MaterialUniform::switches.z`); 0 if it could not be placed.
    pub(crate) headers: Vec<u32>,
}

impl VtRegistration {
    pub(crate) fn header(&self, stack: usize) -> u32 {
        self.headers.get(stack).copied().unwrap_or(0)
    }
}

pub(crate) struct TileState {
    pub layout: TileLayout,
    /// Slot + 1 per page (`TileLayout::local`), 0 when not resident.
    pub resident: Vec<u32>,
}

pub(crate) struct StackState {
    pub range: Range<u32>,
    /// Tiles in meta order.
    pub tiles: Vec<TileState>,
}

pub(crate) struct RegistrationState {
    pub id: u64,
    pub handle: Weak<VtRegistration>,
    pub set: Arc<VirtualTextureSet>,
    pub stacks: Vec<StackState>,
}

/// Entry range → (registration id, stack, tile), for routing feedback and loaded pages.
#[derive(Default)]
pub(crate) struct EntryOwners {
    ranges: BTreeMap<u32, (u32, u64, u16, u16)>,
}

impl EntryOwners {
    pub fn insert(&mut self, entries: Range<u32>, registration: u64, stack: usize, tile: usize) {
        self.ranges.insert(entries.start, (entries.end, registration, stack as u16, tile as u16));
    }

    pub fn remove_registration(&mut self, registration: u64) {
        self.ranges.retain(|_, v| v.1 != registration);
    }

    pub fn find(&self, entry: u32) -> Option<(u64, usize, usize)> {
        let (_, &(end, registration, stack, tile)) = self.ranges.range(..=entry).next_back()?;
        (entry < end).then_some((registration, stack as usize, tile as usize))
    }
}
