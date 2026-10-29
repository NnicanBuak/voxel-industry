use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry};

use crate::machines::MachineKind;

pub const SHOVEL_PORTIONS: [u32; 4] = [100, 200, 400, 800];
pub const VACUUM_CAPACITIES: [u32; 4] = [3200, 6400, 12800, 25600];
pub const VACUUM_RATES: [u32; 4] = [400, 800, 1200, 2400];

#[derive(Clone, Debug, Deserialize)]
pub struct ProgressionConfig {
    pub tool_strength: [f32; 4],
    pub shovel_capacity_voxels: [u32; 4],
    pub backpack_capacity_voxels: [u32; 4],
    pub dynamite_energy: [f32; 4],
    pub jetpack: [JetLevel; 4],
    pub quota_growth: f64,
    pub quotas: Vec<QuotaRule>,
    pub building_prices: Vec<BuildingPrice>,
    pub meteors: MeteorConfig,
}

/// One jetpack level.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct JetLevel {
    /// Seconds of continuous thrust that fill the overload gauge.
    pub fill_s: f32,
    /// Upward acceleration added on top of cancelling the local pull, m/s².
    pub lift_m_s2: f32,
    /// Rise rate the thrust stops adding speed at, m/s.
    pub max_rise_m_s: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct QuotaRule {
    pub material: String,
    pub starts_at: u32,
    pub initial_voxels: u32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct BuildingPrice {
    pub kind: MachineKind,
    pub credits: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub struct MeteorConfig {
    pub radii_m: [f32; 3],
    /// Impact energy of each class, kJ.
    pub energy_kj: [f32; 3],
    /// Mean time between falls of each class over the whole planet, simulated seconds.
    pub mean_interval_s: [f32; 3],
    pub speed_m_s: f32,
    pub lifetime_s: f32,
}

impl ProgressionConfig {
    pub fn load_default() -> anyhow::Result<Self> {
        Ok(ron::from_str(include_str!("../../../assets/progression.ron"))?)
    }

    pub fn quota_for(&self, quota: u32, materials: &MaterialRegistry) -> BTreeMap<MaterialId, u32> {
        self.quotas.iter().filter(|rule| quota >= rule.starts_at).filter_map(|rule| {
            materials.id(&rule.material).map(|id| {
                let exponent = quota.saturating_sub(rule.starts_at);
                let required = (rule.initial_voxels as f64 * self.quota_growth.powi(exponent.min(i32::MAX as u32) as i32)).ceil();
                (id, required.min(u32::MAX as f64) as u32)
            })
        }).collect()
    }

    pub fn building_price(&self, kind: MachineKind) -> Option<f64> {
        self.building_prices.iter().find(|price| price.kind == kind).map(|price| price.credits)
    }
}

/// A delivered upgrade waiting on the launch platform.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewardParcel {
    pub id: u64,
    pub reward: Reward,
    pub level: Option<u8>,
    pub delivered_tick: u64,
}

impl RewardParcel {
    pub fn label(&self) -> String {
        let name = match self.reward {
            Reward::Shovel => "Shovel", Reward::Hammer => "Hammer", Reward::Vacuum => "Vacuum",
            Reward::Drill => "Hand drill", Reward::Backpack => "Backpack", Reward::Dynamite => "Dynamite",
            Reward::Jetpack => "Jetpack", Reward::Building(kind) => kind.display_name(),
        };
        self.level.map_or_else(|| name.to_string(), |level| format!("{name} {}", roman(level)))
    }
}

/// Buildings are unlocked one at a time in this order, and only once every tool upgrade has been
/// taken.
pub const BUILDING_ORDER: [MachineKind; 5] = [
    MachineKind::Conveyor,
    MachineKind::Elevator,
    MachineKind::Drill,
    MachineKind::FlyingDrill,
    MachineKind::GravityGenerator,
];

/// What a reward card shows.
#[derive(Clone, Debug)]
pub struct CardInfo {
    pub title: String,
    /// Level the card brings the tool or backpack to, `None` for a building.
    pub level: Option<u8>,
    pub description: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Reward {
    Shovel,
    Hammer,
    Vacuum,
    Drill,
    Backpack,
    Dynamite,
    Jetpack,
    Building(MachineKind),
}

impl Reward {
    pub fn branch(self) -> u8 {
        match self {
            Reward::Shovel | Reward::Vacuum => 0,
            Reward::Hammer | Reward::Drill => 1,
            Reward::Backpack => 2,
            Reward::Dynamite => 3,
            Reward::Jetpack => 5,
            Reward::Building(_) => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CampaignProgress {
    pub shovel: u8,
    pub hammer: u8,
    pub vacuum: u8,
    pub drill: u8,
    pub backpack: u8,
    pub dynamite: u8,
    /// 0: no jetpack.
    pub jetpack: u8,
    pub buildings: HashSet<MachineKind>,
    pub offers: Vec<Reward>,
    /// Indices of the selected cards in `offers` for the current quota.
    pub selected_offers: Vec<usize>,
    pub quota: u32,
    pub parcels: Vec<RewardParcel>,
}

impl Default for CampaignProgress {
    fn default() -> Self {
        Self {
            parcels: Vec::new(),
            shovel: 1, hammer: 1, vacuum: 0, drill: 0, backpack: 0, dynamite: 0, jetpack: 0,
            buildings: HashSet::from([MachineKind::Block]), offers: Vec::new(), selected_offers: Vec::new(), quota: 1,
        }
    }
}

impl CampaignProgress {
    /// Scenario and debug helper: max every equipment upgrade and unlock every building.
    pub fn grant_all_upgrades_and_buildings(&mut self) {
        self.shovel = 4;
        self.hammer = 4;
        self.vacuum = 4;
        self.drill = 4;
        self.backpack = 4;
        self.dynamite = 4;
        self.jetpack = 4;
        self.buildings.extend(MachineKind::ALL);
    }

    /// Cards that could be offered now: tool and backpack upgrades first; the next building in
    /// [`BUILDING_ORDER`] only when no upgrade is left.
    pub fn next_rewards(&self) -> Vec<Reward> {
        if !self.parcels.is_empty() { return self.projected().next_rewards(); }
        let mut rewards = Vec::new();
        if self.shovel < 4 { rewards.push(Reward::Shovel); }
        if self.shovel == 4 && self.vacuum == 0 { rewards.push(Reward::Vacuum); }
        if (1..4).contains(&self.vacuum) { rewards.push(Reward::Vacuum); }
        if self.hammer < 4 { rewards.push(Reward::Hammer); }
        if self.hammer == 4 && self.drill == 0 { rewards.push(Reward::Drill); }
        if (1..4).contains(&self.drill) { rewards.push(Reward::Drill); }
        if self.vacuum > 0 && self.backpack < 4 { rewards.push(Reward::Backpack); }
        if self.drill > 0 && self.dynamite == 0 { rewards.push(Reward::Dynamite); }
        if (1..4).contains(&self.dynamite) { rewards.push(Reward::Dynamite); }
        if self.jetpack < 4 { rewards.push(Reward::Jetpack); }
        if rewards.is_empty() {
            if let Some(&kind) = BUILDING_ORDER.iter().find(|kind| !self.buildings.contains(kind)) {
                rewards.push(Reward::Building(kind));
            }
        }
        rewards
    }

    /// Creates a stable draw for a quota. A preview copy is advanced after each card so two
    /// cards from one branch can describe successive levels without offering a third.
    pub fn refresh_offers(&mut self, quota: u32) {
        self.quota = quota.max(1);
        self.selected_offers.clear();
        let mut preview = self.projected();
        preview.offers.clear();
        let mut branch_counts = [0u8; 6];
        let mut seed = (quota as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
        self.offers.clear();
        // A card may continue a branch drawn earlier in this offer, but never open a branch that
        // only an earlier card would unlock: each card must be usable when picked alone.
        // Keep the exact rewards available at the start of this offer. Branch IDs group
        // sequential unlocks (shovel/vacuum and hammer/drill), so filtering by branch alone
        // could put the next tool in the same offer as the previous tool's level IV card.
        let open = self.next_rewards();
        for slot in 0..3 {
            let mut candidates: Vec<_> = preview.next_rewards().into_iter()
                .filter(|reward| matches!(reward, Reward::Building(_)) || open.contains(reward))
                // Two cards of one upgrade branch read as successive levels; buildings must stay
                // in order, so one building card per offer.
                .filter(|reward| branch_counts[reward.branch() as usize] < if matches!(reward, Reward::Building(_)) { 1 } else { 2 })
                .collect();
            if slot < 2 {
                // The two tool lines come first: slot 0 prefers shovel/vacuum, slot 1
                // hammer/drill, each falling back to the other line until both are maxed out.
                let preferred = slot as u8;
                let core: Vec<_> = candidates.iter().copied().filter(|r| r.branch() == preferred).collect();
                let other: Vec<_> = candidates.iter().copied().filter(|r| r.branch() == 1 - preferred).collect();
                if !core.is_empty() { candidates = core; } else if !other.is_empty() { candidates = other; }
            }
            if candidates.is_empty() { break; }
            // Small deterministic PRNG: the offer stays the same when the menu is reopened,
            // while each quota gets a different draw.
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let reward = candidates.swap_remove((seed as usize) % candidates.len());
            branch_counts[reward.branch() as usize] += 1;
            self.offers.push(reward);
            preview.grant(reward);
        }
    }

    pub fn required_choices(&self) -> usize {
        self.offers.len().min(2)
    }

    pub fn toggle_offer(&mut self, index: usize) -> bool {
        if index >= self.offers.len() { return false; }
        if let Some(position) = self.selected_offers.iter().position(|&selected| selected == index) {
            self.selected_offers.remove(position);
            return true;
        }
        if self.selected_offers.len() >= self.required_choices() { return false; }
        self.selected_offers.push(index);
        self.selected_offers.sort_unstable();
        true
    }

    pub fn choices_complete(&self) -> bool {
        self.selected_offers.len() == self.required_choices()
    }

    /// Pending deliveries count for offers, but do not unlock equipment until collected.
    fn projected(&self) -> Self {
        let mut preview = self.clone();
        let parcels = std::mem::take(&mut preview.parcels);
        for parcel in parcels { preview.apply_parcel(&parcel); }
        preview
    }

    fn apply_parcel(&mut self, parcel: &RewardParcel) {
        if let Some(level) = parcel.level {
            let current = match parcel.reward {
                Reward::Shovel => &mut self.shovel, Reward::Hammer => &mut self.hammer,
                Reward::Vacuum => &mut self.vacuum, Reward::Drill => &mut self.drill,
                Reward::Backpack => &mut self.backpack, Reward::Dynamite => &mut self.dynamite,
                Reward::Jetpack => &mut self.jetpack, Reward::Building(_) => return,
            };
            *current = (*current).max(level.min(4));
        } else { self.grant(parcel.reward); }
    }

    pub fn deliver_selected(&mut self, tick: u64) {
        let mut preview = self.projected();
        for &index in &self.selected_offers {
            if let Some(&reward) = self.offers.get(index) {
                let level = preview.target_level(reward, &[]);
                self.parcels.push(RewardParcel { id: self.quota as u64 * 16 + index as u64, reward, level, delivered_tick: tick });
                preview.grant(reward);
            }
        }
        self.selected_offers.clear();
    }

    pub fn collect_parcel(&mut self, id: u64) -> bool {
        let Some(index) = self.parcels.iter().position(|p| p.id == id) else { return false };
        let parcel = self.parcels.remove(index);
        self.apply_parcel(&parcel);
        true
    }

    pub fn grant_selected(&mut self) {
        let selected: Vec<_> = self.selected_offers.iter().filter_map(|&index| self.offers.get(index).copied()).collect();
        for reward in selected { self.grant(reward); }
    }

    pub fn unlocked(&self, kind: MachineKind) -> bool {
        self.buildings.contains(&kind)
    }

    /// The card label's next tier, accounting for earlier selected cards from that branch.
    pub fn reward_label(&self, reward: Reward, earlier_selected: &[usize]) -> String {
        let mut preview = self.projected();
        for &index in earlier_selected {
            if let Some(&previous) = self.offers.get(index) { preview.grant(previous); }
        }
        match reward {
            Reward::Shovel => format!("Shovel {}", roman((preview.shovel + 1).min(4))),
            Reward::Hammer => format!("Hammer {}", roman((preview.hammer + 1).min(4))),
            Reward::Vacuum => format!("Vacuum {}", roman((preview.vacuum + 1).min(4))),
            Reward::Drill => format!("Hand drill {}", roman((preview.drill + 1).min(4))),
            Reward::Backpack => format!("Backpack {}", roman((preview.backpack + 1).min(4))),
            Reward::Dynamite => format!("Dynamite {}", roman((preview.dynamite + 1).min(4))),
            Reward::Jetpack => format!("Jetpack {}", roman((preview.jetpack + 1).min(4))),
            Reward::Building(kind) => format!("Unlock {}", kind.display_name()),
        }
    }

    /// Level a card brings its tool to, after the earlier selected cards.
    fn target_level(&self, reward: Reward, earlier_selected: &[usize]) -> Option<u8> {
        let mut preview = self.projected();
        for &index in earlier_selected {
            if let Some(&previous) = self.offers.get(index) { preview.grant(previous); }
        }
        let level = match reward {
            Reward::Shovel => preview.shovel,
            Reward::Hammer => preview.hammer,
            Reward::Vacuum => preview.vacuum,
            Reward::Drill => preview.drill,
            Reward::Backpack => preview.backpack,
            Reward::Dynamite => preview.dynamite,
            Reward::Jetpack => preview.jetpack,
            Reward::Building(_) => return None,
        };
        Some((level + 1).min(4))
    }

    /// Title, level and description of a card, from the level tables in `cfg`.
    pub fn card_info(&self, reward: Reward, earlier_selected: &[usize], cfg: &ProgressionConfig) -> CardInfo {
        let level = self.target_level(reward, earlier_selected);
        let tier = level.map_or(0, |l| (l.clamp(1, 4) - 1) as usize);
        let first = level == Some(1);
        let description = match reward {
            Reward::Shovel => format!("Holds {} units; collects up to {} per swing, or {:.0} voxels per second without unloading.", cfg.shovel_capacity_voxels[tier], SHOVEL_PORTIONS[tier], SHOVEL_PORTIONS[tier] as f32 / 1.8),
            Reward::Hammer => format!("A wider head and deeper strikes: up to {} voxels per blow, or {:.0} per second at hardness 1.", SHOVEL_PORTIONS[tier], SHOVEL_PORTIONS[tier] as f32 / 1.8),
            Reward::Vacuum if first => format!("New tool. Collects up to {} voxels per second and holds {} units of one resource; a backpack enables mixed storage.", VACUUM_RATES[0], VACUUM_CAPACITIES[0]),
            Reward::Vacuum => format!("Collects up to {} voxels per second; holds {} units per resource before backpack upgrades.", VACUUM_RATES[tier], VACUUM_CAPACITIES[tier]),
            Reward::Drill if first => format!("New tool. Grinds up to {} voxels per second at hardness 1.", VACUUM_RATES[tier]),
            Reward::Drill => format!("Faster bit: grinds up to {} voxels per second at hardness 1.", VACUUM_RATES[tier]),
            Reward::Backpack => format!("Stores different resources; Alt + wheel selects which to pour. Capacity per resource: {:.2}x the vacuum capacity.", cfg.backpack_capacity_voxels[tier] as f32 / cfg.backpack_capacity_voxels[0].max(1) as f32),
            Reward::Dynamite if first => format!("New tool. Throw a charge that shatters rock after its fuse."),
            Reward::Dynamite => format!("A bigger bundle: blast energy x{}.", cfg.dynamite_energy[tier]),
            Reward::Jetpack if first => format!("New gear. Hold Space to rise and Ctrl to descend in the air; {:.0} s of thrust before overload, then 15 s to cool.", cfg.jetpack[tier].fill_s),
            Reward::Jetpack => format!("{:.1} s of thrust before overload, stronger lift (15 s to cool).", cfg.jetpack[tier].fill_s),
            Reward::Building(kind) => {
                let price = cfg.building_price(kind).unwrap_or(0.0);
                let per = if kind == MachineKind::Elevator { " per block of height" } else { "" };
                format!("Unlocks building the {} for {price:.0} credits{per}.", kind.display_name())
            }
        };
        let name = match reward {
            Reward::Shovel => "Shovel",
            Reward::Hammer => "Hammer",
            Reward::Vacuum => "Vacuum",
            Reward::Drill => "Hand drill",
            Reward::Backpack => "Backpack",
            Reward::Dynamite => "Dynamite",
            Reward::Jetpack => "Jetpack",
            Reward::Building(kind) => kind.display_name(),
        };
        let title = match level {
            Some(l) => format!("{name} {}", roman(l)),
            None => name.to_string(),
        };
        CardInfo { title, level, description }
    }

    pub fn grant(&mut self, reward: Reward) {
        match reward {
            Reward::Shovel => self.shovel = (self.shovel + 1).min(4),
            Reward::Hammer => self.hammer = (self.hammer + 1).min(4),
            Reward::Vacuum => self.vacuum = (self.vacuum + 1).min(4),
            Reward::Drill => self.drill = (self.drill + 1).min(4),
            Reward::Backpack => self.backpack = (self.backpack + 1).min(4),
            Reward::Dynamite => self.dynamite = (self.dynamite + 1).min(4),
            Reward::Jetpack => self.jetpack = (self.jetpack + 1).min(4),
            Reward::Building(kind) => { self.buildings.insert(kind); }
        }
    }

}

fn roman(level: u8) -> &'static str { ["I", "II", "III", "IV"][level.saturating_sub(1).min(3) as usize] }

#[cfg(test)]
mod tests {
    use super::*;

    fn max_levels(progress: &CampaignProgress) -> bool {
        progress.shovel == 4 && progress.hammer == 4 && progress.vacuum == 4 && progress.drill == 4
            && progress.backpack == 4 && progress.dynamite == 4 && progress.jetpack == 4
            && progress.buildings.len() == 6
    }

    #[test]
    fn the_start_has_shovel_hammer_and_a_block_only() {
        let start = CampaignProgress::default();
        assert_eq!((start.shovel, start.hammer, start.vacuum, start.drill, start.backpack, start.dynamite, start.jetpack), (1, 1, 0, 0, 0, 0, 0));
        assert_eq!(start.buildings, HashSet::from([MachineKind::Block]));
    }

    #[test]
    fn the_unlock_order_follows_the_branches() {
        let mut p = CampaignProgress::default();
        let has = |p: &CampaignProgress, r: Reward| p.next_rewards().contains(&r);
        assert!(has(&p, Reward::Shovel) && has(&p, Reward::Hammer));
        assert!(!has(&p, Reward::Vacuum) && !has(&p, Reward::Drill), "separate cards come after level IV");
        assert!(!has(&p, Reward::Backpack) && !has(&p, Reward::Dynamite));
        for _ in 0..3 {
            p.grant(Reward::Shovel);
            p.grant(Reward::Hammer);
        }
        assert!(has(&p, Reward::Vacuum) && has(&p, Reward::Drill));
        assert!(!has(&p, Reward::Shovel) && !has(&p, Reward::Hammer));
        p.grant(Reward::Vacuum);
        assert_eq!(p.backpack, 0, "mixed storage is a separate upgrade");
        assert!(has(&p, Reward::Backpack));
        assert!(!has(&p, Reward::Dynamite), "dynamite opens with the drill");
        p.grant(Reward::Drill);
        assert!(has(&p, Reward::Dynamite));
    }

    #[test]
    fn offers_never_hold_three_of_a_branch_and_stay_put_for_a_quota() {
        let mut p = CampaignProgress::default();
        for quota in 1..400 {
            p.refresh_offers(quota);
            let again = p.offers.clone();
            assert_eq!(p.offers, again);
            assert!(p.offers.len() <= 3);
            let mut per_branch = [0; 6];
            for reward in &p.offers {
                per_branch[reward.branch() as usize] += 1;
            }
            assert!(per_branch.iter().all(|&n| n <= 2), "{:?}", p.offers);
            // The preview of the second card of a branch shows the level after the first.
            for (i, reward) in p.offers.iter().enumerate() {
                if let Some(first) = p.offers[..i].iter().position(|r| r == reward && !matches!(r, Reward::Building(_))) {
                    assert_ne!(p.reward_label(*reward, &[]), p.reward_label(*reward, &[first]));
                }
            }
            p.offers.iter().for_each(|_| ());
            for index in 0..p.offers.len() {
                if p.selected_offers.len() < p.required_choices() {
                    assert!(p.toggle_offer(index));
                }
            }
            assert!(p.choices_complete());
            assert!(!p.toggle_offer(p.offers.len()), "an index outside the offer");
            p.grant_selected();
            if max_levels(&p) {
                break;
            }
        }
        assert!(max_levels(&p), "the tree could not be finished");
        p.refresh_offers(999);
        assert!(p.offers.is_empty(), "no invented upgrades at the end of the tree");
        assert_eq!(p.required_choices(), 0);
        assert!(p.choices_complete(), "the rocket must be free to fly without a reward");
    }

    #[test]
    fn offers_never_open_a_branch_another_card_unlocks_and_lead_with_tools() {
        for quota in 1..300 {
            let mut p = CampaignProgress::default();
            p.shovel = 4;
            p.hammer = 4;
            p.refresh_offers(quota);
            assert!(!p.offers.contains(&Reward::Backpack), "backpack before the vacuum: {:?}", p.offers);
            assert!(!p.offers.contains(&Reward::Dynamite), "dynamite before the drill: {:?}", p.offers);

            let mut p = CampaignProgress::default();
            p.refresh_offers(quota);
            let tools = p.offers.iter().filter(|r| r.branch() <= 1).count();
            assert!(tools >= 2, "tool lines take two slots: {:?}", p.offers);
            assert_eq!(p.offers[0].branch(), 0);
            assert_eq!(p.offers[1].branch(), 1);
        }
    }

    #[test]
    fn a_nearly_finished_tree_offers_only_what_is_left() {
        let mut p = CampaignProgress::default();
        p.shovel = 4;
        p.hammer = 4;
        p.vacuum = 4;
        p.drill = 4;
        p.backpack = 4;
        p.dynamite = 3;
        p.jetpack = 4;
        p.buildings.extend([MachineKind::Conveyor, MachineKind::Elevator, MachineKind::Drill, MachineKind::FlyingDrill]);
        p.refresh_offers(5);
        assert_eq!(p.offers.len(), 2, "dynamite IV and then the generator are all that remains");
        assert!(p.offers.contains(&Reward::Dynamite) && p.offers.contains(&Reward::Building(MachineKind::GravityGenerator)));
        assert_eq!(p.required_choices(), 2);
        p.buildings.insert(MachineKind::GravityGenerator);
        p.refresh_offers(6);
        assert_eq!(p.offers, vec![Reward::Dynamite]);
        assert_eq!(p.required_choices(), 1);
        // The same branch twice: the second card shows the level after the first.
        p.dynamite = 1;
        p.refresh_offers(7);
        assert_eq!(p.offers, vec![Reward::Dynamite, Reward::Dynamite]);
        assert_eq!(p.reward_label(Reward::Dynamite, &[]), "Dynamite II");
        assert_eq!(p.reward_label(Reward::Dynamite, &[0]), "Dynamite III");
        p.toggle_offer(0);
        p.toggle_offer(1);
        p.grant_selected();
        assert_eq!(p.dynamite, 3);
    }

    #[test]
    fn upgrades_come_before_buildings_and_buildings_open_in_order() {
        let mut p = CampaignProgress::default();
        let mut unlocked = Vec::new();
        for quota in 1..200 {
            p.refresh_offers(quota);
            let buildings = p.offers.iter().filter(|r| matches!(r, Reward::Building(_))).count();
            assert!(buildings <= 1, "two buildings in one offer: {:?}", p.offers);
            if buildings == 1 {
                // Only once the offer's own upgrade cards finish every upgrade.
                let mut preview = p.clone();
                for &reward in p.offers.iter().filter(|r| !matches!(r, Reward::Building(_))) {
                    preview.grant(reward);
                }
                assert!(
                    preview.next_rewards().iter().all(|r| matches!(r, Reward::Building(_))),
                    "a building was offered while upgrades remain: {:?}", p.offers
                );
            }
            for index in 0..p.offers.len() {
                p.toggle_offer(index);
            }
            let before = p.buildings.clone();
            p.grant_selected();
            for kind in p.buildings.difference(&before) {
                unlocked.push(*kind);
            }
            if max_levels(&p) { break; }
        }
        assert_eq!(unlocked, BUILDING_ORDER.to_vec(), "buildings must open one by one in order");
    }

    #[test]
    fn the_shovel_or_vacuum_stays_on_offer_until_the_vacuum_is_maxed() {
        let mut p = CampaignProgress::default();
        for quota in 1..200 {
            p.refresh_offers(quota);
            if p.vacuum < 4 {
                assert!(
                    p.offers.iter().any(|r| matches!(r, Reward::Shovel | Reward::Vacuum)),
                    "quota {quota}: no shovel/vacuum card in {:?} (shovel {}, vacuum {})", p.offers, p.shovel, p.vacuum
                );
            }
            // Take the last cards first: the collect card is first in the offer.
            for index in (0..p.offers.len()).rev() {
                p.toggle_offer(index);
            }
            p.grant_selected();
            if max_levels(&p) { break; }
        }
        assert!(max_levels(&p));
    }

    #[test]
    fn deliveries_wait_for_pickup_and_never_downgrade_or_duplicate() {
        let mut progress = CampaignProgress::default();
        progress.offers = vec![Reward::Shovel, Reward::Shovel];
        progress.selected_offers = vec![0, 1];
        progress.deliver_selected(100);
        assert_eq!(progress.shovel, 1);
        assert_eq!(progress.parcels.len(), 2);
        assert_eq!(progress.parcels[0].level, Some(2));
        assert_eq!(progress.parcels[1].level, Some(3));
        let ids: Vec<_> = progress.parcels.iter().map(|p| p.id).collect();
        progress.deliver_selected(100);
        assert_eq!(progress.parcels.len(), 2);
        assert!(progress.collect_parcel(ids[1]));
        assert_eq!(progress.shovel, 3);
        assert!(progress.collect_parcel(ids[0]));
        assert_eq!(progress.shovel, 3);
        assert!(!progress.collect_parcel(ids[0]));
    }

    #[test]
    fn future_offers_account_for_uncollected_deliveries() {
        let mut progress = CampaignProgress::default();
        progress.shovel = 3;
        progress.offers = vec![Reward::Shovel];
        progress.selected_offers = vec![0];
        progress.deliver_selected(100);
        assert_eq!(progress.shovel, 3);
        assert!(progress.next_rewards().contains(&Reward::Vacuum));
        assert!(!progress.next_rewards().contains(&Reward::Shovel));
    }

    #[test]
    fn cards_describe_their_level_from_the_config() {
        let cfg = ProgressionConfig::load_default().unwrap();
        let mut p = CampaignProgress::default();
        p.offers = vec![Reward::Shovel, Reward::Shovel];
        let first = p.card_info(Reward::Shovel, &[], &cfg);
        assert_eq!(first.title, "Shovel II");
        assert!(first.description.contains("400") && first.description.contains("200"), "{}", first.description);
        let second = p.card_info(Reward::Shovel, &[0], &cfg);
        assert_eq!(second.title, "Shovel III");
        assert!(second.description.contains("800") && second.description.contains("400"));
        let building = p.card_info(Reward::Building(MachineKind::Conveyor), &[], &cfg);
        assert_eq!(building.level, None);
        assert!(building.description.contains("50"));
    }

    #[test]
    fn the_config_holds_every_level_table() {
        let cfg = ProgressionConfig::load_default().unwrap();
        assert_eq!(cfg.tool_strength, [0.25, 0.40, 0.63, 1.0]);
        assert_eq!(cfg.shovel_capacity_voxels, [100, 400, 800, 1600]);
        assert_eq!(cfg.backpack_capacity_voxels, [25_000, 40_000, 63_000, 100_000]);
        assert_eq!(cfg.dynamite_energy, [1.0, 2.0, 4.0, 8.0]);
        assert_eq!(cfg.jetpack.map(|l| l.fill_s), [2.0, 3.0, 4.5, 6.0]);
        assert!(cfg.jetpack.windows(2).all(|w| w[1].lift_m_s2 > w[0].lift_m_s2 && w[1].max_rise_m_s > w[0].max_rise_m_s));
        assert_eq!(cfg.meteors.radii_m, [0.15, 0.3, 0.6]);
        assert_eq!(cfg.meteors.energy_kj, [12.5, 100.0, 800.0]);
        assert_eq!(cfg.meteors.mean_interval_s, [120.0, 600.0, 2400.0]);
    }
}
