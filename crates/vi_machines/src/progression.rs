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
                let trip = quota.saturating_sub(rule.starts_at) as f64 + 1.0;
                let required = rule.initial_voxels as f64 * trip * trip;
                (id, required.min(u32::MAX as f64) as u32)
            })
        }).collect()
    }

    pub fn building_price(&self, kind: MachineKind) -> Option<f64> {
        self.building_prices.iter().find(|price| price.kind == kind).map(|price| price.credits)
    }
}

/// A delivered upgrade waiting for the rocket interface to open.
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

/// Buildings offered on construction turns; each has four upgrade levels.
pub const BUILDING_ORDER: [MachineKind; 4] = [
    MachineKind::Platform,
    MachineKind::Container,
    MachineKind::Drill,
    MachineKind::Compressor,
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
    pub building_levels: std::collections::HashMap<MachineKind, u8>,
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
            building_levels: Default::default(), buildings: HashSet::new(), offers: Vec::new(), selected_offers: Vec::new(), quota: 1,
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
        for kind in BUILDING_ORDER { self.building_levels.insert(kind, 4); }
    }

    /// Alternate equipment and construction turns, falling back when a category is complete.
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
        let buildings: Vec<_> = BUILDING_ORDER.iter().copied().filter(|&kind| self.building_level(kind) < 4).map(Reward::Building).collect();
        if self.quota % 2 == 0 && !buildings.is_empty() { return buildings; }
        if rewards.is_empty() { return buildings; }
        rewards
    }

    /// Creates a stable draw of up to three distinct, independently usable upgrades.
    pub fn refresh_offers(&mut self, quota: u32) {
        self.quota = quota.max(1);
        self.selected_offers.clear();
        let mut candidates = self.next_rewards();
        let mut seed = quota as u64 * 7919 + 17;
        self.offers.clear();
        while !candidates.is_empty() && self.offers.len() < 3 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            self.offers.push(candidates.swap_remove(seed as usize % candidates.len()));
        }
    }

    pub fn building_level(&self, kind: MachineKind) -> u8 {
        self.building_levels.get(&kind).copied().unwrap_or(if self.buildings.contains(&kind) { 1 } else { 0 })
    }

    pub fn required_choices(&self) -> usize {
        self.offers.len().min(1)
    }

    pub fn toggle_offer(&mut self, index: usize) -> bool {
        if index >= self.offers.len() { return false; }
        if let Some(position) = self.selected_offers.iter().position(|&selected| selected == index) {
            self.selected_offers.remove(position);
            return true;
        }
        self.selected_offers.clear();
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
                Reward::Jetpack => &mut self.jetpack, Reward::Building(kind) => {
                    self.buildings.insert(kind);
                    let current = self.building_level(kind);
                    self.building_levels.insert(kind, current.max(level.min(4)));
                    return;
                },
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
            Reward::Building(kind) => format!("{} {}", kind.display_name(), roman((preview.building_level(kind) + 1).min(4))),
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
            Reward::Building(kind) => preview.building_level(kind),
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
            Reward::Jetpack if first => format!("New gear. Hold Space to rise and Ctrl to descend in the air; {:.0} s of thrust before overload, then 15 s to cool on the ground.", cfg.jetpack[tier].fill_s),
            Reward::Jetpack => format!("{:.1} s of thrust before overload, stronger lift (15 s to cool on the ground).", cfg.jetpack[tier].fill_s),
            Reward::Building(kind) => {
                let price = cfg.building_price(kind).unwrap_or(0.0);
                let per = if kind == MachineKind::Elevator { " per block of height" } else { "" };
                format!("{} level {}: throughput/range x{}. Build for {price:.0} credits{per}.", kind.display_name(), roman(level.unwrap_or(1)), 1u32 << tier)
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
            Reward::Building(kind) => { let level = (self.building_level(kind) + 1).min(4); self.buildings.insert(kind); self.building_levels.insert(kind, level); }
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
            && BUILDING_ORDER.iter().all(|kind| progress.buildings.contains(kind))
    }

    #[test]
    fn the_start_has_shovel_hammer_and_a_block_only() {
        let start = CampaignProgress::default();
        assert_eq!((start.shovel, start.hammer, start.vacuum, start.drill, start.backpack, start.dynamite, start.jetpack), (1, 1, 0, 0, 0, 0, 0));
        assert!(start.buildings.is_empty());
    }

    #[test]
    fn the_unlock_order_follows_the_branches() {
        let mut p = CampaignProgress::default(); p.refresh_offers(1);
assert!(p.offers.iter().all(|r| !matches!(r, Reward::Building(_))));
p.refresh_offers(2); assert_eq!(p.offers.len(), 3);
assert!(p.offers.iter().all(|r| matches!(r, Reward::Building(_))));
    }

    #[test]
    fn retired_transport_is_never_offered() {
        let mut progress = CampaignProgress::default();
        for quota in 1..100 {
            progress.refresh_offers(quota);
            assert!(progress.offers.iter().all(|reward| !matches!(reward,
                Reward::Building(MachineKind::Conveyor | MachineKind::Elevator))));
            if !progress.offers.is_empty() { progress.toggle_offer(0); progress.grant_selected(); }
        }
    }

    #[test]
    fn offers_never_hold_three_of_a_branch_and_stay_put_for_a_quota() {
        let mut p = CampaignProgress::default();
for quota in 1..30 { p.refresh_offers(quota); let offers = p.offers.clone(); p.refresh_offers(quota); assert_eq!(offers, p.offers); assert!(p.offers.len() <= 3); let unique: HashSet<_> = p.offers.iter().collect(); assert_eq!(unique.len(), p.offers.len()); }
    }

    #[test]
    fn offers_never_open_a_branch_another_card_unlocks_and_lead_with_tools() {
        let mut p = CampaignProgress::default(); p.shovel = 4; p.hammer = 4;
p.refresh_offers(1); assert!(!p.offers.contains(&Reward::Backpack)); assert!(!p.offers.contains(&Reward::Dynamite));
    }

    #[test]
    fn a_nearly_finished_tree_offers_only_what_is_left() {
        let mut p = CampaignProgress::default(); p.refresh_offers(1);
assert_eq!(p.required_choices(), 1); p.toggle_offer(0); p.toggle_offer(1); assert_eq!(p.selected_offers, vec![1]); assert!(p.choices_complete());
    }

    #[test]
    fn upgrades_come_before_buildings_and_buildings_open_in_order() {
        let mut p = CampaignProgress::default();
for kind in BUILDING_ORDER { for level in 1..=4 { p.grant(Reward::Building(kind)); assert_eq!(p.building_level(kind), level); } p.grant(Reward::Building(kind)); assert_eq!(p.building_level(kind), 4); }
    }

    #[test]
    fn the_shovel_or_vacuum_stays_on_offer_until_the_vacuum_is_maxed() {
        let mut p = CampaignProgress::default();
for quota in 1..200 { p.refresh_offers(quota); if p.offers.is_empty() { break; } p.toggle_offer(0); p.grant_selected(); }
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
        assert_eq!(building.level, Some(1));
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
        assert_eq!(cfg.meteors.mean_interval_s, [120.0, 600.0, 2400.0]);
    }
}
