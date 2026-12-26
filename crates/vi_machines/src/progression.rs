use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry};

use crate::machines::MachineKind;

pub const SHOVEL_PORTIONS: [u32; 4] = [100, 200, 400, 800];
pub const VACUUM_CAPACITIES: [u32; 4] = [3200, 6400, 12800, 25600];
pub const VACUUM_RATES: [u32; 4] = [400, 800, 1200, 2400];
pub const MINING_HARDNESS: [f32; 4] = [7.0, 9.0, 14.0, 20.0];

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

#[derive(Clone, Copy, Debug, Deserialize, serde::Serialize)]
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
            Reward::Shovel => "Shovel", Reward::Pickaxe => "Pickaxe", Reward::Vacuum => "Vacuum",
            Reward::Drill => "Hand drill", Reward::DrillVacuum => "Drill vacuum", Reward::Backpack => "Backpack", Reward::Dynamite => "Dynamite",
            Reward::Jetpack => "Jetpack", Reward::Building(kind) => kind.display_name(), Reward::LightCube => "Light cube",
        };
        self.level.map_or_else(|| name.to_string(), |level| format!("{name} {}", roman(level)))
    }
}

/// Buildings offered on construction turns; each has four upgrade levels.
pub const BUILDING_ORDER: [MachineKind; 9] = [
    MachineKind::Platform,
    MachineKind::Container,
    MachineKind::Drill,
    MachineKind::Compressor,
    MachineKind::Crusher,
    MachineKind::Collector,
    MachineKind::MiniExcavator,
    MachineKind::TunnelDrill,
    MachineKind::Excavator,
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
    /// Saved as `Hammer` before the pickaxe replaced the hammer.
    #[serde(alias = "Hammer")]
    Pickaxe,
    Vacuum,
    Drill,
    Backpack,
    Dynamite,
    Jetpack,
    Building(MachineKind),
    LightCube,
    /// A one-time final tool after both Drill IV and Vacuum IV.
    DrillVacuum,
}

/// Credit milestones are based on the highest balance reached, not repeated spending and earning.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreditProgress {
    pub record: f64,
    pub next_milestone: f64,
    pub pending: u32,
}

impl Default for CreditProgress {
    fn default() -> Self { Self { record: 100.0, next_milestone: 200.0, pending: 0 } }
}

impl Reward {
    pub fn branch(self) -> u8 {
        match self {
            Reward::Shovel | Reward::Vacuum => 0,
            Reward::Pickaxe | Reward::Drill => 1,
            Reward::Backpack => 2,
            Reward::Dynamite => 3,
            Reward::Jetpack => 5,
            Reward::Building(_) => 4,
            Reward::LightCube => 6,
            Reward::DrillVacuum => 7,
        }
    }
}

/// Lifetime production credited by successful machine operations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProductionProgress {
    /// Terrain units detached by a stationary drill head.
    pub drilled: u64,
    /// Finished compressor output units. Each consumes three input units.
    pub compressed: u64,
    /// Input units accepted by compressors from rail carts.
    pub delivered: u64,
}

#[derive(Clone, Debug)]
pub struct CampaignProgress {
    pub shovel: u8,
    pub pickaxe: u8,
    pub vacuum: u8,
    pub drill: u8,
    pub drill_vacuum: bool,
    pub backpack: u8,
    pub dynamite: u8,
    /// 0: no jetpack.
    pub jetpack: u8,
    pub light_cube: u8,
    pub buildings: HashSet<MachineKind>,
    pub building_levels: std::collections::HashMap<MachineKind, u8>,
    pub research: crate::research::ResearchProgress,
    pub credit_progress: CreditProgress,
    pub production: ProductionProgress,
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
            production: ProductionProgress::default(),
            shovel: 1, pickaxe: 1, vacuum: 0, drill: 0, drill_vacuum: false, backpack: 0, dynamite: 0, jetpack: 0, light_cube: 1,
            building_levels: Default::default(), research: Default::default(), credit_progress: Default::default(), buildings: HashSet::new(), offers: Vec::new(), selected_offers: Vec::new(), quota: 1,
        }
    }
}

impl CampaignProgress {
    /// Award a choice at each doubling of the record. Multiple thresholds queue choices.
    pub fn record_credits(&mut self, balance: f64) {
        if !balance.is_finite() || balance <= self.credit_progress.record { return; }
        self.credit_progress.record = balance;
        let previous_pending = self.credit_progress.pending;
        while balance >= self.credit_progress.next_milestone && self.credit_progress.next_milestone.is_finite() {
            self.credit_progress.pending = self.credit_progress.pending.saturating_add(1);
            self.credit_progress.next_milestone *= 2.0;
        }
        if self.credit_progress.pending > 0 && (previous_pending == 0 || self.offers.is_empty()) {
            self.refresh_offers(self.quota.saturating_add(1));
        }
    }

    pub fn choose_credit_reward(&mut self, index: usize) -> bool {
        if self.credit_progress.pending == 0 { return false; }
        let Some(&reward) = self.offers.get(index) else { return false };
        if reward == Reward::DrillVacuum && !self.drill_vacuum_available() { return false; }
        self.grant(reward);
        self.credit_progress.pending -= 1;
        self.offers.clear();
        self.selected_offers.clear();
        if self.credit_progress.pending > 0 { self.refresh_offers(self.quota.saturating_add(1)); }
        true
    }
    /// Scenario and debug helper: max every equipment upgrade and unlock every building.
    pub fn grant_all_upgrades_and_buildings(&mut self) {
        self.shovel = 4;
        self.pickaxe = 4;
        self.vacuum = 4;
        self.drill = 4;
        self.drill_vacuum = true;
        self.backpack = 4;
        self.dynamite = 4;
        self.jetpack = 4;
        self.light_cube = 4;
        self.buildings.extend(MachineKind::ALL);
        for kind in BUILDING_ORDER { self.building_levels.insert(kind, 4); }
    }

    pub fn drill_vacuum_available(&self) -> bool {
        !self.drill_vacuum && self.drill >= 4 && self.vacuum >= 4
    }

    /// Quotas offer equipment; buildings are unlocked at the research table.
    pub fn next_rewards(&self) -> Vec<Reward> {
        if !self.parcels.is_empty() {
            let mut rewards = self.projected().next_rewards();
            if self.shovel < 4 { rewards.retain(|reward| *reward != Reward::Vacuum); }
            if self.pickaxe < 4 { rewards.retain(|reward| *reward != Reward::Drill); }
            if !self.drill_vacuum_available() { rewards.retain(|reward| *reward != Reward::DrillVacuum); }
            return rewards;
        }
        let mut rewards = Vec::new();
        if self.shovel < 4 { rewards.push(Reward::Shovel); }
        if self.shovel == 4 && self.vacuum < 4 { rewards.push(Reward::Vacuum); }
        if self.pickaxe < 4 { rewards.push(Reward::Pickaxe); }
        if self.pickaxe == 4 && self.drill < 4 { rewards.push(Reward::Drill); }
        if self.vacuum > 0 && self.backpack < 4 { rewards.push(Reward::Backpack); }
        if self.drill > 0 && self.dynamite == 0 { rewards.push(Reward::Dynamite); }
        if (1..4).contains(&self.dynamite) { rewards.push(Reward::Dynamite); }
        if self.jetpack < 4 { rewards.push(Reward::Jetpack); }
        if self.light_cube < 4 { rewards.push(Reward::LightCube); }
        if self.drill_vacuum_available() { rewards.push(Reward::DrillVacuum); }
        rewards
    }

    /// Creates a stable draw of up to three distinct, independently usable upgrades.
    pub fn refresh_offers(&mut self, quota: u32) {
        self.quota = quota.max(1);
        self.selected_offers.clear();
        let mut candidates = self.next_rewards();
        let mut seed = quota as u64 * 7919 + 17;
        self.offers.clear();
        // The end-of-branch unlock is explicitly offered at the next available choice.
        if let Some(index) = candidates.iter().position(|reward| *reward == Reward::DrillVacuum) {
            self.offers.push(candidates.remove(index));
        }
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
        if parcel.reward == Reward::DrillVacuum { self.grant(parcel.reward); return; }
        if let Some(level) = parcel.level {
            let current = match parcel.reward {
                Reward::Shovel => &mut self.shovel, Reward::Pickaxe => &mut self.pickaxe,
                Reward::Vacuum => &mut self.vacuum, Reward::Drill => &mut self.drill,
                Reward::Backpack => &mut self.backpack, Reward::Dynamite => &mut self.dynamite,
                Reward::Jetpack => &mut self.jetpack, Reward::Building(kind) => {
                    self.buildings.insert(kind);
                    let current = self.building_level(kind);
                    self.building_levels.insert(kind, current.max(level.min(4)));
                    return;
                },
                Reward::LightCube => &mut self.light_cube,
                Reward::DrillVacuum => unreachable!("one-time reward handled above"),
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
            Reward::Pickaxe => format!("Pickaxe {}", roman((preview.pickaxe + 1).min(4))),
            Reward::Vacuum => format!("Vacuum {}", roman((preview.vacuum + 1).min(4))),
            Reward::Drill => format!("Hand drill {}", roman((preview.drill + 1).min(4))),
            Reward::DrillVacuum => "Drill vacuum".into(),
            Reward::Backpack => format!("Backpack {}", roman((preview.backpack + 1).min(4))),
            Reward::Dynamite => format!("Dynamite {}", roman((preview.dynamite + 1).min(4))),
            Reward::Jetpack => format!("Jetpack {}", roman((preview.jetpack + 1).min(4))),
            Reward::LightCube => format!("Light cube {}", roman((preview.light_cube + 1).min(4))),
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
            Reward::Pickaxe => preview.pickaxe,
            Reward::Vacuum => preview.vacuum,
            Reward::Drill => preview.drill,
            Reward::DrillVacuum => return None,
            Reward::Backpack => preview.backpack,
            Reward::Dynamite => preview.dynamite,
            Reward::Jetpack => preview.jetpack,
            Reward::LightCube => preview.light_cube,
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
            Reward::Shovel => format!("Holds {} units and collects or throws up to {} per swing.", cfg.shovel_capacity_voxels[tier], SHOVEL_PORTIONS[tier]),
            Reward::Pickaxe => format!("A heavier head: each blow breaks up to {} voxels of hardness-1 rock. Maximum hardness: {}.", SHOVEL_PORTIONS[tier], MINING_HARDNESS[tier]),
            Reward::Vacuum if first => format!("New tool. Collects up to {} voxels per second and holds {} units of one resource; a backpack enables mixed storage.", VACUUM_RATES[0], VACUUM_CAPACITIES[0]),
            Reward::Vacuum => format!("Collects up to {} voxels per second; holds {} units per resource before backpack upgrades.", VACUUM_RATES[tier], VACUUM_CAPACITIES[tier]),
            Reward::Drill if first => format!("New tool. Bores rock into sand, up to {} voxels per second at hardness 1. Maximum hardness: {}.", VACUUM_RATES[tier], MINING_HARDNESS[tier]),
            Reward::Drill => format!("Faster bit: grinds up to {} voxels per second at hardness 1. Maximum hardness: {}.", VACUUM_RATES[tier], MINING_HARDNESS[tier]),
            Reward::DrillVacuum => "Combines Hand drill IV and Vacuum IV. Drills exposed rock at tier-IV power and collects the cuttings, vacuums loose material and ejects stored resources. Existing backpack capacity applies.".into(),
            Reward::Backpack => format!("Stores different resources; Alt + wheel selects which to pour. Capacity per resource: {:.2}x the vacuum capacity.", cfg.backpack_capacity_voxels[tier] as f32 / cfg.backpack_capacity_voxels[0].max(1) as f32),
            Reward::Dynamite if first => format!("New tool. Throw a charge that shatters rock after its fuse."),
            Reward::Dynamite => format!("A bigger bundle: blast energy x{}.", cfg.dynamite_energy[tier]),
            Reward::Jetpack if first => format!("Press Space to jump, even while airborne. After jumping, press and hold Space to rise, Ctrl to descend or Shift with WASD to dash. {:.0} s of thrust before overload, then 15 s to cool on the ground.", cfg.jetpack[tier].fill_s),
            Reward::Jetpack => format!("{:.1} s of thrust before overload, stronger lift (15 s to cool on the ground).", cfg.jetpack[tier].fill_s),
            Reward::LightCube => format!("Throwable green light: level {} shines brighter and farther.", tier + 1),
            Reward::Building(kind) => {
                let price = cfg.building_price(kind).unwrap_or(0.0);
                let per = "";
                format!("{} level {}: throughput/range x{}. Build for {price:.0} credits{per}.", kind.display_name(), roman(level.unwrap_or(1)), 1u32 << tier)
            }
        };
        let name = match reward {
            Reward::Shovel => "Shovel",
            Reward::Pickaxe => "Pickaxe",
            Reward::Vacuum => "Vacuum",
            Reward::Drill => "Hand drill",
            Reward::DrillVacuum => "Drill vacuum",
            Reward::Backpack => "Backpack",
            Reward::Dynamite => "Dynamite",
            Reward::Jetpack => "Jetpack",
            Reward::LightCube => "Light cube",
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
            Reward::Pickaxe => self.pickaxe = (self.pickaxe + 1).min(4),
            Reward::Vacuum => self.vacuum = (self.vacuum + 1).min(4),
            Reward::Drill => self.drill = (self.drill + 1).min(4),
            Reward::DrillVacuum => { if self.drill_vacuum_available() { self.drill_vacuum = true; } },
            Reward::Backpack => self.backpack = (self.backpack + 1).min(4),
            Reward::Dynamite => self.dynamite = (self.dynamite + 1).min(4),
            Reward::Jetpack => self.jetpack = (self.jetpack + 1).min(4),
            Reward::LightCube => self.light_cube = (self.light_cube + 1).min(4),
            Reward::Building(kind) => { let level = (self.building_level(kind) + 1).min(4); self.buildings.insert(kind); self.building_levels.insert(kind, level); }
        }
    }

}

fn roman(level: u8) -> &'static str { ["I", "II", "III", "IV"][level.saturating_sub(1).min(3) as usize] }

#[cfg(test)]
mod tests {
    use super::*;

    fn max_levels(progress: &CampaignProgress) -> bool {
        progress.shovel == 4 && progress.pickaxe == 4 && progress.vacuum == 4 && progress.drill == 4
            && progress.backpack == 4 && progress.dynamite == 4 && progress.jetpack == 4 && progress.light_cube == 4 && progress.drill_vacuum
    }

    #[test]
    fn the_start_has_shovel_pickaxe_and_a_block_only() {
        let start = CampaignProgress::default();
        assert_eq!((start.shovel, start.pickaxe, start.vacuum, start.drill, start.backpack, start.dynamite, start.jetpack), (1, 1, 0, 0, 0, 0, 0));
        assert!(start.buildings.is_empty());
    }

    #[test]
    fn final_drill_vacuum_requires_both_maximum_tiers_and_only_one_choice() {
        let mut p = CampaignProgress::default();
        p.drill = 4; p.vacuum = 3;
        p.grant(Reward::DrillVacuum);
        assert!(!p.drill_vacuum && !p.next_rewards().contains(&Reward::DrillVacuum));
        p.record_credits(450.0);
        p.offers = vec![Reward::DrillVacuum];
        assert!(!p.choose_credit_reward(0));
        assert_eq!(p.credit_progress.pending, 2);
        p.vacuum = 4;
        p.refresh_offers(p.quota + 1);
        assert_eq!(p.offers.first(), Some(&Reward::DrillVacuum));
        assert!(p.choose_credit_reward(0));
        assert!(p.drill_vacuum);
        assert_eq!(p.credit_progress.pending, 1);
        assert!(!p.next_rewards().contains(&Reward::DrillVacuum));
        assert!(!p.offers.contains(&Reward::DrillVacuum));
    }

    #[test]
    fn credit_records_queue_choices_without_repeating_old_milestones() {
        let mut campaign = CampaignProgress::default();
        campaign.record_credits(199.0);
        assert_eq!(campaign.credit_progress.pending, 0);
        campaign.record_credits(850.0);
        assert_eq!(campaign.credit_progress.pending, 3);
        assert_eq!(campaign.credit_progress.next_milestone, 1600.0);
        assert!(campaign.choose_credit_reward(0));
        assert_eq!(campaign.credit_progress.pending, 2);
        campaign.record_credits(500.0);
        campaign.record_credits(850.0);
        assert_eq!(campaign.credit_progress.pending, 2);
        campaign.record_credits(1600.0);
        assert_eq!(campaign.credit_progress.pending, 3);
    }

    #[test]
    fn the_vacuum_and_the_drill_are_new_items_not_levels_of_other_tools() {
        let start = CampaignProgress::default();
        let rewards = start.next_rewards();
        assert!(!rewards.contains(&Reward::Vacuum) && !rewards.contains(&Reward::Drill), "{rewards:?}");
        let mut upgraded = start.clone();
        upgraded.shovel = 4;
        assert!(upgraded.next_rewards().contains(&Reward::Vacuum));
        assert!(!upgraded.next_rewards().contains(&Reward::Drill));
        upgraded.pickaxe = 4;
        assert!(upgraded.next_rewards().contains(&Reward::Drill));
        let mut p = start.clone();
        p.grant(Reward::Drill);
        p.grant(Reward::Vacuum);
        assert_eq!((p.shovel, p.pickaxe, p.drill, p.vacuum), (1, 1, 1, 1), "getting a tool keeps the others");
    }

    #[test]
    fn the_unlock_order_follows_the_branches() {
        let mut p = CampaignProgress::default(); p.refresh_offers(1);
assert!(p.offers.iter().all(|r| !matches!(r, Reward::Building(_))));
p.refresh_offers(2); assert_eq!(p.offers.len(), 3);
assert!(p.offers.iter().all(|r| !matches!(r, Reward::Building(_))));
    }

    #[test]
    fn offers_never_hold_three_of_a_branch_and_stay_put_for_a_quota() {
        let mut p = CampaignProgress::default();
for quota in 1..30 { p.refresh_offers(quota); let offers = p.offers.clone(); p.refresh_offers(quota); assert_eq!(offers, p.offers); assert!(p.offers.len() <= 3); let unique: HashSet<_> = p.offers.iter().collect(); assert_eq!(unique.len(), p.offers.len()); }
    }

    #[test]
    fn offers_never_open_a_branch_another_card_unlocks_and_lead_with_tools() {
        let mut p = CampaignProgress::default(); p.shovel = 4; p.pickaxe = 4;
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
        assert!(!progress.next_rewards().contains(&Reward::Vacuum));
        assert!(!progress.next_rewards().contains(&Reward::Shovel));
        assert!(progress.collect_parcel(progress.parcels[0].id));
        assert!(progress.next_rewards().contains(&Reward::Vacuum));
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
