//! Research prerequisites and material payments, independent of the interface.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use vi_core::{MaterialId, MaterialRegistry};

use crate::machines::MachineKind;
use crate::progression::{CampaignProgress, Reward, BUILDING_ORDER};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResearchProject {
    Building(MachineKind),
    Drone,
    DroneSuction,
    DroneStorage,
    DroneDrill,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResearchProgress {
    /// Zero means the drone has not been built yet.
    pub drone: u8,
    pub suction: u8,
    pub storage: u8,
    pub drill: u8,
    #[serde(default)]
    pub analyzed: Vec<String>,
    /// Consumed samples and research materials stay on the moon in the station.
    #[serde(default)]
    pub spent: BTreeMap<MaterialId, u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResearchError {
    Locked,
    Complete,
    MissingMaterial,
    InsufficientMaterials,
    Undiscovered,
}

impl CampaignProgress {
    pub fn research_level(&self, project: ResearchProject) -> u8 {
        match project {
            ResearchProject::Building(kind) => self.building_level(kind),
            ResearchProject::Drone => self.research.drone,
            ResearchProject::DroneSuction => self.research.suction,
            ResearchProject::DroneStorage => self.research.storage,
            ResearchProject::DroneDrill => self.research.drill,
        }
    }

    /// A building's first level opens the next building, independent of later upgrades.
    pub fn research_available(&self, project: ResearchProject) -> bool {
        match project {
            ResearchProject::Building(kind) => BUILDING_ORDER.iter().position(|&item| item == kind)
                .is_some_and(|index| index == 0 || self.building_level(BUILDING_ORDER[index - 1]) > 0),
            ResearchProject::Drone => true,
            ResearchProject::DroneSuction | ResearchProject::DroneStorage => self.research.drone > 0,
            ResearchProject::DroneDrill => self.research.drone > 0 && self.research.suction > 0,
        }
    }

    /// The next level's cost. Named resources keep the tree stable if material IDs change.
    pub fn research_cost(&self, project: ResearchProject) -> Result<(&'static str, u32), ResearchError> {
        let level = self.research_level(project);
        if !self.research_available(project) { return Err(ResearchError::Locked); }
        if level >= 4 || (project == ResearchProject::Drone && level >= 1) { return Err(ResearchError::Complete); }
        if project == ResearchProject::Drone && level == 0 { return Ok(("regolith", 0)); }
        let branch = match project {
            ResearchProject::Building(kind) => BUILDING_ORDER.iter().position(|&item| item == kind).unwrap_or(0),
            ResearchProject::DroneDrill => 3,
            ResearchProject::DroneStorage => 2,
            _ => 0,
        };
        let tiers = ["regolith", "breccia_rubble", "anorthosite_sand", "ilmenite_ore_grit"];
        let material = tiers[(level as usize).max(branch).min(tiers.len() - 1)];
        let base = match project {
            ResearchProject::Building(_) => 100,
            ResearchProject::Drone => 150,
            ResearchProject::DroneSuction | ResearchProject::DroneStorage | ResearchProject::DroneDrill => 100,
        };
        Ok((material, base * (level as u32 + 1)))
    }

    /// Checks the entire cost before consuming anything. Inventory and progress change together.
    pub fn research_purchase(&mut self, project: ResearchProject, inventory: &mut BTreeMap<MaterialId, u32>, materials: &MaterialRegistry) -> Result<(), ResearchError> {
        let (name, count) = self.research_cost(project)?;
        if count == 0 {
            if project == ResearchProject::Drone { self.research.drone = 1; return Ok(()); }
            return Err(ResearchError::MissingMaterial);
        }
        if count > 0 && !self.research.analyzed.iter().any(|known| known == name) { return Err(ResearchError::Undiscovered); }
        let material = materials.id(name).ok_or(ResearchError::MissingMaterial)?;
        let available = inventory.get(&material).copied().unwrap_or(0);
        if available < count { return Err(ResearchError::InsufficientMaterials); }
        if available == count { inventory.remove(&material); } else { inventory.insert(material, available - count); }
        if count > 0 { *self.research.spent.entry(material).or_default() += count as u64; }
        match project {
            ResearchProject::Building(kind) => self.grant(Reward::Building(kind)),
            ResearchProject::Drone => self.research.drone += 1,
            ResearchProject::DroneSuction => self.research.suction += 1,
            ResearchProject::DroneStorage => self.research.storage += 1,
            ResearchProject::DroneDrill => self.research.drill += 1,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn materials() -> MaterialRegistry {
        MaterialRegistry::from_ron_str(include_str!("../../../assets/materials.ron")).unwrap()
    }

    #[test]
    fn all_buildings_have_research_costs() {
        let mut campaign = CampaignProgress::default();
        for kind in BUILDING_ORDER {
            assert!(campaign.research_cost(ResearchProject::Building(kind)).is_ok());
            campaign.grant(Reward::Building(kind));
        }
    }

    #[test]
    fn building_research_opens_next_branch_after_first_level_and_pays_atomically() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        campaign.research.analyzed.push("regolith".into());
        let first = ResearchProject::Building(BUILDING_ORDER[0]);
        let second = ResearchProject::Building(BUILDING_ORDER[1]);
        let mut inventory = BTreeMap::new();
        let regolith = materials.id("regolith").unwrap();
        inventory.insert(regolith, 99);
        assert_eq!(campaign.research_purchase(second, &mut inventory, &materials), Err(ResearchError::Locked));
        assert_eq!(campaign.research_purchase(first, &mut inventory, &materials), Err(ResearchError::InsufficientMaterials));
        assert_eq!(inventory[&regolith], 99);
        inventory.insert(regolith, 200);
        assert_eq!(campaign.research_purchase(first, &mut inventory, &materials), Ok(()));
        assert_eq!(inventory[&regolith], 100);
        assert!(campaign.unlocked(BUILDING_ORDER[0]));
        assert!(campaign.research_available(second));
        assert_eq!(campaign.building_level(BUILDING_ORDER[0]), 1);
    }

    #[test]
    fn drone_features_require_the_drone_and_cannot_exceed_four() {
        let materials = materials();
        let mut campaign = CampaignProgress::default();
        let mut inventory = BTreeMap::new();
        campaign.research_purchase(ResearchProject::Drone, &mut inventory, &materials).unwrap();
        assert!(inventory.is_empty(), "the basic drone is free");
        for name in ["regolith", "breccia_rubble", "anorthosite_sand", "ilmenite_ore_grit"] {
            inventory.insert(materials.id(name).unwrap(), 10_000);
            campaign.research.analyzed.push(name.into());
        }
        assert_eq!(CampaignProgress::default().research_purchase(ResearchProject::DroneSuction, &mut inventory, &materials), Err(ResearchError::Locked));
        for _ in 0..4 { campaign.research_purchase(ResearchProject::DroneSuction, &mut inventory, &materials).unwrap(); }
        let before = inventory.clone();
        assert_eq!(campaign.research_purchase(ResearchProject::DroneSuction, &mut inventory, &materials), Err(ResearchError::Complete));
        assert_eq!(inventory, before);
    }
}
