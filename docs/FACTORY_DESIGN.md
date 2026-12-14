# Factory design: approved requirements

These are user-approved target mechanics, not claims about the existing implementation. Implement against the agreed authoritative ECS/object and command boundary where relevant; preserve specialized machine simulation. Existing extraction machines are prototypes for model testing, not accepted final gameplay. The detailed design, alternatives, layout notes and original questions are preserved in [the original design](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/FACTORY_DESIGN.md); consult the relevant sections when implementing.

- Energy generation exists only at the base: solar, radioisotope, fission and fusion. No coal, batteries, grid simulation or heat-transfer fluids; research improves output. Generators occupy base sections, are added via the base tree and cannot be freely placed in the world.
- Power reaches buildings along chained wires from the base, Astroneer-style.
- Use the drone research tree as the base research UI model.
- Transport is exclusively suspended rails with carts.
- Buildings and generator instances cost credits, not construction materials. Found resources pay for research and generator-type/output upgrades.
- The player builds only four categories: decoration/foundations, extraction, processing and logistics. Storage and power generation belong only to the base.
- Equipment upgrades retain random choice of one of three.
- Rocket shipment milestones unlock research tiers; nodes within tiers are researched at a research table using found resources.

Working assumptions, not confirmed implementation: Scanner expands quota-material highlight radius; core remains 5×5 m and the 7.6 m rocket overhangs. The original design recorded no open questions at that point. Revalidate assumptions before implementing affected details.
