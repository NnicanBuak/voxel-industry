# Voxel Industry

Destructible voxel moon (Teardown-style) with 3D falling-sand physics (Sandustry-style) and
mining machines. Custom engine in Rust + wgpu; the world is rendered by GPU raymarching.

## Run

```bash
cargo run --release -p vi_game
```

Smaller moon for quick iteration: `--radius 256`. Assets are read from `assets/`
(override with `VI_ASSETS`).

### Controls

| Key | Action |
|---|---|
| Click / Esc | capture / release mouse |
| WASD, Space, Shift | walk, jump, sprint |
| F | fly (Space / Ctrl up and down) |
| 1–9, 0 | Hand drill, Explosive, Dump, Drill rig, Conveyor belt, Elevator, Hopper, Hover drill rig, Gravity generator, Remove |
| LMB / RMB | use tool (hand drill: break rock / vacuum loose matter) |
| ←/→, ↑/↓, Q/E | rotate the build ghost: yaw, pitch, roll by 15° (5° with Shift); R = yaw, G = reset |
| Mouse wheel | elevator height |
| Belt tool | LMB start (snaps to an output port), LMB end (snaps to an input port), RMB cancel |
| V | sell backpack and hopper contents (the cargo leaves the moon) |
| M | test aid: ship 5 % of the moon's mass off-world without digging |
| P, F3, H | pause simulation, show active sim chunks, toggle help |

## Gameplay loop

Rock never disappears when mined: it turns into loose rubble of its own layer, which falls,
slides and piles up. Deeper layers are denser, harder (slower to break) and worth more; the
core is cheese. The hand drill stops at hardness 7, so iron-nickel and cheese need a drill rig.
Machines: drill rig (bores and sucks up rubble), elevator (lifts rubble out of a pit),
hopper (stores it for sale) and Satisfactory-style belts. A belt is laid between two points
along a curve, links an output port to an input port and carries items (0.125 m³ of one
material each); an open end throws items off as loose matter. Loose voxels that fall onto a belt are picked up.
Buildings stand along local gravity and snap their anchor to the voxel grid; their rotation is
free and their shape (defined in metres) is voxelized with it.

The world is a cube that extends `margin_voxels` beyond the surface on every side; that cube
is the build limit.

## Physics of a dying moon

The moon is a physical body whose mass is booked voxel by voxel (`vi_moon`, tuned in the
`physics` block of `assets/world.ron`). Digging a shaft to the cheese core barely changes it;
taking the whole moon apart forces the industry to be rebuilt for near-weightlessness.

| What changes | How it is modelled |
|---|---|
| Gravity weakens | The intact moon is a symmetric sphere calibrated to `surface_gravity` (1.62 m/s²). Every write to the voxel grid goes into a mass ledger, so gravity follows the mass that is left. Rubble and cargo in hoppers, buffers and the backpack still count; only **shipped** cargo (sale, grains that leave the world) is gone. |
| Direction changes | Mass removed unevenly pulls from where it really was (per 64-voxel block, with a dipole correction). Local "up" leans towards the heavy side; buildings, the player and falling rubble follow it. |
| Spin changes | A free rigid body: angular momentum is conserved and only leaves with shipped cargo, which takes the momentum of the rotating ground it was sold from. Rock mined deep and lifted to the surface slows the moon, mass sinking inwards spins it up, off-axis holes make it precess. Earth and the sun in the sky follow the spin; a tidally locked moon keeps Earth still. |
| Orbit stays | The orbit around Earth does not depend on the moon's mass, and rocket impulses are ignored, so the sky keeps its schedule. |
| Flyers lose orbits | Blast ejecta are real grains in free flight (`vi_world::debris`) in the live gravity field. With less mass the same blast throws rock farther, orbits widen and fast grains leave the world box for good (counted as shipped mass). `vi_moon::Orbit` classifies a state as stable, suborbital or escaping. |
| Ground machinery slips | A drill rig works at `local gravity / original gravity` of its power. The **Hover drill rig** runs at a fixed 55 %, so it overtakes the ground rig once gravity falls below about half. The player's steering grip fades too, and jumps carry higher. |
| Artificial gravity | **Gravity generators** add a 1.62 m/s² field (24 m reach) pulling towards their base. Below 30 % of normal gravity loose matter settles slowly and below 1 % it hangs in place, so rubble only reaches belts, hoppers and elevators inside a generator's field; ground rigs regain their grip there. |

The HUD shows local gravity, remaining mass, spin and the lean of gravity. Spin is exact but
slow at real-time rates (a 27-day orbit); raise `time_scale` in the `physics` block to watch
the sky drift. Rotation is simulated about the moon's centre: the motion of its centre of mass
under uneven mining is not.

## Layout

| Crate | Role |
|---|---|
| `vi_core` | materials (`assets/materials.ron`), world config (`assets/world.ron`), noise |
| `vi_moon` | the moon as a body: mass ledger, gravity field, artificial gravity, rotation and sky, orbit classification |
| `vi_world` | chunk/brick storage, moon generator, procedural (unmaterialized) chunks, ray picking, flying debris |
| `vi_sim` | granular cellular automaton: live gravity field, checkerboard parallel passes, chunk sleep |
| `vi_render` | sparse GPU voxel buffers and the raymarching shader |
| `vi_physics` | first-person controller under local gravity |
| `vi_machines` | mining, explosions, machines (drill rigs, hover rigs, belts, gravity generators) |
| `vi_game` | window, HUD, tools, offscreen captures |

Storage: 32³ chunks of 8³ bricks, each uniform or dense (`u8` material ids). Buried chunks
stay procedural until something digs next to them. The default moon (0.5 km across, 1/6 m
voxels, R = 1536) takes ~13 s to generate, ~750 MB RAM and ~850 MB VRAM.

## Verification

```bash
cargo test --release --workspace
```

Offscreen capture and scripted scenarios (no window):

```bash
cargo run --release -p vi_game -- --scenario pit --ticks 900 --screenshot shots/pit.png
```

Views: `--view surface|high|space`. Scenarios: `explode`, `dig`, `chain` (drill rig →
conveyor → hopper), `pit` (quarry → elevator → conveyor → hopper), `dismantle` (quarry a flank
and ship the rock off-world; logs gravity, lean and spin before and after; use a small
`--radius`, e.g. 160).
