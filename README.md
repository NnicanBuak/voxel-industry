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
| 1–9 | Hand drill, Vacuum, Explosive, Dump, Drill rig, Conveyor belt, Elevator, Hopper, Remove |
| LMB / RMB | use tool (hand drill: break rock; vacuum: hold LMB to pull loose matter along the view) |
| ←/→, ↑/↓, Q/E | rotate the build ghost: yaw, pitch, roll by 15° (5° with Shift); R = yaw, G = reset |
| Mouse wheel | elevator height |
| Belt tool | LMB start (snaps to an output port), LMB end (snaps to an input port), RMB cancel |
| V | sell backpack and hopper contents |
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

Falling grains and blast debris are animated by simulation tick: every automaton move is a
one-tick `Flight` (see `vi_world::flight`), drawn as a cube lerped from its old to its new cell
by the fraction of the tick elapsed; blast ejecta flies a multi-tick arc and is written into the
grid on landing. The raymarcher skips the destination cell while its cube is in the air.

The world is a cube that extends `margin_voxels` beyond the surface on every side; that cube
is the build limit.

## Layout

| Crate | Role |
|---|---|
| `vi_core` | materials (`assets/materials.ron`), world config (`assets/world.ron`), noise |
| `vi_world` | chunk/brick storage, moon generator, procedural (unmaterialized) chunks, ray picking |
| `vi_sim` | granular cellular automaton: radial gravity, checkerboard parallel passes, chunk sleep |
| `vi_render` | sparse GPU voxel buffers and the raymarching shader |
| `vi_physics` | first-person controller on a sphere |
| `vi_machines` | mining, explosions, machines |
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
conveyor → hopper), `pit` (quarry → elevator → conveyor → hopper).
