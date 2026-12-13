# Bevy migration: outcome and acceptance

The audited main snapshot (13 Dec 2026) still uses winit for the main game. Bevy 0.20.1 integration, editor/spike and presentation ECS exist; physics, machine logic and tick order remain in legacy simulation. The prior migration report recorded 13 matching reference states, not a new verification of this commit.

## Required outcome

- Move the game shell, input, UI, states, gameplay components and systems to Bevy ECS; use Bevy audio, glTF, animation and PBR where appropriate. Retain custom voxel renderer, voxel storage, granular simulation, spherical character/planet physics and save format. Do not introduce an entity per voxel.
- Keep authoritative simulation in its worker with a fixed, explicit schedule, stable IDs and deterministic command/replay protocol. Presentation mirrors authoritative results; renderer/ECS entity IDs cannot change state hashes. See [determinism](../determinism.md).
- Integrate the voxel renderer with Bevy's rendering schedule (the current editor uses Core3d systems). Preserve common depth, lighting, material and RT capabilities; test Bevy model integration before replacing current model rendering. Impostors and SVT were designated for removal without replacement.
- Preserve save DTOs, generation and compatibility; do not change unrelated world generation. Keep headless scenarios, replays and benchmarks reproducible.
- Migrate remaining shell and machine/player/tool/world systems, UI, audio and model paths; remove superseded shell code and dependencies only when equivalent behavior is demonstrated.

## Acceptance

- Game launches, menus/saves, mining/building/rails/rocket, audio and input work; test migration boundaries and old saves.
- Replay hashes match expected baselines across thread counts for behavior-preserving changes. Run relevant Rust tests, GPU checks and visual comparisons where applicable; report intentional shading differences and let the user judge subjective art.
- Use comparable render, simulation and full-loop measurements. The 13 Dec report recorded 75.4 FPS static / 91.4 FPS combined in independent offscreen runs at 1280×720 Low (Arc B580, Vulkan), but p99 combined frame time 48.48 ms and stable 60 FPS was not achieved. The reported next bottleneck is GPU data preparation (light and buffer writes). These are historical observations, not current measurements.

[Original migration plan, commands and full baseline report](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/bevy-migration/PLAN.md); [reference hashes](baseline-hashes.md); [editor instructions](editor.md). The old phase sequence and agent assignments are historical, not required execution steps. Merge the migration into main only with user authorization.
