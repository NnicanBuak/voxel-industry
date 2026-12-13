# Code navigation

Use this short semantic map to locate ownership; search source for exact symbols. The [generated source index](code-index.md) enumerates actual Rust/WGSL files and the Cargo workspace dependency graph. Its deterministic check catches added, deleted or renamed files and dependency changes. Semantic ownership is maintained when behavior moves; verify against code rather than treating this map as a specification.

## Entry points

| Area | Source |
| --- | --- |
| Units, materials, world configuration | [units](../crates/vi_core/src/units.rs), [config](../crates/vi_core/src/config.rs), [materials](../crates/vi_core/src/material.rs), [asset data](../assets/materials.ron) |
| Deterministic IDs, commands, RNG and lint | [determinism](../crates/vi_core/src/determinism.rs), [lint](../crates/vi_core/src/determinism_lint.rs), [replay tests](../crates/vi_game/src/replay_tests.rs), [contract](determinism.md) |
| World storage, generation, streaming and saves | [world](../crates/vi_world/src/world.rs), [chunk/region](../crates/vi_world/src/chunk.rs), [generator](../crates/vi_world/src/generator.rs), [stream order](../crates/vi_world/src/stream_order.rs), [DAG](../crates/vi_world/src/dag.rs), [SVDAG](../crates/vi_world/src/svdag.rs) |
| Lunar physics and gravity | [moon](../crates/vi_moon/src/lib.rs), [field](../crates/vi_moon/src/field.rs), [ledger](../crates/vi_moon/src/ledger.rs), [game tick](../crates/vi_game/src/moon_step.rs) |
| Granular simulation, fragments and collisions | [simulation](../crates/vi_sim/src/lib.rs), [footprint](../crates/vi_sim/src/footprint.rs), [physics](../crates/vi_physics/src/lib.rs), [fracture](../crates/vi_physics/src/fracture.rs), [debris](../crates/vi_world/src/debris.rs) |
| Player, tools and building | [game](../crates/vi_game/src/game.rs), [tools](../crates/vi_game/src/tools.rs), [build](../crates/vi_game/src/build.rs), [pose](../crates/vi_game/src/build_pose.rs), [placement](../crates/vi_machines/src/placement.rs) |
| Machines, economy and research | [machines](../crates/vi_machines/src/machines.rs), [flat](../crates/vi_machines/src/machines/flat.rs), [ground](../crates/vi_machines/src/machines/ground.rs), [rocket](../crates/vi_machines/src/machines/rocket.rs), [progression](../crates/vi_machines/src/progression.rs), [research](../crates/vi_machines/src/research.rs) |
| Monorails, carts and previews | [rail logic](../crates/vi_machines/src/rail.rs), [geometry](../crates/vi_machines/src/rail_geometry.rs), [construction](../crates/vi_game/src/rail_build.rs), [ghost](../crates/vi_game/src/rail_ghost.rs), [models](../crates/vi_game/src/rail_models.rs), [tests](../crates/vi_machines/src/rail_tests.rs) |
| Application shell, simulation worker, UI | [main](../crates/vi_game/src/main.rs), [winit app](../crates/vi_game/src/app.rs), [worker](../crates/vi_game/src/sim_worker.rs), [HUD](../crates/vi_game/src/hud.rs), [menu](../crates/vi_game/src/main_menu.rs), [tutorial](../crates/vi_game/src/tutorial.rs) |
| Bevy migration and presentation ECS | [plugin](../crates/vi_game/src/bevy_render/mod.rs), [presentation scene](../crates/vi_game/src/scene_ecs.rs), [editor](../crates/vi_game/src/bin/render_editor.rs), [spike](../crates/vi_game/src/bin/bevy_spike.rs), [migration goal](bevy-migration/PLAN.md) |
| Renderer and GPU world | [renderer](../crates/vi_render/src/renderer.rs), [GPU setup](../crates/vi_render/src/gpu.rs), [buffers](../crates/vi_render/src/voxel_buffers.rs), [stream planner](../crates/vi_render/src/stream_plan.rs), [SVO](../crates/vi_render/src/svo.rs), [work ledger](../crates/vi_render/src/work_ledger.rs) |
| Voxel tracing, LOD and normals | [world shader](../crates/vi_render/src/shaders/world.wgsl), [shared shader](../crates/vi_render/src/shaders/common.wgsl), [clipmaps](../crates/vi_render/src/clipmaps.rs), [LOD](../crates/vi_render/src/lod_l1.rs), [normal cache](../crates/vi_render/src/voxel_normals.rs) |
| Lighting, GI and shadows | [world light](../crates/vi_world/src/light.rs), [cave ambient](../crates/vi_render/src/cave_ambient.rs), [HVIC](../crates/vi_render/src/hvic.rs), [scene shadows](../crates/vi_render/src/scene_shadows.rs), [invariants](LIGHTING_INVARIANTS.md) |
| Cached, Samples, TAA, post-processing | [cached](../crates/vi_render/src/cached.rs), [sample budget](../crates/vi_render/src/sample_budget.rs), [sample lighting](../crates/vi_render/src/sample_lighting.rs), [TAA](../crates/vi_render/src/taa.rs), [bloom](../crates/vi_render/src/bloom.rs), [composite](../crates/vi_render/src/shaders/composite.wgsl) |
| Hardware ray tracing | [acceleration](../crates/vi_render/src/rt/accel.rs), [frame](../crates/vi_render/src/rt/frame.rs), [GI](../crates/vi_render/src/rt/gi.rs), [capabilities](../crates/vi_render/src/rt/caps.rs) |
| Models, effects, audio | [model](../crates/vi_render/src/model.rs), [model GPU](../crates/vi_render/src/model_gpu.rs), [box models](../crates/vi_render/src/box_models.rs), [dynamic light](../crates/vi_render/src/dynamic_light.rs), [VFX](../crates/vi_game/src/vfx.rs), [vortex](../crates/vi_render/src/vortex.rs), [audio](../crates/vi_game/src/audio.rs) |
| Graphics, quality and hardware | [graphics](../crates/vi_game/src/graphics.rs), [quality](../crates/vi_game/src/quality.rs), [hardware](../crates/vi_game/src/hardware.rs), [Windows hardware](../crates/vi_game/src/hardware/windows.rs) |
| Saves and replay | [save](../crates/vi_game/src/save.rs), [format](../crates/vi_game/src/save_file.rs), [container](../crates/vi_game/src/save_container.rs), [recordings](recordings.md), [save format](SAVES.md) |
| CLI, benchmarks, diagnostics | [args](../crates/vi_game/src/args.rs), [headless](../crates/vi_game/src/headless.rs), [scenarios](../crates/vi_game/src/scenarios.rs), [profiling](../crates/vi_game/src/profiling.rs), [report](../crates/vi_game/src/bench_report.rs), [diagnostics](../crates/vi_game/src/diagnostics.rs), [Windows diagnostics](../crates/vi_game/src/diagnostics/windows.rs) |
| Builds, shaders and packaging | [workspace](../Cargo.toml), [game build](../crates/vi_game/build.rs), [WGSL validation](../crates/vi_render/build.rs), [package](../scripts/package.py), [release CI](../.github/workflows/release.yml), [map CI](../.github/workflows/code-map.yml) |

## Operational notes

- The main game uses a winit shell; Bevy renderer integration is a separate editor/spike and presentation ECS is partial. Verify current entry points before migration work.
- The player-facing chunk is 8³ voxels (Brick); region is 32³ (Chunk). Storage, simulation, scheduling and draw granularity are separate concerns.
- Renderer receives scene data from the game rather than depending on simulation or machines directly.
- Debug-only scenario/capture/benchmark flags are defined in the CLI source. Build with `cargo build -p vi_game`; use isolated assets/data/logs for interactive checks.
- See [documentation index](README.md) for topic-specific contracts. Do not preload historical plans.
