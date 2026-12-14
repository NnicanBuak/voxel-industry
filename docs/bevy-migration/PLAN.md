# Sandbox architecture: Bevy ECS and extensible commands

## Purpose (14 Dec 2026)

Use ECS to make the world a flexible sandbox: game objects can be composed, queried, spawned, modified and removed through clear component/system boundaries and an extensible command interface. A developer console should make these operations and diagnostics easy. Bevy is a tool, not an end in itself. Minecraft-like flexibility is a product direction, not a requirement to clone its implementation.

The old wholesale Bevy migration plan is superseded. The audited 13 Dec main still uses winit and Game; scene_ecs wraps a presentation World, Avatar and imported models, and the Bevy editor/plugin runs separately. This is a useful transition, not proof of a completed ECS sandbox. Keep it if it serves the outcome; do not rewrite working systems merely to use Bevy APIs.

## Architectural constraints

- Retain specialized voxel storage/streaming, custom voxel renderer and ray tracing, granular materials, lunar physics, deterministic simulation and save formats. Do not create an ECS entity per voxel. Do not force Bevy PBR, glTF, audio, windowing or UI onto existing systems. Select integration only when it reduces complexity or improves measured results.
- Establish a single authoritative owner of gameplay objects and their stable IDs. Avoid parallel ECS and legacy authoritative states. Presentation mirrors authoritative state; Bevy entity IDs, renderer residency, frame time and console timing must not leak into authoritative hashes.
- Commands should have one typed, extensible registration/dispatch boundary. Console text parsing, UI actions, headless scenarios and replay should share command semantics; authoritative mutations run at explicit deterministic tick boundaries, not in presentation callbacks. Validate parameters, targets, permissions/scope where relevant, and return meaningful failures. Read-only diagnostics must not mutate authoritative state.
- Preserve save DTOs and replay compatibility; version intentional rule changes and verify expected changes. Keep the existing worker/tick protocol and optimized domain algorithms unless a measured or architectural reason justifies changing them. Follow [determinism](../determinism.md).
- Plan migration by complete vertical slices with clear ownership, actual execution path, no hidden duplicate implementation, and explicit acceptance. Prototype commands or machine models are not production-complete mechanics.

## Proposed acceptance for the sandbox foundation

Define exact task-level criteria in the completion ledger before implementation. The foundation is accepted when:
- A representative object can be created, queried, modified and removed using component/system APIs and typed commands; console help/discovery and parameter errors work.
- The same authoritative command semantics are exercised by console and at least one non-console path, with deterministic replay and appropriate save/load coverage.
- The normal playable game uses the chosen object boundary (not just a standalone editor or wrapper); old ownership for the migrated slice is removed or explicitly isolated.
- Existing mining/building/rails/rocket, UI and input remain usable for affected paths; no renderer, physics, generation or save regression. Run relevant tests and comparable performance measurements, not mandatory rewrites of unrelated systems.

These are target requirements, not a claim that the console or ECS sandbox exists. Decide the concrete data model and migration slice through the architect role only if the existing contracts do not settle it.

## References

[Previous migration plan and measured baseline](https://github.com/NnicanBuak/voxel-industry/blob/f22e2db6df6b47f35132eb69374688077a00cd8d/docs/bevy-migration/PLAN.md), [reference hashes](baseline-hashes.md), [editor instructions](editor.md). Prior measurements (Arc B580, 1280x720 Low offscreen) reported p99 combined frame time 48.48 ms; stable 60 FPS was not established. Reproduce relevant conditions before claiming current performance. The prior 13 reference states were subsequently updated for simulation rule version 3; intended versus incidental changes remain to be reviewed.
