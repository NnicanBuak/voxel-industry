# Sandbox architecture: Bevy ECS and extensible commands

## Purpose (14 Dec 2026)

Use ECS to make the world a flexible sandbox: game objects can be composed, queried, spawned, modified and removed through clear component/system boundaries and an extensible command interface. A developer console should make these operations and diagnostics easy. Bevy is a tool, not an end in itself. Minecraft-like flexibility is a product direction, not a requirement to clone its implementation.

The old wholesale Bevy migration plan is superseded. The audited 13 Dec main still uses winit and Game; scene_ecs wraps a presentation World, Avatar and imported models, and the Bevy editor/plugin runs separately. This is a useful transition, not proof of a completed ECS sandbox. Keep it if it serves the outcome; do not rewrite working systems merely to use Bevy APIs.

## Architectural constraints

- Retain specialized voxel storage/streaming, custom voxel renderer and ray tracing, granular materials, lunar physics, deterministic simulation and save formats. Do not create an ECS entity per voxel. Do not force Bevy PBR, windowing or other general-purpose replacements onto specialized systems. Prefer existing Bevy utilities for standard game-engine concerns when they demonstrably simplify maintenance or improve functionality. Preserve working behavior and avoid rewriting solely for framework uniformity.
- Establish a single authoritative owner of gameplay objects and their stable IDs. Avoid parallel ECS and legacy authoritative states. Presentation mirrors authoritative state; Bevy entity IDs, renderer residency, frame time and console timing must not leak into authoritative hashes.
- Commands should have one typed, extensible registration/dispatch boundary. Console text parsing, UI actions, headless scenarios and replay should share command semantics; authoritative mutations run at explicit deterministic tick boundaries, not in presentation callbacks. Validate parameters, targets, permissions/scope where relevant, and return meaningful failures. Read-only diagnostics must not mutate authoritative state.
- Preserve save DTOs and replay compatibility; version intentional rule changes and verify expected changes. Keep the existing worker/tick protocol and optimized domain algorithms unless a measured or architectural reason justifies changing them. Follow [determinism](../determinism.md).
- Plan migration by complete vertical slices with clear ownership, actual execution path, no hidden duplicate implementation, and explicit acceptance. Prototype commands or machine models are not production-complete mechanics.

## Selective Bevy integration

- Adopt ECS components, systems, hierarchy, transforms, typed commands and object lifecycle as the shared game-object foundation. Evaluate Bevy reflection, scene templates, asset handles/hot reload, picking, gizmos, input and state utilities as needs arise; do not activate unused plugins just because they exist.
- Prefer evaluating Bevy's asset management, glTF loading, animation graphs/skinning and audio (including spatial audio) to avoid maintaining generic implementations unnecessarily. Existing game-specific animation logic, geometry/material semantics, voxel lighting, reflections and custom rendering remain valid. Model loading and animation evaluation are separate from drawing; validate an adapter to the existing renderer before replacing any working path. Preserve specialized audio behaviors and verify parity before retiring code.
- Evaluate the community `bevy_console` 0.19 (Bevy 0.20 / bevy_egui 0.43) for history, completion, help and parsing. It is not a built-in Bevy console. Keep game commands independent of its UI and dispatch authoritative operations through the same deterministic boundary. [Console documentation](https://docs.rs/crate/bevy_console/0.19.0).
- Scope each integration independently. A working old subsystem is not a migration failure; replace it only when the improvement justifies the cost and regression risk.

## Player-facing UI direction

Redesign the existing egui HUD and menus towards a native, retained, declarative UI inspired by Unity UI Toolkit (UXML/USS/UIDocument): hierarchical UI templates, reusable components, separate theme/style and layout, Rust event handlers and data bindings. CSS-like flex/grid layout and responsive scaling are desired. No embedded browser, JavaScript runtime or full HTML/CSS compatibility requirement. Keep egui for development tools, diagnostics and the console when useful; do not rewrite their UI for stylistic consistency.

Evaluate native Bevy UI with BSN templates and reusable widgets first. Bevy 0.20 has CSS-inspired flex/grid layout, native widgets and editor-oriented Feathers; its first-party file-based hot-reloadable BSN format is still roadmap work in the 0.20 release. [Bevy UI](https://docs.rs/bevy/0.20.1/bevy/ui/), [0.20 release notes](https://bevy.org/news/bevy-0-20/). If separate editable markup and style files are materially useful, evaluate `bevy_markup` 0.9 (Bevy 0.20, native entities from HTML/CSS, hot reload; early unstable API) or `bevy_hui` 0.8 (component templates). Do not implement a new browser or template engine before testing suitable existing options. [bevy_markup](https://docs.rs/crate/bevy_markup/0.9.0), [bevy_hui](https://github.com/Lommix/bevy_hui), [Unity UI Toolkit reference](https://docs.unity.com/en-us/engine/6000.7/manual/uitoolkits/uielements/introduction-ui-toolkit).

Before selecting the UI stack, verify a small representative in-game slice (inventory or settings) with reusable styled elements, keyboard/mouse focus, scroll, layout scaling, dynamic state binding, localization, and correct overlay/input capture on the custom renderer. Check feature dependencies, maintenance, hot reload if needed, and frame cost. Keep gameplay mutations in the command layer, not UI callbacks. Replace menus/HUD in accepted vertical slices; preserve existing functionality and startup/shader-error handling. Framework selection is pending; no dependency or runtime change is implied by this document.

## Proposed acceptance for the sandbox foundation

Define exact task-level criteria in the completion ledger before implementation. The foundation is accepted when:
- A representative object can be created, queried, modified and removed using component/system APIs and typed commands; console help/discovery and parameter errors work.
- The same authoritative command semantics are exercised by console and at least one non-console path, with deterministic replay and appropriate save/load coverage.
- The normal playable game uses the chosen object boundary (not just a standalone editor or wrapper); old ownership for the migrated slice is removed or explicitly isolated.
- Existing mining/building/rails/rocket, UI and input remain usable for affected paths; no renderer, physics, generation or save regression. Run relevant tests and comparable performance measurements, not mandatory rewrites of unrelated systems.

These are target requirements, not a claim that the console or ECS sandbox exists. Decide the concrete data model and migration slice through the architect role only if the existing contracts do not settle it.

## References

[Previous migration plan and measured baseline](https://github.com/NnicanBuak/voxel-industry/blob/f22e2db6df6b47f35132eb69374688077a00cd8d/docs/bevy-migration/PLAN.md), [reference hashes](baseline-hashes.md), [editor instructions](editor.md). Prior measurements (Arc B580, 1280x720 Low offscreen) reported p99 combined frame time 48.48 ms; stable 60 FPS was not established. Reproduce relevant conditions before claiming current performance. The prior 13 reference states were subsequently updated for simulation rule version 3; intended versus incidental changes remain to be reviewed.
