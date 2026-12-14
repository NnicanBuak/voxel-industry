# Sandbox architecture: Bevy ECS and extensible commands

## Purpose (14 Dec 2026)

Use ECS to make the world a flexible sandbox: game objects can be composed, queried, spawned, modified and removed through clear component/system boundaries and an extensible command interface. A developer console should make these operations and diagnostics easy. Bevy is a tool, not an end in itself. Minecraft-like flexibility is a product direction, not a requirement to clone its implementation.

The old wholesale Bevy migration plan is superseded. The audited 13 Dec main still uses winit and Game; scene_ecs wraps a presentation World, Avatar and imported models, and the Bevy editor/plugin runs separately. This is a useful transition, not proof of a completed ECS sandbox. Keep it if it serves the outcome; do not rewrite working systems merely to use Bevy APIs.

## Architectural constraints

- Retain specialized voxel storage/streaming, custom voxel renderer and ray tracing, granular materials, lunar physics, deterministic simulation and save formats. Do not create an ECS entity per voxel. Do not force Bevy PBR or other general-purpose replacements onto specialized systems. Bevy App is the selected application host for the playable game, including Bevy's winit integration. Prefer existing Bevy utilities for standard game-engine concerns when they demonstrably simplify maintenance or improve functionality. Preserve working behavior and avoid rewriting solely for framework uniformity.
- Establish a single authoritative owner of gameplay objects and their stable IDs. Avoid parallel ECS and legacy authoritative states. Presentation mirrors authoritative state; Bevy entity IDs, renderer residency, frame time and console timing must not leak into authoritative hashes.
- Commands should have one typed, extensible registration/dispatch boundary. Console text parsing, UI actions, headless scenarios and replay should share command semantics; authoritative mutations run at explicit deterministic tick boundaries, not in presentation callbacks. Validate parameters, targets, permissions/scope where relevant, and return meaningful failures. Read-only diagnostics must not mutate authoritative state.
- Preserve save DTOs and replay compatibility; version intentional rule changes and verify expected changes. Keep the existing worker/tick protocol and optimized domain algorithms unless a measured or architectural reason justifies changing them. Follow [determinism](../determinism.md).
- Plan migration by complete vertical slices with clear ownership, actual execution path, no hidden duplicate implementation, and explicit acceptance. Prototype commands or machine models are not production-complete mechanics.

## Adopt useful Bevy infrastructure

The following are approved target integrations, not claims of existing implementation. Migrate each in a complete, verified slice; avoid replacing working specialized algorithms just for framework uniformity.

| Concern | Target |
| --- | --- |
| Game objects | Bevy ECS entities, components, systems, hierarchy and lifecycle |
| Transforms and cameras | Bevy transforms, hierarchy and camera infrastructure; preserve custom camera behavior and renderer |
| Assets | Bevy asset handles, loaders, lifecycle and hot reload |
| Models | Bevy glTF/scene loading; adapt model data to the existing renderer |
| Animation | Bevy animation, skeletons and blending; retain game-specific procedural animation and custom rendering |
| Sound | Bevy audio, playback and spatial audio; preserve existing game-specific sound behavior |
| Inspection and editing | Bevy reflection, scene utilities and picking for suitable game objects |
| Diagnostics | Bevy gizmos and logging; retain egui development tools where useful |
| Input and application | Bevy App owns the main application lifecycle, schedule, window/event loop via bevy_winit, input, events/messages and states |
| Player-facing UI | Native Bevy UI with declarative reusable component composition and data bindings |
| Developer console | Community bevy_console plugin with typed commands, help, history and completion |

Move the playable game's application shell from the directly managed winit event loop into Bevy App. Let Bevy own window creation, input dispatch, lifecycle and frame scheduling; do not run a second competing application event loop. Keep the existing Game/domain abstraction for game and session rules, and bridge the custom renderer into the Bevy frame/render lifecycle without replacing its algorithms or maintaining a second conflicting GPU surface/device owner. Preserve deterministic worker ticks independently of variable frame scheduling. The shell migration must exercise the actual playable game, including startup/shader preparation, resize, fullscreen, focus, input capture, suspend/resume and shutdown/save behavior; retire superseded direct window/event-loop ownership only after parity is verified.

Keep game/session rules in the existing game/domain layer rather than forcing everything into ECS. Keep custom voxel storage and streaming, world generation, voxel and model rendering, ray tracing, lighting, materials simulation, lunar physics, deterministic rules and saves. No ECS entity per voxel. Bevy asset loading and animation evaluation do not imply replacing model drawing or lighting. Validate adapters and parity before retiring existing code.

Use [bevy_console 0.19](https://docs.rs/crate/bevy_console/0.19.0) as the current compatible candidate (Bevy 0.20 / bevy_egui 0.43); confirm actual dependency compatibility at implementation. It is not built into Bevy. Its UI and parser must call the common game command API, not mutate authoritative state directly.

Use additional standard Bevy utilities when they offer concrete benefit; avoid unused plugins. If a target integration conflicts with specialized behavior or causes a meaningful regression, preserve the current behavior, record the blocker and propose an adapter or alternative rather than silently dropping the target.

## Player-facing UI: native Bevy UI

Native [Bevy UI](https://docs.rs/bevy/0.20.1/bevy/ui/) is the selected stack for redesigning the existing egui HUD and menus. Use declarative hierarchical component composition, reusable widgets, native layout (flex/grid), consistent themes and responsive scaling. Unity UI Toolkit is an inspiration for architecture and maintainability, not a file-format specification.

- Data bindings are required: UI derives its displayed values from ECS components/resources or read-only domain projections. Update affected widgets when the underlying state changes; use typed actions/commands for mutations. Avoid duplicating authoritative state in widgets or scattering manual label updates. Support input focus, accessibility where supported, localization and validation.
- Use native Rust/Bevy UI composition and existing Bevy facilities first. BSN may be used where supported and helpful; separate HTML/XML templates, CSS files, web-style tooling, custom template engines and a browser runtime are not required. Do not spend a task comparing HTML markup frameworks or reproducing web development unless explicitly requested.
- Keep egui for developer diagnostics, editor tools and the console when useful. Migrate player-facing HUD and menus in complete slices, preserving startup/shader-error handling and existing functionality.

First prove a representative real in-game slice (inventory or settings): reusable components, live bindings, command dispatch, focus, scroll, layout scaling, localization, and correct overlay/input capture with the custom renderer. Verify frame cost and regression behavior; remove the corresponding obsolete UI only after acceptance. This is a target, not a claim that the UI has already been migrated.

## Proposed acceptance for the sandbox foundation

Define exact task-level criteria in the completion ledger before implementation. The foundation is accepted when:
- A representative object can be created, queried, modified and removed using component/system APIs and typed commands; console help/discovery and parameter errors work.
- The same authoritative command semantics are exercised by console and at least one non-console path, with deterministic replay and appropriate save/load coverage.
- The normal playable game runs under Bevy App and uses the chosen object boundary (not just a standalone editor or wrapper); the custom renderer, worker and game/domain logic are integrated, and superseded direct winit event-loop ownership is removed after verified parity.
- Existing mining/building/rails/rocket, UI and input remain usable for affected paths; no renderer, physics, generation or save regression. Run relevant tests and comparable performance measurements, not mandatory rewrites of unrelated systems.

These are target requirements, not a claim that the console or ECS sandbox exists. Decide the concrete data model and migration slice through the architect role only if the existing contracts do not settle it.

## References

[Previous migration plan and measured baseline](https://github.com/NnicanBuak/voxel-industry/blob/f22e2db6df6b47f35132eb69374688077a00cd8d/docs/bevy-migration/PLAN.md), [reference hashes](baseline-hashes.md), [editor instructions](editor.md). Prior measurements (Arc B580, 1280x720 Low offscreen) reported p99 combined frame time 48.48 ms; stable 60 FPS was not established. Reproduce relevant conditions before claiming current performance. The prior 13 reference states were subsequently updated for simulation rule version 3; intended versus incidental changes remain to be reviewed.
