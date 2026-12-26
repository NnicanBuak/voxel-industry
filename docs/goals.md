# Current project goals

This page records project direction, not a mandatory agent execution plan. The user's current assignment takes precedence. Do not start unrelated goals automatically. Confirm current implementation from code and tests.

## Flexible sandbox: ECS and commands

Use Bevy ECS where it materially improves game object composition, systems, tools and a flexible command console. This is not a rewrite into Bevy's general-purpose engine: retain the specialized voxel renderer, storage, physics, material simulation and existing optimized subsystems. Move the playable application shell to Bevy App (window/event loop via bevy_winit, scheduling, input and lifecycle), keeping the custom renderer and deterministic worker. Adopt the approved Bevy infrastructure (ECS, transforms, assets, glTF, animation, audio, reflection, picking, gizmos, input, states and console) in verified slices; do not rewrite working specialized systems just for uniformity. Use native Bevy UI for player-facing HUD and menus with declarative reusable components and required data bindings. HTML/CSS templates and web tooling are not requirements; keep egui for useful developer tooling. Keep game/session rules in the domain layer. The audited snapshot has a winit game and partial presentation ECS. See [sandbox architecture and acceptance](bevy-migration/PLAN.md).

## Factory gameplay

User-approved mechanics are in [FACTORY_DESIGN.md](FACTORY_DESIGN.md). Implement against the agreed object/command architecture; do not require a full Bevy rewrite. The current extraction machines are model-test prototypes, not accepted production mechanics. Do not confuse approved design with current behavior.

## Rendering and performance

Preserve lighting continuity, valid fallback geometry, responsiveness under streaming load and authoritative simulation independence. Prioritize measured bottlenecks over speculative architecture. See [rendering contracts](RENDERING.md) and [performance rules](perf-rules.md). Stable 60 FPS was not established by the last documented migration benchmark; reproduce on matching conditions before claiming progress.

A goal is complete only when its acceptance criteria are demonstrated, remaining limitations are explicit, and the code map reflects the actual result.

## Release plan: shader preparation and startup

Target the first playable frame with responsive controls within **5 seconds on repeat launch**, **10 seconds on first launch with a prepared cache**, and **30 seconds on first launch without a cache**. Measure from process start with automatic entry into the same representative world. These are release targets pending verification.

- **Steam on Windows and Linux (Vulkan):** test Steam Shader Pre-Caching on shipped builds, including background processing where available. Validate Steam Deck separately. Verify actual driver cache reuse with Steam pre-caching enabled and disabled.
- **Windows (Direct3D 12):** if this backend ships, evaluate [Advanced Shader Delivery](https://learn.microsoft.com/en-us/windows/win32/direct3d12/advanced-shader-delivery) for supported devices and storefronts.
- **macOS (Metal):** evaluate shipping [Metal binary archives](https://developer.apple.com/documentation/metal/metal-binary-archives) for supported GPU families and measure the download size trade-off.

Open the interactive main menu before compiling world pipelines. Creating/loading a world, connecting to multiplayer, and starting its simulation must not depend on per-player graphics compilation. A separate native base receipt covers fast terrain, objects and initial models; only this local minimum is necessary before the first playable frame. The isolated selected-mode compiler uses its own cache and recovery scope while base rendering, simulation and transport proceed. Import its verified registry on the same device without replacing the world, then activate optional effects as their pipeline handles become ready. Temporary compatibility rendering must never replace saved graphics preferences, and a local graphics failure must not disconnect other players. Reuse compatible pipelines across game updates and rebuild missing or rejected entries locally, including offline and after driver changes.

Verify each target on release builds using the [performance rules](perf-rules.md). Record GPU, driver, backend, cache state, time spent preparing shaders before launch, time to first playable frame, and frame-time spikes during first use of optional effects. Include a Rust-only rebuild and a shader change to check cache invalidation.
