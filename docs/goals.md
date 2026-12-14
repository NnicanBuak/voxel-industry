# Current project goals

This page records project direction, not a mandatory agent execution plan. The user's current assignment takes precedence. Do not start unrelated goals automatically. Confirm current implementation from code and tests.

## Flexible sandbox: ECS and commands

Use Bevy ECS where it materially improves game object composition, systems, tools and a flexible command console. This is not a rewrite into Bevy's general-purpose engine: retain the specialized voxel renderer, storage, physics, material simulation and existing optimized subsystems. Adopt useful standard Bevy utilities selectively (assets, transforms, reflection, glTF, animation, audio, console); do not rewrite working systems just for uniformity. Redesign the player-facing egui interface toward native retained declarative UI with reusable components and separated structure/style/behavior, inspired by Unity UI Toolkit. Evaluate native Bevy UI/BSN and compatible markup plugins before selecting the stack; keep egui for useful developer tooling. The audited snapshot has a winit game and partial presentation ECS. See [sandbox architecture and acceptance](bevy-migration/PLAN.md).

## Factory gameplay

User-approved mechanics are in [FACTORY_DESIGN.md](FACTORY_DESIGN.md). Implement against the agreed object/command architecture; do not require a full Bevy rewrite. The current extraction machines are model-test prototypes, not accepted production mechanics. Do not confuse approved design with current behavior.

## Rendering and performance

Preserve lighting continuity, valid fallback geometry, responsiveness under streaming load and authoritative simulation independence. Prioritize measured bottlenecks over speculative architecture. See [rendering contracts](RENDERING.md) and [performance rules](perf-rules.md). Stable 60 FPS was not established by the last documented migration benchmark; reproduce on matching conditions before claiming progress.

A goal is complete only when its acceptance criteria are demonstrated, remaining limitations are explicit, and the code map reflects the actual result.
