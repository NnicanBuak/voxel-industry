# Current project goals

This page records project direction, not a mandatory agent execution plan. The user's current assignment takes precedence. Do not start unrelated goals automatically. Confirm current implementation from code and tests.

## Bevy migration

User-approved direction: move the application, presentation and game systems to Bevy ECS while preserving the custom destructible voxel world, renderer, granular simulation, spherical physics and saves. The main executable still uses winit in the audited snapshot; a Bevy editor/plugin and presentation ECS exist. See [migration acceptance criteria](bevy-migration/PLAN.md).

## Factory gameplay

User-approved mechanics are in [FACTORY_DESIGN.md](FACTORY_DESIGN.md). Implement after the relevant machine/ECS migration. Do not confuse approved design with current behavior.

## Rendering and performance

Preserve lighting continuity, valid fallback geometry, responsiveness under streaming load and authoritative simulation independence. Prioritize measured bottlenecks over speculative architecture. See [rendering contracts](RENDERING.md) and [performance rules](perf-rules.md). Stable 60 FPS was not established by the last documented migration benchmark; reproduce on matching conditions before claiming progress.

A goal is complete only when its acceptance criteria are demonstrated, remaining limitations are explicit, and the code map reflects the actual result.
