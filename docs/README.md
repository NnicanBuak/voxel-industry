# Documentation guide

Only AGENTS.md is global agent policy. Use code and tests for implementation facts, and open the relevant contract or reference on demand. New internal docs are English. Translate legacy material when it is actively revised; do not spend context translating historical logs.

| Need | Start here |
| --- | --- |
| Source navigation | [code-map](code-map.md), [generated index](code-index.md) |
| Current direction | [goals](goals.md) |
| Development / verification | [workflow and completion gate](workflow.md), [agent defaults](../.codex/config.toml), [active task](../.codex/progress.json), [performance rules](perf-rules.md) |
| Authoritative simulation | [determinism](determinism.md), [saves](SAVES.md), [recordings](recordings.md) |
| Multiplayer reliability | [fault matrix and live release checks](multiplayer-resilience.md) |
| Factory requirements | [factory design](FACTORY_DESIGN.md) |
| Sandbox ECS / commands | [current architecture goals](bevy-migration/PLAN.md), [editor](bevy-migration/editor.md) |
| Rendering | [rendering contracts](RENDERING.md), [lighting invariants](LIGHTING_INVARIANTS.md) |

Other docs (including VOXEL_ARCHITECTURE, VOXEL_LOD, GRAPHICS_PRESETS, RT reports, profiling reports, diagnostics and files under plans/) are topic-specific, dated references or proposals. Their old implementation claims, agent schedules and task order are not binding. Read only when the current goal requires their details; verify against code. Historical benchmarks are not measurements of current main.

Keep durable requirements, API contracts and reproduction instructions. Replace completed checklists and superseded plans with short summaries or links to immutable Git history. Retain user-approved requirements and unresolved questions, and update links. Never delete the only record of a still-relevant decision just to reduce document count.
