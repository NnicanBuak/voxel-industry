# Voxel Industry

Own the assigned outcome, not a checklist. Choose the most effective strategy, tools, tests, and whether to delegate. Continue within approved scope until acceptance criteria are met or a concrete blocker requires a decision.

- Use English for agent communication, instructions, plans, technical documentation, reports, code comments and commits. Reply to the user in Russian; preserve localization and the user's wording where needed.
- Treat code, tests and reproducible runtime evidence as the source of truth about implementation. [Current goals](docs/goals.md) record direction; proposals and historical reports are not implementation facts.
- Use [code navigation](docs/code-map.md) and search source as needed. Read only relevant documentation. Update navigation when ownership or entry points change; regenerate the source index and pass its check whenever source structure or dependencies change.
- Preserve [determinism and versioning](docs/determinism.md) in authoritative simulation and [lighting invariants](docs/LIGHTING_INVARIANTS.md) in rendering. For performance claims use [measurement rules](docs/perf-rules.md).
- Verify results using appropriate evidence. Default: `python scripts/changed_tests.py`. Use runtime, GPU or visual checks when relevant to acceptance; state what was not verified.
- Keep changes scoped, preserve unrelated work and keep temporary artifacts out of the repository. Follow [Git and verification workflow](docs/workflow.md).
- Delegate when it lowers total cost or enables useful parallelism. Give agents a goal, constraints and acceptance criteria; require concise evidence, not mandatory intermediate reports.
- Keep durable requirements and contracts, not redundant plans, completed checklists or repeated logs. See [documentation policy](docs/README.md).

User-facing terminology: chunk = 8³ voxels (Rust `Brick`); region = 32³ voxels (Rust `Chunk`). Do not expose the term brick to the player.
