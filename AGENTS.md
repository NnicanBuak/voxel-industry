# Voxel Industry

Own the assigned outcome, not a checklist. Choose the most effective strategy, tools, tests, and whether to delegate. Continue within approved scope until acceptance criteria are met or a concrete blocker requires a decision.

- Use English for agent communication, instructions, plans, technical documentation, reports, code comments and commits. Reply to the user in Russian; preserve localization and the user's wording where needed.
- Treat code, tests and reproducible runtime evidence as the source of truth about implementation. [Current goals](docs/goals.md) record direction; proposals and historical reports are not implementation facts.
- Use [code navigation](docs/code-map.md) and search source as needed. Read only relevant documentation. Update navigation when ownership or entry points change; regenerate the source index and pass its check whenever source structure or dependencies change.
- Preserve [determinism and versioning](docs/determinism.md) in authoritative simulation and [lighting invariants](docs/LIGHTING_INVARIANTS.md) in rendering. For performance claims use [measurement rules](docs/perf-rules.md).
- Verify results using appropriate evidence. Default: `python scripts/changed_tests.py`. Use runtime, GPU or visual checks when relevant to acceptance; state what was not verified.
- Keep changes scoped, preserve unrelated work and keep temporary artifacts out of the repository. Follow [Git and verification workflow](docs/workflow.md).
- Work directly on main by default. Do not create a branch or worktree for each task; isolate only when the user explicitly requests it or when needed to preserve concurrent changes.
- The primary thread is the coordinator. Use the named roles and economical routing in [workflow](docs/workflow.md); delegate meaningful implementation, not every tiny edit. Only use Astra for consequential architectural uncertainty; never use Medium/High or higher on Astra without an explicit user budget decision. Do not spawn nested agents or poll repeatedly.
- Before changing behavior, record the goal and mandatory acceptance criteria in [.codex/progress.json](.codex/progress.json). The coordinator owns this ledger. Implementation is not acceptance: use the [completion gate](docs/workflow.md#completion-gate), preserve unfinished criteria across sessions, and do not start dependent work before acceptance and integration. Run `python scripts/completion_gate.py --ready` before integrating an active task. Never claim an unverified criterion passed.
- Keep durable requirements and contracts, not redundant plans, completed checklists or repeated logs. See [documentation policy](docs/README.md).

User-facing terminology: chunk = 8³ voxels (Rust `Brick`); region = 32³ voxels (Rust `Chunk`). Do not expose the term brick to the player.
