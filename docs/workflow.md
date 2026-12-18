# Development workflow

- Keep the primary session on main. Start a separate agent session for each task that needs an independent worktree. Use a task branch in the linked checkout. Preserve other agents’ changes.
- Rebase onto the current target branch before integration. Use `git pull --rebase`, local `git merge --ff-only`, or GitHub **Rebase and merge**. No merge commits or squash merges. Do not force-push shared branches or merge into main without user authorization.
- Commit messages and handoffs are in English. Report outcome, changed paths, verification commands/results and remaining blockers. Do not copy entire logs or plans.
- Remove finished worktrees when safe; inspect `git status --short` before delivery. Store temporary builds, captures, logs and patches in the OS temporary directory or session scratchpad. Normal Cargo output belongs in the worktree's `target/`; use an external temporary CARGO_TARGET_DIR only when isolation is necessary.
- Avoid overlapping edits and more than three simultaneous heavy Rust builds. Only the primary thread delegates. Prefer one developer at a time; at most two concurrently open subagent threads by default. Parallel work must be independent and within the current accepted scope.

## Verification

- Default: `python scripts/changed_tests.py` for affected crates and source-index verification. After committing, use `--base main` (or actual base). `--dry-run` displays planned commands. Select narrower tests when appropriate.
- Run full workspace tests before integrating code changes when not covered by equivalent evidence. Run GPU tests, visual captures, replays or stress tests when the affected subsystem warrants them. Never claim these passed without running them.
- WGSL validation runs in the render crate build; compilation is not proof of correct images or performance. Read [performance rules](perf-rules.md) for measurements.
- Run a debug game copy from a unique temporary directory with copied assets and isolated VI_ASSETS, VI_DATA and VI_LOG_DIR when the live executable or saves must be protected. Debug builds expose scenario, capture and benchmark flags; inspect CLI code for exact usage.
- Keep output focused on relevant errors, warnings and results, but inspect additional context when needed to diagnose failures.
- Regenerate the source index with `python scripts/generate_code_map.py` after adding, removing or moving source files or changing workspace dependencies; `--check` is read-only. Update semantic navigation if its links or ownership become stale.

## Agent routing and cost

Project defaults live in [config.toml](../.codex/config.toml); named agents live in .codex/agents/. Local client availability and explicit user overrides take precedence. Never silently substitute a more expensive model.

| Role | Default | Assignment |
| --- | --- | --- |
| Main thread / coordinator | Sol 6.2 Low | Own goal, scope, task ledger, delegation, integration and acceptance. Keep context small; no duplicate implementation or log analysis. |
| Architect | Astra 6.3 Low | Only consequential boundaries, data ownership, formats, ECS, scheduling, GPU architecture, determinism and unresolved system-wide tradeoffs. |
| Developer | Sol 6.2 Medium | Implement a coherent slice against criteria and verify it. |
| Verifier | Sol 6.2 Low | Independent evidence-based review for significant or risky behavior changes; escalate only specific uncertainty. |
| Fixer | Terra 6.1 Low | Bounded compiler/integration fixes with reproduction. |
| Utility | Luna 6 Low | Narrow search, log extraction or mechanical edits. |

Do not create all roles for every task. A localized change may be completed directly with deterministic checks; a substantial change normally uses a developer and focused independent verification. Invoke the architect only when established contracts do not answer a costly decision. Use Astra Low first and return a compact contract to the developer. Astra Medium/High/Extra High require explicit user approval for a specific justified escalation, not a permanent default. If the needed model is unavailable, report it and choose a user-approved fallback. Use normal cost mode.

Give each subagent only the goal, relevant files/contracts, criterion IDs, permitted scope and expected concise evidence. Wait for results using the client's native wait mechanism; no repeated polling or duplicate scans. Keep raw logs out of the main context. Run scripts directly instead of spawning an agent for deterministic work. If limits interrupt execution, persist remaining criteria and the candidate branch; resume the same task after restart, not a new task.

- Start with the relevant section of [code-map.md](code-map.md). Locate symbols with `rg -n`, use `rg -l` for paths, and read bounded ranges. Reuse earlier findings. Expand the search only when a dependency or failing check calls for it.
- Start independently scoped work with a fresh agent context when supported. Keep shared rules in AGENTS.md and this workflow. Pass the current task and links to the relevant contracts in the prompt. After a context reset, recover from the task ledger and candidate revision.
- Batch related edits before running focused checks. Keep diagnostics in a temporary log and return the failing excerpts, final counts and log path. For visual acceptance, capture the smallest representative scene and send one or two decisive images to the coordinator. Keep additional captures available by path.
- Use 60–150 tool calls as a planning range for substantial agent tasks. Around 200 calls, or when the next coherent step risks exceeding the available context, reassess scope and hand off a verified checkpoint if needed. These are review points; task acceptance still follows the completion gate.
- Run `python scripts/codex_stats.py --since YYYY-MM-DD` to establish a baseline. Compare batches of 5–10 similarly scoped agents and track acceptance separately in the ledger. Compare the coordinator, implementation agents and automatic review separately. Use total and uncached input, median and peak input per response, and calls and exploration before the first edit. Cache hits count toward input volume. The logs do not establish monetary cost.

## Completion gate

The coordinator owns the single active task in .codex/progress.json. Commit the task definition before implementation in its task branch; retain the branch across sessions. Backlog entries are unassigned ideas or deferred work, not accepted features. Do not silently turn unfinished mandatory criteria into backlog entries.

1. Define a bounded outcome and mandatory, observable criteria before implementation. Include normal execution paths, relevant failure/edge cases, compatibility, regression and performance/architecture contracts where applicable. Give each criterion a stable ID. A task may be a complete prototype if that is explicitly the agreed scope; do not call it production-ready.
2. Start with status `in_progress`, criteria `pending`, revision/snapshot null. The coordinator sets status `implemented` only after a coherent candidate exists. A developer report alone is not evidence. Record `blocked` with the exact obstacle and requested decision when progress is genuinely impossible; keep all remaining criteria.
3. Verify each criterion against the actual candidate. A nontrivial task needs independent substantive review (verifier or coordinator when qualified); no second model is required for purely mechanical checks. Use tests that exercise behavior and failure modes, not merely new types or test names. Record evidence with reproducible commands, outcome, relevant file/symbol or durable result reference. Unrun or failed required checks stay pending/failed. When changing a previously approved baseline, demonstrate intended differences independently; never regenerate it merely to turn red into green.
4. Commit implementation and criteria definition before recording final evidence. Run `python scripts/completion_gate.py --snapshot` on the clean candidate (ledger edits excluded), record the printed snapshot and the candidate commit SHA as `revision`. Only the coordinator sets each demonstrated criterion to `passed` and the task to `verified`. All evidence must correspond to this snapshot; any later non-ledger change invalidates readiness. Scope removal/weakening or task replacement requires an explicit user decision recorded as `scope_change`, never an agent assumption.
5. Run `python scripts/completion_gate.py --ready` and the relevant build/tests. Acceptance and merge approval are local coordinator rules; CI only runs automated checks. For a PR, wait for the automated source-map, tooling and integration tests. Do not integrate failed tests without resolving them or an explicit user-authorized exception. After successful authorized integration into the target, VERIFIED becomes DONE logically (the verified ledger is retained on main; the next task can replace it only after integration). A `done` status may also be recorded after integration; it is not a substitute for verification.
6. Resume incomplete tasks from their branch and ledger, even after context reset. Never report 100% on the basis of time spent, commits or lines changed. Report passed/total criteria, failed or pending IDs and blockers. User-approved scope changes must be explicit, not disguised as completion. Do not start a dependent task while this task is unresolved.

Minimal active record (illustrative, not evidence):
```json
{"id":"EXAMPLE","goal":"Observable behavior","status":"in_progress","revision":null,"snapshot":null,"criteria":[{"id":"C1","requirement":"Observable acceptance","status":"pending","evidence":[]}],"blocker":null}
```

The Python gate checks structure, acceptance completeness, unchanged candidate snapshot and committed task-definition history; it cannot judge whether evidence is truthful. CI independently runs tests on code-changing PRs without an acceptance/approval gate. The local coordinator remains responsible for task acceptance and merge authorization. Ordinary `python scripts/build-all.py` builds Windows and Linux locally (or the native host platform) with no GitHub Actions run, using the release profile in `dist/release-vX.Y.Z`. Use `python scripts/build-all.py --debug` for local debug packages in `dist/debug-vX.Y.Z` (debug assertions and symbols retained); it supports the same local platform selection and cannot be combined with publication. Existing versioned packages are left untouched. `python scripts/build-all.py --release` on Windows x64 requires a clean, pushed checkout and authenticated GitHub CLI. It rejects a pre-existing Cargo version release (including drafts) before starting a build, builds Windows and Linux locally, dispatches the macOS ARM64 package workflow once for the exact commit, verifies all three archives and SHA-256 files, then creates one GitHub Release tagged `vX.Y.Z`. A tag or ordinary push does not start the macOS workflow. Artifacts expire after one day; published releases are not affected. The macOS release workflow separately caches compiled Rust dependencies keyed by the Rust/Cargo and Xcode/SDK toolchain plus dependency manifests; saves are skipped above a conservative 4 GiB source-size limit and occur before package artifact upload. The cache is optional and its failure must not block a release.
