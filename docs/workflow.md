# Development workflow

- Work in a task branch; isolate concurrent edits in worktrees under `.git/wt/<name>`. Never put worktrees in Git's internal `.git/worktrees` directory. Preserve other agents' changes.
- Rebase onto the current target branch before integration. Use `git pull --rebase`, local `git merge --ff-only`, or GitHub **Rebase and merge**. No merge commits or squash merges. Do not force-push shared branches or merge into main without user authorization.
- Commit messages and handoffs are in English. Report outcome, changed paths, verification commands/results and remaining blockers. Do not copy entire logs or plans.
- Remove finished worktrees when safe; inspect `git status --short` before delivery. Store temporary builds, captures, logs and patches in the OS temporary directory or session scratchpad. Normal Cargo output belongs in the worktree's `target/`; use an external temporary CARGO_TARGET_DIR only when isolation is necessary.
- Avoid overlapping edits and more than three simultaneous heavy Rust builds. Delegate independent work when useful, not by default. Choose models based on expected total cost and risk; no mandatory planner/reviewer/tester chain.

## Verification

- Default: `python scripts/changed_tests.py` for affected crates and source-index verification. After committing, use `--base main` (or actual base). `--dry-run` displays planned commands. Select narrower tests when appropriate.
- Run full workspace tests before integrating code changes when not covered by equivalent evidence. Run GPU tests, visual captures, replays or stress tests when the affected subsystem warrants them. Never claim these passed without running them.
- WGSL validation runs in the render crate build; compilation is not proof of correct images or performance. Read [performance rules](perf-rules.md) for measurements.
- Run a debug game copy from a unique temporary directory with copied assets and isolated VI_ASSETS, VI_DATA and VI_LOG_DIR when the live executable or saves must be protected. Debug builds expose scenario, capture and benchmark flags; inspect CLI code for exact usage.
- Keep output focused on relevant errors, warnings and results, but inspect additional context when needed to diagnose failures.
- Regenerate the source index with `python scripts/generate_code_map.py` after adding, removing or moving source files or changing workspace dependencies; `--check` is read-only. Update semantic navigation if its links or ownership become stale.
