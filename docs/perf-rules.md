# Performance verification

Read for performance-sensitive tasks only.

- Stress tests are optional unless required by the goal or necessary to assess a concrete risk. Pick representative scale and workload. A single production line does not validate a large factory. Do not repeat successful expensive runs without relevant changes or unresolved risks.
- **Simulation:** measure independently of rendering: tick p50/p99/max, granular and machine work, actual tick rate, processed/deferred work and production throughput. Report budgets and resulting delays.
- **Rendering:** use a stable world snapshot with simulation paused; separate GPU pass timings and complete frame time, warm-up/streaming and steady state.
- **Combined:** measure actual full-loop FPS with simulation, player physics, snapshot exchange and GPU uploads. State window/offscreen, UI, VSync and simulation rate. Do not label 1000 / GPU time as game FPS.
- Compare matching hardware, voxel size, world scale, actual machine/line counts, resolution, warm-up, duration and budget. Report omitted work. Less work processed is not an optimization if it reduces production or quality.
- Report crashes, OOM, incomplete scenarios and unrun tests honestly. Preserve reproduction commands and relevant measurements; keep raw logs outside the repository unless a durable fixture is needed.

## Native staged startup smoke (debug build)

Set `VI_TEST_STAGED_MENU=1` and point `VI_DATA`, `VI_LOG_DIR`, and `VI_SHADER_CACHE_DIR` at absolute **isolated test directories** (not a player's saves/cache). Launch the normal windowed debug executable, e.g. `voxel-industry --backend vulkan --quality ultra --render-mode rt --gi --no-taa`. The smoke sends the ordinary New World action after the first menu frame and exits once the first playable frame, the requested selected rendering mode (and active RT GI where requested), and simulation ticks have been observed. `STAGED_SMOKE` log markers record the base frame, selected completion, and ticks while the selected receipt was pending. Optional `VI_TEST_STAGED_SELECTED_DELAY_MS` deliberately holds back the selected child to exercise the asynchronous transition; report this as a controlled readiness test, never as natural compilation time. Keep both base and selected application cache paths isolated, and distinguish a cold application cache from a genuinely cold system driver cache.
