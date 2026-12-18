# Determinism and versioning

Authoritative state (world, granules, machines, tools, meteors, player physics, progression, economy and random events) must be bit-identical for the same initial state and command sequence. The Windows EOS multiplayer candidate connects the transferred save to the game, using the host as the sole round/roster authority. Guests send their input and prior-state hash to the host; the host grants a single canonical ascending actor batch with its prior-state hash and an active-actor mask. Every surviving peer verifies the grant and applies the same actor steps to its local copy, with independent actor inventories and state-hash checks between rounds. Actor IDs are fixed within a match, and only the host may retire a missing or divergent non-host actor at a barrier. Retired IDs cannot be reused until a new manifest/roster. A solo lobby uses the same local-only barrier. The simulation worker executes the full canonical batch as one job with its exact end hash; streaming edited-region hash bytes preserves the existing canonical order. This implementation advances one simulation step per active actor; live two/four-client performance and physics fidelity remain to be verified. Host-only checkpoints retain the world and host inventory in a separate normal-format save at complete canonical batch boundaries; they never mutate authoritative state. Individual guest inventories and live mid-match hot-join are not persisted/supported. A guest may reconnect to the same active lobby and wait until the host returns with a fresh checkpoint and starts a new manifest. Primitives and lint live in vi_core; replay checks live in vi_game.

### Next protocol: one world tick and client prediction

Do not treat the current per-actor execution batch or cosmetic pose stream as rollback. A future host grant must commit **one** common world step: apply all actor commands in stable order, then advance shared world physics, machines, meteors, debris and the moon once. Work areas and budget priority must cover every active player deterministically; collision impulses and cargo must retain actor identity. The change needs a simulation and wire version bump.

Local input is kept in an immutable sequenced queue outside the speculative branch. A prediction window forks confirmed state, speculates bounded future steps, and reconciles each authenticated host grant by exact normalized commands and roster. A mismatch rebuilds the branch from confirmed state and replays still-pending input. Hashes, saves and irreversible effects come only from confirmed state; speculative audiovisual effects require separate identities so correction does not duplicate them. The generic prediction window and simulation replay test do not enable this protocol in the live game.

## Contracts

1. Tick time only: TickId and fixed 1 / TICKS_PER_SECOND. Wall-clock time and frame delta are not inputs to rules. Profiling clocks may collect measurements only.
2. Canonical traversal and reduction: sort hash collections by stable keys; merge parallel results by stable block index, never completion order.
3. Randomness only via event_seed / EventRng seeded by (world_seed, tick, stream, event); no OS entropy, thread_rng or rand::random.
4. Conflicting edits use CommandKey order (tick, phase, priority, actor, command, voxel). Phase ordering is versioned.
5. Authoritative results are independent of worker count, GPU, renderer, LOD, residency and frame rate.
6. Player input becomes commands in TickRequest. Camera, animations, lighting, particles, sound and UI are presentation-only: rules and hashes must not read them.
7. Deterministic work budgets count units (chunks, machines), not milliseconds.
8. ECS entity IDs must not leak into authoritative IDs, save DTOs or replay hashes.

## Rules and world generation versions

- Bump SIMULATION_RULES_VERSION when identical commands would produce different authoritative state, including phase order or tick constants. Old recordings must not replay under new rules without migration. Read actual version from source, not a copied number.
- Before alpha, maintain a single generator without old implementations or migrations. GENERATION_VERSION is the game semver at the last generation change, not every release.
- Save headers record game_version and generation_version; load only matching generation. Legacy saves lacking generation_version fall back to x.y.0 from their game_version; saves lacking both cannot load. Menu shows both versions and the incompatibility reason.
- When generation changes, in the same commit set GENERATION_VERSION to the current game version and update GENERATION_FINGERPRINT from the failing generation_guard test. Do not change these constants for unrelated work. Existing worlds of older generations become incompatible.
- After alpha/beta and 1.0, the existing design calls for an integer generator version and retained old generators; that is a future requirement, not current implementation.

## Evidence for authoritative changes

Treat approved replay baselines as independent acceptance evidence. A rule-version bump does not by itself justify every changed hash. Record expected differences by subsystem and demonstrate unaffected contracts; do not regenerate reference values to conceal unintended changes. Add representative coverage for new authoritative command/object behavior.

Update StateHashes/hash_state, use stable order and EventRng::for_event with unique streams, resolve conflicting edits through CommandKey, and add replay/thread-count regression tests where applicable. Run `cargo test -p vi_core determinism_lint` and relevant replay tests. The lint is heuristic: justified exceptions use `// determinism: ok — <reason>` on the same or preceding line. Its source defines checked modules and permitted profiling clocks.

See [save contract](SAVES.md) and [code navigation](code-map.md).
