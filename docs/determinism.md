# Determinism and versioning

Authoritative state (world, granules, machines, tools, meteors, player physics, progression, economy and random events) must be bit-identical for the same initial state and command sequence. The Windows EOS multiplayer candidate connects the transferred save to the game, using the host as the sole round/roster authority. Guests send sequenced input and their latest confirmed checkpoint hash to the host; the host grants a single canonical ascending actor batch with its prior-state hash and an active-actor mask. Every surviving peer verifies the grant and applies all actor-local commands exactly once in ascending stable actor order, then advances the shared world once, with independent actor inventories and state-hash checks between rounds. Actor IDs are fixed within a match, and only the host may retire a missing or divergent non-host actor at a barrier. Retired IDs cannot be reused until a new manifest/roster. A solo lobby uses the same local-only barrier. The worker executes one world step per canonical grant with one global snapshot, per-actor inventory/impulse outcomes and its exact end hash. The area is the union of active players’ spheres; granular and machine priority use nearest active focus and deterministic age/index ties with one global budget. Meteor scheduling, debris/fragments, flights, production and moon spin advance once; coherent sand portions pass through every player capsule and split only on terrain/building contact, all actor detonations contribute to each active player’s impulse, and cargo includes every actor’s backpack and drone at its own position. Retired inventories retain their cargo at the last known position; their already launched objects continue while new actions stop. Single-player and replay rules version 11 and network rules version 13 (+wire6) include a single authoritative player capsule for granular contacts, with sole-pressure samples derived without additional collision solids, plus immediate hammer impact with persistent recovery, tier-scaled vacuum ejection, blade-origin shovel ejection and player-pass-through sand balls, in addition to mineable meteor deposits and lifetime production progress. The deposit uses the existing iron_nickel material and deterministic voxel writes after fracture, entering the moon mass ledger. Natural meteor bodies are capped at 2.5 m radius; calibrated impact energy follows the capped volume, including oversized in-flight meteors restored from old saves. Existing geological material IDs and the generation fingerprint are unchanged. The shared target is 30 world ticks/s, but host latency and simulation throughput can still lower observed TPS. Live two/four-client EOS performance remains unverified. Host-only checkpoints retain the world and host inventory in a separate normal-format save at complete canonical batch boundaries; they never mutate authoritative state. Individual guest inventories and live mid-match hot-join are not persisted/supported. A guest may reconnect to the same active lobby and wait until the host returns with a fresh checkpoint and starts a new manifest. Primitives and lint live in vi_core; replay checks live in vi_game.

Prediction-first wire7 milestone: local speculative world steps do not wait for the owner grant or checkpoint reply. Keep the existing confirmed owner-mediated order/retirement until peer-region ownership and causal rollback are implemented. Queue bounded predicted and confirmed jobs; reuse exact matching single-round forecasts; hash modified regions incrementally and check full subsystem checksums every eight confirmed ticks. Local and confirmed TPS are logged separately. Native four-player 30 TPS is not yet measured.

### Production progress

Replay rules 19 and network rules 22 let the Mule exchange unreachable targets for reachable ones and collect a bounded footprint of exposed granular cells in stable ray order. Terrain, filters and storage limits still apply.

Replay rules 18 and network rules 21 use model colliders and opposing recessed rail ports for containers. Existing connected anchors retain their saved coordinates.

Single-player and replay rules version 17 and network rules version 20 enable base Mule collection and 500 units of storage. Full loads or a 40 m separation trigger delivery. The cargo capsule collects radially, vacuum launches use 4 m/s at every tier, and the tier IV shovel prioritizes a deeper 0.75 m radius cut. Shovel intake and pouring follow the held blade.

Single-player and replay rules version 16 and network rules version 19 launch tunnel drills from a surface pivot at a selectable incline. They move without ground support along their fixed axis. Only previously attached tracks retain their saved drill outlet.

Single-player and replay rules version 15 and network rules version 18 block excavator wheel core entry and alternate overlapping tangent sweeps one voxel per layer.

Single-player and replay rules version 14 and network rules version 17 allow closed rail rings with continuously circulating carts.

Single-player and replay rules version 13 and network rules version 16 place both container ports on one face and give new compressors an input only. Saved connected outlets retain their anchors.

Single-player and replay rules version 12 and network rules version 15 allow steep and intersecting rail sections, permit tighter quarter turns, and reduce the tunnel drill’s placement and excavation volume.

Starting with single-player and replay rules version 9 and network rules version 11, the rules include lifetime drill extraction, rail deliveries to compressors and compressor output in the campaign's machine-state hash. The existing network packet layout is unchanged. The v7 reference test still compares established physics and machine state through a test-only hash projection that omits the new counters. Older saves initialize all three counters to zero when the optional player-section field is absent.

### Bounded local prediction and reconciliation

Network rules version 15 adds the actor-scoped debug grant. The canonical batch resolves grants against active actor IDs before tool execution. Each recipient's equipment, drone research and construction access are derived from the shared campaign plus a hashed, session-local grant flag. World progression and credits remain shared. Release peers decode and execute the same command so debug and release builds stay in sync.

The network protocol (+wire6) separates a proposal's immutable sequence from the latest **confirmed** checkpoint it reports. A client may submit up to eight consecutive world rounds before receiving their grants (about 267 ms at 30 Hz). The host validates each report against the exact tick in its retained confirmed hash history, then broadcasts one stable canonical batch with the previous world hash. A guest buffers out-of-order future complete grants within the window, consumes them in sequence, and verifies the exact prior hash. Only the authenticated host can commit a batch or retire an actor. A solo host can execute a canonical tick directly, without unnecessary speculative simulation. Gameplay input uses bounded lossless little-endian binary data (bincode varints, optional Zstandard when worthwhile); reliable fragments remain at most 1170 bytes. The lobby bucket includes the wire and rules versions; older clients must update together. Packet throughput and worker prediction/canonical/reconciliation/hash timings are logged separately. The host still waits at the canonical barrier for active actor proposals; compression does not establish a sustained 30 TPS or remove the barrier.

A local proposal is normalized by the same decoder used for canonical commands and applied to a disposable worker branch immediately, before transport confirmation. The branch owns independent actor inventory, world and machine state; remote actors use the last canonical pose and neutral controls until their real command is received. On a grant, the worker commits the exact canonical round, drops its local proposal, forks confirmed state, and replays still-pending immutable commands. Full replacements for the union of old speculative edits, canonical edits and new speculative edits restore affected render regions, including pristine regions. Dense regions are copy-on-write, not deep copied on every checkpoint. Network actions addressing a machine/rail/cart/endpoint ID include observed object signatures; stale or reassigned objects are rejected rather than applying a command to another actor's construction.

Predicted inventory, construction, breaking and tool animations are presented from the disposable branch; only confirmed rounds count toward TPS. Hashes, saves, one-shot sound/particle counters, and physical impulses are only taken from canonical state. The independent frame-driven local character controller does not yet rewind player collision history; remote poses remain independent visual interpolation. The eight-round limit intentionally stops unlimited speculation during loss of connectivity. The shared target remains 30 TPS, not a per-player rate. Native EOS latency, performance and visual behavior still require Windows playtesting.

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
