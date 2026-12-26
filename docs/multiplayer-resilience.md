# Multiplayer resilience and release checks

The product goal is a playable four-person lobby and 30 local simulation TPS even when graphics or networking become slow. A crash or a transient connection problem on one computer must not discard the healthy participants' lobby. Authoritative state must never advance twice for a retransmission. Actual online sessions on different hardware are mandatory before describing these criteria as verified.

## Automated, offline gate

Run from the repository root with the desktop EOS SDK available. The wire/worker tests use actual command serialization, GameSession, Lockstep and simulation workers. Memory channels are not a substitute for EOS or GPU driver behavior.

```powershell
cargo test --locked --offline -p vi_game --bin voxel-industry lobby_transfer::tests
cargo test --locked --offline -p vi_game --bin voxel-industry app::lobby_fault_tests
cargo test --locked --offline -p vi_game --bin voxel-industry main_menu::tests
cargo test --locked --offline -p vi_game --bin voxel-industry sim_worker::tests
cargo test --locked --offline -p vi_game --bin voxel-industry app::input_tests
cargo test --locked --offline -p vi_game --bin voxel-industry quality::
```

The fault matrix checks one to four real local simulation workers, reordered peer arrival (preserving reliable packet ordering), duplicate command/grant fragments, failed per-peer sends and ordered retries, startup grace, a stalled guest's retirement, and equality of confirmed state hashes. The lobby tests check stale reconnect probes, former host tickets, ownership transitions, and first-launch user-data creation. A malformed or conflicting command must isolate its actor, never corrupt accepted state.

## Live release matrix (not proven by unit tests)

Use a new private test session, test saves, matching build/network versions and each peer's existing main `game-*.log`. Compare the shared session ID, actor ID and build. Test at least 1, 2, 3 and 4 players on Windows NVIDIA/Intel/AMD; mixed Windows/Linux/macOS where supported. Repeat at 1080p and 4K, RT on/off, cold/warm shader cache, and with one deliberately low-FPS computer. Do not mix Debug and Release in a performance comparison without recording the difference.

| Stage or injected fault | Acceptance criteria |
| --- | --- |
| Fresh install, slow shader compilation, player joins before others are ready | Lobby remains usable; clear readiness/progress; nobody starts an unverified world; no duplicate create/join |
| Join/leave/rejoin from lobby repeatedly; all four slots; fifth join | Stable lobby ID and names; limit of four; no ghost slots or stale Ready states; intentional kick respected |
| Owner closes while other players wait, transfer a save, or are pressing Start | Remaining lobby survives owner election; old snapshot/Ready/Start invalidated; successor explicitly selects/loads a world before starting |
| Transient EOS send/receive/snapshot failure; RTT 0/50/150/300 ms, jitter and 1–5% loss | Reliable messages ordered and retried without duplicate application; other peers receive; lobby not discarded for a single failure |
| Two or four players dig different regions, neighboring regions and the same last voxel | Correct resources exactly once; matching checkpoints; local target 30 TPS, no global pause for unrelated actions |
| One guest freezes or quits, including during a grant or during startup | Others continue when roster retires the missing player; no committed resources lost; guest retains/rejoins the lobby |
| Guest reconnect after short loss, long loss, app restart; new player joins a running world | User can return to the same live world and recover inventory/context without restarting others. This criterion is **not implemented** by the current fixed roster; returning to the lobby is a partial recovery, not a pass |
| Host quits mid-match, then returns; successor continues without restarting | Preserve last agreed world and actor inventories, transfer simulation authority; old grants rejected. Current lobby-owner migration is **not seamless world/host migration**; live play stops and the lobby is retained |
| GPU loss, minimized window, low FPS, slow rendering or device recovery | No unrelated clients crash; local input and network ticking continue while GPU polling is nonblocking; graphics recovery preserves the Game; real RTX 4070 Ti SUPER 4K Vulkan test required |
| Repeated connect/start/leave cycles and 30-minute active session | No stale worker or EOS platform, resource leaks, ghost peers or duplicate saves; user can start another game without restarting the application |

Capture local and confirmed TPS (not FPS), confirmed tick count, scheduler wait phases, actual hash worker time, p50/p95/p99 tick/RTT and GPU frame time, packet and byte rates, failed sends/retries, and memory growth. A failure is an actionable log/case, never a successful benchmark. The existing eight-tick prediction window and host-grant dependency remain obstacles to unconditional 30 TPS and live rejoin. A clean idle test must not be used to claim four-player active mining or hardware stability.
