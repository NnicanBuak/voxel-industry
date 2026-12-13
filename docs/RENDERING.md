# Rendering contracts and navigation

The custom voxel renderer owns terrain tracing and GPU representation; gameplay and authoritative simulation remain independent of graphics residency and LOD.

- Global sky/ambient must not change merely because voxel distance, geometry LOD, residency or shadow mode changes. Shadows Off removes cast-shadow visibility, not ambient or cave darkness. See [lighting invariants](LIGHTING_INVARIANTS.md).
- Render from valid snapshots. Under load defer refinement rather than blocking the next frame or introducing missing terrain, reset lighting or reverting edited terrain to base terrain.
- Choose detail based on screen demand; LOD may lose high-frequency detail without changing authoritative material/physics.
- Preserve separation of voxel terrain and polygonal objects. Use actual code for current modes and formats, [code navigation](code-map.md) for ownership, [performance rules](perf-rules.md) for evidence.
- Samples target: full-resolution geometry, lighting history independent from geometry, bounded GPU lighting work, correct convergence/invalidation without flashes or trails. Details and unfinished requirements are linked from [Samples reference](SAMPLES_PLAN.md).
- Dust is independent of Smooth and does not participate in authoritative material accounting. Fog distance, density and color are separate settings.

Historical rendering notes (including removed near rasterization and former far-field implementation) are preserved [at the audit base](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/RENDERING.md). They contain reproduction commands and measurements, not current architecture or agent instructions.
