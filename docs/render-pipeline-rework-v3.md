# Render pipeline redesign v3

Historical reference. The [original dated document](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/render-pipeline-rework-v3.md) is preserved in Git history. It is not a task queue or evidence of current implementation. Consult it only for details relevant to the assigned goal.

Durable goals are summarized in [rendering contracts](RENDERING.md): stable ambient independent of LOD/residency, valid fallback geometry, responsive frame start under load, simulation independence and improvement measured on the full frame. Investigate actual residency stalls and lighting regressions before selecting algorithms. Dynamic octree management and other alternative structures are candidates, not mandated solutions. The original contains detailed experiments and rationale.
