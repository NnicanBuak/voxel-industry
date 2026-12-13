# Progressive rendering: historical plan

Historical reference. The [original dated document](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/PROGRESSIVE_RENDERING_PLAN.md) is preserved in Git history. It is not a task queue or evidence of current implementation. Consult it only for details relevant to the assigned goal.

Durable acceptance: stationary scenes converge without false resets; motion, shadow/settings changes and world edits update history correctly; shadow selection is independent of accumulation strategy. An old problematic camera pose was not fully resolved in this report; reproduce on current code rather than assuming it still occurs. [Samples reference](SAMPLES_PLAN.md) describes the related target.
