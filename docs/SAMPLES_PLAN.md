# Samples: rendering requirements

Historical reference. The [original dated document](https://github.com/NnicanBuak/voxel-industry/blob/dd4f5652b404d099f9ef311f57ceec52e4729d32/docs/SAMPLES_PLAN.md) is preserved in Git history. It is not a task queue or evidence of current implementation. Consult it only for details relevant to the assigned goal.

Target behavior from the original plan:
- Full internal-resolution geometry every frame; accumulate lighting, not geometry, in linear HDR.
- In stationary scenes converge by weighted sample count; do not repeatedly spend work after convergence. Invalidate affected history on motion, lighting/settings changes and edits without flashes, trails or grid artifacts.
- Keep GPU lighting work bounded (original target 8 ms; verify current configuration), expose deferred work and sample counts, and avoid multi-second switching with a warmed cache.
- Validate geometry and lighting against comparable modes, including movement, Smooth/Hard shadows and edits. Measure full render and combined performance separately.

The October implementation status and sequencing are obsolete as instructions. Inspect current source before choosing work. The original plan retains detailed acceptance thresholds and design decisions.
