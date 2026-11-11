//! Per-frame metric maps. Keys of timings end in `_ms`; the report treats every other key as a
//! counter. The values come from the same structures the F3 screen reads, so the two agree.

use std::collections::BTreeMap;

use vi_render::VoxelRenderer;

use crate::profiling::{FrameCpu, SimTimings};

pub type Metrics = BTreeMap<String, f32>;

fn put(m: &mut Metrics, key: &str, value: impl Into<f64>) {
    let value = value.into() as f32;
    if value.is_finite() {
        m.insert(key.to_owned(), value);
    }
}

/// Window-thread CPU stages of the frame (F3 "CPU timings").
pub fn add_cpu(m: &mut Metrics, cpu: &FrameCpu) {
    put(m, "cpu.game_update_ms", cpu.game_update_ms);
    put(m, "cpu.world_apply_ms", cpu.world_apply_ms);
    put(m, "cpu.gpu_upload_prep_ms", cpu.gpu_upload_prep_ms);
    put(m, "cpu.model_prepare_ms", cpu.model_prepare_ms);
    put(m, "cpu.render_encode_ms", cpu.render_encode_ms);
    put(m, "cpu.ui_ms", cpu.ui_ms);
    if let Some(path) = super::stage_stats::critical_path_ms(m) {
        put(m, "cpu.critical_path_ms", path);
    }
}

/// Simulation worker ticks finished during the frame: mean per tick, and how many there were.
pub fn add_sim(m: &mut Metrics, ticks: &[SimTimings]) {
    put(m, "sim.ticks", ticks.len() as f64);
    if ticks.is_empty() { return; }
    let n = ticks.len() as f32;
    let mean = |pick: fn(&SimTimings) -> f32| ticks.iter().map(pick).sum::<f32>() / n;
    put(m, "sim.granular_ms", mean(|t| t.granular_ms));
    put(m, "sim.machines_ms", mean(|t| t.machines_ms));
    put(m, "sim.debris_ms", mean(|t| t.debris_ms));
    put(m, "sim.world_updates_ms", mean(|t| t.world_updates_ms));
    put(m, "sim.tools_ms", mean(|t| t.tools_ms));
    put(m, "sim.snapshot_ms", mean(|t| t.snapshot_ms));
    put(m, "sim.tick_ms", mean(|t| t.tick_ms));
    put(m, "sim.wait_ms", mean(|t| t.wait_ms));
}

/// GPU timings, "GPU Upload Prep" with its sub-timings, caches and queues. `extended` adds the
/// counters that only a render recording needs.
pub fn add_renderer(m: &mut Metrics, renderer: &VoxelRenderer, extended: bool) {
    let p = renderer.upload_prep;
    put(m, "prep.feedback_ms", p.feedback_ms);
    put(m, "prep.world_stream_ms", p.world_stream_ms);
    put(m, "prep.mirror_ms", p.mirror_ms);
    put(m, "prep.rt_ms", p.rt_ms);
    put(m, "prep.rt_queue_ms", p.rt_queue_ms);
    put(m, "prep.bindings_ms", p.bindings_ms);
    put(m, "prep.light_ms", p.light_ms);
    put(m, "prep.flights_ms", p.flights_ms);
    add_work(m, renderer);
    if let Some(ms) = p.render_thread_cpu_ms { put(m, "prep.render_thread_cpu_ms", ms); }

    let u = renderer.upload_stats();
    put(m, "upload.dirty_prep_ms", u.dirty_prep_ms);
    put(m, "upload.dirty_merge_ms", u.dirty_merge_ms);
    put(m, "upload.replan_ms", u.replan_ms);
    put(m, "upload.neighbours_ms", u.neighbours_ms);
    put(m, "upload.plan_ms", u.plan_ms);
    put(m, "upload.promote_ms", u.promote_ms);
    put(m, "upload.enforce_ms", u.enforce_ms);
    put(m, "upload.commit_ms", u.commit_ms);
    put(m, "upload.pyramid_spawn_ms", u.pyramid_spawn_ms);
    put(m, "upload.pyramid_sync_ms", u.pyramid_sync_ms);
    put(m, "upload.update_chunk_ms", u.update_chunk_ms);
    put(m, "upload.buffer_grow_ms", u.buffer_grow_ms);
    put(m, "upload.buffer_grows", u.buffer_grows);
    put(m, "upload.rt_candidates_ms", u.rt_candidates_ms);
    put(m, "upload.pyramid_jobs", u.pyramid_jobs);
    put(m, "upload.pyramid_commits", u.pyramid_commits);
    put(m, "upload.pyramid_cancels", u.pyramid_cancels);
    put(m, "upload.pyramid_sync_regions", u.pyramid_sync_regions);
    put(m, "resident.exact", u.resident_exact);
    put(m, "resident.coarse", u.resident_coarse);
    put(m, "resident.procedural", u.resident_procedural);
    put(m, "upload.residency_ms", u.residency_ms);
    put(m, "upload.pyramid_ms", u.pyramid_ms);
    put(m, "upload.update_ms", u.update_ms);
    put(m, "upload.rt_occupancy_ms", u.rt_occupancy_ms);
    put(m, "upload.lod_pages_ms", u.lod_pages_ms);
    put(m, "upload.flush_ms", u.flush_ms);
    put(m, "upload.chunk_lod_ms", u.chunk_lod_ms);
    put(m, "upload.device_wait_ms", u.device_wait_ms);
    put(m, "upload.dirty_regions", u.dirty_regions);
    put(m, "upload.merged_regions", u.merged_regions);
    put(m, "upload.deferred_regions", u.deferred_regions);
    put(m, "upload.rest_regions", u.rest_regions);
    put(m, "upload.stream_limit", u.stream_limit);
    put(m, "upload.stream_cost_ms", u.stream_cost_ms);
    put(m, "upload.stream_budget_ms", u.stream_budget_ms);
    put(m, "upload.effective_range", u.effective_range);
    put(m, "upload.deferred_new", u.deferred_new);
    put(m, "upload.budget_hit_frames", u.budget_hit_frames);
    put(m, "upload.writes", u.writes);
    put(m, "upload.bytes", u.upload_bytes as f64);
    put(m, "upload.promotions", u.promotions);
    put(m, "upload.demotions", u.demotions);
    put(m, "upload.lod_page_candidates", u.lod_page_candidates);

    let rt = renderer.rt_build_stats();
    put(m, "rt.cpu_ms", rt.cpu_ms);
    put(m, "rt.pack_ms", rt.pack_ms);
    put(m, "rt.regions", rt.regions);
    put(m, "rt.blas_created", rt.blas_created);
    put(m, "rt.queued_left", rt.queued_left);

    if let Some(g) = renderer.gpu_timings().latest {
        put(m, "gpu.total_ms", g.total());
        for (name, ms) in [
            ("normals", g.normals), ("cache", g.cache), ("rt_trace", g.rt_trace), ("rt_shadow", g.rt_shadow),
            ("gi", g.gi), ("clipmaps", g.clipmaps), ("world", g.world), ("surface", g.surface),
            ("objects", g.objects), ("composite", g.composite), ("vortex", g.vortex), ("models", g.models),
            ("model_shadows", g.model_shadows), ("smoke", g.smoke), ("svt_feedback", g.svt_feedback),
            ("particles", g.particles), ("boxes", g.boxes), ("viewmodel_shadows", g.viewmodel_shadows),
            ("viewmodels", g.viewmodels), ("impostors", g.impostors), ("cache_hits", g.cache_hits), ("frame", g.frame),
        ] {
            put(m, &format!("gpu.{name}_ms"), ms);
        }
    }

    if !extended { return; }
    put(m, "upload.chunks", u.chunks);
    put(m, "upload.bricks_in_use", u.bricks_in_use);
    put(m, "upload.brick_capacity", u.brick_capacity);
    put(m, "upload.gpu_bytes", u.gpu_bytes as f64);
    put(m, "upload.dag_nodes", u.dag_nodes);
    put(m, "upload.detail_bytes", u.detail_bytes as f64);
    put(m, "upload.far_regions", u.far_regions);
    put(m, "upload.lod_pages", u.lod_pages);
    put(m, "upload.lod_page_chunks", u.lod_page_chunks);
    put(m, "upload.lod_page_bytes", u.lod_page_bytes as f64);
    let r = renderer.frame_stats();
    put(m, "render.draw_calls", r.draw_calls);
    put(m, "render.models_drawn", r.models_drawn);
    put(m, "render.models_culled", r.models_culled);
    put(m, "render.flying_voxels", r.flying_voxels);
    put(m, "render.smoke_puffs", r.smoke_puffs);
    put(m, "render.upload_bytes", r.upload_bytes as f64);
    let c = renderer.cache_stats();
    put(m, "cache.primary_rays", c.primary_rays);
    put(m, "cache.reused", c.reused);
    put(m, "cache.pixels", c.pixels);
    put(m, "cache.coverage", c.coverage);
    put(m, "cache.max_age", c.max_age);
    put(m, "cache.geometry_ms", c.geometry_ms);
    put(m, "cache.gi_ms", c.gi_ms);
    put(m, "cache.gi_rays", c.gi_rays);
    put(m, "cache.clipmap_texels", c.clipmap_texels);
    let h = c.hvic;
    put(m, "hvic.urgent", h.urgent);
    put(m, "hvic.refresh", h.refresh);
    put(m, "hvic.rays", h.rays);
    put(m, "hvic.budget", h.budget);
    put(m, "hvic.inserted", h.inserted);
    put(m, "hvic.evicted", h.evicted);
    put(m, "hvic.invalidated", h.invalidated);
    put(m, "hvic.deferred", h.deferred);
    put(m, "hvic.missed", h.missed);
    let s = r.svt;
    if s.registrations > 0 {
        put(m, "svt.resident_pages", s.resident_pages);
        put(m, "svt.page_faults", s.page_faults);
        put(m, "svt.uploads_frame", s.uploads_frame);
        put(m, "svt.evictions_frame", s.evictions_frame);
        put(m, "svt.queued", s.queued);
        put(m, "svt.streaming_cpu_ms", s.streaming_cpu_ms);
        put(m, "svt.update_cpu_ms", s.update_cpu_ms);
    }
}

/// Work counters of the last sync: `work.<executed|deferred|cancelled>.<reason>` for the eight
/// reasons, `stage.<name>.<executed|deferred|cancelled>` for the stages of `VoxelRenderer::sync`
/// and the world's streaming counters. Skipped when all zero keeps recordings small.
fn add_work(m: &mut Metrics, renderer: &VoxelRenderer) {
    use vi_render::work_ledger::WorkReason;
    let p = renderer.upload_prep;
    for reason in WorkReason::ALL {
        put(m, &format!("work.executed.{}", reason.name()), p.ledger.executed.get(reason));
        put(m, &format!("work.deferred.{}", reason.name()), p.ledger.deferred.get(reason));
        put(m, &format!("work.cancelled.{}", reason.name()), p.ledger.cancelled.get(reason));
    }
    let st = p.stages;
    for (name, w) in [("feedback", st.feedback), ("stream", st.stream), ("light", st.light), ("flights", st.flights), ("mirror", st.mirror), ("rt", st.rt)] {
        put(m, &format!("stage.{name}.executed"), w.executed);
        put(m, &format!("stage.{name}.deferred"), w.deferred);
        put(m, &format!("stage.{name}.cancelled"), w.cancelled);
    }
    put(m, "stream.started", p.stream.started);
    put(m, "stream.evicted", p.stream.evicted);
    put(m, "stream.restored", p.stream.restored);
}
