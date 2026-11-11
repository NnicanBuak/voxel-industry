//! F3 timing lists: builds the timing trees from the published snapshot and draws ranked rows.

use crate::hud::{ms_label, HudState, PERF_DIM};
use crate::perf_rows::{PerfRow, RowKind, TimingNode as N};
use egui::{Align2, Color32, RichText};

/// One timing row shifted right by `indent`; bar scaled to `scale_ms`, value on the right.
#[allow(clippy::too_many_arguments)]
fn timing_row_at(ui: &mut egui::Ui, name: &str, ms: f32, scale_ms: f32, name_width: f32, value_width: f32, indent: f32, font: f32) {
    ui.horizontal(|ui| {
        ui.add_space(indent);
        // Exact-size slot with the text at its left edge, so bars line up whatever the label.
        let (slot, _) = ui.allocate_exact_size(egui::vec2(name_width - indent, font + 4.0), egui::Sense::hover());
        ui.painter().text(slot.left_center(), Align2::LEFT_CENTER, name, egui::FontId::proportional(font), Color32::WHITE);
        let (rect, _) = ui.allocate_exact_size(egui::vec2((ui.available_width() - value_width).max(24.0), 8.0), egui::Sense::hover());
        let rect = rect.translate(egui::vec2(0.0, 4.0));
        ui.painter().rect_filled(rect, 4.0, Color32::from_white_alpha(18));
        let mut fill = rect;
        fill.set_width((rect.width() * (ms / scale_ms.max(0.001)).clamp(0.0, 1.0)).max(if ms > 0.0 { 3.0 } else { 0.0 }));
        ui.painter().rect_filled(fill, 4.0, Color32::from_rgb(88, 160, 220));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(ms_label(ms)).size(font).monospace());
        });
    });
}

/// Draws a ranked tree: parts are indented, set smaller and barred against their parent.
pub fn perf_tree(ui: &mut egui::Ui, rows: &[PerfRow], name_width: f32) {
    let top = rows.iter().filter(|r| r.depth == 0 && r.kind == RowKind::Timing).map(|r| r.ms).fold(0.0_f32, f32::max);
    let mut parents = [top; 4];
    let sub_spacing = ui.spacing().item_spacing.y.min(2.0);
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = sub_spacing;
        for row in rows {
            let depth = usize::from(row.depth).min(3);
            let indent = 14.0 * depth as f32;
            let font = if depth == 0 { 16.0 } else { 14.0 };
            match row.kind {
                RowKind::Timing => {
                    timing_row_at(ui, &row.label, row.ms, parents[depth], name_width, 80.0, indent, font);
                    if depth < 3 {
                        parents[depth + 1] = row.ms;
                    }
                }
                RowKind::Empty => {
                    // Same slot as a timing row so the list keeps its height.
                    ui.horizontal(|ui| {
                        ui.add_space(indent);
                        let (slot, _) = ui.allocate_exact_size(egui::vec2(name_width - indent, font + 4.0), egui::Sense::hover());
                        ui.painter().text(slot.left_center(), Align2::LEFT_CENTER, &row.label, egui::FontId::proportional(font), PERF_DIM);
                    });
                }
                RowKind::Note => {
                    ui.horizontal(|ui| {
                        ui.add_space(indent);
                        ui.label(RichText::new(&row.label).size(font).color(PERF_DIM));
                    });
                }
            }
        }
    });
}

/// GPU timings as a tree. The renderer measures whole passes only, so every entry is a root.
pub fn gpu_timing_tree(t: &vi_render::PassTimes) -> Vec<N> {
    let world = t.world + t.cache;
    // Profiling runs the surface search as its own pass, so the world splits into
    // finding the surface and lighting it; without that pass only the total is known.
    let mut rows = if t.rt_trace > 0.0 {
        // G-buffer path (--render-mode dda|rt): trace and shadows are compute passes, the world pass lights.
        vec![("G-buffer: trace", t.rt_trace), ("G-buffer: shadows", t.rt_shadow), ("G-buffer: lighting", world)]
    } else if t.surface > 0.0 {
        vec![("World: surface search", t.surface), ("World: lighting", (world - t.surface).max(0.0))]
    } else {
        vec![("Voxel World", world)]
    };
    rows.extend([("glTF Models", t.models), ("SVT Feedback", t.svt_feedback), ("Impostors", t.impostors), ("Model Shadows", t.model_shadows),
        ("Tool Shadows", t.viewmodel_shadows), ("First-Person Tools", t.viewmodels), ("GI", t.gi),
        ("Clipmaps", t.clipmaps), ("Composite", t.composite),
        ("Voxel Particles", t.particles), ("Smoke Particles", t.smoke)]);
    rows.into_iter().map(|(name, ms)| N::new(name, ms)).collect()
}

/// CPU timings as a tree; GPU upload prep carries its parts and counters of the last frame.
pub fn cpu_timing_tree(hud: &HudState) -> Vec<N> {
    let (sim, cpu) = (&hud.perf.sim, &hud.perf.cpu);
    let (p, u, rt) = (hud.upload_prep, hud.upload_detail, hud.rt_build);
    let mirror = N::new("World data to GPU", p.mirror_ms)
        .with(vec![
            N::new("Light field", p.light_ms), N::new("In-flight voxels", p.flights_ms),
            N::new("Dirty merge and planning", u.dirty_prep_ms).with(vec![
                N::new("Collect dirty regions", u.dirty_merge_ms), N::new("Cancel stale pyramid jobs", u.replan_ms),
                N::new("Mark face neighbours", u.neighbours_ms), N::new("Stream planner", u.plan_ms),
            ]),
            N::new("Residency (exact / coarse)", u.residency_ms).with(vec![
                N::new("Promote to exact", u.promote_ms), N::new("Enforce budget (demote)", u.enforce_ms),
            ]),
            N::new("LOD pyramids", u.pyramid_ms).with(vec![
                N::new("Start worker jobs", u.pyramid_spawn_ms), N::new("Blocking build", u.pyramid_sync_ms),
            ]),
            N::new("Write regions to GPU copy", u.update_ms).with(vec![
                N::new("Publish finished pyramids", u.commit_ms), N::new("Update region", u.update_chunk_ms),
            ]),
            N::new("RT occupancy", u.rt_occupancy_ms), N::new("RT candidates", u.rt_candidates_ms),
            N::new("LOD pages", u.lod_pages_ms),
            N::new("Upload batches", u.flush_ms).with(vec![N::new("Chunk LOD", u.chunk_lod_ms)]),
            N::new("Explicit device wait", u.device_wait_ms),
        ])
        .note("Breakdown of the last frame; GPU Upload Prep above is the window average".to_owned())
        .note(format!("Dirty {} · merged {} · deferred {}", u.dirty_regions, u.merged_regions, u.deferred_regions))
        .note(format!("Pyramids: running {} · published {} · cancelled {} · blocking {}", u.pyramid_jobs, u.pyramid_commits, u.pyramid_cancels, u.pyramid_sync_regions))
        .note(format!("Uploads {} · {:.1} KiB · promotions {} · demotions {} · buffer growth {} ({})", u.writes, u.upload_bytes as f64 / 1024.0, u.promotions, u.demotions, u.buffer_grows, ms_label(u.buffer_grow_ms)))
        .note(format!("LOD page candidates checked: {}", u.lod_page_candidates))
        .note(format!("Regions on GPU: exact {} · coarse {} · procedural {}", u.resident_exact, u.resident_coarse, u.resident_procedural))
        .note(work_note(&p.ledger))
        .note(stage_note(&p.stages, &p.stream));
    let rt_total = N::new("RT total", p.rt_ms)
        .with(vec![N::new("RT queue", p.rt_queue_ms), N::new("BLAS / TLAS preparation", rt.cpu_ms).with(vec![N::new("RT geometry packing", rt.pack_ms)])])
        .note(format!("BLAS built {} · allocated {} · TLAS {} · queued {}", rt.regions, rt.blas_created, u8::from(rt.tlas_built), rt.queued_left));
    let mut upload = N::new("GPU Upload Prep", cpu.gpu_upload_prep_ms).with(vec![
        N::new("Feedback / device poll", p.feedback_ms), N::new("World streaming", p.world_stream_ms),
        mirror, rt_total, N::new("Bindings and remaining work", p.bindings_ms),
    ]);
    // Always present so the row count does not depend on the platform counter.
    upload = upload.note(format!("Render thread CPU time: {}", p.render_thread_cpu_ms.map_or("—".to_owned(), ms_label)));
    vec![
        N::new("Granular Sim", sim.granular_ms), N::new("Machines", sim.machines_ms),
        N::new("Debris Physics", sim.debris_ms), N::new("World Updates", sim.world_updates_ms),
        N::new("Model Prepare", cpu.model_prepare_ms), upload,
        N::new("Render Encoding", cpu.render_encode_ms), N::new("Game Update", cpu.game_update_ms),
        N::new("World Apply", cpu.world_apply_ms), N::new("UI", cpu.ui_ms),
    ]
}

/// Work of the last sync by reason as `reason run/deferred/cancelled`, zeros left out.
pub fn work_note(ledger: &vi_render::work_ledger::WorkLedger) -> String {
    let parts: Vec<String> = vi_render::work_ledger::WorkReason::ALL.iter().filter_map(|&r| {
        let (e, d, c) = (ledger.executed.get(r), ledger.deferred.get(r), ledger.cancelled.get(r));
        (e + d + c > 0).then(|| format!("{} {e}/{d}/{c}", r.name()))
    }).collect();
    if parts.is_empty() { "Work run/deferred/cancelled: none".to_owned() } else { format!("Work run/deferred/cancelled: {}", parts.join(" · ")) }
}

/// Per-stage work of the last sync, `run/deferred/cancelled`, plus the streaming counters.
pub fn stage_note(stages: &vi_render::work_ledger::StageLedger, stream: &vi_world::StreamFrameStats) -> String {
    let f = |name: &str, w: vi_render::work_ledger::StageWork| format!("{name} {}/{}/{}", w.executed, w.deferred, w.cancelled);
    format!("Stages: {} · {} · {} · {} · {} · {} | stream started {} · evicted {}",
        f("feedback", stages.feedback), f("stream", stages.stream), f("light", stages.light),
        f("flights", stages.flights), f("mirror", stages.mirror), f("rt", stages.rt), stream.started, stream.evicted)
}

/// Text/layout scale (up to 1) that makes `content_h` fit into `avail_h`; 1 when it already fits
/// or nothing is measured yet.
pub fn fit_scale(content_h: f32, avail_h: f32) -> f32 {
    if content_h <= 0.0 || avail_h <= 0.0 { 1.0 } else { (avail_h / content_h).min(1.0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unscaled height of a typical F3 panel: header, cards, graph, ~45 timing rows, padding.
    const TYPICAL_CONTENT_H: f32 = 1250.0;

    #[test]
    fn panel_fits_screen_at_common_heights() {
        for screen_h in [720.0_f32, 1080.0, 1440.0] {
            let avail = screen_h - 20.0;
            let s = fit_scale(TYPICAL_CONTENT_H, avail);
            assert!(TYPICAL_CONTENT_H * s <= avail + 0.01, "{screen_h}: {}", TYPICAL_CONTENT_H * s);
            assert!(s > 0.0 && s <= 1.0);
        }
        assert_eq!(fit_scale(500.0, 1060.0), 1.0);
        assert_eq!(fit_scale(0.0, 700.0), 1.0);
    }

    #[test]
    fn system_section_lives_in_f4_not_f3() {
        let source = include_str!("hud.rs");
        let f3 = &source[source.find("fn perf_window").unwrap()..source.find("fn camera_debug").unwrap()];
        assert!(!f3.contains("\"System\"") && !f3.contains("\"Scene\"") && !f3.contains("ScrollArea"));
        let details = &source[source.find("fn system_details").unwrap()..source.find("fn perf_window").unwrap()];
        assert!(details.contains("\"System\"") && details.contains("\"Scene\""));
        assert!(source.contains("system_details(ui, hud, game)"));
    }
}
