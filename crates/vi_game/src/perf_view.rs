//! F3 timing lists: builds the timing trees from the published snapshot and draws ranked rows.

use crate::hud::{ms_label, HudState, PERF_DIM};
use crate::perf_rows::TimingNode as N;
use egui::{Align2, Color32};

/// A fixed reference budget, not the current monitor refresh or imposed FPS cap.
pub const FRAME_BUDGET_MS: f32 = 1000.0 / 60.0;
pub const TICK_BUDGET_MS: f32 = 1000.0 / vi_core::determinism::TICKS_PER_SECOND as f32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PerfPage {
    #[default]
    Overview,
    GpuPasses,
    UploadBreakdown,
    UploadCounters,
}
impl PerfPage {
    pub fn next(self) -> Self {
        match self {
            Self::Overview => Self::GpuPasses, Self::GpuPasses => Self::UploadBreakdown,
            Self::UploadBreakdown => Self::UploadCounters, Self::UploadCounters => Self::Overview,
        }
    }
    pub fn title(self) -> &'static str { match self {
        Self::Overview => "1/4 Overview", Self::GpuPasses => "2/4 GPU passes",
        Self::UploadBreakdown => "3/4 CPU upload detail", Self::UploadCounters => "4/4 Upload counters",
    }}
}

pub type Timing = (&'static str, Option<f32>);
fn sample(value:f32) -> Option<f32> { (value.is_finite() && value >= 0.0).then_some(value) }

/// Fixed rows; partition the measured GPU passes without counting the diagnostic
/// surface-only pass or duplicating the whole-frame encoder timestamp.
pub fn gpu_summary(t: Option<&vi_render::PassTimes>) -> [Timing;8] {
    let rows:[(&str, fn(&vi_render::PassTimes)->f32);7] = [
        ("World lighting / combined", |t| t.world+t.cache-if t.rt_trace>0.0{0.0}else{t.surface.min(t.world+t.cache)}),
        ("World trace (if split)", |t| t.cache_hits+if t.rt_trace>0.0{t.rt_trace}else{t.surface.min(t.world+t.cache)}),
        ("Shadows", |t| t.rt_shadow+t.model_shadows+t.viewmodel_shadows),
        ("Models & tools", |t| t.models+t.viewmodels+t.boxes),
        ("Particles & smoke", |t| t.particles+t.smoke),
        ("GI, clipmaps & normals", |t| t.gi+t.clipmaps+t.normals),
        ("Post-processing & vortex", |t| t.composite+t.taa+t.vortex),
    ];
    let mut result = [("",None);8];
    for (i,(name,pick)) in rows.into_iter().enumerate() { result[i]=(name,t.and_then(|t|sample(pick(t)))); }
    result[7] = ("Other GPU frame time", t.and_then(|t| {
        // Missing encoder timestamps or an inconsistent pass sum are unknown,
        // not zero. The measured intervals need not sum to the CPU frame.
        (t.frame.is_finite() && t.frame>0.0 && t.frame+0.001>=t.total()).then(||(t.frame-t.total()).max(0.0))
    }));
    result
}

pub fn cpu_frame_summary(p:&crate::profiling::PerfSnapshot) -> [Timing;6] {
    let c=&p.cpu;
    [("Game / input",c.game_update_ms),("Apply world updates",c.world_apply_ms),
     ("Prepare GPU uploads",c.gpu_upload_prep_ms),("Prepare models",c.model_prepare_ms),
     ("Record render commands",c.render_encode_ms),("UI",c.ui_ms)]
        .map(|(n,v)|(n,p.valid.then(||sample(v)).flatten()))
}

pub fn sim_summary(p:&crate::profiling::PerfSnapshot) -> [Timing;7] {
    let s=&p.sim;
    let measured = p.valid && p.sim_ticks>0;
    let times=[("Granular material",s.granular_ms),("Machines",s.machines_ms),
        ("Debris physics",s.debris_ms),("World updates",s.world_updates_ms),
        ("Tools & progression",s.tools_ms),("Publish snapshot",s.snapshot_ms)];
    let sum=times.iter().map(|(_,v)|v).sum::<f32>();
    let mut result=[("",None);7];
    for (i,(n,v)) in times.into_iter().enumerate(){result[i]=(n,measured.then(||sample(v)).flatten());}
    result[6]=("Other tick work", (measured && s.tick_ms.is_finite() && s.tick_ms+0.001>=sum).then(||(s.tick_ms-sum).max(0.0)));
    result
}

/// Single exact-size row. Neither the text nor timing values participate in
/// measurement of the parent window; bar and numeric column cannot jump.
pub fn draw_timing(ui:&mut egui::Ui, name:&str, value:Option<f32>, budget:f32, color:Color32, depth:usize) {
    let width=ui.available_width();
    let (row,response)=ui.allocate_exact_size(egui::vec2(width,17.0),egui::Sense::hover());
    let label_width=(width*0.46).clamp(100.0,width-100.0);
    let value_width=126.0;
    let x=row.left()+label_width;
    let bar=egui::Rect::from_min_max(egui::pos2(x,row.center().y-3.0),egui::pos2((row.right()-value_width).max(x+1.0),row.center().y+3.0));
    let clip=egui::Rect::from_min_max(row.min,egui::pos2(x-4.0,row.bottom()));
    let painter=ui.painter();
    painter.with_clip_rect(clip).text(egui::pos2(row.left()+14.0*depth.min(4) as f32,row.center().y),Align2::LEFT_CENTER,name,egui::FontId::proportional(14.0),if depth==0{Color32::WHITE}else{PERF_DIM});
    painter.rect_filled(bar,3.0,Color32::from_white_alpha(17));
    if let Some(ms)=value {
        let fraction=(ms/budget.max(0.001)).clamp(0.0,1.0);
        if fraction>0.0 {
            painter.rect_filled(egui::Rect::from_min_size(bar.min,egui::vec2(bar.width()*fraction,bar.height())),3.0,color);
        }
    }
    let val=value.map_or("—".to_owned(),|ms| { let share=100.0*ms/budget.max(0.001); format!("{} | {}",ms_label(ms),if share>999.0{"999%+".to_owned()}else{format!("{share:.0}%")}) });
    painter.text(row.right_center(),Align2::RIGHT_CENTER,val,egui::FontId::monospace(14.0),if value.is_some(){Color32::WHITE}else{PERF_DIM});
    if let Some(ms)=value { response.on_hover_text(format!("{name} · {} · {:.1}% of {:.1} ms reference",ms_label(ms),100.0*ms/budget.max(0.001),budget)); }
}

/// Raw, unranked depth-first detail rows. Child time is included in its parent;
/// no cross-sample smoothing of the last-frame upload tree.
pub fn detail_tree(ui:&mut egui::Ui, nodes:&[N], budget:f32, color:Color32, depth:usize) {
    for n in nodes {
        draw_timing(ui,n.name,sample(n.ms),budget,color,depth);
        detail_tree(ui,&n.children,budget,color,depth+1);
    }
}

pub fn detail_notes(nodes:&[N], out:&mut Vec<String>) {
    for n in nodes { out.extend(n.notes.iter().cloned()); detail_notes(&n.children,out); }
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
        vec![("World: surface search", t.surface.min(world)), ("World: lighting", (world - t.surface).max(0.0))]
    } else {
        vec![("Voxel World", world)]
    };
    rows.extend([("glTF Models", t.models), ("Model Shadows", t.model_shadows),
        ("Tool Shadows", t.viewmodel_shadows), ("First-Person Tools", t.viewmodels), ("GI", t.gi),
        ("Clipmaps", t.clipmaps), ("Composite", t.composite),
        ("Voxel Particles", t.particles), ("Smoke Particles", t.smoke),
        ("Normal pages",t.normals),("Cache hits",t.cache_hits),("Legacy boxes",t.boxes),("TAA",t.taa),("Vortex",t.vortex)]);
    rows.into_iter().map(|(name, ms)| N::new(name, ms)).collect()
}

/// Last sync call only; do not mix window averages and per-tick simulation.
pub fn cpu_upload_tree(hud:&HudState) -> Vec<N> {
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
    let mut upload = N::new("GPU upload prep (last sync)", p.feedback_ms+p.world_stream_ms+p.mirror_ms+p.rt_ms+p.bindings_ms).with(vec![
        N::new("Feedback / device poll", p.feedback_ms), N::new("World streaming", p.world_stream_ms),
        mirror, rt_total, N::new("Bindings and remaining work", p.bindings_ms),
    ]);
    // Always present so the row count does not depend on the platform counter.
    upload = upload.note(format!("Render thread CPU time: {}", p.render_thread_cpu_ms.map_or("—".to_owned(), ms_label)));
    vec![upload]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_groups_partition_real_passes_without_diagnostic_or_frame_double_counting() {
        let t=vi_render::PassTimes{world:5.0,cache:0.2,rt_trace:2.0,rt_shadow:1.0,gi:0.3,clipmaps:0.1,
            normals:0.4,cache_hits:0.2,models:1.1,model_shadows:0.5,viewmodels:0.2,viewmodel_shadows:0.1,
            particles:2.1,smoke:1.3,boxes:0.2,composite:0.4,taa:0.1,vortex:0.2,
            surface:100.0,objects:200.0,frame:22.0};
        let rows=gpu_summary(Some(&t));
        let sum: f32=rows[..7].iter().map(|(_,v)|v.unwrap()).sum();
        assert!((sum-t.total()).abs()<1e-4);
        assert!((rows[7].1.unwrap() - (t.frame-t.total())).abs()<1e-4);
        let tree=gpu_timing_tree(&t);
        assert!((tree.iter().map(|n|n.ms).sum::<f32>()-t.total()).abs()<1e-4);
        let no_whole=vi_render::PassTimes{frame:0.0,..t};
        assert!(gpu_summary(Some(&no_whole))[7].1.is_none());
        assert!(gpu_summary(None).iter().all(|(_,v)|v.is_none()));
    }

    #[test]
    fn frame_and_tick_have_independent_denominators_and_idle_is_not_work() {
        let mut p=crate::profiling::PerfSnapshot::demo();
        p.sim.wait_ms=500.0;
        assert!((cpu_frame_summary(&p).iter().map(|(_,v)|v.unwrap()).sum::<f32>()-p.cpu.critical_path_ms()).abs()<1e-4);
        assert!((sim_summary(&p).iter().map(|(_,v)|v.unwrap()).sum::<f32>()-p.sim.tick_ms).abs()<1e-4);
        assert!((FRAME_BUDGET_MS-16.666666).abs()<0.001 && (TICK_BUDGET_MS-33.333333).abs()<0.001);
        p.sim_ticks=0;
        assert!(sim_summary(&p).iter().all(|(_,v)|v.is_none()));
        assert!(cpu_frame_summary(&p).iter().all(|(_,v)|v.is_some()));
        p.valid=false;
        assert!(cpu_frame_summary(&p).iter().all(|(_,v)|v.is_none()));
    }

    #[test]
    fn upload_tree_is_last_sync_not_mean_and_pages_cycle() {
        let mut hud=HudState::new();
        hud.perf=crate::profiling::PerfSnapshot::demo();
        hud.perf.cpu.gpu_upload_prep_ms=100.0;
        hud.upload_prep.feedback_ms=1.0; hud.upload_prep.mirror_ms=2.0;
        hud.upload_prep.bindings_ms=3.0;
        assert_eq!(cpu_upload_tree(&hud)[0].ms,6.0);
        let mut page=PerfPage::Overview;
        for expected in [PerfPage::GpuPasses,PerfPage::UploadBreakdown,PerfPage::UploadCounters,PerfPage::Overview] { page=page.next(); assert_eq!(page,expected); }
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
