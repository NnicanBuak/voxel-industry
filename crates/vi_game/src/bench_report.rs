//! Machine-readable benchmark output: one flat record per run, written as JSON or CSV.
//!
//! The record carries what is needed to repeat the run (commit, GPU, resolution, render mode and
//! settings, scenario, profiling mode) next to the separate simulation, render and combined
//! results required by AGENTS.md.

use std::path::Path;

use anyhow::{Context, Result};
use vi_render::{PassTimes, VoxelRenderer};

use crate::profiling::percentiles;

#[derive(Clone, Debug)]
pub enum Value {
    Text(String),
    Num(f64),
    Flag(bool),
    /// Not measured in this run (for example GPU timers while profiling is off).
    Missing,
}

#[derive(Default)]
pub struct Report {
    fields: Vec<(String, Value)>,
}

impl Report {
    pub fn text(&mut self, key: &str, value: impl Into<String>) -> &mut Self {
        self.fields.push((key.to_owned(), Value::Text(value.into())));
        self
    }

    pub fn num(&mut self, key: &str, value: impl Into<f64>) -> &mut Self {
        let value = value.into();
        self.fields.push((key.to_owned(), if value.is_finite() { Value::Num(value) } else { Value::Missing }));
        self
    }

    pub fn flag(&mut self, key: &str, value: bool) -> &mut Self {
        self.fields.push((key.to_owned(), Value::Flag(value)));
        self
    }

    pub fn missing(&mut self, key: &str) -> &mut Self {
        self.fields.push((key.to_owned(), Value::Missing));
        self
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        for (index, (key, value)) in self.fields.iter().enumerate() {
            let rendered = match value {
                Value::Text(text) => format!("\"{}\"", json_escape(text)),
                Value::Num(number) => format!("{number}"),
                Value::Flag(flag) => flag.to_string(),
                Value::Missing => "null".to_owned(),
            };
            out.push_str(&format!("  \"{}\": {rendered}{}\n", json_escape(key), if index + 1 == self.fields.len() { "" } else { "," }));
        }
        out.push_str("}\n");
        out
    }

    pub fn to_csv(&self) -> String {
        let header: Vec<_> = self.fields.iter().map(|(key, _)| csv_escape(key)).collect();
        let row: Vec<_> = self.fields.iter().map(|(_, value)| match value {
            Value::Text(text) => csv_escape(text),
            Value::Num(number) => format!("{number}"),
            Value::Flag(flag) => flag.to_string(),
            Value::Missing => String::new(),
        }).collect();
        format!("{}\n{}\n", header.join(","), row.join(","))
    }

    /// `.csv` writes CSV, anything else JSON. Parent folders are created.
    pub fn write(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let csv = path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("csv"));
        std::fs::write(path, if csv { self.to_csv() } else { self.to_json() })
            .with_context(|| format!("writing {}", path.display()))?;
        log::info!("benchmark report written to {}", path.display());
        Ok(())
    }
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn csv_escape(text: &str) -> String {
    if text.contains([',', '"', '\n']) { format!("\"{}\"", text.replace('"', "\"\"")) } else { text.to_owned() }
}

/// Short commit id of the working tree, `-dirty` when it has uncommitted changes. Best effort.
pub fn git_revision() -> String {
    let run = |args: &[&str]| {
        std::process::Command::new("git").args(args).output().ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    match run(&["rev-parse", "--short=12", "HEAD"]) {
        Some(commit) if run(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty()) => format!("{commit}-dirty"),
        Some(commit) => commit,
        None => "unknown".to_owned(),
    }
}

/// GPU categories gathered frame by frame from the asynchronous timestamp queue.
#[derive(Default)]
pub struct GpuLog {
    samples: Vec<PassTimes>,
    last_measured: u32,
}

impl GpuLog {
    /// Call once per frame; stores the newest measurement only when a new one has arrived.
    pub fn observe(&mut self, renderer: &VoxelRenderer) {
        let timings = renderer.gpu_timings();
        if timings.measured != self.last_measured {
            self.last_measured = timings.measured;
            if let Some(latest) = timings.latest {
                self.samples.push(latest);
            }
        }
    }

    /// Per-category mean and p99 over all measured frames. Missing when nothing was measured.
    pub fn write(&self, report: &mut Report, renderer: &VoxelRenderer, profiling: bool) {
        let timings = renderer.gpu_timings();
        report.flag("gpu_timestamps_supported", timings.supported);
        report.num("gpu_samples", self.samples.len() as f64);
        report.num("gpu_samples_skipped", timings.skipped as f64);
        // Every pass is in exactly one category; `pass_sum` adds them once. `frame_span` is the
        // whole GPU frame between encoder timestamps, so `untimed` is what no pass timer covers.
        let categories: [(&str, fn(&PassTimes) -> f32); 24] = [
            ("voxel_world", |t| t.world + t.cache),
            ("rt_trace", |t| t.rt_trace),
            ("rt_shadow", |t| t.rt_shadow),
            ("voxel_world_surface", |t| t.surface),
            ("voxel_world_lighting", |t| if t.surface > 0.0 { (t.world + t.cache - t.surface).max(0.0) } else { 0.0 }),
            ("gltf_models", |t| t.models),
            ("impostors", |t| t.impostors),
            ("model_shadows", |t| t.model_shadows),
            ("svt_feedback", |t| t.svt_feedback),
            ("viewmodel_shadows", |t| t.viewmodel_shadows),
            ("viewmodels", |t| t.viewmodels),
            ("voxel_particles", |t| t.particles),
            ("smoke_particles", |t| t.smoke),
            ("legacy_boxes", |t| t.boxes),
            ("clipmaps", |t| t.clipmaps),
            ("gi", |t| t.gi),
            ("vortex", |t| t.vortex),
            ("composite", |t| t.composite),
            ("taa", |t| t.taa),
            ("cache_hits", |t| t.cache_hits),
            ("objects_unsplit", |t| t.objects),
            ("pass_sum", PassTimes::total),
            ("frame_span", |t| t.frame),
            ("untimed", |t| if t.frame > 0.0 { (t.frame - t.total()).max(0.0) } else { f32::NAN }),
        ];
        for (name, pick) in categories {
            if !profiling || !timings.supported || self.samples.is_empty() {
                report.missing(&format!("gpu_{name}_mean_ms"));
                report.missing(&format!("gpu_{name}_p99_ms"));
                continue;
            }
            let values: Vec<f32> = self.samples.iter().map(pick).filter(|v| v.is_finite()).collect();
            if values.is_empty() {
                report.missing(&format!("gpu_{name}_mean_ms"));
                report.missing(&format!("gpu_{name}_p99_ms"));
                continue;
            }
            report.num(&format!("gpu_{name}_mean_ms"), values.iter().sum::<f32>() as f64 / values.len() as f64);
            report.num(&format!("gpu_{name}_p99_ms"), percentiles(values.iter().copied()).p99 as f64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_and_csv_carry_the_same_fields() {
        let mut report = Report::default();
        report.text("scenario", "fac\"tory, x2").num("fps", 59.5).flag("gi", true).missing("gpu_gi_mean_ms");
        let json = report.to_json();
        assert!(json.contains("\"scenario\": \"fac\\\"tory, x2\""));
        assert!(json.contains("\"fps\": 59.5") && json.contains("\"gi\": true") && json.contains("\"gpu_gi_mean_ms\": null"));
        assert_eq!(report.to_csv(), "scenario,fps,gi,gpu_gi_mean_ms\n\"fac\"\"tory, x2\",59.5,true,\n");
    }

    #[test]
    fn non_finite_numbers_become_missing() {
        let mut report = Report::default();
        report.num("x", f64::NAN);
        assert!(report.to_json().contains("null"));
    }
}
