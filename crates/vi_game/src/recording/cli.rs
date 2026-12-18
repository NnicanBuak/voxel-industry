//! Command line of the replay tool: `voxel-industry --replay <file> [options]`.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};

use super::format::Recording;
use super::replay::{self, ReplayOptions};
use super::report;
use super::store;

pub const USAGE: &str = "\
Replay of F6 recordings (debug build):
  voxel-industry --replay <file.jsonl|name> [--render] [--no-warmup] [--size WxH] [--ticks N] [--json <out.json>]
  voxel-industry --replay-window <file.jsonl|name>   (visible benchmark in the game window; F3 overlay, Esc exits)
  voxel-industry --replay-list
  voxel-industry --replay-synthetic <out.jsonl> [--pattern flyover|walk|turns|orbit] [--radius N] [--seconds S] [--speed M/S] [--altitude M]
A bare name is looked up in the recordings folder. Exit code 1: the state hashes diverged.";

/// Flags that switch the executable into replay mode; checked before the game's own parser.
/// (`--replay-window` is handled by the app: it opens the game window.)
pub fn requested(args: &[String]) -> bool {
    args.iter().any(|a| matches!(a.as_str(), "--replay" | "--replay-list" | "--replay-synthetic"))
}

fn take_value(args: &mut Vec<String>, flag: &str) -> Result<Option<String>> {
    let Some(at) = args.iter().position(|a| a == flag) else { return Ok(None) };
    anyhow::ensure!(at + 1 < args.len(), "{flag} needs a value");
    let value = args.remove(at + 1);
    args.remove(at);
    Ok(Some(value))
}

fn take_flag(args: &mut Vec<String>, flag: &str) -> bool {
    args.iter().position(|a| a == flag).map(|at| args.remove(at)).is_some()
}

fn parse_size(text: &str) -> Result<(u32, u32)> {
    let (w, h) = text.split_once(['x', 'X']).context("size is WxH, for example 1920x1080")?;
    Ok((w.parse()?, h.parse()?))
}

/// Runs the tool; the return value is the process exit code.
pub fn run(mut args: Vec<String>) -> Result<i32> {
    if take_flag(&mut args, "--replay-list") {
        let dir = store::recordings_dir()?;
        println!("{}", dir.display());
        for e in store::list(&dir) {
            let s = &e.summary;
            println!("{}  {}  {}  {}  {} ticks", s.name, store::duration_text(s.duration_s), s.mode.label(), store::size_text(e.bytes), s.ticks);
        }
        return Ok(0);
    }
    if let Some(out) = take_value(&mut args, "--replay-synthetic")? {
        return synthetic(PathBuf::from(out), args);
    }
    let Some(target) = take_value(&mut args, "--replay")? else { bail!("{USAGE}") };
    let options = ReplayOptions {
        render: take_flag(&mut args, "--render"),
        size: take_value(&mut args, "--size")?.map(|s| parse_size(&s)).transpose()?,
        max_ticks: take_value(&mut args, "--ticks")?.map(|s| s.parse()).transpose()?,
        no_warmup: take_flag(&mut args, "--no-warmup"),
    };
    let json = take_value(&mut args, "--json")?.map(PathBuf::from);
    if let Some(extra) = args.first() { bail!("unknown option {extra}\n{USAGE}"); }

    let mut path = PathBuf::from(&target);
    if !path.is_file() {
        let candidate = store::recording_path(&store::recordings_dir()?, &target);
        if candidate.is_file() { path = candidate; }
    }
    let recording = Recording::load(&path)?;
    print!("{}", header_text(&path, &recording));

    let result = replay::replay(&recording, &path, &options, replay::load_materials()?)?;
    let hash = &result.hash;
    print!("{}", hash_text(&recording, hash));
    println!("\nВоспроизведено {} тиков за {:.1} с.\n", result.ticks, result.wall_s);
    let ticks = report::analyze_ticks(&result.tick_timings);
    println!("{}", ticks.text());
    let recorded = report::analyze_presented("как записано у игрока", &recording.frames);
    println!("{}", recorded.text());
    println!("{}", report::events_summary(&recording.events));
    let mut replayed = None;
    if options.render {
        match (&result.render_note, result.frames.is_empty()) {
            (Some(note), _) => println!("## Рендер при воспроизведении\n{note}\n"),
            (None, true) => println!("## Рендер при воспроизведении\nВ записи нет кадров.\n"),
            (None, false) => {
                let label = format!("повторный рендер офскрин на {}", result.adapter.as_deref().unwrap_or("?"));
                let r = report::analyze(&label, &result.frames);
                println!("{}", r.text());
                match &result.warmup {
                    Some(w) => println!("warmup_ms: {:.0}, warmup_regions: {}", w.ms, w.regions),
                    None => println!("warmup_ms: 0, warmup_regions: 0 (--no-warmup)"),
                }
                replayed = Some(r);
            }
        }
    }
    if let Some(out) = json {
        #[derive(serde::Serialize)]
        struct All<'a> { hash: &'a replay::HashCheck, ticks: &'a report::TickReport, recorded: &'a report::Report, replayed: Option<&'a report::Report>, warmup_ms: f32, warmup_regions: u32 }
        let (warmup_ms, warmup_regions) = result.warmup.as_ref().map_or((0.0, 0), |w| (w.ms, w.regions));
        let all = All { hash, ticks: &ticks, recorded: &recorded, replayed: replayed.as_ref(), warmup_ms, warmup_regions };
        std::fs::write(&out, serde_json::to_vec_pretty(&all)?).with_context(|| format!("writing {}", out.display()))?;
        println!("JSON-отчёт: {}", out.display());
    }
    Ok(i32::from(hash.first_divergence.is_some()))
}

/// Title block of a replay report: recording, build and size.
pub fn header_text(path: &std::path::Path, recording: &Recording) -> String {
    let h = &recording.header;
    format!(
        "# Воспроизведение {}
{} · игра {} ({}) · правила v{} · мир seed {} радиус {} · старт: {:?}
{} тиков, {} кадров, {:.1} с{}

",
        path.display(), h.mode.label(), h.game_version, h.git_commit, h.rules_version, h.config.seed, h.config.radius_voxels, h.start,
        recording.commands.len(), recording.frames.len(), recording.duration_s,
        if recording.complete { "" } else { " (запись оборвана: нет строки end)" },
    )
}

/// The "state hashes" section of a replay report.
pub fn hash_text(recording: &Recording, hash: &replay::HashCheck) -> String {
    let mut out = String::from("## Хеши состояния
");
    if recording.hashes.is_empty() {
        out.push_str("В записи нет хешей: сравнивать нечего.
");
        return out;
    }
    out.push_str(&format!("Сравнено {} из {}; стартовый хеш: {}
", hash.checked, recording.hashes.len(), match hash.baseline_matches {
        Some(true) => "совпал", Some(false) => "не совпал", None => "нет",
    }));
    if !hash.unverified.is_empty() {
        out.push_str(&format!("Снимок при старте не бит-в-бит для: {}. Эти подсистемы не сверяются, остальные проверены.
", hash.unverified.join(", ")));
    }
    match &hash.first_divergence {
        Some(d) => out.push_str(&format!("**РАСХОЖДЕНИЕ после тика {}**: {}
", d.n, d.subsystems.join(", "))),
        None if hash.verified() => out.push_str("**Все хеши совпали**: воспроизведение детерминировано.
"),
        None => out.push_str("Расхождений нет, но проверка неполная.
"),
    }
    out
}

fn synthetic(out: PathBuf, mut args: Vec<String>) -> Result<i32> {
    use super::synthetic::Pattern;
    let pattern = match take_value(&mut args, "--pattern")? {
        Some(text) => Pattern::parse(&text).with_context(|| format!("unknown pattern {text}: flyover, walk, turns or orbit"))?,
        None => Pattern::Flyover,
    };
    let mut spec = pattern.spec();
    let radius: u32 = take_value(&mut args, "--radius")?.map(|s| s.parse()).transpose()?.unwrap_or(2048);
    if let Some(v) = take_value(&mut args, "--seconds")? { spec.seconds = v.parse()?; }
    if let Some(v) = take_value(&mut args, "--speed")? { spec.speed_m_s = v.parse()?; }
    if let Some(v) = take_value(&mut args, "--altitude")? { spec.altitude_m = v.parse()?; }
    if let Some(extra) = args.first() { bail!("unknown option {extra}\n{USAGE}"); }
    let mut config = vi_core::config::WorldConfig::default();
    config.radius_voxels = radius;
    config.heightmap_resolution = Some(crate::worldgen::heightmap_for_radius(radius));
    let mut game = crate::game::Game::new(config, replay::load_materials()?)?;
    game.install_starting_capsule();
    let name = out.file_stem().and_then(|s| s.to_str()).unwrap_or("synthetic").to_owned();
    std::fs::write(&out, super::synthetic::flyover(&game, &name, &spec)).with_context(|| format!("writing {}", out.display()))?;
    println!("{}", out.display());
    Ok(0)
}
