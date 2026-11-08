//! Source lint for `docs/determinism.md`: authoritative modules must not read a clock, draw
//! unseeded random numbers or iterate a hash collection in its memory order.
//!
//! Heuristic, not a proof. An acceptable use is marked on the same or previous line with
//! `// determinism: ok — <reason>`; whole files that only time their own work are listed in
//! `CLOCK_FILES`. Test modules are not scanned.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Directories (whole crates) and single files that hold authoritative state or rules.
const ROOTS: &[&str] = &[
    "vi_sim/src",
    "vi_machines/src",
    "vi_world/src",
    "vi_physics/src",
    "vi_moon/src",
    "vi_game/src/sim_worker.rs",
    "vi_game/src/tools.rs",
    "vi_game/src/meteors.rs",
    "vi_game/src/blast.rs",
    "vi_game/src/moon_step.rs",
];

/// Files that read the wall clock only to fill profiling counters. The values must never reach
/// a rule; a budget that depends on elapsed time is called out in `docs/determinism.md`.
const CLOCK_FILES: &[(&str, &str)] = &[
    ("vi_sim/src/lib.rs", "tick_ms statistics"),
    ("vi_sim/src/footprint.rs", "profiling"),
    ("vi_machines/src/machines.rs", "per-machine timing counters"),
    ("vi_world/src/world.rs", "streaming statistics"),
    ("vi_game/src/sim_worker.rs", "tick phase timings and idle time"),
    ("vi_game/src/tools.rs", "profiling"),
];

const FORBIDDEN: &[&str] = &["SystemTime", "thread_rng", "rand::random", "from_entropy", "getrandom"];
const ITERATORS: &[&str] = &[
    ".iter()", ".iter_mut()", ".keys()", ".values()", ".values_mut()", ".drain()", ".into_iter()",
    ".into_keys()", ".into_values()",
];

fn workspace_crates() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("crates dir").to_path_buf()
}

fn collect(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if let Ok(dir) = fs::read_dir(path) {
        let mut entries: Vec<_> = dir.flatten().map(|e| e.path()).collect();
        entries.sort();
        for entry in entries {
            collect(&entry, out);
        }
    }
}

fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    !name.ends_with(".rs") || name == "tests.rs" || name.ends_with("_tests.rs") || name.starts_with("tests_")
}

/// Production lines: stops at the first `#[cfg(test)]` that opens a module.
fn production_lines(text: &str) -> Vec<(usize, &str)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.trim() == "#[cfg(test)]" {
            let next = lines[i + 1..].iter().map(|l| l.trim()).find(|l| !l.starts_with("#["));
            if next.is_some_and(|l| l.starts_with("mod ") || l.starts_with("pub mod ") || l.starts_with("pub(crate) mod ")) {
                break;
            }
        }
        out.push((i + 1, *line));
    }
    out
}

fn code(line: &str) -> &str {
    line.split("//").next().unwrap_or("")
}

fn marked(lines: &[(usize, &str)], at: usize) -> bool {
    let has = |l: &str| l.contains("determinism: ok");
    has(lines[at].1) || (at > 0 && has(lines[at - 1].1))
}

/// Names declared as a hash collection in this file: fields, lets and parameters.
fn hash_names(lines: &[(usize, &str)]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for (_, line) in lines {
        let l = code(line);
        if !(l.contains("HashMap") || l.contains("HashSet") || l.contains("FastSet")) {
            continue;
        }
        // `name: HashSet<..>` and `let [mut] name = HashSet::new()` / `: HashMap<..> =`.
        let head = l.split(['=', '<']).next().unwrap_or("");
        let candidate = if let Some((left, _)) = head.split_once(':') { left } else { l.split('=').next().unwrap_or("") };
        let ident = candidate
            .trim()
            .trim_start_matches("pub(crate)")
            .trim_start_matches("pub(super)")
            .trim_start_matches("pub")
            .trim()
            .trim_start_matches("let")
            .trim()
            .trim_start_matches("mut")
            .trim();
        if !ident.is_empty() && ident.chars().all(|c| c.is_alphanumeric() || c == '_') {
            names.insert(ident.to_string());
        }
    }
    names
}

fn iterates(line: &str, name: &str) -> bool {
    let l = code(line);
    for it in ITERATORS {
        for prefix in [format!("{name}{it}"), format!("self.{name}{it}")] {
            if let Some(pos) = l.find(&prefix) {
                let before = l[..pos].chars().last();
                if !before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                    return true;
                }
            }
        }
    }
    l.trim_start().starts_with("for ")
        && [
            format!("in &{name} "), format!("in &mut {name} "), format!("in {name} "),
            format!("in &self.{name} "), format!("in self.{name} "), format!("in &mut self.{name} "),
        ]
        .iter()
        .any(|p| l.contains(p.as_str()))
        || (l.trim_start().starts_with("for ") && l.contains(&format!(".{name} {{")))
}

/// Iteration whose result cannot depend on order: a reduction, or a collect into another
/// hash collection.
fn order_insensitive(line: &str) -> bool {
    let l = code(line);
    let lhs_is_hash = l.trim_start().starts_with("let ") && {
        let decl = l.split('=').next().unwrap_or("");
        decl.contains("HashSet") || decl.contains("HashMap")
    };
    lhs_is_hash
        || [".any(", ".all(", ".count()", ".sum::", ".min()", ".max()", "collect::<HashSet", "collect::<HashMap"]
            .iter()
            .any(|p| l.contains(p))
}

/// A sort within the next few lines restores a canonical order.
fn sorted_soon(lines: &[(usize, &str)], at: usize) -> bool {
    lines[at..lines.len().min(at + 8)].iter().any(|(_, l)| code(l).contains(".sort"))
}

/// Violations as `path:line: message`, and the number of production lines scanned.
fn scan() -> (Vec<String>, usize) {
    let base = workspace_crates();
    let mut files = Vec::new();
    for root in ROOTS {
        collect(&base.join(root), &mut files);
    }
    let mut violations = Vec::new();
    let mut scanned = 0;
    for path in files.iter().filter(|p| !is_test_file(p)) {
        let rel = path.strip_prefix(&base).unwrap().to_string_lossy().replace('\\', "/");
        let text = fs::read_to_string(path).expect("source file");
        let lines = production_lines(&text);
        scanned += lines.len();
        let clock_ok = CLOCK_FILES.iter().any(|(file, _)| *file == rel);
        let names = hash_names(&lines);
        for (at, (number, line)) in lines.iter().enumerate() {
            let l = code(line);
            if marked(&lines, at) {
                continue;
            }
            if !clock_ok && (l.contains("Instant::now") || l.contains("SystemTime")) {
                violations.push(format!("{rel}:{number}: wall clock outside a profiling file"));
            }
            if let Some(word) = FORBIDDEN.iter().find(|w| l.contains(**w)) {
                violations.push(format!("{rel}:{number}: `{word}` is not reproducible; use EventRng"));
            }
            if order_insensitive(line) || sorted_soon(&lines, at) {
                continue;
            }
            if let Some(name) = names.iter().find(|n| iterates(line, n)) {
                violations.push(format!("{rel}:{number}: iteration over hash collection `{name}` without a sort or `determinism: ok`"));
            }
        }
    }
    (violations, scanned)
}

#[test]
fn authoritative_modules_follow_the_determinism_rules() {
    let (violations, scanned) = scan();
    assert!(scanned > 10_000, "lint scanned only {scanned} lines; ROOTS are stale");
    assert!(violations.is_empty(), "docs/determinism.md violations:\n{}", violations.join("\n"));
}

#[test]
fn lint_recognises_forbidden_constructs() {
    let sample = "struct S {\n    cells: HashSet<u32>,\n}\nfn f(s: &S) {\n    for c in &s.cells {}\n    let t = rand::random::<u32>();\n}\n";
    let lines: Vec<(usize, &str)> = sample.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    assert!(hash_names(&lines).contains("cells"));
    assert!(iterates(lines[4].1, "cells"));
    assert!(code(lines[5].1).contains("rand::random"));
    let ok = "// determinism: ok — sorted below\nfor c in &cells {}";
    let ok_lines: Vec<(usize, &str)> = ok.lines().enumerate().map(|(i, l)| (i + 1, l)).collect();
    assert!(marked(&ok_lines, 1));
}
