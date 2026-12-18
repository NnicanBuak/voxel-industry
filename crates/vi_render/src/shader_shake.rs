//! Tree-shaking of assembled WGSL sources.
//!
//! Every pipeline is built from `COMMON` plus its own passes, so one edit to any helper in
//! `common.wgsl` would change the text, and therefore the driver pipeline-cache key, of every
//! pipeline. [`shake`] drops top-level declarations that the entry points cannot reach, so only
//! pipelines that use an edited item see a different source. Comments are stripped too: editing
//! a comment must not invalidate anything.
//!
//! The scan is deliberately conservative. A dependency is any identifier equal to a top-level
//! name (locals, members and comments are not distinguished from them, which can only keep
//! extra items). Entry points, global `var`s (so bind-group layouts do not change), `override`s,
//! directives and `const_assert`s are always roots. This file has no crate dependencies:
//! `build.rs` includes it by path to validate the shaken sources.

/// Shared fallback for devices that cannot bind the model reflection BVH.
pub const MODEL_REFLECTION_FALLBACK: &str = "fn model_reflection_radiance(ro: vec3f, rd: vec3f, t_base: f32) -> vec3f { return vec3f(0.0); }";

/// Assemble the split DDA lighting module identically at build time and runtime.
/// Git may check out WGSL with CRLF on Windows. Normalize before searching multiline
/// anchors, and let the shaker canonicalize the complete assembled source for cache keys.
pub fn dda_light_source(building_grid_inv: f32, common: &str, world: &str, gbuffer: &str, lighting: &str) -> String {
    let common = common.replace(
        "reflection_radiance(origin, direction, distance)",
        "select(dda_cached_mirror, dda_cached_behind, exit_ray)");
    let mut dda_world = world.replace("\r\n", "\n");
    let start = dda_world.find("    var shadow = 0.0;\n    if (SHADOW_FROM_BUFFER)").expect("world shadow branch");
    let end = start + dda_world[start..].find("    if (!terrain_sun_uses_shading_normal(natural) && frame.params.w >= 0.0)").expect("world shadow end");
    dda_world.replace_range(start..end, "    var shadow = shadow_in;\n    if (frame.params.w < 0.0) {\n        let surface = p + n * 0.05;\n        shadow = mix(sun_sky_access(surface), far_sun_access(surface), far_shadow_fade(hit.t));\n    }\n");
    format!("const BUILDING_GRID_INV: f32 = {building_grid_inv:?};\n{common}\n{dda_world}\n{}\n{}",
        gbuffer, lighting)
}

/// Returns `source` without comments and without top-level declarations unreachable from
/// entry points, global variables, overrides and directives. Output order matches the input.
pub fn shake(source: &str) -> String {
    shake_impl(source, None)
}

/// Keep only the selected entry points (and their transitive declarations). Globals and
/// specialization constants remain roots to preserve the pipeline layout.
pub fn shake_selected(source: &str, entries: &[&str]) -> String {
    let result = shake_impl(source, Some(entries));
    debug_assert!(!entries.is_empty());
    result
}

fn shake_impl(source: &str, entries: Option<&[&str]>) -> String {
    // Canonical source keys must not depend on Git's core.autocrlf or the host OS.
    let normalized = source.replace("\r\n", "\n");
    let clean = strip_comments(&normalized);
    let decls = split_declarations(&clean);
    let mut by_name = std::collections::HashMap::new();
    for (i, d) in decls.iter().enumerate() {
        if let Some(name) = &d.name {
            by_name.insert(name.as_str(), i);
        }
    }
    let permitted = |d: &Decl| !d.entry || entries.is_none_or(|names| {
        d.name.as_deref().is_some_and(|name| names.contains(&name))
    });
    let mut keep = vec![false; decls.len()];
    let mut stack: Vec<usize> = decls.iter().enumerate()
        .filter(|(_, d)| d.root && permitted(d)).map(|(i, _)| i).collect();
    while let Some(i) = stack.pop() {
        if std::mem::replace(&mut keep[i], true) {
            continue;
        }
        for_each_identifier(decls[i].text, |id| {
            if let Some(&j) = by_name.get(id) {
                if !keep[j] && permitted(&decls[j]) {
                    stack.push(j);
                }
            }
        });
    }
    let mut out = String::with_capacity(clean.len());
    for (d, _) in decls.iter().zip(&keep).filter(|(_, k)| **k) {
        out.push_str(d.text);
        out.push('\n');
    }
    out
}

struct Decl<'a> {
    text: &'a str,
    name: Option<String>,
    root: bool,
    entry: bool,
}

/// Removes `//` and (nested) `/* */` comments; newlines of line comments are kept.
fn strip_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let (mut i, mut start) = (0, 0);
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            out.push_str(&src[start..i]);
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            start = i;
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            out.push_str(&src[start..i]);
            let mut depth = 0;
            while i < b.len() {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            out.push(' ');
            start = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&src[start..]);
    out
}

/// Calls `f` for each identifier; numeric literals (`1u`, `0x1fu`, `1e5f`) are skipped.
fn for_each_identifier(text: &str, mut f: impl FnMut(&str)) {
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            f(&text[s..i]);
        } else {
            i += 1;
        }
    }
}

fn split_declarations(src: &str) -> Vec<Decl<'_>> {
    let b = src.as_bytes();
    let mut decls = Vec::new();
    let (mut i, mut depth) = (0, 0i32);
    let mut start: Option<usize> = None;
    while i < b.len() {
        let c = b[i];
        if start.is_none() {
            if c.is_ascii_whitespace() || c == b';' {
                i += 1;
                continue;
            }
            start = Some(i);
        }
        match c {
            b'{' | b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    decls.push(classify(&src[start.take().unwrap()..=i]));
                }
            }
            b';' if depth == 0 => decls.push(classify(&src[start.take().unwrap()..=i])),
            _ => {}
        }
        i += 1;
    }
    if let Some(s) = start {
        // Unterminated tail: keep verbatim so naga reports the real error.
        decls.push(Decl { text: src[s..].trim_end(), name: None, root: true, entry: false });
    }
    decls
}

fn classify(text: &str) -> Decl<'_> {
    let mut words = Vec::new();
    let mut entry = false;
    let b = text.as_bytes();
    let mut i = 0;
    // Skip attributes (`@name` with an optional parenthesised argument list).
    loop {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b.get(i) != Some(&b'@') {
            break;
        }
        i += 1;
        let s = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        entry |= matches!(&text[s..i], "vertex" | "fragment" | "compute");
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b.get(i) == Some(&b'(') {
            let mut d = 0;
            while i < b.len() {
                match b[i] {
                    b'(' => d += 1,
                    b')' => {
                        d -= 1;
                        if d == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
        }
    }
    for_each_identifier(&text[i..], |w| {
        if words.len() < 2 {
            words.push(w.to_owned());
        }
    });
    let kind = words.first().map(String::as_str).unwrap_or("");
    let name = words.get(1).cloned();
    let (name, root) = match kind {
        "fn" => (name, entry),
        "const" | "struct" | "alias" => (name, false),
        // Globals stay so bind-group layouts never depend on what the entry points touch.
        _ => (None, true),
    };
    Decl { text: text.trim_end(), name, root, entry }
}
