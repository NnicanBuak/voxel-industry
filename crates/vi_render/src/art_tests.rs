//! Art palette checks that need no GPU: CPU mirrors of the light and fog formulas in
//! `common.wgsl`, fed with the palette constants parsed from the shader source itself.

fn common() -> String {
    std::fs::read_to_string(format!("{}/src/shaders/common.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap().replace("\r\n", "\n")
}

fn number(src: &str, name: &str) -> f32 {
    let line = src.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("const {name}"));
    line.split('=').nth(1).unwrap().trim().trim_end_matches(';').parse().unwrap()
}

fn vec3(src: &str, name: &str) -> [f32; 3] {
    let line = src.lines().find(|l| l.starts_with(&format!("const {name}:"))).unwrap_or_else(|| panic!("const {name}"));
    let inner = line.split("vec3f(").nth(1).unwrap().split(')').next().unwrap();
    let v: Vec<f32> = inner.split(',').map(|c| c.trim().parse().unwrap()).collect();
    [v[0], v[1], v[2]]
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    a.map(|c| c * k)
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

/// Mirror of `earth_light` in common.wgsl.
fn earth_light(src: &str, sun: [f32; 3], earth: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let phase = 0.5 - 0.5 * dot(sun, earth);
    let risen = smoothstep(-0.1, 0.2, dot(up, earth));
    let min = number(src, "EARTH_LIGHT_MIN");
    scale(vec3(src, "EARTH_LIGHT_COLOR"), (min + (1.0 - min) * phase) * risen)
}

/// Mirror of the sky ambient of `light_channels` for a fully open sky at `up`.
fn sky_ambient(src: &str, sun: [f32; 3], earth: [f32; 3], up: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let day = smoothstep(-0.15, 0.25, dot(up, sun));
    let hemi = 0.55 + 0.45 * dot(n, up);
    let fill = scale(vec3(src, "SKY_FILL_COLOR"), hemi * day);
    let night = vec3(src, "NIGHT_FILL_COLOR");
    let shine = scale(earth_light(src, sun, earth, up), dot(n, earth).max(0.0));
    add(add(fill, night), shine)
}

fn hg(c: f32, g: f32) -> f32 {
    let d = (1.0 + g * g - 2.0 * g * c).max(1e-4);
    (1.0 - g * g) / (d * d.sqrt())
}

/// Mirror of `fog_radiance` in common.wgsl.
fn fog_radiance(src: &str, base: [f32; 3], c: f32, sun: f32, day: f32, earth: [f32; 3]) -> [f32; 3] {
    let share = number(src, "FOG_BACK_SHARE");
    let phase = hg(c, number(src, "FOG_FORWARD_G")) * (1.0 - share) + hg(c, number(src, "FOG_BACK_G")) * share;
    let t = smoothstep(-0.3, 0.9, c);
    let (warm, cool) = (vec3(src, "FOG_SUNWARD_TINT"), vec3(src, "FOG_ANTISUN_TINT"));
    let tint: [f32; 3] = std::array::from_fn(|i| cool[i] + (warm[i] - cool[i]) * t);
    let lit = number(src, "FOG_NIGHT_AMBIENT") + day * (number(src, "FOG_DAY_AMBIENT") + sun * number(src, "FOG_SUN_GAIN") * phase);
    mul(base, add(scale(tint, lit), scale(earth, number(src, "FOG_EARTH_GAIN"))))
}

const SUN: [f32; 3] = [0.0, 1.0, 0.0];
const EARTH: [f32; 3] = [0.6, 0.0, 0.8];

#[test]
fn sunlit_side_is_warmer_than_the_shadow_side() {
    let src = common();
    let sun = vec3(&src, "SUN_COLOR");
    let shade = sky_ambient(&src, SUN, EARTH, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    assert!(sun[0] / sun[2] > 1.4, "sun is golden: {sun:?}");
    assert!(sun[0] / sun[2] > 2.0 * (shade[0] / shade[2]), "sun {sun:?} against shade {shade:?}");
}

#[test]
fn shadow_ambient_is_blue_violet() {
    let src = common();
    let day = sky_ambient(&src, SUN, EARTH, [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    assert!(day[2] > day[0] * 1.5 && day[2] > day[1], "day shade {day:?}");
    // Away from Earth and sun, the night floor keeps the same cast.
    let night = sky_ambient(&src, [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
    assert!(night[2] > night[0] * 1.5, "night shade {night:?}");
}

#[test]
fn earth_facing_surface_is_more_turquoise_at_night() {
    let src = common();
    // Night: sun below the horizon, Earth risen, full phase.
    let (sun, earth, up) = ([0.0, -1.0, 0.0], [0.0, 0.8, 0.6], [0.0, 1.0, 0.0]);
    let toward = sky_ambient(&src, sun, earth, up, earth);
    let away = sky_ambient(&src, sun, earth, up, [0.0, -0.6, -0.8]);
    let cyan = |c: [f32; 3]| (c[1] + c[2]) * 0.5 / c[0];
    assert!(cyan(toward) > 1.5 * cyan(away), "toward {toward:?} away {away:?}");
    assert!(toward[1] > 3.0 * away[1], "earthshine is the main night light: {toward:?} against {away:?}");
    // Earth below the horizon gives nothing.
    let hidden = earth_light(&src, sun, [0.0, -1.0, 0.0], up);
    assert_eq!(hidden, [0.0; 3]);
}

#[test]
fn fog_towards_the_sun_is_warmer_than_away_from_it() {
    let src = common();
    let base = [0.6, 0.66, 0.86];
    let toward = fog_radiance(&src, base, 0.95, 1.2, 1.0, [0.0; 3]);
    let away = fog_radiance(&src, base, -0.8, 1.2, 1.0, [0.0; 3]);
    assert!(toward[0] / toward[2] > 1.4 * (away[0] / away[2]), "toward {toward:?} away {away:?}");
    assert!(toward[0] > away[0], "forward lobe is brighter");
    assert!(away[2] > away[0], "fog away from the sun stays blue-violet: {away:?}");
}

#[test]
fn night_fog_takes_the_earth_colour() {
    let src = common();
    let base = [0.6, 0.66, 0.86];
    let earth = earth_light(&src, [0.0, -1.0, 0.0], [0.0, 0.8, 0.6], [0.0, 1.0, 0.0]);
    let lit = fog_radiance(&src, base, 0.0, 1.2, 0.0, earth);
    let dark = fog_radiance(&src, base, 0.0, 1.2, 0.0, [0.0; 3]);
    assert!(lit[1] > 1.5 * dark[1] && lit[1] > lit[0] * 1.5, "night fog {lit:?} against {dark:?}");
}

#[test]
fn lamps_and_ore_are_saturated() {
    let src = common();
    let lamp = vec3(&src, "LAMP_COLOR");
    assert!(lamp[0] > 1.5 * lamp[2] && lamp[0] > lamp[1], "lamp is orange: {lamp:?}");
    assert!(number(&src, "EMISSIVE_SATURATION") > 1.0 && number(&src, "ORE_EMISSION") > 0.35);
}

#[test]
fn art_toggles_reach_the_shader_through_grade() {
    let src = common();
    assert!(src.contains("z: light shafts 0..1, w: dust motes 0..1"));
    let composite = std::fs::read_to_string(format!("{}/src/shaders/composite.wgsl", env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert!(composite.contains("frame.grade.z") && composite.contains("frame.grade.w"));
}
