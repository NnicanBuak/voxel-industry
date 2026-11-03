fn impostor_dither(pixel: vec2f, seed: f32) -> f32 {
    let p=vec2u(pixel); var h=p.x*1664525u+p.y*1013904223u+u32(seed)*747796405u;
    h=(h^(h>>16u))*2246822519u; return f32(h&65535u)/65536.0;
}
