// Heat accumulation update (low-resolution, R32Float ping-pong).
//
// new = prev * decay + sum_i weight_i * exp(-q_i / 2),  q = d^T Sigma^-1 d
//
// Distances are measured in aspect space (x * width/height, y) so sigmas are fractions of the
// screen height and circles stay round. Must match `heatmap::eval_splat` on the CPU and the
// `HeatUpdateUniforms` / `SplatGpu` Rust structs.

struct Splat {
    // (x * aspect, y, weight, unused)
    center_weight: vec4<f32>,
    // (a, b, c, unused): q = a dx^2 + 2 b dx dy + c dy^2
    inv_cov: vec4<f32>,
}

struct UpdateParams {
    decay: f32,
    count: u32,
    aspect: f32,
    divisor: f32,
    screen_size: vec2<f32>,
    _pad: vec2<f32>,
    splats: array<Splat, 32>,
}

@group(0) @binding(0) var<uniform> params: UpdateParams;
@group(0) @binding(1) var prev_density: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
}

// Fullscreen triangle.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(in.pos.xy);
    var d = textureLoad(prev_density, texel, 0).r * params.decay;
    // Centre of this texel in screen pixels, then normalized aspect space.
    let screen_px = in.pos.xy * params.divisor;
    let uv = screen_px / params.screen_size;
    let p = vec2<f32>(uv.x * params.aspect, uv.y);
    let n = min(params.count, 32u);
    for (var i = 0u; i < n; i = i + 1u) {
        let s = params.splats[i];
        let dl = p - s.center_weight.xy;
        let q = s.inv_cov.x * dl.x * dl.x + 2.0 * s.inv_cov.y * dl.x * dl.y + s.inv_cov.z * dl.y * dl.y;
        if (q < 25.0) {
            d = d + s.center_weight.z * exp(-0.5 * q);
        }
    }
    // Flush tiny values so the field really reaches zero (no denormal tails).
    if (d < 1e-5) {
        d = 0.0;
    }
    return vec4<f32>(d, 0.0, 0.0, 1.0);
}
