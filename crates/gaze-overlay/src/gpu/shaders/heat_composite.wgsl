// Heat composite: upsample the low-resolution density with a cubic B-spline (C2-smooth, so
// no blocky texel edges or bilinear "diamonds"), map through the colormap LUT and output
// PREMULTIPLIED RGBA. Fully transparent below the soft threshold. Ordered noise of +-0.5 LSB
// hides 8-bit banding in the soft gradients; it is never added where alpha is zero.

struct CompositeParams {
    screen_size: vec2<f32>,
    accum_size: vec2<f32>,
    divisor: f32,
    opacity: f32,
    t0: f32,
    t1: f32,
    saturation: f32,
    dither: f32,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: CompositeParams;
@group(0) @binding(1) var density: texture_2d<f32>;
@group(0) @binding(2) var lut: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

// Uniform cubic B-spline weights for fractional offset t in [0, 1).
fn bspline(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    let s = 1.0 - t;
    return vec4<f32>(
        s * s * s / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    );
}

fn load(x: i32, y: i32, maxc: vec2<i32>) -> f32 {
    return textureLoad(density, vec2<i32>(clamp(x, 0, maxc.x), clamp(y, 0, maxc.y)), 0).r;
}

fn row(y: i32, x0: i32, w: vec4<f32>, maxc: vec2<i32>) -> f32 {
    return w.x * load(x0 - 1, y, maxc)
         + w.y * load(x0, y, maxc)
         + w.z * load(x0 + 1, y, maxc)
         + w.w * load(x0 + 2, y, maxc);
}

fn lut_color(v: f32) -> vec3<f32> {
    let x = clamp(v, 0.0, 1.0) * 255.0;
    let i0 = i32(floor(x));
    let i1 = min(i0 + 1, 255);
    let f = x - f32(i0);
    let a = textureLoad(lut, vec2<i32>(i0, 0), 0).rgb;
    let b = textureLoad(lut, vec2<i32>(i1, 0), 0).rgb;
    return mix(a, b, f);
}

// PCG-style integer hash -> [0, 1).
fn hash2(p: vec2<f32>) -> f32 {
    let v = u32(p.x) * 1973u + u32(p.y) * 9277u + 26699u;
    var h = v * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Texel i covers screen pixels [i*div, (i+1)*div); its centre is at (i + 0.5) * div.
    let q = in.pos.xy / params.divisor - vec2<f32>(0.5, 0.5);
    let base = floor(q);
    let f = q - base;
    let wx = bspline(f.x);
    let wy = bspline(f.y);
    let maxc = vec2<i32>(params.accum_size) - vec2<i32>(1, 1);
    let bx = i32(base.x);
    let by = i32(base.y);
    let d = wy.x * row(by - 1, bx, wx, maxc)
          + wy.y * row(by, bx, wx, maxc)
          + wy.z * row(by + 1, bx, wx, maxc)
          + wy.w * row(by + 2, bx, wx, maxc);

    let ramp = smoothstep(params.t0, params.t1, d);
    if (ramp <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    // Tone map (heatmap::tone_map): steep for short glances, never clips for long stares.
    let v = clamp(d / (d + params.saturation), 0.0, 1.0);
    let rgb = lut_color(v);
    let n = (hash2(in.pos.xy) - 0.5) * params.dither;
    let a = clamp(params.opacity * ramp * mix(0.55, 1.0, v) + n, 0.0, 1.0);
    if (a < 0.5 / 255.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    // Premultiply; keep rgb <= a so the result is valid premultiplied alpha.
    let c = clamp(rgb * a + vec3<f32>(n, n, n), vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(a, a, a));
    return vec4<f32>(c, a);
}
