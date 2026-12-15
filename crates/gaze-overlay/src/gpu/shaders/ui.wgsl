// 2D UI: instanced quads drawing SDF shapes (anti-aliased rounded rects, rings/arcs, discs),
// text coverage textures and the grayscale camera preview. Output is PREMULTIPLIED RGBA
// (instance colours arrive premultiplied).

struct Globals {
    screen_size: vec2<f32>,
    time: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var samp: sampler;
@group(1) @binding(0) var tex: texture_2d<f32>;

struct InstanceIn {
    @location(0) rect: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) extra: vec4<f32>,
    @location(4) uv: vec4<f32>,
}

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) params: vec4<f32>,
    @location(4) @interpolate(flat) half_size: vec2<f32>,
    @location(5) @interpolate(flat) extra: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, inst: InstanceIn) -> VsOut {
    // Two triangles: (0,0) (1,0) (0,1) / (0,1) (1,0) (1,1).
    let cx = select(0.0, 1.0, vi == 1u || vi == 4u || vi == 5u);
    let cy = select(0.0, 1.0, vi == 2u || vi == 3u || vi == 5u);
    let corner = vec2<f32>(cx, cy);
    let px = mix(inst.rect.xy, inst.rect.zw, corner);
    var out: VsOut;
    out.pos = vec4<f32>(
        px.x / globals.screen_size.x * 2.0 - 1.0,
        1.0 - px.y / globals.screen_size.y * 2.0,
        0.0,
        1.0,
    );
    out.local = px - (inst.rect.xy + inst.rect.zw) * 0.5;
    out.uv = mix(inst.uv.xy, inst.uv.zw, corner);
    out.color = inst.color;
    out.params = inst.params;
    out.half_size = (inst.rect.zw - inst.rect.xy) * 0.5;
    out.extra = inst.extra;
    return out;
}

fn sd_round_box(p: vec2<f32>, half_size: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half_size + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Sample unconditionally (textureSample must be in uniform control flow).
    let texel = textureSample(tex, samp, in.uv);
    let kind = u32(in.params.x + 0.5);
    var cov = 0.0;
    if (kind == 0u) {
        // Rounded rect: params.y = corner radius, params.z = outline thickness (0 = filled).
        let r = min(in.params.y, min(in.half_size.x, in.half_size.y));
        let d = sd_round_box(in.local, in.half_size, r);
        if (in.params.z > 0.0) {
            let t = in.params.z;
            cov = clamp(0.5 - (abs(d + 0.5 * t) - 0.5 * t), 0.0, 1.0);
        } else {
            cov = clamp(0.5 - d, 0.0, 1.0);
        }
    } else if (kind == 1u) {
        // Ring: params.y = radius, params.z = thickness, params.w = arc fraction,
        // extra.x = start angle (0 = 12 o'clock, clockwise on screen).
        let radius = in.params.y;
        let dist = length(in.local);
        cov = clamp(0.5 - (abs(dist - radius) - 0.5 * in.params.z), 0.0, 1.0);
        if (in.params.w < 1.0) {
            let ang = atan2(in.local.x, -in.local.y);
            let a = fract((ang - in.extra.x) / 6.2831853);
            let arc_px = (in.params.w - a) * 6.2831853 * max(radius, 1.0);
            cov = cov * clamp(arc_px + 0.5, 0.0, 1.0);
        }
    } else if (kind == 2u) {
        cov = clamp(0.5 - (length(in.local) - in.params.y), 0.0, 1.0);
    } else if (kind == 3u) {
        cov = texel.r;
    } else {
        // Grayscale image, opaque inside the quad, faded by color.a.
        let a = in.color.a;
        return vec4<f32>(texel.r * a, texel.r * a, texel.r * a, a);
    }
    return in.color * cov;
}
