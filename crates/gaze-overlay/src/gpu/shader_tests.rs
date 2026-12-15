//! Headless shader checks (CPU only: no device, no window).
//!
//! * every WGSL file parses and validates with naga (the same front end wgpu uses);
//! * naga's HLSL output (what wgpu's DX12 backend generates) compiles with FXC
//!   (`d3dcompiler_47.dll`, the DX12 backend's default compiler) at shader model 5.1;
//! * Rust uniform/instance structs match the WGSL struct layouts naga computes.

use wgpu::naga;

use super::pod::{CompositeUniforms, HeatUpdateUniforms, MAX_SPLATS, SplatGpu, UiGlobals, UiInstance};
use super::scene::{HEAT_COMPOSITE_WGSL, HEAT_UPDATE_WGSL, UI_WGSL};

const SHADERS: [(&str, &str); 3] = [("heat_update", HEAT_UPDATE_WGSL), ("heat_composite", HEAT_COMPOSITE_WGSL), ("ui", UI_WGSL)];

fn parse(name: &str, src: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}.wgsl: {}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name}.wgsl failed validation: {e:?}"));
    (module, info)
}

#[test]
fn wgsl_parses_and_validates() {
    for (name, src) in SHADERS {
        let (module, _) = parse(name, src);
        let eps: Vec<&str> = module.entry_points.iter().map(|e| e.name.as_str()).collect();
        assert!(eps.contains(&"vs_main") && eps.contains(&"fs_main"), "{name}: {eps:?}");
    }
}

/// Struct member `(name, offset)` list and total size of a WGSL struct.
fn struct_layout(module: &naga::Module, name: &str) -> (Vec<(String, u32)>, u32) {
    for (_, ty) in module.types.iter() {
        if ty.name.as_deref() == Some(name)
            && let naga::TypeInner::Struct { members, span } = &ty.inner
        {
            return (members.iter().map(|m| (m.name.clone().unwrap_or_default(), m.offset)).collect(), *span);
        }
    }
    panic!("struct {name} not found");
}

macro_rules! assert_layout {
    ($module:expr, $wgsl:literal, $rust:ty, [$($field:ident),* $(,)?]) => {{
        let (members, span) = struct_layout(&$module, $wgsl);
        assert_eq!(span as usize, std::mem::size_of::<$rust>(), "size of {}", $wgsl);
        let expected: Vec<(String, u32)> = vec![$((stringify!($field).to_string(), std::mem::offset_of!($rust, $field) as u32)),*];
        assert_eq!(members, expected, "layout of {}", $wgsl);
    }};
}

#[test]
fn uniform_layouts_match_wgsl() {
    let (update, _) = parse("heat_update", HEAT_UPDATE_WGSL);
    assert_layout!(update, "Splat", SplatGpu, [center_weight, inv_cov]);
    assert_layout!(update, "UpdateParams", HeatUpdateUniforms, [decay, count, aspect, divisor, screen_size, _pad, splats]);
    let (composite, _) = parse("heat_composite", HEAT_COMPOSITE_WGSL);
    assert_layout!(composite, "CompositeParams", CompositeUniforms, [screen_size, accum_size, divisor, opacity, t0, t1, saturation, dither, _pad]);
    let (ui, _) = parse("ui", UI_WGSL);
    assert_layout!(ui, "Globals", UiGlobals, [screen_size, time, _pad]);
    // Vertex input: locations in declaration order, consecutive vec4<f32>.
    let (members, _) = struct_layout(&ui, "InstanceIn");
    let rust = [
        ("rect", std::mem::offset_of!(UiInstance, rect)),
        ("color", std::mem::offset_of!(UiInstance, color)),
        ("params", std::mem::offset_of!(UiInstance, params)),
        ("extra", std::mem::offset_of!(UiInstance, extra)),
        ("uv", std::mem::offset_of!(UiInstance, uv)),
    ];
    for (i, ((name, _), (rname, roff))) in members.iter().zip(rust).enumerate() {
        assert_eq!(name, rname);
        assert_eq!(roff, i * 16, "{name} must be attribute {i} at offset {}", i * 16);
    }
    assert_eq!(std::mem::size_of::<UiInstance>(), members.len() * 16);
    // The WGSL splat array length matches.
    assert!(HEAT_UPDATE_WGSL.contains(&format!("array<Splat, {MAX_SPLATS}>")));
    assert!(HEAT_UPDATE_WGSL.contains(&format!("min(params.count, {MAX_SPLATS}u)")));
}

#[test]
fn shader_constants_match_cpu() {
    use crate::heatmap::{DENSITY_FLUSH, SPLAT_CUTOFF_Q};
    assert!(HEAT_UPDATE_WGSL.contains(&format!("q < {SPLAT_CUTOFF_Q:?}")), "cutoff");
    assert!(HEAT_UPDATE_WGSL.contains("d < 1e-5") && DENSITY_FLUSH == 1e-5, "flush");
}

fn fxc_compile(name: &str, hlsl: &str, entry: &str, target: &str) -> Result<usize, String> {
    use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_ENABLE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
    use windows::Win32::Graphics::Direct3D::{ID3DBlob, ID3DInclude};
    use windows::core::PCSTR;
    let entry_c = std::ffi::CString::new(entry).unwrap();
    let target_c = std::ffi::CString::new(target).unwrap();
    let name_c = std::ffi::CString::new(name).unwrap();
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: all pointers are valid for the call; D3DCompile is a pure CPU compiler.
    let r = unsafe {
        D3DCompile(
            hlsl.as_ptr().cast(),
            hlsl.len(),
            PCSTR(name_c.as_ptr().cast()),
            None,
            None::<&ID3DInclude>,
            PCSTR(entry_c.as_ptr().cast()),
            PCSTR(target_c.as_ptr().cast()),
            D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let blob_text = |b: &ID3DBlob| {
        // SAFETY: the blob owns `GetBufferSize()` bytes at `GetBufferPointer()`.
        let bytes = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    match (r, code) {
        // SAFETY: as above.
        (Ok(()), Some(c)) => Ok(unsafe { c.GetBufferSize() }),
        (r, _) => Err(format!("{r:?}: {}", errors.as_ref().map(blob_text).unwrap_or_default())),
    }
}

#[test]
fn hlsl_output_compiles_with_fxc() {
    for (name, src) in SHADERS {
        let (module, info) = parse(name, src);
        let options = naga::back::hlsl::Options { shader_model: naga::back::hlsl::ShaderModel::V5_1, ..Default::default() };
        let pipeline_options = naga::back::hlsl::PipelineOptions::default();
        let mut hlsl = String::new();
        let reflection = naga::back::hlsl::Writer::new(&mut hlsl, &options, &pipeline_options)
            .write(&module, &info, None)
            .unwrap_or_else(|e| panic!("{name}: HLSL generation failed: {e}"));
        for (ep, ep_name) in module.entry_points.iter().zip(&reflection.entry_point_names) {
            let ep_name = ep_name.as_ref().unwrap_or_else(|e| panic!("{name}::{}: {e:?}", ep.name));
            let target = match ep.stage {
                naga::ShaderStage::Vertex => "vs_5_1",
                naga::ShaderStage::Fragment => "ps_5_1",
                other => panic!("unexpected stage {other:?}"),
            };
            let size = fxc_compile(name, &hlsl, ep_name, target).unwrap_or_else(|e| panic!("{name}::{ep_name} ({target}) FXC failed: {e}\n{hlsl}"));
            assert!(size > 0);
        }
    }
}
