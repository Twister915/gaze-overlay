//! Tests that need a GPU device or a window. All `#[ignore]`d: run them manually with
//! `cargo test -p gaze-overlay -- --ignored` when nothing else is using the GPU/screen.

use super::block_on::block_on;
use super::scene::{CompositeSettings, FrameInput, HeatInput, Scene, SceneSettings};
use crate::colormap::ColormapKind;
use crate::heatmap::{SplatSettings, splat_from_estimate};
use crate::ui::{DrawItem, Shape};
use gaze_types::GazeEstimate;

fn headless_device() -> (wgpu::Device, wgpu::Queue) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::DX12;
    desc.flags = wgpu::InstanceFlags::debugging();
    let instance = wgpu::Instance::new(desc);
    let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("adapter");
    block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device")
}

fn read_texture(device: &wgpu::Device, queue: &wgpu::Queue, tex: &wgpu::Texture, w: u32, h: u32, bpp: u32) -> Vec<u8> {
    let row = (w * bpp).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row * h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let view = buf.slice(..).get_mapped_range().expect("mapped");
    let mut out = Vec::with_capacity((w * h * bpp) as usize);
    for y in 0..h {
        let start = (y * row) as usize;
        out.extend_from_slice(&view[start..start + (w * bpp) as usize]);
    }
    out
}

#[test]
#[ignore = "needs a GPU device"]
fn offscreen_heatmap_render_pixels() {
    let (device, queue) = headless_device();
    device.on_uncaptured_error(std::sync::Arc::new(|e: wgpu::Error| panic!("GPU error: {e}")));
    let (w, h) = (256u32, 128u32);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut scene = Scene::new(
        &device,
        &queue,
        SceneSettings { format, width: w, height: h, divisor: 8, colormap: ColormapKind::Inferno },
        crate::platform::gdi_text::rasterize,
    );
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());
    let settings = SplatSettings { decay_seconds: 2.0, min_sigma: 0.08, max_sigma: 0.3, intensity: 1.0, uncertainty_dimming: 1.0 };
    let est = GazeEstimate { pos: [0.5, 0.5], cov: [[0.0, 0.0], [0.0, 0.0]], confidence: 1.0, timestamp: 0.0 };
    // Weight of one 2-second sample = intensity: the peak should be ~1.
    let splat = splat_from_estimate(&est, w as f32 / h as f32, &settings, 2.0).unwrap();
    let ui = [DrawItem::Shape(Shape::disc([20.0, 20.0], 8.0, [1.0, 1.0, 1.0, 1.0]))];
    let frame = FrameInput {
        time: 0.0,
        heat_update: Some(HeatInput { decay: 1.0, splats: &[splat] }),
        heat_visible: true,
        // Tone-mapping scale 0.1: the peak of ~1 maps to ~0.91, near the top of the colormap.
        composite: CompositeSettings { opacity: 1.0, threshold: 0.06, softness: 0.12, saturation: 0.1 },
        ui: &ui,
    };
    let mut enc = device.create_command_encoder(&Default::default());
    scene.encode(&device, &queue, &mut enc, &view, &frame);
    queue.submit([enc.finish()]);

    let px = read_texture(&device, &queue, &target, w, h, 4);
    let at = |x: u32, y: u32| {
        let i = ((y * w + x) * 4) as usize;
        [px[i], px[i + 1], px[i + 2], px[i + 3]]
    };
    // Every pixel is valid premultiplied alpha.
    for p in px.as_chunks::<4>().0 {
        assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3], "{p:?}");
    }
    // Far corner: exactly transparent.
    assert_eq!(at(w - 1, h - 1), [0, 0, 0, 0]);
    // Centre: strong and bright (top of the colormap).
    let c = at(w / 2, h / 2);
    assert!(c[3] > 200, "{c:?}");
    assert!(c[0] > 200, "{c:?}");
    // UI disc: opaque white.
    assert_eq!(at(20, 20), [255, 255, 255, 255]);

    // Accumulation field: peak ≈ 1 at the centre.
    let (aw, ah) = scene.accum_size();
    let field = read_texture(&device, &queue, scene.current_accum_texture(), aw, ah, 4);
    let val = |x: u32, y: u32| {
        let i = ((y * aw + x) * 4) as usize;
        f32::from_le_bytes([field[i], field[i + 1], field[i + 2], field[i + 3]])
    };
    let peak = val(aw / 2, ah / 2).max(val(aw / 2 - 1, ah / 2 - 1));
    assert!((0.8..=1.05).contains(&peak), "peak {peak}");
    assert_eq!(val(0, 0), 0.0);

    // Decay to nothing: one long frame empties the field and the composite.
    let frame = FrameInput { heat_update: Some(HeatInput { decay: 0.0, splats: &[] }), ui: &[], ..frame };
    let mut enc = device.create_command_encoder(&Default::default());
    scene.encode(&device, &queue, &mut enc, &view, &frame);
    queue.submit([enc.finish()]);
    let px = read_texture(&device, &queue, &target, w, h, 4);
    assert!(px.iter().all(|&b| b == 0), "cleared frame must be fully transparent");
}

#[test]
#[ignore = "creates a (hidden) window and a GPU device"]
fn hidden_window_surface_offers_premultiplied_alpha() {
    use crate::platform::monitor::RectI;
    use crate::platform::window::create_overlay_window;
    use super::renderer::{GpuOptions, Renderer};
    let win = create_overlay_window(RectI { left: 0, top: 0, right: 64, bottom: 64 }, true).expect("window");
    let r = Renderer::new(
        win.raw(),
        64,
        64,
        GpuOptions {
            power_preference: crate::config::PowerPreferenceSetting::Auto,
            monitor: 0,
            debug: true,
            divisor: 8,
            colormap: ColormapKind::Inferno,
        },
    );
    match r {
        Ok(r) => {
            assert_eq!(r.size(), (64, 64));
            // Never presented, never shown.
            drop(r);
        }
        Err(e) => panic!("{e}"),
    }
    drop(win);
}
