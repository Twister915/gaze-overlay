//! Device-level rendering: heat accumulation (ping-pong), heat composite and the 2D UI, into
//! any colour target of the configured format. Knows nothing about surfaces, so it can also
//! render offscreen (tests).
//!
//! Per frame:
//! 1. (only while the heatmap is live) one or more fullscreen passes over the low-resolution
//!    `R32Float` field: `new = prev · decay + Σ splats` (32 splats per pass, decay applied in
//!    the first pass only), ping-ponging between two textures;
//! 2. one pass into the target, **cleared to transparent black** (premultiplied zero), drawing
//!    the composite (if visible) and then the UI quads with premultiplied blending.

use crate::colormap::{ColormapKind, LUT_SIZE};
use crate::heatmap::SplatParams;
use crate::ui::{DrawItem, ShapeKind, TextKey, TextMeasurer};
use gaze_types::GrayImage;

use super::pod::{
    CompositeUniforms, HeatUpdateUniforms, MAX_SPLATS, Pod, SplatGpu, UiGlobals, UiInstance, bytes_of, slice_bytes, ui_kind,
};
use super::text::{RasterizeFn, TextCache};

/// WGSL source of the heat update pass.
pub const HEAT_UPDATE_WGSL: &str = include_str!("shaders/heat_update.wgsl");
/// WGSL source of the heat composite pass.
pub const HEAT_COMPOSITE_WGSL: &str = include_str!("shaders/heat_composite.wgsl");
/// WGSL source of the UI pass.
pub const UI_WGSL: &str = include_str!("shaders/ui.wgsl");

/// Update passes per frame at most (`MAX_UPDATE_CHUNKS · 32` splats). Excess splats (only
/// after a long stall) are dropped oldest-first by the caller.
pub const MAX_UPDATE_CHUNKS: usize = 4;

/// Accumulation format.
pub const ACCUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Composite look.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompositeSettings {
    /// Overall opacity 0..1.
    pub opacity: f32,
    /// Density where the heatmap starts to appear.
    pub threshold: f32,
    /// Width of the soft ramp above the threshold.
    pub softness: f32,
    /// Tone-mapping scale: density `d` is drawn at colormap position `d / (d + saturation)`
    /// (see [`crate::heatmap::tone_map`] and [`crate::heatmap::tone_scale`]).
    pub saturation: f32,
}

/// New heat for this frame.
#[derive(Debug, Clone, Copy)]
pub struct HeatInput<'a> {
    /// Multiplier for the previous field, `exp(-dt/τ)`.
    pub decay: f32,
    /// Splats to add (at most `MAX_UPDATE_CHUNKS · MAX_SPLATS` are used).
    pub splats: &'a [SplatParams],
}

/// Everything needed to draw one frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameInput<'a> {
    /// Seconds, for animation.
    pub time: f32,
    /// Update the heat field (skip entirely while it is provably empty).
    pub heat_update: Option<HeatInput<'a>>,
    /// Draw the heat composite.
    pub heat_visible: bool,
    /// Composite parameters.
    pub composite: CompositeSettings,
    /// UI items, back to front.
    pub ui: &'a [DrawItem],
}

impl FrameInput<'_> {
    /// A fully transparent frame.
    pub fn clear() -> FrameInput<'static> {
        FrameInput {
            time: 0.0,
            heat_update: None,
            heat_visible: false,
            composite: CompositeSettings { opacity: 0.0, threshold: 1.0, softness: 1.0, saturation: 1.0 },
            ui: &[],
        }
    }
}

/// Number of accumulation texels along an axis.
pub fn accum_extent(pixels: u32, divisor: u32) -> u32 {
    pixels.max(1).div_ceil(divisor.max(1))
}

/// Builds the GPU splat array for one update chunk.
pub fn pack_splats(chunk: &[SplatParams]) -> ([SplatGpu; MAX_SPLATS], u32) {
    let mut out = [SplatGpu::default(); MAX_SPLATS];
    let n = chunk.len().min(MAX_SPLATS);
    for (dst, s) in out.iter_mut().zip(&chunk[..n]) {
        *dst = SplatGpu {
            center_weight: [s.center[0], s.center[1], s.weight, 0.0],
            inv_cov: [s.inv_cov[0], s.inv_cov[1], s.inv_cov[2], 0.0],
        };
    }
    (out, n as u32)
}

/// Premultiplies a straight colour.
pub fn premultiply(c: [f32; 4]) -> [f32; 4] {
    let a = c[3].clamp(0.0, 1.0);
    [c[0].clamp(0.0, 1.0) * a, c[1].clamp(0.0, 1.0) * a, c[2].clamp(0.0, 1.0) * a, a]
}

/// Which texture a UI quad samples.
#[derive(Debug, Clone, PartialEq)]
enum QuadTex {
    White,
    Text(TextKey),
    Preview,
}

/// Converts draw items to instances plus their texture, skipping what cannot be drawn.
fn build_instances(items: &[DrawItem], text_size: &mut dyn FnMut(&TextKey) -> Option<(u32, u32)>, have_preview: bool) -> Vec<(UiInstance, QuadTex)> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            DrawItem::Shape(s) => {
                let kind = match s.kind {
                    ShapeKind::RoundRect => ui_kind::ROUND_RECT,
                    ShapeKind::Ring => ui_kind::RING,
                    ShapeKind::Disc => ui_kind::DISC,
                };
                if s.color[3] <= 0.0 || s.rect[2] <= s.rect[0] || s.rect[3] <= s.rect[1] {
                    continue;
                }
                out.push((
                    UiInstance {
                        rect: s.rect,
                        color: premultiply(s.color),
                        params: [kind, s.radius, s.thickness, s.progress],
                        extra: [s.start_angle, 0.0, 0.0, 0.0],
                        uv: [0.0, 0.0, 1.0, 1.0],
                    },
                    QuadTex::White,
                ));
            }
            DrawItem::Text { key, pos, color } => {
                let Some((w, h)) = text_size(key) else { continue };
                if color[3] <= 0.0 {
                    continue;
                }
                let x = pos[0].round();
                let y = pos[1].round();
                out.push((
                    UiInstance {
                        rect: [x, y, x + w as f32, y + h as f32],
                        color: premultiply(*color),
                        params: [ui_kind::TEXT, 0.0, 0.0, 1.0],
                        extra: [0.0; 4],
                        uv: [0.0, 0.0, 1.0, 1.0],
                    },
                    QuadTex::Text(key.clone()),
                ));
            }
            DrawItem::Preview { rect, alpha } => {
                if !have_preview || *alpha <= 0.0 {
                    continue;
                }
                let a = alpha.clamp(0.0, 1.0);
                out.push((
                    UiInstance { rect: *rect, color: [a, a, a, a], params: [ui_kind::IMAGE, 0.0, 0.0, 1.0], extra: [0.0; 4], uv: [0.0, 0.0, 1.0, 1.0] },
                    QuadTex::Preview,
                ));
            }
        }
    }
    out
}

struct Accum {
    _textures: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    /// `[chunk][source]`.
    update_groups: Vec<[wgpu::BindGroup; 2]>,
    /// By source.
    composite_groups: [wgpu::BindGroup; 2],
    size: (u32, u32),
}

struct Preview {
    group: wgpu::BindGroup,
    size: (u32, u32),
    texture: wgpu::Texture,
}

/// All GPU state that does not depend on the surface.
pub struct Scene {
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    divisor: u32,

    heat_layout: wgpu::BindGroupLayout,
    heat_pipeline: wgpu::RenderPipeline,
    heat_uniforms: Vec<wgpu::Buffer>,

    composite_layout: wgpu::BindGroupLayout,
    composite_pipeline: wgpu::RenderPipeline,
    composite_uniform: wgpu::Buffer,
    lut_texture: wgpu::Texture,
    lut_view: wgpu::TextureView,

    accum: Accum,
    current: usize,
    needs_clear: bool,

    ui_pipeline: wgpu::RenderPipeline,
    ui_globals: wgpu::Buffer,
    ui_group0: wgpu::BindGroup,
    tex_layout: wgpu::BindGroupLayout,
    white_group: wgpu::BindGroup,
    _white: wgpu::Texture,
    instances: wgpu::Buffer,
    instance_capacity: usize,

    text: TextCache,
    preview: Option<Preview>,
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

fn texture_entry(binding: u32, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_buffer<T: Pod>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn texture_2d(device: &wgpu::Device, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn write_texture_2d(queue: &wgpu::Queue, tex: &wgpu::Texture, data: &[u8], size: (u32, u32), bytes_per_pixel: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        data,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(size.0 * bytes_per_pixel), rows_per_image: Some(size.1) },
        wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
    );
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(layout)], immediate_size: 0 });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Initial parameters of a [`Scene`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneSettings {
    /// Target format.
    pub format: wgpu::TextureFormat,
    /// Target size.
    pub width: u32,
    /// Target size.
    pub height: u32,
    /// Screen pixels per accumulation texel.
    pub divisor: u32,
    /// Colormap.
    pub colormap: ColormapKind,
}

impl Scene {
    /// Creates every pipeline and resource.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, s: SceneSettings, rasterize: RasterizeFn) -> Self {
        // Heat update.
        let heat_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("heat update"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), texture_entry(1, false)],
        });
        let heat_pipeline = fullscreen_pipeline(device, "heat update", HEAT_UPDATE_WGSL, &heat_layout, ACCUM_FORMAT, None);
        let heat_uniforms: Vec<wgpu::Buffer> = (0..MAX_UPDATE_CHUNKS).map(|_| uniform_buffer::<HeatUpdateUniforms>(device, "heat update params")).collect();

        // Composite.
        let composite_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("heat composite"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT), texture_entry(1, false), texture_entry(2, true)],
        });
        let composite_pipeline = fullscreen_pipeline(
            device,
            "heat composite",
            HEAT_COMPOSITE_WGSL,
            &composite_layout,
            s.format,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
        );
        let composite_uniform = uniform_buffer::<CompositeUniforms>(device, "heat composite params");
        let lut_texture = texture_2d(
            device,
            "colormap",
            (LUT_SIZE as u32, 1),
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        write_texture_2d(queue, &lut_texture, &s.colormap.lut_rgba8(), (LUT_SIZE as u32, 1), 4);
        let lut_view = lut_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // UI.
        let ui_layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ui globals"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ui texture"), entries: &[texture_entry(0, true)] });
        let ui_globals = uniform_buffer::<UiGlobals>(device, "ui globals");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let ui_group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui globals"),
            layout: &ui_layout0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ui_globals.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let white = texture_2d(device, "white", (1, 1), wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        write_texture_2d(queue, &white, &[255], (1, 1), 1);
        let white_view = white.create_view(&wgpu::TextureViewDescriptor::default());
        let white_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("white"),
            layout: &tex_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&white_view) }],
        });
        let ui_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("ui"), source: wgpu::ShaderSource::Wgsl(UI_WGSL.into()) });
        let ui_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ui"),
            bind_group_layouts: &[Some(&ui_layout0), Some(&tex_layout)],
            immediate_size: 0,
        });
        let attrs = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4];
        let ui_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui"),
            layout: Some(&ui_pl),
            vertex: wgpu::VertexState {
                module: &ui_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<UiInstance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &attrs,
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &ui_module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: s.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let instance_capacity = 64;
        let instances = Self::instance_buffer(device, instance_capacity);

        let accum = Self::make_accum(device, &heat_layout, &heat_uniforms, &composite_layout, &composite_uniform, &lut_view, (s.width, s.height), s.divisor);
        Self {
            format: s.format,
            width: s.width.max(1),
            height: s.height.max(1),
            divisor: s.divisor.max(1),
            heat_layout,
            heat_pipeline,
            heat_uniforms,
            composite_layout,
            composite_pipeline,
            composite_uniform,
            lut_texture,
            lut_view,
            accum,
            current: 0,
            needs_clear: true,
            ui_pipeline,
            ui_globals,
            ui_group0,
            tex_layout,
            white_group,
            _white: white,
            instances,
            instance_capacity,
            text: TextCache::new(rasterize),
            preview: None,
        }
    }

    fn instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui instances"),
            size: (capacity * std::mem::size_of::<UiInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn make_accum(
        device: &wgpu::Device,
        heat_layout: &wgpu::BindGroupLayout,
        heat_uniforms: &[wgpu::Buffer],
        composite_layout: &wgpu::BindGroupLayout,
        composite_uniform: &wgpu::Buffer,
        lut_view: &wgpu::TextureView,
        screen: (u32, u32),
        divisor: u32,
    ) -> Accum {
        let size = (accum_extent(screen.0, divisor), accum_extent(screen.1, divisor));
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let textures = [texture_2d(device, "heat a", size, ACCUM_FORMAT, usage), texture_2d(device, "heat b", size, ACCUM_FORMAT, usage)];
        let views = [
            textures[0].create_view(&wgpu::TextureViewDescriptor::default()),
            textures[1].create_view(&wgpu::TextureViewDescriptor::default()),
        ];
        let update_group = |buf: &wgpu::Buffer, src: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("heat update"),
                layout: heat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[src]) },
                ],
            })
        };
        let update_groups = heat_uniforms.iter().map(|b| [update_group(b, 0), update_group(b, 1)]).collect();
        let composite_group = |src: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("heat composite"),
                layout: composite_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: composite_uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[src]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(lut_view) },
                ],
            })
        };
        let composite_groups = [composite_group(0), composite_group(1)];
        Accum { _textures: textures, views, update_groups, composite_groups, size }
    }

    /// Target format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Accumulation size in texels.
    pub fn accum_size(&self) -> (u32, u32) {
        self.accum.size
    }

    /// The accumulation texture holding the current field (tests read it back).
    pub fn current_accum_texture(&self) -> &wgpu::Texture {
        &self.accum._textures[self.current]
    }

    /// Resizes the target (and the accumulation field, which is cleared).
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32, divisor: u32) {
        let (width, height, divisor) = (width.max(1), height.max(1), divisor.max(1));
        if (width, height, divisor) == (self.width, self.height, self.divisor) {
            return;
        }
        self.width = width;
        self.height = height;
        self.divisor = divisor;
        self.accum = Self::make_accum(
            device,
            &self.heat_layout,
            &self.heat_uniforms,
            &self.composite_layout,
            &self.composite_uniform,
            &self.lut_view,
            (width, height),
            divisor,
        );
        self.current = 0;
        self.needs_clear = true;
    }

    /// Clears the heat field on the next frame.
    pub fn clear_heat(&mut self) {
        self.needs_clear = true;
    }

    /// Replaces the colormap.
    pub fn set_colormap(&self, queue: &wgpu::Queue, kind: ColormapKind) {
        write_texture_2d(queue, &self.lut_texture, &kind.lut_rgba8(), (LUT_SIZE as u32, 1), 4);
    }

    /// Uploads a camera preview frame.
    pub fn set_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, img: &GrayImage) {
        let (w, h) = (img.width, img.height);
        let limit = device.limits().max_texture_dimension_2d;
        if w == 0 || h == 0 || w > limit || h > limit || img.data.len() < (w as usize) * (h as usize) {
            return;
        }
        if self.preview.as_ref().map(|p| p.size) != Some((w, h)) {
            let texture = texture_2d(device, "preview", (w, h), wgpu::TextureFormat::R8Unorm, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("preview"),
                layout: &self.tex_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
            });
            self.preview = Some(Preview { group, size: (w, h), texture });
        }
        if let Some(p) = &self.preview {
            write_texture_2d(queue, &p.texture, &img.data[..(w as usize) * (h as usize)], (w, h), 1);
        }
    }

    /// Drops the preview texture.
    pub fn clear_preview(&mut self) {
        self.preview = None;
    }

    /// Size of the current preview texture.
    pub fn preview_size(&self) -> Option<(u32, u32)> {
        self.preview.as_ref().map(|p| p.size)
    }

    /// A [`TextMeasurer`] that rasterizes into this scene's cache.
    pub fn text_measurer<'a>(&'a mut self, device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> SceneText<'a> {
        SceneText { scene: self, device, queue }
    }

    /// Records the frame into `encoder`, drawing into `target` (which must have this scene's
    /// format and size).
    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, frame: &FrameInput<'_>) {
        self.encode_field(queue, encoder, frame);
        self.encode_target(device, queue, encoder, target, frame);
    }

    /// Records only the heat-field work of `frame` (pending clear, decay and splats), without
    /// drawing anything. Used when no surface texture could be acquired: the caller has already
    /// accounted for this frame's decay and consumed its splats, so the field must advance too.
    pub fn encode_field(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, frame: &FrameInput<'_>) {
        if self.needs_clear {
            for view in &self.accum.views {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("heat clear"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            self.needs_clear = false;
        }

        if let Some(h) = frame.heat_update {
            self.encode_heat_update(queue, encoder, h);
        }
    }

    fn encode_target(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, frame: &FrameInput<'_>) {
        let composite = CompositeUniforms {
            screen_size: [self.width as f32, self.height as f32],
            accum_size: [self.accum.size.0 as f32, self.accum.size.1 as f32],
            divisor: self.divisor as f32,
            opacity: frame.composite.opacity.clamp(0.0, 1.0),
            t0: frame.composite.threshold,
            t1: frame.composite.threshold + frame.composite.softness.max(1e-4),
            saturation: frame.composite.saturation.max(1e-4),
            dither: 1.0 / 255.0,
            _pad: [0.0; 2],
        };
        queue.write_buffer(&self.composite_uniform, 0, bytes_of(&composite));
        queue.write_buffer(&self.ui_globals, 0, bytes_of(&UiGlobals { screen_size: [self.width as f32, self.height as f32], time: frame.time, _pad: 0.0 }));

        // Text first (may rasterize/upload), then build instances.
        let (text, device_ref, queue_ref, layout) = (&mut self.text, device, queue, &self.tex_layout);
        let mut size_of_text = |k: &TextKey| text.ensure(device_ref, queue_ref, layout, k);
        let quads = build_instances(frame.ui, &mut size_of_text, self.preview.is_some());
        if quads.len() > self.instance_capacity {
            self.instance_capacity = quads.len().next_power_of_two();
            self.instances = Self::instance_buffer(device, self.instance_capacity);
        }
        if !quads.is_empty() {
            let data: Vec<UiInstance> = quads.iter().map(|q| q.0).collect();
            queue.write_buffer(&self.instances, 0, slice_bytes(&data));
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("overlay"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                // Premultiplied transparent black: anything not drawn is fully see-through.
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if frame.heat_visible && composite.opacity > 0.0 {
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.accum.composite_groups[self.current], &[]);
            pass.draw(0..3, 0..1);
        }
        if !quads.is_empty() {
            pass.set_pipeline(&self.ui_pipeline);
            pass.set_bind_group(0, &self.ui_group0, &[]);
            pass.set_vertex_buffer(0, self.instances.slice(..));
            let mut start = 0usize;
            while start < quads.len() {
                let tex = &quads[start].1;
                let mut end = start + 1;
                while end < quads.len() && quads[end].1 == *tex {
                    end += 1;
                }
                let group = match tex {
                    QuadTex::White => Some(&self.white_group),
                    QuadTex::Text(k) => self.text.get(k).map(|g| g.0),
                    QuadTex::Preview => self.preview.as_ref().map(|p| &p.group),
                };
                if let Some(g) = group {
                    pass.set_bind_group(1, g, &[]);
                    pass.draw(0..6, start as u32..end as u32);
                }
                start = end;
            }
        }
        drop(pass);
        self.text.end_frame();
    }

    fn encode_heat_update(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, h: HeatInput<'_>) {
        let max = MAX_UPDATE_CHUNKS * MAX_SPLATS;
        let splats = if h.splats.len() > max { &h.splats[h.splats.len() - max..] } else { h.splats };
        let chunks = splats.len().div_ceil(MAX_SPLATS).max(1);
        let aspect = self.width as f32 / self.height as f32;
        for k in 0..chunks {
            let lo = (k * MAX_SPLATS).min(splats.len());
            let hi = ((k + 1) * MAX_SPLATS).min(splats.len());
            let (packed, count) = pack_splats(&splats[lo..hi]);
            let u = HeatUpdateUniforms {
                decay: if k == 0 { h.decay.clamp(0.0, 1.0) } else { 1.0 },
                count,
                aspect,
                divisor: self.divisor as f32,
                screen_size: [self.width as f32, self.height as f32],
                _pad: [0.0; 2],
                splats: packed,
            };
            queue.write_buffer(&self.heat_uniforms[k], 0, bytes_of(&u));
            let src = self.current;
            let dst = 1 - src;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("heat update"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.accum.views[dst],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.heat_pipeline);
            pass.set_bind_group(0, &self.accum.update_groups[k][src], &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            self.current = dst;
        }
    }
}

/// Text measurement backed by the scene's cache.
pub struct SceneText<'a> {
    scene: &'a mut Scene,
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

impl TextMeasurer for SceneText<'_> {
    fn measure(&mut self, key: &TextKey) -> Option<(u32, u32)> {
        let s = &mut *self.scene;
        s.text.ensure(self.device, self.queue, &s.tex_layout, key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::Shape;

    #[test]
    fn accum_extent_rounds_up() {
        assert_eq!(accum_extent(1920, 8), 240);
        assert_eq!(accum_extent(1921, 8), 241);
        assert_eq!(accum_extent(0, 8), 1);
        assert_eq!(accum_extent(10, 0), 10);
    }

    #[test]
    fn splat_packing() {
        let s = SplatParams { center: [0.5, 0.25], inv_cov: [1.0, 2.0, 3.0], weight: 0.7 };
        let many = vec![s; 40];
        let (p, n) = pack_splats(&many);
        assert_eq!(n, 32);
        assert_eq!(p[31].center_weight, [0.5, 0.25, 0.7, 0.0]);
        assert_eq!(p[0].inv_cov, [1.0, 2.0, 3.0, 0.0]);
        let (p, n) = pack_splats(&[]);
        assert_eq!(n, 0);
        assert_eq!(p[0], SplatGpu::default());
    }

    #[test]
    fn premultiply_clamps() {
        assert_eq!(premultiply([1.0, 0.5, 0.0, 0.5]), [0.5, 0.25, 0.0, 0.5]);
        assert_eq!(premultiply([2.0, -1.0, 0.5, 2.0]), [1.0, 0.0, 0.5, 1.0]);
        let p = premultiply([0.3, 0.6, 0.9, 0.4]);
        assert!(p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3]);
    }

    #[test]
    fn instances_batch_and_skip() {
        let key = TextKey::new("hi", 16.0, false, 100.0);
        let missing = TextKey::new("gone", 16.0, false, 100.0);
        let items = vec![
            DrawItem::Shape(Shape::disc([10.0, 10.0], 5.0, [1.0, 0.0, 0.0, 0.5])),
            DrawItem::Shape(Shape::disc([10.0, 10.0], 5.0, [1.0, 0.0, 0.0, 0.0])), // invisible
            DrawItem::Text { key: key.clone(), pos: [3.4, 7.6], color: [1.0; 4] },
            DrawItem::Text { key: missing.clone(), pos: [0.0, 0.0], color: [1.0; 4] },
            DrawItem::Preview { rect: [0.0, 0.0, 10.0, 10.0], alpha: 1.0 },
        ];
        let mut sizes = |k: &TextKey| (k.text == "hi").then_some((20, 12));
        let out = build_instances(&items, &mut sizes, false);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].1, QuadTex::White);
        assert_eq!(out[0].0.color, [0.5, 0.0, 0.0, 0.5]);
        assert_eq!(out[0].0.params[0], ui_kind::DISC);
        assert_eq!(out[1].1, QuadTex::Text(key));
        assert_eq!(out[1].0.rect, [3.0, 8.0, 23.0, 20.0]);
        let out = build_instances(&items, &mut sizes, true);
        assert_eq!(out.last().unwrap().1, QuadTex::Preview);
    }
}
