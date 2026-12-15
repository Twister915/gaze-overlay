//! Cache of rasterized strings as GPU textures (one small `R8Unorm` texture per string).
//!
//! Strings are rasterized once with GDI and reused until unused for a while; the overlay only
//! ever shows a handful (banners, calibration labels), so a per-string texture is simpler
//! than an atlas and costs nothing measurable.

use std::collections::HashMap;

use crate::platform::gdi_text::TextBitmap;
use crate::ui::TextKey;

/// Rasterizer function (GDI in production; injectable for tests).
pub type RasterizeFn = fn(&TextKey) -> Option<TextBitmap>;

struct Entry {
    gpu: Option<(wgpu::Texture, wgpu::BindGroup, (u32, u32))>,
    last_used: u64,
}

/// The cache.
pub struct TextCache {
    entries: HashMap<TextKey, Entry>,
    rasterize: RasterizeFn,
    frame: u64,
}

impl TextCache {
    /// Entries kept regardless of age.
    const SOFT_LIMIT: usize = 48;
    /// Frames an entry may stay unused once over the soft limit.
    const MAX_IDLE_FRAMES: u64 = 240;

    /// Empty cache.
    pub fn new(rasterize: RasterizeFn) -> Self {
        Self { entries: HashMap::new(), rasterize, frame: 0 }
    }

    /// Rasterizes and uploads `key` if needed; returns its pixel size (`None` if it cannot be
    /// rendered, e.g. empty text).
    pub fn ensure(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, key: &TextKey) -> Option<(u32, u32)> {
        let frame = self.frame;
        if let Some(e) = self.entries.get_mut(key) {
            e.last_used = frame;
            return e.gpu.as_ref().map(|g| g.2);
        }
        let gpu = (self.rasterize)(key).and_then(|bmp| upload(device, queue, layout, &bmp));
        let size = gpu.as_ref().map(|g| g.2);
        self.entries.insert(key.clone(), Entry { gpu, last_used: frame });
        size
    }

    /// Bind group and size of an already-ensured string.
    pub fn get(&self, key: &TextKey) -> Option<(&wgpu::BindGroup, (u32, u32))> {
        self.entries.get(key).and_then(|e| e.gpu.as_ref()).map(|g| (&g.1, g.2))
    }

    /// Ends a frame: evicts long-unused entries when the cache is large.
    pub fn end_frame(&mut self) {
        self.frame += 1;
        if self.entries.len() > Self::SOFT_LIMIT {
            let frame = self.frame;
            self.entries.retain(|_, e| frame - e.last_used <= Self::MAX_IDLE_FRAMES);
        }
    }

    /// Number of cached strings.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops everything (GPU objects included).
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

fn upload(device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout, bmp: &TextBitmap) -> Option<(wgpu::Texture, wgpu::BindGroup, (u32, u32))> {
    let limit = device.limits().max_texture_dimension_2d;
    if bmp.width == 0 || bmp.height == 0 || bmp.width > limit || bmp.height > limit {
        return None;
    }
    let size = wgpu::Extent3d { width: bmp.width, height: bmp.height, depth_or_array_layers: 1 };
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        &bmp.coverage,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bmp.width), rows_per_image: Some(bmp.height) },
        size,
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("text"),
        layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
    });
    Some((tex, bg, (bmp.width, bmp.height)))
}
