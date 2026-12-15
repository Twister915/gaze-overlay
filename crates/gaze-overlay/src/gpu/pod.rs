//! GPU-visible structs and hand-rolled byte casts (no bytemuck).
//!
//! Every struct here is `#[repr(C)]`, made only of `f32`/`u32` (and arrays of them or of other
//! such structs), and has no padding: the `const` assertions below check that its size equals
//! the sum of its fields, and unit tests compare offsets against the WGSL layouts computed by
//! naga.

use std::mem::size_of;

/// Marker for plain-old-data that can be viewed as bytes.
///
/// # Safety
///
/// Implementors must be `#[repr(C)]`, contain no padding bytes, no pointers/references, and be
/// valid for every bit pattern (only `f32`/`u32` and arrays/structs thereof).
pub unsafe trait Pod: Copy + 'static {}

/// Views a value as bytes.
pub fn bytes_of<T: Pod>(v: &T) -> &[u8] {
    // SAFETY: `T: Pod` guarantees no padding, so every byte of the value is initialised.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Views a slice as bytes.
pub fn slice_bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: as for `bytes_of`; the slice is contiguous with stride `size_of::<T>()`.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Maximum splats per heat update pass (WGSL `array<Splat, 32>`).
pub const MAX_SPLATS: usize = 32;

/// WGSL `Splat` in `heat_update.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SplatGpu {
    /// `(x·aspect, y, weight, 0)`.
    pub center_weight: [f32; 4],
    /// `(a, b, c, 0)` with `q = a·dx² + 2b·dx·dy + c·dy²`.
    pub inv_cov: [f32; 4],
}

/// WGSL `UpdateParams` in `heat_update.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatUpdateUniforms {
    /// Multiplier applied to the previous density.
    pub decay: f32,
    /// Number of valid splats.
    pub count: u32,
    /// Screen width / height.
    pub aspect: f32,
    /// Screen pixels per accumulation texel.
    pub divisor: f32,
    /// Screen size in pixels.
    pub screen_size: [f32; 2],
    /// Padding to 16 bytes.
    pub _pad: [f32; 2],
    /// Splats.
    pub splats: [SplatGpu; MAX_SPLATS],
}

impl Default for HeatUpdateUniforms {
    fn default() -> Self {
        Self { decay: 1.0, count: 0, aspect: 1.0, divisor: 8.0, screen_size: [1.0, 1.0], _pad: [0.0; 2], splats: [SplatGpu::default(); MAX_SPLATS] }
    }
}

/// WGSL `CompositeParams` in `heat_composite.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CompositeUniforms {
    /// Screen size in pixels.
    pub screen_size: [f32; 2],
    /// Accumulation texture size in texels.
    pub accum_size: [f32; 2],
    /// Screen pixels per accumulation texel.
    pub divisor: f32,
    /// Overall opacity.
    pub opacity: f32,
    /// Density where alpha starts to rise.
    pub t0: f32,
    /// Density where the ramp reaches 1.
    pub t1: f32,
    /// Density mapped to the top of the colormap.
    pub saturation: f32,
    /// Dither amplitude (1/255 = one 8-bit step).
    pub dither: f32,
    /// Padding to 16 bytes.
    pub _pad: [f32; 2],
}

/// WGSL `Globals` in `ui.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UiGlobals {
    /// Screen size in pixels.
    pub screen_size: [f32; 2],
    /// Seconds (for animated shaders).
    pub time: f32,
    /// Padding.
    pub _pad: f32,
}

/// Per-instance vertex data for `ui.wgsl` (`InstanceIn`, locations 0..=4).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UiInstance {
    /// `[x0, y0, x1, y1]` pixels.
    pub rect: [f32; 4],
    /// Premultiplied RGBA.
    pub color: [f32; 4],
    /// `(kind, radius, thickness, progress)`.
    pub params: [f32; 4],
    /// `(start_angle, 0, 0, 0)`.
    pub extra: [f32; 4],
    /// `[u0, v0, u1, v1]`.
    pub uv: [f32; 4],
}

/// Shape kinds understood by `ui.wgsl`.
pub mod ui_kind {
    /// Rounded rectangle (fill or outline).
    pub const ROUND_RECT: f32 = 0.0;
    /// Ring / arc.
    pub const RING: f32 = 1.0;
    /// Disc.
    pub const DISC: f32 = 2.0;
    /// Text coverage texture.
    pub const TEXT: f32 = 3.0;
    /// Grayscale image texture.
    pub const IMAGE: f32 = 4.0;
}

// SAFETY: all of these are #[repr(C)] f32/u32 aggregates without padding (asserted below).
unsafe impl Pod for SplatGpu {}
// SAFETY: as above.
unsafe impl Pod for HeatUpdateUniforms {}
// SAFETY: as above.
unsafe impl Pod for CompositeUniforms {}
// SAFETY: as above.
unsafe impl Pod for UiGlobals {}
// SAFETY: as above.
unsafe impl Pod for UiInstance {}

const _: () = assert!(size_of::<SplatGpu>() == 8 * 4);
const _: () = assert!(size_of::<HeatUpdateUniforms>() == 8 * 4 + MAX_SPLATS * size_of::<SplatGpu>());
const _: () = assert!(size_of::<CompositeUniforms>() == 12 * 4);
const _: () = assert!(size_of::<UiGlobals>() == 4 * 4);
const _: () = assert!(size_of::<UiInstance>() == 20 * 4);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_views() {
        let g = UiGlobals { screen_size: [1.0, 2.0], time: 3.0, _pad: 0.0 };
        let b = bytes_of(&g);
        assert_eq!(b.len(), 16);
        assert_eq!(&b[0..4], &1.0f32.to_ne_bytes());
        assert_eq!(&b[8..12], &3.0f32.to_ne_bytes());
        let v = [UiInstance::default(); 3];
        assert_eq!(slice_bytes(&v).len(), 240);
        let u = HeatUpdateUniforms { count: 7, ..Default::default() };
        assert_eq!(&bytes_of(&u)[4..8], &7u32.to_ne_bytes());
    }
}
