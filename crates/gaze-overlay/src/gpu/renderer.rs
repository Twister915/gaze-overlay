//! Surface-owning renderer: instance, adapter selection, device, premultiplied-alpha
//! DirectComposition swapchain, and the [`Scene`].
//!
//! # Transparency
//!
//! wgpu's DX12 backend only offers non-opaque alpha modes for swapchains created *for
//! composition*. With `Dx12SwapchainKind::DxgiFromVisual` the HWND surface becomes
//! `SurfaceTarget::VisualFromWndHandle` (wgpu-hal `dx12/instance.rs`, `create_surface`), whose
//! capabilities list `PreMultiplied` (wgpu-hal `auxil/dxgi/swapchain.rs`,
//! `surface_capabilities`: only `WndHandle` is opaque-only). Configuring with `PreMultiplied`
//! maps to `DXGI_ALPHA_MODE_PREMULTIPLIED` (`auxil/dxgi/conv.rs`, `map_acomposite_alpha_mode`;
//! `Auto` would map to `UNSPECIFIED`, so we never use it) and the swapchain is created with
//! `CreateSwapChainForComposition` and attached to a DirectComposition visual targeting the
//! window (`dx12/mod.rs` `Surface::configure`, `auxil/dxgi/dcomp.rs`).
//!
//! If the adapter/surface pair does not offer `PreMultiplied`, construction fails with
//! [`GpuError::NoPremultipliedAlpha`] — we never fall back to an opaque mode.

use std::num::NonZeroIsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use gaze_types::GrayImage;

use super::block_on::block_on;
use super::scene::{FrameInput, Scene, SceneSettings, SceneText};
use crate::colormap::ColormapKind;
use crate::config::PowerPreferenceSetting;

/// Why the renderer could not be created.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// Surface creation failed.
    #[error("could not create a DirectX 12 surface for the overlay window: {0}")]
    Surface(String),
    /// No usable adapter.
    #[error("no DirectX 12 GPU adapter can present to the overlay window")]
    NoAdapter,
    /// The surface cannot do per-pixel transparency.
    #[error(
        "the GPU driver does not offer premultiplied-alpha composition for the overlay (offered alpha modes: {0}); \
         a transparent overlay is impossible on this system"
    )]
    NoPremultipliedAlpha(String),
    /// No 8-bit UNORM surface format.
    #[error("the overlay surface offers no Bgra8Unorm/Rgba8Unorm format (offered: {0})")]
    NoFormat(String),
    /// Device creation failed.
    #[error("could not create the GPU device: {0}")]
    Device(String),
}

impl GpuError {
    /// Errors that retrying will not fix.
    pub fn is_permanent(&self) -> bool {
        matches!(self, Self::NoPremultipliedAlpha(_) | Self::NoFormat(_))
    }
}

/// Outcome of one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameStatus {
    /// Presented.
    Presented,
    /// Nothing presented this time (timeout/occluded/validation); try again later.
    Skipped,
    /// The surface was reconfigured; render again.
    Reconfigured,
    /// The surface or device is gone; recreate the renderer (and window).
    Lost,
}

/// Renderer construction options.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOptions {
    /// Adapter preference.
    pub power_preference: PowerPreferenceSetting,
    /// `HMONITOR` the overlay covers (to pick the adapter driving it), 0 if unknown.
    pub monitor: isize,
    /// Enable wgpu/D3D12 validation (env `GAZE_GPU_DEBUG=1`).
    pub debug: bool,
    /// Screen pixels per accumulation texel.
    pub divisor: u32,
    /// Initial colormap.
    pub colormap: ColormapKind,
}

/// Adapter facts used for selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterCandidate {
    /// Device type.
    pub device_type: wgpu::DeviceType,
    /// One of its outputs is the overlay's monitor.
    pub drives_monitor: bool,
    /// Can present to the surface.
    pub supports_surface: bool,
}

/// Picks an adapter index. Software adapters only as a last resort. With `Auto` the adapter
/// driving the overlay's monitor wins (no cross-adapter copy in the compositor); with an
/// explicit preference the device type decides and driving the monitor breaks ties.
pub fn choose_adapter(cands: &[AdapterCandidate], pref: PowerPreferenceSetting) -> Option<usize> {
    let type_rank = |t: wgpu::DeviceType| -> u32 {
        use wgpu::DeviceType as T;
        match (pref, t) {
            (_, T::Cpu) => 9,
            (PowerPreferenceSetting::HighPerformance, T::DiscreteGpu) => 0,
            (PowerPreferenceSetting::HighPerformance, T::IntegratedGpu) => 1,
            (PowerPreferenceSetting::LowPower, T::IntegratedGpu) => 0,
            (PowerPreferenceSetting::LowPower, T::DiscreteGpu) => 1,
            (PowerPreferenceSetting::Auto, T::DiscreteGpu | T::IntegratedGpu) => 0,
            _ => 2,
        }
    };
    cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.supports_surface)
        .min_by_key(|(i, c)| {
            let t = type_rank(c.device_type);
            let m = u32::from(!c.drives_monitor);
            let key = match pref {
                // Software adapters still last even if they "drive" the monitor (they never do).
                PowerPreferenceSetting::Auto => (u32::from(t == 9), m, t),
                _ => (t, m, 0),
            };
            (key, *i)
        })
        .map(|(i, _)| i)
}

/// Picks the swapchain format: non-sRGB 8-bit (our colours are already display-encoded and
/// blending happens in that space, like the rest of the desktop).
pub fn choose_format(formats: &[wgpu::TextureFormat]) -> Option<wgpu::TextureFormat> {
    [wgpu::TextureFormat::Bgra8Unorm, wgpu::TextureFormat::Rgba8Unorm].into_iter().find(|f| formats.contains(f))
}

fn adapter_drives_monitor(adapter: &wgpu::Adapter, monitor: isize) -> bool {
    if monitor == 0 {
        return false;
    }
    // SAFETY: we only call read-only DXGI queries on the raw adapter while the guard is alive
    // and do not keep any reference past this function.
    let Some(hal) = (unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }) else { return false };
    let raw: &windows::Win32::Graphics::Dxgi::IDXGIAdapter3 = hal.raw_adapter();
    for i in 0..16 {
        // SAFETY: EnumOutputs/GetDesc are plain COM queries; an out-of-range index returns
        // DXGI_ERROR_NOT_FOUND.
        let Ok(output) = (unsafe { raw.EnumOutputs(i) }) else { break };
        // SAFETY: as above.
        if let Ok(desc) = unsafe { output.GetDesc() }
            && desc.Monitor.0 as isize == monitor
        {
            return true;
        }
    }
    false
}

/// Runs `f` inside validation, out-of-memory and internal error scopes and returns the first
/// error raised (validation first). Scopes are popped in reverse push order, as wgpu requires.
fn capture_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<wgpu::Error>) {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let out = f();
    let internal = block_on(internal.pop());
    let oom = block_on(oom.pop());
    let validation = block_on(validation.pop());
    (out, validation.or(oom).or(internal))
}

/// The renderer. Field order is drop order: GPU objects before the device, the surface
/// before the instance.
pub struct Renderer {
    scene: Scene,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    queue: wgpu::Queue,
    device: wgpu::Device,
    adapter: wgpu::Adapter,
    _instance: wgpu::Instance,
    lost: Arc<AtomicBool>,
    summary: String,
}

impl Renderer {
    /// Creates the instance, surface, adapter and device for `hwnd` and configures a
    /// premultiplied-alpha swapchain of `width x height`. Presents nothing.
    pub fn new(hwnd: isize, width: u32, height: u32, opts: GpuOptions) -> Result<Self, GpuError> {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::DX12;
        desc.flags = if opts.debug { wgpu::InstanceFlags::debugging() } else { wgpu::InstanceFlags::empty() };
        desc.backend_options.dx12.presentation_system = wgpu::Dx12SwapchainKind::DxgiFromVisual;
        // FXC (d3dcompiler_47.dll, always in System32) is the compiler `shader_tests` checks the
        // generated HLSL against. The default (`Auto`) would instead load any `dxcompiler.dll`
        // found on the DLL search path, an untested compiler whose version we do not control
        // (and whose load failure other than "not found" makes DX12 instance creation fail).
        desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
        let instance = wgpu::Instance::new(desc);

        let hwnd_nz = NonZeroIsize::new(hwnd).ok_or_else(|| GpuError::Surface("null window handle".into()))?;
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(wgpu::rwh::RawDisplayHandle::Windows(wgpu::rwh::WindowsDisplayHandle::new())),
            raw_window_handle: wgpu::rwh::RawWindowHandle::Win32(wgpu::rwh::Win32WindowHandle::new(hwnd_nz)),
        };
        // SAFETY: `hwnd` is a live window owned by the UI thread; the app destroys the renderer
        // (and thus the surface) before destroying the window.
        let surface = unsafe { instance.create_surface_unsafe(target) }.map_err(|e| GpuError::Surface(e.to_string()))?;

        let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::DX12));
        let cands: Vec<AdapterCandidate> = adapters
            .iter()
            .map(|a| {
                let info = a.get_info();
                let c = AdapterCandidate {
                    device_type: info.device_type,
                    drives_monitor: adapter_drives_monitor(a, opts.monitor),
                    supports_surface: a.is_surface_supported(&surface),
                };
                tracing::info!(
                    "GPU adapter: {} ({:?}, vendor {:#06x}, driver {} {}) surface={} drives_overlay_monitor={}",
                    info.name,
                    info.device_type,
                    info.vendor,
                    info.driver,
                    info.driver_info,
                    c.supports_surface,
                    c.drives_monitor
                );
                c
            })
            .collect();
        let idx = choose_adapter(&cands, opts.power_preference).ok_or(GpuError::NoAdapter)?;
        let adapter = adapters.into_iter().nth(idx).ok_or(GpuError::NoAdapter)?;
        let info = adapter.get_info();
        tracing::info!("using adapter: {} ({:?}, power_preference={})", info.name, info.device_type, opts.power_preference.name());

        let caps = surface.get_capabilities(&adapter);
        tracing::info!(
            "surface capabilities: formats={:?} present_modes={:?} alpha_modes={:?} usages={:?}",
            caps.formats,
            caps.present_modes,
            caps.alpha_modes,
            caps.usages
        );
        if !caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::PreMultiplied) {
            return Err(GpuError::NoPremultipliedAlpha(format!("{:?}", caps.alpha_modes)));
        }
        let format = choose_format(&caps.formats).ok_or_else(|| GpuError::NoFormat(format!("{:?}", caps.formats)))?;

        let limits = wgpu::Limits {
            max_texture_dimension_2d: adapter.limits().max_texture_dimension_2d,
            ..wgpu::Limits::default()
        };
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gaze-overlay"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| GpuError::Device(e.to_string()))?;

        let lost = Arc::new(AtomicBool::new(false));
        {
            let lost = lost.clone();
            device.set_device_lost_callback(move |reason, msg| {
                lost.store(true, Ordering::Release);
                tracing::error!("GPU device lost ({reason:?}): {msg}");
            });
        }
        // Must be installed before anything can raise a validation error: the default handler
        // panics.
        let error_count = Arc::new(AtomicU32::new(0));
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let n = error_count.fetch_add(1, Ordering::Relaxed);
            if n < 20 {
                tracing::error!("GPU error: {e}");
            } else if n == 20 {
                tracing::error!("GPU error: further errors suppressed");
            }
        }));

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: Default::default(),
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::PreMultiplied,
            view_formats: vec![],
        };
        // A failed `configure` is only reported to the error handler and leaves the surface
        // unconfigured; wgpu then *panics* in the first `get_current_texture` (no configured
        // device to report to). Capture the error here and fail construction instead.
        let ((), err) = capture_errors(&device, || surface.configure(&device, &config));
        if let Some(e) = err {
            return Err(GpuError::Surface(format!("swapchain configuration failed: {e}")));
        }
        tracing::info!(
            "surface configured: {}x{} {:?} alpha={:?} present={:?}",
            config.width,
            config.height,
            config.format,
            config.alpha_mode,
            config.present_mode
        );

        // Invalid pipelines would otherwise only be logged, leaving an overlay that silently
        // never draws anything.
        let (scene, err) = capture_errors(&device, || {
            Scene::new(
                &device,
                &queue,
                SceneSettings { format, width: config.width, height: config.height, divisor: opts.divisor, colormap: opts.colormap },
                crate::platform::gdi_text::rasterize,
            )
        });
        if let Some(e) = err {
            return Err(GpuError::Device(format!("GPU pipeline setup failed: {e}")));
        }
        if lost.load(Ordering::Acquire) {
            return Err(GpuError::Device("device lost during setup".into()));
        }
        let summary = format!("{} ({:?})", info.name, info.device_type);
        Ok(Self { scene, surface, config, queue, device, adapter, _instance: instance, lost, summary })
    }

    /// Adapter description for logs/tooltips.
    pub fn summary(&self) -> &str {
        &self.summary
    }

    /// True once the device was lost.
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Current surface size.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Resizes the swapchain and scene (clears the heat field).
    pub fn resize(&mut self, width: u32, height: u32, divisor: u32) {
        let (w, h) = (width.max(1), height.max(1));
        if (w, h) != (self.config.width, self.config.height) {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.device, &self.config);
        }
        self.scene.resize(&self.device, w, h, divisor);
    }

    /// Clears the heat field.
    pub fn clear_heat(&mut self) {
        self.scene.clear_heat();
    }

    /// Replaces the colormap.
    pub fn set_colormap(&self, kind: ColormapKind) {
        self.scene.set_colormap(&self.queue, kind);
    }

    /// Uploads a preview frame.
    pub fn set_preview(&mut self, img: &GrayImage) {
        self.scene.set_preview(&self.device, &self.queue, img);
    }

    /// Drops the preview texture.
    pub fn clear_preview(&mut self) {
        self.scene.clear_preview();
    }

    /// Preview texture size.
    pub fn preview_size(&self) -> Option<(u32, u32)> {
        self.scene.preview_size()
    }

    /// Text measurer for UI layout.
    pub fn text_measurer(&mut self) -> SceneText<'_> {
        self.scene.text_measurer(&self.device, &self.queue)
    }

    /// Renders and presents one frame.
    pub fn render(&mut self, frame: &FrameInput<'_>) -> FrameStatus {
        if self.is_lost() {
            return FrameStatus::Lost;
        }
        let (texture, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => (t, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => (t, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                self.submit_field_only(frame);
                return FrameStatus::Skipped;
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.submit_field_only(frame);
                self.surface.configure(&self.device, &self.config);
                return FrameStatus::Reconfigured;
            }
            wgpu::CurrentSurfaceTexture::Lost => return FrameStatus::Lost,
            wgpu::CurrentSurfaceTexture::Validation => {
                tracing::warn!("validation error acquiring the surface texture");
                self.submit_field_only(frame);
                return FrameStatus::Skipped;
            }
        };
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        self.scene.encode(&self.device, &self.queue, &mut encoder, &view, frame);
        self.queue.submit([encoder.finish()]);
        self.queue.present(texture);
        if suboptimal {
            self.surface.configure(&self.device, &self.config);
        }
        if self.is_lost() { FrameStatus::Lost } else { FrameStatus::Presented }
    }

    /// Applies the heat-field part of `frame` without presenting. The caller (the app) has
    /// already advanced its density bound by this frame's decay and dropped its pending splats
    /// whatever the outcome, so skipping the field update would lose those splats and leave the
    /// field undecayed, i.e. above the bound that decides whether the heatmap is drawn at all.
    fn submit_field_only(&mut self, frame: &FrameInput<'_>) {
        if frame.heat_update.is_none() {
            return;
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("heat only") });
        self.scene.encode_field(&self.queue, &mut encoder, frame);
        self.queue.submit([encoder.finish()]);
    }

    /// Presents a fully transparent frame.
    pub fn present_clear(&mut self) -> FrameStatus {
        self.render(&FrameInput::clear())
    }

    /// Lets wgpu reclaim finished resources without blocking.
    pub fn maintain(&self) {
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// The adapter in use.
    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::DeviceType as T;

    fn c(device_type: wgpu::DeviceType, drives_monitor: bool, supports_surface: bool) -> AdapterCandidate {
        AdapterCandidate { device_type, drives_monitor, supports_surface }
    }

    #[test]
    fn adapter_choice() {
        use PowerPreferenceSetting as P;
        // Hybrid laptop: iGPU drives the panel, dGPU listed first.
        let hybrid = [c(T::DiscreteGpu, false, true), c(T::IntegratedGpu, true, true), c(T::Cpu, false, true)];
        assert_eq!(choose_adapter(&hybrid, P::Auto), Some(1));
        assert_eq!(choose_adapter(&hybrid, P::HighPerformance), Some(0));
        assert_eq!(choose_adapter(&hybrid, P::LowPower), Some(1));
        // Desktop: dGPU drives the monitor.
        let desktop = [c(T::DiscreteGpu, true, true), c(T::Cpu, false, true)];
        for p in [P::Auto, P::HighPerformance, P::LowPower] {
            assert_eq!(choose_adapter(&desktop, p), Some(0), "{p:?}");
        }
        // Unknown monitor: first hardware adapter.
        let unknown = [c(T::Cpu, false, true), c(T::IntegratedGpu, false, true), c(T::DiscreteGpu, false, true)];
        assert_eq!(choose_adapter(&unknown, P::Auto), Some(1));
        assert_eq!(choose_adapter(&unknown, P::HighPerformance), Some(2));
        // Surface support is a hard requirement; software only as last resort.
        assert_eq!(choose_adapter(&[c(T::DiscreteGpu, true, false), c(T::Cpu, false, true)], P::Auto), Some(1));
        assert_eq!(choose_adapter(&[c(T::DiscreteGpu, true, false)], P::Auto), None);
        assert_eq!(choose_adapter(&[], P::Auto), None);
    }

    #[test]
    fn format_choice() {
        use wgpu::TextureFormat as F;
        assert_eq!(choose_format(&[F::Bgra8UnormSrgb, F::Bgra8Unorm, F::Rgba8Unorm]), Some(F::Bgra8Unorm));
        assert_eq!(choose_format(&[F::Rgba8UnormSrgb, F::Rgba8Unorm]), Some(F::Rgba8Unorm));
        assert_eq!(choose_format(&[F::Bgra8UnormSrgb, F::Rgba16Float]), None);
    }

    #[test]
    fn permanent_errors() {
        assert!(GpuError::NoPremultipliedAlpha("[Opaque]".into()).is_permanent());
        assert!(!GpuError::NoAdapter.is_permanent());
        assert!(GpuError::NoPremultipliedAlpha("x".into()).to_string().contains("premultiplied"));
    }
}
