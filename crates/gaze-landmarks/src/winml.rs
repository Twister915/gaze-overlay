//! Thin wrapper over `Windows.AI.MachineLearning`: one model, one session, one binding, and
//! persistent input/output tensors that are written and read in place every frame.

use std::path::Path;

use tracing::{debug, info, warn};
use windows::AI::MachineLearning::{
    LearningModel, LearningModelBinding, LearningModelDevice, LearningModelDeviceKind, LearningModelSession,
    LearningModelSessionOptions, TensorFeatureDescriptor, TensorFloat,
};
use windows::Foundation::IMemoryBufferReference;
use windows::Win32::System::Com::{CO_MTA_USAGE_COOKIE, CoDecrementMTAUsage, CoIncrementMTAUsage};
use windows::Win32::System::WinRT::IMemoryBufferByteAccess;
use windows::Win32::System::WinRT::ML::{ILearningModelSessionOptionsNative, ILearningModelSessionOptionsNative1};
use windows::core::{HSTRING, Interface};

use crate::error::{LandmarkError, platform};

/// Which Windows ML device to run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DevicePreference {
    /// CPU first (the overlaid game owns the GPU); DirectX if a CPU session cannot be created.
    #[default]
    Auto,
    /// `LearningModelDeviceKind::DirectX` (default adapter) only.
    Gpu,
    /// `LearningModelDeviceKind::Cpu` only.
    Cpu,
}

/// The device a session actually runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveDevice {
    /// CPU execution provider.
    Cpu,
    /// DirectML on the default adapter.
    Gpu,
}

impl ActiveDevice {
    fn label(self) -> &'static str {
        match self {
            ActiveDevice::Cpu => "Cpu",
            ActiveDevice::Gpu => "DirectX",
        }
    }
}

/// `CoIncrementMTAUsage` guard: lets any thread (even one that never initialised COM) use the
/// agile Windows ML objects through the implicit MTA.
struct MtaUsage(CO_MTA_USAGE_COOKIE);

// SAFETY: the cookie is an opaque token; CoDecrementMTAUsage may be called from any thread.
unsafe impl Send for MtaUsage {}
// SAFETY: no operations are exposed through `&self`.
unsafe impl Sync for MtaUsage {}

impl MtaUsage {
    fn acquire() -> Result<Self, LandmarkError> {
        // SAFETY: no preconditions; the cookie is released exactly once in Drop.
        let cookie = unsafe { CoIncrementMTAUsage() }.map_err(platform("CoIncrementMTAUsage"))?;
        Ok(Self(cookie))
    }
}

impl Drop for MtaUsage {
    fn drop(&mut self) {
        // SAFETY: the cookie came from CoIncrementMTAUsage and is released once.
        if let Err(e) = unsafe { CoDecrementMTAUsage(self.0) } {
            warn!("CoDecrementMTAUsage failed: {e}");
        }
    }
}

/// Shape of a model tensor (dimensions, -1 for free dimensions).
pub(crate) fn tensor_shape(model: &LearningModel, input: bool, name: &str) -> Result<Option<Vec<i64>>, LandmarkError> {
    let features = if input { model.InputFeatures() } else { model.OutputFeatures() }.map_err(platform("reading model features"))?;
    for i in 0..features.Size().map_err(platform("reading model features"))? {
        let d = features.GetAt(i).map_err(platform("reading model features"))?;
        if d.Name().map_err(platform("reading model features"))? == name {
            let td: TensorFeatureDescriptor = d
                .cast()
                .map_err(|_| LandmarkError::UnexpectedModel(format!("feature {name} is not a tensor")))?;
            let s = td.Shape().map_err(platform("reading tensor shape"))?;
            let mut v = Vec::new();
            for k in 0..s.Size().map_err(platform("reading tensor shape"))? {
                v.push(s.GetAt(k).map_err(platform("reading tensor shape"))?);
            }
            return Ok(Some(v));
        }
    }
    Ok(None)
}

/// Closes an `IMemoryBufferReference` on drop.
struct CloseReference(IMemoryBufferReference);
impl Drop for CloseReference {
    fn drop(&mut self) {
        let _ = self.0.Close();
    }
}

/// Runs `f` on the tensor's backing store as `&mut [f32]` (exactly `len` elements).
fn with_tensor_data<R>(tensor: &TensorFloat, len: usize, f: impl FnOnce(&mut [f32]) -> R) -> Result<R, LandmarkError> {
    let reference = CloseReference(tensor.CreateReference().map_err(platform("TensorFloat::CreateReference"))?);
    let access: IMemoryBufferByteAccess = reference.0.cast().map_err(platform("IMemoryBufferByteAccess"))?;
    let mut data: *mut u8 = std::ptr::null_mut();
    let mut capacity = 0u32;
    // SAFETY: valid out-pointers; the buffer stays valid until `reference` is closed, which
    // happens after `f` returns (the guard is dropped at the end of this function).
    unsafe { access.GetBuffer(&mut data, &mut capacity) }.map_err(platform("IMemoryBufferByteAccess::GetBuffer"))?;
    let bytes = len * std::mem::size_of::<f32>();
    if data.is_null() || (capacity as usize) < bytes || !(data as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        return Err(LandmarkError::Platform {
            what: "tensor buffer",
            message: format!("unusable buffer ({capacity} bytes at {data:p}, need {bytes} aligned to 4)"),
        });
    }
    // SAFETY: checked non-null, f32-aligned and at least `len` floats long; the memory is owned by
    // the tensor, which outlives this call, and no other Rust reference to it exists (the session
    // only touches it inside `Evaluate`, which cannot run concurrently: `Session` methods take
    // `&mut self`).
    let slice = unsafe { std::slice::from_raw_parts_mut(data.cast::<f32>(), len) };
    Ok(f(slice))
}

struct Output {
    tensor: TensorFloat,
    len: usize,
}

/// A loaded model with persistent, pre-bound tensors.
pub(crate) struct Session {
    // Field order matters for drop: WinRT objects first, the MTA usage cookie last.
    session: LearningModelSession,
    binding: LearningModelBinding,
    input: TensorFloat,
    input_len: usize,
    outputs: Vec<Output>,
    correlation: HSTRING,
    device: ActiveDevice,
    _mta: MtaUsage,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session").field("device", &self.device).field("input_len", &self.input_len).finish_non_exhaustive()
    }
}

impl Session {
    /// Loads `path`, creates a session on the preferred device and binds an input tensor of
    /// `input_shape` plus output tensors of the given shapes.
    pub(crate) fn open(
        path: &Path,
        preference: DevicePreference,
        cpu_threads: u32,
        input: (&str, &[i64]),
        outputs: &[(&str, &[i64])],
    ) -> Result<Self, LandmarkError> {
        let bytes = std::fs::read(path)
            .map_err(|e| LandmarkError::ModelMissing { path: path.to_path_buf(), reason: e.to_string() })?;
        if let Some(reason) = crate::onnx_prep::inbox_incompatibility(&bytes) {
            return Err(LandmarkError::ModelNeedsPreparation { path: path.to_path_buf(), reason });
        }
        drop(bytes);
        let mta = MtaUsage::acquire()?;
        let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let wide: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(absolute.as_os_str()).collect();
        let model = LearningModel::LoadFromFilePath(&HSTRING::from_wide(&wide))
            .map_err(|e| LandmarkError::ModelLoad { path: path.to_path_buf(), message: e.message() })?;

        // Signature check before creating a session (cheap, and gives a clear error).
        let check = |is_input: bool, name: &str, want: &[i64]| -> Result<(), LandmarkError> {
            match tensor_shape(&model, is_input, name)? {
                None => Err(LandmarkError::UnexpectedModel(format!(
                    "no {} named {name:?}",
                    if is_input { "input" } else { "output" }
                ))),
                Some(s) if s.len() == want.len() && s.iter().zip(want).all(|(&a, &b)| a == b || a < 0) => Ok(()),
                Some(s) => Err(LandmarkError::UnexpectedModel(format!("{name} has shape {s:?}, expected {want:?}"))),
            }
        };
        check(true, input.0, input.1)?;
        for (name, shape) in outputs {
            check(false, name, shape)?;
        }

        let order: &[ActiveDevice] = match preference {
            DevicePreference::Auto => &[ActiveDevice::Cpu, ActiveDevice::Gpu],
            DevicePreference::Cpu => &[ActiveDevice::Cpu],
            DevicePreference::Gpu => &[ActiveDevice::Gpu],
        };
        let mut last_err = None;
        let mut created = None;
        for &dev in order {
            match Self::create_session(&model, dev, cpu_threads) {
                Ok(s) => {
                    created = Some((s, dev));
                    break;
                }
                Err(LandmarkError::ModelNeedsPreparation { reason, .. }) => {
                    return Err(LandmarkError::ModelNeedsPreparation { path: path.to_path_buf(), reason });
                }
                Err(e) => {
                    warn!("Windows ML {} session failed: {e}", dev.label());
                    last_err = Some(e);
                }
            }
        }
        let Some((session, device)) = created else {
            return Err(last_err.unwrap_or(LandmarkError::DeviceUnavailable { device: "none", message: "no device".into() }));
        };

        let binding = LearningModelBinding::CreateFromSession(&session).map_err(platform("LearningModelBinding::CreateFromSession"))?;
        let input_len = input.1.iter().product::<i64>() as usize;
        let zeros = vec![0.0f32; input_len];
        let input_tensor =
            TensorFloat::CreateFromShapeArrayAndDataArray(input.1, &zeros).map_err(platform("TensorFloat::CreateFromShapeArrayAndDataArray"))?;
        binding.Bind(&HSTRING::from(input.0), &input_tensor).map_err(platform("binding the input tensor"))?;
        let mut outs = Vec::new();
        for (name, shape) in outputs {
            let len = shape.iter().product::<i64>() as usize;
            let t = TensorFloat::CreateFromShapeArrayAndDataArray(shape, &vec![0.0f32; len])
                .map_err(platform("TensorFloat::CreateFromShapeArrayAndDataArray"))?;
            binding.Bind(&HSTRING::from(*name), &t).map_err(platform("binding an output tensor"))?;
            outs.push(Output { tensor: t, len });
        }
        info!(?device, path = %path.display(), "landmark model ready");
        Ok(Self {
            session,
            binding,
            input: input_tensor,
            input_len,
            outputs: outs,
            correlation: HSTRING::from("gaze-landmarks"),
            device,
            _mta: mta,
        })
    }

    fn create_session(model: &LearningModel, dev: ActiveDevice, cpu_threads: u32) -> Result<LearningModelSession, LandmarkError> {
        let kind = match dev {
            ActiveDevice::Cpu => LearningModelDeviceKind::Cpu,
            ActiveDevice::Gpu => LearningModelDeviceKind::DirectX,
        };
        let device = LearningModelDevice::Create(kind)
            .map_err(|e| LandmarkError::DeviceUnavailable { device: dev.label(), message: e.message() })?;
        let options = LearningModelSessionOptions::new().map_err(platform("LearningModelSessionOptions"))?;
        if dev == ActiveDevice::Cpu && cpu_threads > 0 {
            // Keep ONNX Runtime's CPU thread pool small and non-spinning: a busy-waiting pool
            // would steal cores from the game being overlaid.
            match options.cast::<ILearningModelSessionOptionsNative>() {
                // SAFETY: plain setter on a live COM object.
                Ok(native) => {
                    if let Err(e) = unsafe { native.SetIntraOpNumThreadsOverride(cpu_threads) } {
                        warn!("SetIntraOpNumThreadsOverride({cpu_threads}) failed: {e}");
                    }
                }
                Err(e) => debug!("ILearningModelSessionOptionsNative unavailable: {e}"),
            }
            match options.cast::<ILearningModelSessionOptionsNative1>() {
                // SAFETY: plain setter on a live COM object (0 = spinning off).
                Ok(native) => {
                    if let Err(e) = unsafe { native.SetIntraOpThreadSpinning(0) } {
                        warn!("SetIntraOpThreadSpinning(false) failed: {e}");
                    }
                }
                Err(e) => debug!("ILearningModelSessionOptionsNative1 unavailable: {e}"),
            }
        }
        LearningModelSession::CreateFromModelOnDeviceWithSessionOptions(model, &device, &options).map_err(|e| {
            let message = e.message();
            if message.contains("IR version") || message.contains("opset") || message.contains("model_path must not be empty") {
                LandmarkError::ModelNeedsPreparation { path: Default::default(), reason: message }
            } else {
                LandmarkError::DeviceUnavailable { device: dev.label(), message }
            }
        })
    }

    pub(crate) fn device(&self) -> ActiveDevice {
        self.device
    }

    /// Fills the input tensor in place.
    ///
    /// No re-bind is needed: Windows ML re-reads a bound CPU tensor on every `Evaluate`, on the
    /// CPU and on the DirectX device alike (verified by the `rewrites_the_input_in_place` test,
    /// which alternates inputs without re-binding).
    pub(crate) fn write_input(&mut self, f: impl FnOnce(&mut [f32])) -> Result<(), LandmarkError> {
        with_tensor_data(&self.input, self.input_len, f)
    }

    /// Runs the model synchronously.
    pub(crate) fn evaluate(&mut self) -> Result<(), LandmarkError> {
        let r = self.session.Evaluate(&self.binding, &self.correlation).map_err(|e| LandmarkError::Evaluation(e.message()))?;
        if !r.Succeeded().unwrap_or(false) {
            let status = r.ErrorStatus().unwrap_or(0);
            return Err(LandmarkError::Evaluation(format!("ErrorStatus {status:#010x}")));
        }
        Ok(())
    }

    /// Reads output `index` (in the order given to [`Session::open`]) in place. Takes `&mut self`
    /// like the other tensor accessors: [`with_tensor_data`] forms a `&mut [f32]` over the
    /// tensor's memory, which must not coexist with another view of it.
    pub(crate) fn read_output<R>(&mut self, index: usize, f: impl FnOnce(&[f32]) -> R) -> Result<R, LandmarkError> {
        let o = &self.outputs[index];
        with_tensor_data(&o.tensor, o.len, |s| f(s))
    }
}
