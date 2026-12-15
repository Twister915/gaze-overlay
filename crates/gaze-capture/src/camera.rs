//! Webcam capture through the Media Foundation source reader, on a dedicated thread with a
//! latest-frame-wins handoff.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use gaze_types::GrayImage;
use tracing::{debug, info, warn};
use windows::Win32::Media::MediaFoundation::{
    IMF2DBuffer2, IMFActivate, IMFAttributes, IMFMediaBuffer, IMFMediaSource, IMFMediaType, IMFSample,
    IMFSourceReader, MF_E_NO_MORE_TYPES, MF_LOW_LATENCY, MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_RATE,
    MF_MT_FRAME_SIZE, MF_MT_GEOMETRIC_APERTURE, MF_MT_MAJOR_TYPE, MF_MT_MINIMUM_DISPLAY_APERTURE, MF_MT_SUBTYPE, MF_SOURCE_READER_ALL_STREAMS,
    MF_SOURCE_READER_CURRENT_TYPE_INDEX, MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING,
    MF_SOURCE_READER_FIRST_VIDEO_STREAM, MF_SOURCE_READER_FLAG, MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ENDOFSTREAM,
    MF_SOURCE_READERF_ERROR, MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED, MF_SOURCE_READERF_STREAMTICK,
    MF2DBuffer_LockFlags_Read, MFCreateAttributes, MFCreateMediaType, MFCreateSourceReaderFromMediaSource,
    MFGetStrideForBitmapInfoHeader, MFMediaType_Video,
};
use windows::core::Interface;

use crate::clock::{TimestampMapper, backdate, clock_epoch, seconds_since_epoch};
use crate::com::{ComApartment, MfRuntime};
use crate::convert::{ChromaPlanes, LumaLayout, PlaneLayout, chroma_size, luma_into, nv12_chroma_into, nv12_uv_plane, packed422_chroma_into};
use crate::device::{CameraDevice, DeviceSelector, enumerate, select_device};
use crate::error::{CaptureError, ConvertError, win_err};
use crate::format::{CapturePreference, NativeFormat, VideoSubtype, output_candidates, rank_formats};

/// `MF_SOURCE_READER_FIRST_VIDEO_STREAM` as the DWORD stream index the reader expects.
const VIDEO_STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
/// `MF_SOURCE_READER_ALL_STREAMS` as a DWORD.
const ALL_STREAMS: u32 = MF_SOURCE_READER_ALL_STREAMS.0 as u32;
/// `MF_SOURCE_READER_CURRENT_TYPE_INDEX` as a DWORD.
const CURRENT_TYPE: u32 = MF_SOURCE_READER_CURRENT_TYPE_INDEX.0 as u32;

/// How many ranked native formats to try before giving up on the preferred plan.
const MAX_FORMAT_ATTEMPTS: usize = 8;
/// Consecutive frames that fail to convert before the stream is declared unsupported.
const MAX_CONVERSION_FAILURES: u32 = 30;
/// Samples without a frame (stream ticks / gaps) tolerated while waiting for the first frame.
const MAX_EMPTY_READS_BEFORE_FIRST_FRAME: u32 = 200;
/// How long `Drop` waits for the capture thread to release the device.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(3);

/// What to open. `Default` = first camera, [`CapturePreference::default`], 10 s open timeout.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraRequest {
    /// Which camera.
    pub device: DeviceSelector,
    /// Which format to aim for.
    pub preference: CapturePreference,
    /// How long [`Camera::open`] waits for the device to start and deliver its first frame
    /// (some webcams need 1-3 s for auto-exposure before the first frame).
    pub open_timeout: Duration,
    /// Also deliver the colour planes ([`Frame::chroma`]) where the output format has them
    /// (NV12/NV21, YUY2/UYVY). Off by default: luma-only capture pays nothing for it.
    pub capture_chroma: bool,
}

impl Default for CameraRequest {
    fn default() -> Self {
        Self {
            device: DeviceSelector::First,
            preference: CapturePreference::default(),
            open_timeout: Duration::from_secs(10),
            capture_chroma: false,
        }
    }
}

/// The format actually negotiated with the camera, as verified after configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptureFormat {
    /// Width of delivered frames in pixels.
    pub width: u32,
    /// Height of delivered frames in pixels.
    pub height: u32,
    /// Nominal frame-rate numerator (0 if the device did not say).
    pub fps_num: u32,
    /// Nominal frame-rate denominator (0 if the device did not say).
    pub fps_den: u32,
    /// What the camera sends (e.g. MJPG).
    pub native_subtype: VideoSubtype,
    /// What the source reader hands us after decoding / conversion (e.g. NV12).
    pub output_subtype: VideoSubtype,
}

impl CaptureFormat {
    /// Nominal frames per second (0 if unknown). Low light can make cameras deliver fewer.
    pub fn fps(&self) -> f64 {
        if self.fps_den == 0 { 0.0 } else { self.fps_num as f64 / self.fps_den as f64 }
    }
}

impl std::fmt::Display for CaptureFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}x{} @ {:.2} fps, camera sends {}, reader delivers {}",
            self.width,
            self.height,
            self.fps(),
            self.native_subtype,
            self.output_subtype
        )
    }
}

/// Description of an opened camera.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraInfo {
    /// The device that was opened.
    pub device: CameraDevice,
    /// The negotiated format.
    pub format: CaptureFormat,
    /// Every native format the camera offered (for logs / diagnostics).
    pub native_formats: Vec<NativeFormat>,
    /// `true` if the preferred format could not be used (e.g. another app was already streaming
    /// the camera in a different format) and the camera's current format was kept instead.
    pub used_current_format: bool,
}

/// One captured frame.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Luminance, full capture resolution, not mirrored.
    pub image: GrayImage,
    /// Capture time in seconds since [`crate::clock_epoch`] (see [`Frame::captured_at`]).
    pub timestamp: f64,
    /// Capture time on the `Instant` clock: the device sample time mapped onto QPC so that the
    /// least-delayed frame equals its arrival time (removes delivery jitter; still includes the
    /// camera's fixed pipeline latency). Equals `arrived_at` when the device gives no usable time.
    pub captured_at: Instant,
    /// When `ReadSample` returned this frame on the capture thread.
    pub arrived_at: Instant,
    /// Raw device sample time in 100 ns units (arbitrary epoch), if available.
    pub device_time_hns: Option<i64>,
    /// 1-based count of frames delivered by the camera since open.
    pub sequence: u64,
    /// Frames that arrived and were discarded (overwritten unread) since the previous
    /// [`Camera::next_frame`] / [`Camera::try_frame`] call returned a frame.
    pub dropped: u64,
    /// Colour planes at 4:2:0 resolution, same visible area as `image`. Only when
    /// [`CameraRequest::capture_chroma`] is set and the output format carries chroma: NV12/NV21
    /// (de-interleaved UV plane) and YUY2/UYVY (row pairs averaged). `None` for RGB/L8/I420/YV12
    /// outputs, an odd display-aperture offset, or a frame whose chroma could not be read.
    pub chroma: Option<ChromaPlanes>,
}

// ---------------------------------------------------------------------------------------------
// Shared state between the capture thread and the handles.

#[derive(Default)]
struct SlotState {
    latest: Option<Frame>,
    dropped: u64,
    terminal: Option<CaptureError>,
    finished: bool,
    spare: Option<Vec<u8>>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<SlotState>,
    cond: Condvar,
    stop: AtomicBool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, SlotState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        let _guard = self.lock();
        self.cond.notify_all();
    }

    /// Stores `frame` as the latest; returns a buffer to reuse (from a replaced frame or one
    /// handed back by the consumer).
    fn publish(&self, frame: Frame) -> Option<Vec<u8>> {
        let mut st = self.lock();
        let reclaimed = match st.latest.replace(frame) {
            Some(old) => {
                st.dropped += 1;
                Some(old.image.data)
            }
            None => st.spare.take(),
        };
        drop(st);
        self.cond.notify_all();
        reclaimed
    }

    fn fail(&self, e: CaptureError) {
        let mut st = self.lock();
        st.terminal = Some(e);
        drop(st);
        self.cond.notify_all();
    }

    fn finish(&self) {
        let mut st = self.lock();
        st.finished = true;
        drop(st);
        self.cond.notify_all();
    }

    fn take(&self, st: &mut SlotState) -> Option<Frame> {
        st.latest.take().map(|mut f| {
            f.dropped = std::mem::take(&mut st.dropped);
            f
        })
    }
}

/// Cloneable handle that stops a [`Camera`] from any thread.
///
/// `stop()` returns immediately: threads blocked in [`Camera::next_frame`] wake up with
/// [`CaptureError::Stopped`], and the capture thread releases the device after its current
/// `ReadSample` returns (normally within one frame interval). `Send + Sync`.
#[derive(Clone)]
pub struct StopHandle(Arc<Shared>);

impl StopHandle {
    /// Requests the capture to stop. Idempotent.
    pub fn stop(&self) {
        self.0.request_stop();
    }
}

impl std::fmt::Debug for StopHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StopHandle").field("stopped", &self.0.stop_requested()).finish()
    }
}

/// An open webcam delivering luminance frames.
///
/// A dedicated thread ("gaze-capture") owns every Media Foundation object (COM MTA), reads
/// frames with synchronous `IMFSourceReader::ReadSample` as fast as the camera delivers them,
/// converts each to [`GrayImage`] and stores it in a one-slot mailbox. Consumers take the newest
/// frame; older unread frames are dropped, never queued.
///
/// `Camera` is `Send + Sync`: it can be moved to the integrator's worker thread or shared by
/// reference. Dropping it stops the capture thread and waits (up to 3 s) for it to release the
/// device, so the camera light goes off before `drop` returns. A `Camera` can never be dropped
/// while one of its own `&self` methods is running on another thread (borrow rules); to unblock
/// another thread that is waiting in [`Camera::next_frame`], use a [`StopHandle`].
///
/// Error handling: once the stream fails (device lost, in use, ...) the error is sticky — every
/// later call returns it. Drop the camera and open a new one after a pause if
/// [`CaptureError::is_retryable`] says so.
pub struct Camera {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    info: CameraInfo,
}

impl std::fmt::Debug for Camera {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Camera").field("info", &self.info).finish_non_exhaustive()
    }
}

impl Camera {
    /// Opens a camera, negotiates the format and waits for the first frame (bounded by
    /// `request.open_timeout`). On success the first frame is already available.
    ///
    /// Blocking; call it on the capture/worker thread, not a UI thread.
    pub fn open(request: &CameraRequest) -> Result<Camera, CaptureError> {
        let _ = clock_epoch(); // pin the timestamp epoch before any frame exists
        let shared = Arc::new(Shared::default());
        let (tx, rx) = mpsc::sync_channel(1);
        let worker = {
            let shared = Arc::clone(&shared);
            let request = request.clone();
            thread::Builder::new()
                .name("gaze-capture".into())
                .spawn(move || worker_main(request, shared, tx))
                .map_err(|e| CaptureError::Internal(format!("failed to spawn the capture thread: {e}")))?
        };
        match rx.recv_timeout(request.open_timeout) {
            Ok(Ok(info)) => {
                info!(device = %info.device, format = %info.format, "camera opened");
                Ok(Camera { shared, worker: Some(worker), info })
            }
            Ok(Err(e)) => {
                let _ = worker.join();
                Err(e)
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // The thread finishes opening (or fails) in the background, sees the stop flag
                // and releases the device; it is detached here so we never block longer.
                shared.request_stop();
                Err(CaptureError::Timeout { what: "the camera to open and deliver a first frame", after: request.open_timeout })
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let _ = worker.join();
                Err(CaptureError::Internal("capture thread exited without reporting".into()))
            }
        }
    }

    /// Opens the first camera with default preferences.
    pub fn open_default() -> Result<Camera, CaptureError> {
        Self::open(&CameraRequest::default())
    }

    /// Device and negotiated format (as of open; frames carry their own dimensions in case the
    /// camera changes format mid-stream).
    pub fn info(&self) -> &CameraInfo {
        &self.info
    }

    /// Waits up to `timeout` for a frame newer than the last one returned, and returns it.
    ///
    /// Errors: [`CaptureError::Timeout`] if no new frame arrived in time (the stream may simply
    /// be slow; after several seconds of timeouts, reopen), the sticky stream error, or
    /// [`CaptureError::Stopped`].
    pub fn next_frame(&self, timeout: Duration) -> Result<Frame, CaptureError> {
        // `None`: the deadline is not representable (e.g. `Duration::MAX`), so wait without one.
        // (`Instant + Duration` would panic on overflow.)
        let deadline = Instant::now().checked_add(timeout);
        let mut st = self.shared.lock();
        loop {
            if self.shared.stop_requested() {
                return Err(CaptureError::Stopped);
            }
            if let Some(f) = self.shared.take(&mut st) {
                return Ok(f);
            }
            if let Some(e) = &st.terminal {
                return Err(e.clone());
            }
            if st.finished {
                return Err(CaptureError::Stopped);
            }
            st = match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(CaptureError::Timeout { what: "a camera frame", after: timeout });
                    }
                    self.shared.cond.wait_timeout(st, deadline - now).unwrap_or_else(PoisonError::into_inner).0
                }
                None => self.shared.cond.wait(st).unwrap_or_else(PoisonError::into_inner),
            };
        }
    }

    /// Non-blocking: the newest unread frame, `Ok(None)` if none arrived since the last call.
    pub fn try_frame(&self) -> Result<Option<Frame>, CaptureError> {
        if self.shared.stop_requested() {
            return Err(CaptureError::Stopped);
        }
        let mut st = self.shared.lock();
        if let Some(f) = self.shared.take(&mut st) {
            return Ok(Some(f));
        }
        match &st.terminal {
            Some(e) => Err(e.clone()),
            None if st.finished => Err(CaptureError::Stopped),
            None => Ok(None),
        }
    }

    /// Optionally hands a finished frame's pixel buffer back so the capture thread can reuse the
    /// allocation instead of allocating a new one per frame.
    pub fn recycle(&self, image: GrayImage) {
        let mut st = self.shared.lock();
        if st.spare.is_none() {
            st.spare = Some(image.data);
        }
    }

    /// A handle that can stop this camera from another thread.
    pub fn stop_handle(&self) -> StopHandle {
        StopHandle(Arc::clone(&self.shared))
    }
}

impl Drop for Camera {
    fn drop(&mut self) {
        self.shared.request_stop();
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        let mut st = self.shared.lock();
        while !st.finished {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            st = self.shared.cond.wait_timeout(st, deadline - now).unwrap_or_else(PoisonError::into_inner).0;
        }
        let finished = st.finished;
        drop(st);
        match self.worker.take() {
            Some(handle) if finished => {
                let _ = handle.join();
                debug!("camera released");
            }
            Some(_) => warn!(
                "capture thread did not stop within {SHUTDOWN_WAIT:?} (ReadSample blocked); detaching it, \
                 it releases the camera when the read returns"
            ),
            None => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Capture thread.

/// Marks the capture thread finished when dropped — also while a panic unwinds out of the
/// capture code (after the MF objects were released by unwinding), so consumers get a terminal
/// error instead of timing out forever and `Drop` does not wait for a thread that is gone.
struct FinishOnExit<'a>(&'a Shared);

impl Drop for FinishOnExit<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.fail(CaptureError::Internal("the capture thread panicked".into()));
        }
        self.0.finish();
    }
}

fn worker_main(
    request: CameraRequest,
    shared: Arc<Shared>,
    ready: mpsc::SyncSender<Result<CameraInfo, CaptureError>>,
) {
    let _finish = FinishOnExit(&shared);
    let mut ready = Some(ready);
    if let Err(e) = worker_body(&request, &shared, &mut ready) {
        match ready.take() {
            Some(tx) => {
                let _ = tx.send(Err(e));
            }
            None => {
                if !matches!(e, CaptureError::Stopped) {
                    warn!("camera capture ended: {e}");
                }
                shared.fail(e);
            }
        }
    }
}

fn worker_body(
    request: &CameraRequest,
    shared: &Shared,
    ready: &mut Option<mpsc::SyncSender<Result<CameraInfo, CaptureError>>>,
) -> Result<(), CaptureError> {
    // Declared first so they are dropped last, after every MF object.
    let _com = ComApartment::init_mta()?;
    let _mf = MfRuntime::start()?;
    let mut spare = Vec::new();
    let (session, info, first) = open_session(request, shared, &mut spare)?;
    if let Some(v) = shared.publish(first) {
        spare = v;
    }
    if let Some(tx) = ready.take() {
        let _ = tx.send(Ok(info));
    }
    session.run(shared, spare)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Plan {
    /// Choose the best native format for the preference.
    Preferred,
    /// Keep whatever native format the device currently has (works when another app is
    /// already streaming it in shared mode).
    KeepCurrent,
}

fn open_session(
    request: &CameraRequest,
    shared: &Shared,
    spare: &mut Vec<u8>,
) -> Result<(Session, CameraInfo, Frame), CaptureError> {
    let (device, activate) = find_device(&request.device)?;
    info!("opening camera {device}");
    match Session::start(&device, &activate, request, Plan::Preferred, shared, spare) {
        Ok(v) => Ok(v),
        // Another app streaming the camera in shared mode can make a different format fail in
        // several ways (in use, invalid request, start failure); keeping the device's current
        // format is cheap to try. Not retried: access denied, missing device, stop, timeout.
        Err(
            e @ (CaptureError::DeviceInUse { .. }
            | CaptureError::UnsupportedFormat(_)
            | CaptureError::DeviceLost { .. }
            | CaptureError::Windows { .. }),
        ) => {
            warn!("could not stream {device} in the preferred format ({e}); retrying with its current format");
            drop(activate);
            if shared.stop_requested() {
                return Err(CaptureError::Stopped);
            }
            // Fresh activation object for the same device.
            let (device, activate) = find_device(&DeviceSelector::SymbolicLink(device.symbolic_link.clone()))
                .or_else(|_| find_device(&request.device))?;
            Session::start(&device, &activate, request, Plan::KeepCurrent, shared, spare)
        }
        Err(e) => Err(e),
    }
}

fn find_device(selector: &DeviceSelector) -> Result<(CameraDevice, IMFActivate), CaptureError> {
    let devices = enumerate()?;
    let list: Vec<CameraDevice> = devices.iter().map(|(d, _)| d.clone()).collect();
    let idx = select_device(&list, selector)?;
    devices
        .into_iter()
        .nth(idx)
        .ok_or_else(|| CaptureError::Internal("device index out of range".into()))
}

/// The activated media source; shut down when dropped.
struct DeviceSource {
    source: IMFMediaSource,
    activate: IMFActivate,
}

impl Drop for DeviceSource {
    fn drop(&mut self) {
        // SAFETY: plain COM calls on live objects owned by this struct. Shutdown stops the device
        // (camera light off); a second Shutdown after the reader already did it just returns
        // MF_E_SHUTDOWN. ShutdownObject releases the activation's internal reference.
        unsafe {
            let _ = self.source.Shutdown();
            let _ = self.activate.ShutdownObject();
        }
    }
}

/// The output format we read from, after verification.
#[derive(Debug, Clone, Copy)]
struct OutputFormat {
    subtype: VideoSubtype,
    layout: LumaLayout,
    /// Visible size (the frames we deliver): the display aperture if the type has one.
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    default_stride: Option<i32>,
    /// Size of the buffer's pixel grid (`MF_MT_FRAME_SIZE`); larger than the visible size when a
    /// decoder pads to whole macroblocks (e.g. 1920x1088 for 1080p).
    coded_width: u32,
    coded_height: u32,
    /// Top-left pixel of the visible area inside the coded frame.
    crop_x: u32,
    crop_y: u32,
}

/// The visible area of a frame (`MFVideoArea` with integer offsets), validated against the
/// coded frame size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Aperture {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl Aperture {
    /// Parses a serialized `MFVideoArea` (`MFOffset` x, `MFOffset` y, `SIZE`; 16 bytes). Returns
    /// `None` unless it is non-empty and lies inside `frame_w x frame_h`. Fractional offsets are
    /// ignored (they are sub-pixel).
    fn parse(blob: &[u8], frame_w: u32, frame_h: u32) -> Option<Self> {
        let [_, _, xl, xh, _, _, yl, yh, w0, w1, w2, w3, h0, h1, h2, h3] = *blob else { return None };
        let x = u32::try_from(i16::from_le_bytes([xl, xh])).ok()?;
        let y = u32::try_from(i16::from_le_bytes([yl, yh])).ok()?;
        let width = u32::try_from(i32::from_le_bytes([w0, w1, w2, w3])).ok()?;
        let height = u32::try_from(i32::from_le_bytes([h0, h1, h2, h3])).ok()?;
        let fits = |o: u32, len: u32, max: u32| len > 0 && o.checked_add(len).is_some_and(|end| end <= max);
        (fits(x, width, frame_w) && fits(y, height, frame_h)).then_some(Self { x, y, width, height })
    }
}

/// Moves `plane` (the coded frame's top-left pixel) to the visible area's top-left pixel.
fn visible_plane(plane: PlaneLayout, f: &OutputFormat) -> Result<PlaneLayout, ConvertError> {
    if f.crop_x == 0 && f.crop_y == 0 {
        return Ok(plane);
    }
    let bad = ConvertError::InvalidOffset { offset: plane.offset, stride: plane.stride };
    let bytes_per_pixel = f.layout.row_bytes(1).unwrap_or(1);
    let dx = isize::try_from(f.crop_x as usize * bytes_per_pixel).map_err(|_| bad.clone())?;
    let dy = isize::try_from(f.crop_y).ok().and_then(|y| y.checked_mul(plane.stride)).ok_or(bad.clone())?;
    let offset = isize::try_from(plane.offset)
        .ok()
        .and_then(|o| o.checked_add(dy))
        .and_then(|o| o.checked_add(dx))
        .and_then(|o| usize::try_from(o).ok())
        .ok_or(bad)?;
    Ok(PlaneLayout { offset, stride: plane.stride })
}

struct Session {
    // Field order matters: the reader is released before the device source is shut down.
    reader: IMFSourceReader,
    _device: Option<DeviceSource>,
    out: OutputFormat,
    mapper: TimestampMapper,
    sequence: u64,
    conversion_failures: u32,
    /// [`CameraRequest::capture_chroma`].
    chroma: bool,
    /// Chroma frames that could not be read (logged on the first and every 100th).
    chroma_failures: u64,
}

/// The visible area's chroma from a locked buffer. `coded` locates the coded frame's top-left
/// pixel (before the aperture crop). `Ok(None)` for formats without usable chroma.
fn chroma_from(f: &OutputFormat, bytes: &[u8], coded: PlaneLayout) -> Result<Option<ChromaPlanes>, ConvertError> {
    let (mut u, mut v) = (Vec::new(), Vec::new());
    match (f.subtype, f.layout) {
        (VideoSubtype::Nv12 | VideoSubtype::Nv21, LumaLayout::Planar8) => {
            let uv = nv12_uv_plane(coded, f.coded_height, f.crop_x, f.crop_y)?;
            nv12_chroma_into(bytes, f.width, f.height, uv, f.subtype == VideoSubtype::Nv21, &mut u, &mut v)?;
        }
        (_, LumaLayout::Yuyv | LumaLayout::Uyvy) => {
            packed422_chroma_into(f.layout, bytes, f.width, f.height, visible_plane(coded, f)?, &mut u, &mut v)?;
        }
        _ => return Ok(None),
    }
    let (cw, ch) = chroma_size(f.width, f.height);
    Ok(Some(ChromaPlanes { u: GrayImage { width: cw, height: ch, data: u }, v: GrayImage { width: cw, height: ch, data: v } }))
}

impl Session {
    /// Activates the device, configures the reader and reads the first frame.
    fn start(
        device: &CameraDevice,
        activate: &IMFActivate,
        request: &CameraRequest,
        plan: Plan,
        shared: &Shared,
        spare: &mut Vec<u8>,
    ) -> Result<(Session, CameraInfo, Frame), CaptureError> {
        // SAFETY: activates the device source; the result is owned (and shut down) by DeviceSource.
        let source: IMFMediaSource = unsafe { activate.ActivateObject() }.map_err(win_err("activating the camera"))?;
        let device_source = DeviceSource { source, activate: activate.clone() };
        let attrs = reader_attributes()?;
        // SAFETY: both interfaces are live; the reader AddRefs the source.
        let reader = unsafe { MFCreateSourceReaderFromMediaSource(&device_source.source, &attrs) }
            .map_err(win_err("creating the source reader"))?;
        Self::start_with_reader(reader, Some(device_source), device, request, plan, shared, spare)
    }

    /// Configures an existing reader and reads the first frame. `device_source` (if any) is shut
    /// down when the session ends. Separate from `start` so tests can drive a file-based reader.
    fn start_with_reader(
        reader: IMFSourceReader,
        device_source: Option<DeviceSource>,
        device: &CameraDevice,
        request: &CameraRequest,
        plan: Plan,
        shared: &Shared,
        spare: &mut Vec<u8>,
    ) -> Result<(Session, CameraInfo, Frame), CaptureError> {
        let opened = Instant::now();
        // SAFETY: stream-selection calls with the documented special stream indices.
        unsafe {
            reader.SetStreamSelection(ALL_STREAMS, false).map_err(win_err("deselecting streams"))?;
            reader.SetStreamSelection(VIDEO_STREAM, true).map_err(win_err("selecting the video stream"))?;
        }

        let natives = native_types(&reader)?;
        if natives.is_empty() {
            return Err(CaptureError::UnsupportedFormat("the camera reports no video formats".into()));
        }
        for (nf, _) in &natives {
            debug!("native format {}: {nf}", nf.index);
        }
        let (chosen, out) = configure(&reader, &natives, plan, &request.preference)?;
        // Report what the device is really sending now (best effort).
        let native_now = current_native(&reader).unwrap_or(chosen);
        info!(
            "camera format: native {native_now}, output {} {}x{} (stride {:?}), plan {plan:?}",
            out.subtype, out.width, out.height, out.default_stride
        );

        let info = CameraInfo {
            device: device.clone(),
            format: CaptureFormat {
                width: out.width,
                height: out.height,
                fps_num: if out.fps_den != 0 { out.fps_num } else { native_now.fps_num },
                fps_den: if out.fps_den != 0 { out.fps_den } else { native_now.fps_den },
                native_subtype: native_now.subtype,
                output_subtype: out.subtype,
            },
            native_formats: natives.iter().map(|(n, _)| *n).collect(),
            used_current_format: plan == Plan::KeepCurrent,
        };

        let mut session = Session {
            reader,
            _device: device_source,
            out,
            mapper: TimestampMapper::default(),
            sequence: 0,
            conversion_failures: 0,
            chroma: request.capture_chroma,
            chroma_failures: 0,
        };

        // The first ReadSample starts the device; failures to start show up here.
        let mut empty_reads = 0;
        let first = loop {
            if shared.stop_requested() {
                return Err(CaptureError::Stopped);
            }
            if let Some(f) = session.read_frame(spare)? {
                break f;
            }
            empty_reads += 1;
            if empty_reads > MAX_EMPTY_READS_BEFORE_FIRST_FRAME {
                return Err(CaptureError::Timeout { what: "the first camera frame", after: opened.elapsed() });
            }
        };
        info!("first frame after {:?}", opened.elapsed());
        Ok((session, info, first))
    }

    /// Reads frames until stopped or the stream fails. Consumes (and so releases) the session.
    fn run(mut self, shared: &Shared, mut spare: Vec<u8>) -> Result<(), CaptureError> {
        loop {
            if shared.stop_requested() {
                return Ok(());
            }
            if let Some(frame) = self.read_frame(&mut spare)?
                && let Some(v) = shared.publish(frame)
            {
                spare = v;
            }
        }
    }

    /// One synchronous `ReadSample`. `Ok(None)` for stream ticks, gaps and frames that failed to
    /// convert (bounded by [`MAX_CONVERSION_FAILURES`]).
    fn read_frame(&mut self, buf: &mut Vec<u8>) -> Result<Option<Frame>, CaptureError> {
        let mut stream_index = 0u32;
        let mut flags = 0u32;
        let mut timestamp = 0i64;
        let mut sample: Option<IMFSample> = None;
        // SAFETY: synchronous-mode ReadSample; all out-pointers reference locals that outlive the call.
        let result = unsafe {
            self.reader.ReadSample(
                VIDEO_STREAM,
                0,
                Some(&mut stream_index),
                Some(&mut flags),
                Some(&mut timestamp),
                Some(&mut sample),
            )
        };
        let arrived_at = Instant::now();
        result.map_err(|e| mid_stream(win_err("reading a frame")(e)))?;

        let has = |f: MF_SOURCE_READER_FLAG| flags & f.0 as u32 != 0;
        if has(MF_SOURCE_READERF_ERROR) {
            return Err(CaptureError::DeviceLost {
                context: "reading a frame",
                hresult: None,
                message: "the source reader reported a stream error".into(),
            });
        }
        if has(MF_SOURCE_READERF_ENDOFSTREAM) {
            return Err(CaptureError::DeviceLost {
                context: "reading a frame",
                hresult: None,
                message: "the camera ended the stream".into(),
            });
        }
        if has(MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED) || has(MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
            self.refresh_output()?;
        }
        let Some(sample) = sample else {
            if has(MF_SOURCE_READERF_STREAMTICK) {
                debug!("stream tick (gap) at {timestamp}");
            }
            return Ok(None);
        };

        self.sequence += 1;
        let chroma = match self.sample_to_luma(&sample, buf) {
            Ok(c) => c,
            Err(e) => {
                self.conversion_failures += 1;
                if self.conversion_failures == 1 || self.conversion_failures.is_multiple_of(10) {
                    warn!("frame {} could not be converted ({e}); skipping", self.sequence);
                }
                if self.conversion_failures >= MAX_CONVERSION_FAILURES {
                    return Err(CaptureError::UnsupportedFormat(format!(
                        "{} consecutive frames failed to convert from {}: {e}",
                        self.conversion_failures, self.out.subtype
                    )));
                }
                return Ok(None);
            }
        };
        self.conversion_failures = 0;

        let arrival_s = seconds_since_epoch(arrived_at);
        let mapped = self.mapper.map(Some(timestamp), arrival_s);
        let captured_at = backdate(arrived_at, arrival_s - mapped);
        Ok(Some(Frame {
            image: GrayImage { width: self.out.width, height: self.out.height, data: std::mem::take(buf) },
            timestamp: seconds_since_epoch(captured_at),
            captured_at,
            arrived_at,
            device_time_hns: Some(timestamp),
            sequence: self.sequence,
            dropped: 0,
            chroma,
        }))
    }

    /// Re-reads the output type after a format-change flag; re-negotiates if it is no longer
    /// something we can read.
    fn refresh_output(&mut self) -> Result<(), CaptureError> {
        // SAFETY: plain getter on the live reader.
        let cur = unsafe { self.reader.GetCurrentMediaType(VIDEO_STREAM) }.map_err(win_err("reading the new format"))?;
        let t = type_info(&cur)?;
        if let Some(layout) = t.subtype.luma_layout() {
            self.out = t.output(layout);
        } else {
            let native = current_native(&self.reader).ok_or_else(|| {
                CaptureError::UnsupportedFormat(format!("camera switched to {} and no native format is readable", t.subtype))
            })?;
            self.out = set_output(&self.reader, &native)?;
        }
        info!("camera format changed: {} {}x{}", self.out.subtype, self.out.width, self.out.height);
        Ok(())
    }

    /// Luma into `out`; also the chroma planes when requested (a chroma problem only drops the
    /// chroma of this frame, never the frame).
    fn sample_to_luma(&mut self, sample: &IMFSample, out: &mut Vec<u8>) -> Result<Option<ChromaPlanes>, CaptureError> {
        let f = self.out;
        let want_chroma = self.chroma;
        let mut chroma_failures = self.chroma_failures;
        let mut chroma = |bytes: &[u8], coded: PlaneLayout| -> Option<ChromaPlanes> {
            if !want_chroma {
                return None;
            }
            match chroma_from(&f, bytes, coded) {
                Ok(c) => c,
                Err(e) => {
                    chroma_failures += 1;
                    if chroma_failures == 1 || chroma_failures.is_multiple_of(100) {
                        warn!("chroma of a {} frame could not be read ({e}); {chroma_failures} so far", f.subtype);
                    }
                    None
                }
            }
        };
        let result = self.sample_planes(sample, out, &mut chroma);
        self.chroma_failures = chroma_failures;
        result
    }

    fn sample_planes(
        &self,
        sample: &IMFSample,
        out: &mut Vec<u8>,
        chroma: &mut dyn FnMut(&[u8], PlaneLayout) -> Option<ChromaPlanes>,
    ) -> Result<Option<ChromaPlanes>, CaptureError> {
        let f = self.out;
        // SAFETY: returns an AddRef'd buffer (the sample's own buffer if it has exactly one).
        let buffer = unsafe { sample.ConvertToContiguousBuffer() }.map_err(win_err("getting the frame buffer"))?;

        // Preferred path: 2-D lock gives the real pitch and the buffer bounds.
        if let Ok(b2) = buffer.cast::<IMF2DBuffer2>() {
            let mut scan0: *mut u8 = std::ptr::null_mut();
            let mut pitch = 0i32;
            let mut start: *mut u8 = std::ptr::null_mut();
            let mut len = 0u32;
            // SAFETY: valid out-pointers; on success the buffer stays locked until the guard unlocks it.
            let locked =
                unsafe { b2.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut scan0, &mut pitch, &mut start, &mut len) };
            if locked.is_ok() {
                let _unlock = Unlock2D(&b2);
                if start.is_null() || (scan0 as usize) < (start as usize) {
                    return Err(ConvertError::InvalidOffset { offset: 0, stride: pitch as isize }.into());
                }
                let coded = PlaneLayout { offset: scan0 as usize - start as usize, stride: pitch as isize };
                let plane = visible_plane(coded, &f)?;
                // SAFETY: while locked, MF guarantees [start, start + len) is readable; `_unlock`
                // outlives every use of the slice.
                let bytes = unsafe { std::slice::from_raw_parts(start, len as usize) };
                luma_into(f.layout, bytes, f.width, f.height, plane, out)?;
                return Ok(chroma(bytes, coded));
            }
            debug!("Lock2DSize failed; falling back to a contiguous lock");
        }

        // Fallback: contiguous lock; the stride is the media type's default stride.
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut cur_len = 0u32;
        // SAFETY: valid out-pointers; unlocked by the guard.
        unsafe { buffer.Lock(&mut ptr, None, Some(&mut cur_len)) }.map_err(win_err("locking the frame buffer"))?;
        let _unlock = Unlock(&buffer);
        if ptr.is_null() {
            return Err(ConvertError::BufferTooSmall { needed: 1, actual: 0 }.into());
        }
        let stride = f.default_stride.map(|s| s as isize).unwrap_or_else(|| fallback_stride(&f));
        // The bottom-up offset depends on the coded (buffer) height, not the visible one.
        let coded = PlaneLayout::from_stride(stride, f.coded_height)
            .ok_or(ConvertError::InvalidDimensions { width: f.coded_width, height: f.coded_height })?;
        let plane = visible_plane(coded, &f)?;
        // SAFETY: while locked, [ptr, ptr + cur_len) holds the valid data; `_unlock` outlives the slice.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, cur_len as usize) };
        luma_into(f.layout, bytes, f.width, f.height, plane, out)?;
        Ok(chroma(bytes, coded))
    }
}

/// Mid-stream, unknown Windows errors are treated as a lost device so the integrator reopens.
fn mid_stream(e: CaptureError) -> CaptureError {
    match e {
        CaptureError::Windows { context, hresult, message } => {
            CaptureError::DeviceLost { context, hresult: Some(hresult), message }
        }
        other => other,
    }
}

struct Unlock2D<'a>(&'a IMF2DBuffer2);
impl Drop for Unlock2D<'_> {
    fn drop(&mut self) {
        // SAFETY: pairs the successful Lock2DSize on the same buffer.
        let _ = unsafe { self.0.Unlock2D() };
    }
}

struct Unlock<'a>(&'a IMFMediaBuffer);
impl Drop for Unlock<'_> {
    fn drop(&mut self) {
        // SAFETY: pairs the successful Lock on the same buffer.
        let _ = unsafe { self.0.Unlock() };
    }
}

/// Default stride when the media type lacks `MF_MT_DEFAULT_STRIDE`.
fn fallback_stride(f: &OutputFormat) -> isize {
    // SAFETY: pure computation in mfplat; no pointers besides the out-param handled by the wrapper.
    match unsafe { MFGetStrideForBitmapInfoHeader(f.subtype.code(), f.coded_width) } {
        Ok(s) if s != 0 => s as isize,
        _ => f.layout.row_bytes(f.coded_width).unwrap_or(0) as isize,
    }
}

/// Source-reader attributes: advanced video processing on (decoders + video processor so we can
/// ask for NV12/YUY2/RGB32 whatever the camera sends), low latency requested.
fn reader_attributes() -> Result<IMFAttributes, CaptureError> {
    let mut attrs: Option<IMFAttributes> = None;
    // SAFETY: valid out-pointer.
    unsafe { MFCreateAttributes(&mut attrs, 2) }.map_err(win_err("MFCreateAttributes"))?;
    let attrs = attrs.ok_or_else(|| CaptureError::Internal("MFCreateAttributes returned null".into()))?;
    // SAFETY: attribute setters with pointers to live static GUIDs.
    unsafe {
        attrs
            .SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1)
            .map_err(win_err("enabling video processing"))?;
        // Best effort: ask decoders not to buffer frames.
        if let Err(e) = attrs.SetUINT32(&MF_LOW_LATENCY, 1) {
            debug!("MF_LOW_LATENCY not set: {e}");
        }
    }
    Ok(attrs)
}

/// Fields of a video media type we care about.
#[derive(Debug, Clone, Copy)]
struct TypeInfo {
    subtype: VideoSubtype,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    stride: Option<i32>,
    /// Visible area, if the type declares one smaller than the frame (decoder padding).
    aperture: Option<Aperture>,
}

impl TypeInfo {
    fn output(&self, layout: LumaLayout) -> OutputFormat {
        // A packed 4:2:2 row can only be entered at a macropixel boundary (even x).
        let usable = |a: &Aperture| a.x % 2 == 0 || !matches!(layout, LumaLayout::Yuyv | LumaLayout::Uyvy);
        let visible = self.aperture.filter(usable).unwrap_or(Aperture {
            x: 0,
            y: 0,
            width: self.width,
            height: self.height,
        });
        OutputFormat {
            subtype: self.subtype,
            layout,
            width: visible.width,
            height: visible.height,
            fps_num: self.fps_num,
            fps_den: self.fps_den,
            default_stride: self.stride,
            coded_width: self.width,
            coded_height: self.height,
            crop_x: visible.x,
            crop_y: visible.y,
        }
    }

    fn native(&self, index: u32) -> NativeFormat {
        NativeFormat {
            index,
            subtype: self.subtype,
            width: self.width,
            height: self.height,
            fps_num: self.fps_num,
            fps_den: self.fps_den,
        }
    }
}

const fn hi32(v: u64) -> u32 {
    (v >> 32) as u32
}
const fn lo32(v: u64) -> u32 {
    v as u32
}
const fn pack(hi: u32, lo: u32) -> u64 {
    ((hi as u64) << 32) | lo as u64
}

fn type_info(mt: &IMFMediaType) -> Result<TypeInfo, CaptureError> {
    // SAFETY: attribute getters with pointers to live static GUIDs.
    unsafe {
        let subtype = mt.GetGUID(&MF_MT_SUBTYPE).map_err(win_err("reading MF_MT_SUBTYPE"))?;
        let size = mt.GetUINT64(&MF_MT_FRAME_SIZE).map_err(win_err("reading MF_MT_FRAME_SIZE"))?;
        let rate = mt.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or(0);
        // MF_MT_DEFAULT_STRIDE is stored as UINT32 but is a signed INT32.
        let stride = mt.GetUINT32(&MF_MT_DEFAULT_STRIDE).ok().map(|s| s as i32);
        let (width, height) = (hi32(size), lo32(size));
        // Display area, in the order of Microsoft's GetVideoDisplayArea helper (pan-scan is not
        // used for capture): decoders pad 1080 to 1088 rows and mark the valid rows this way.
        let aperture = [MF_MT_MINIMUM_DISPLAY_APERTURE, MF_MT_GEOMETRIC_APERTURE].iter().find_map(|key| {
            let mut blob = [0u8; 16];
            let mut len = 0u32;
            mt.GetBlob(key, &mut blob, Some(&mut len)).ok()?;
            Aperture::parse(blob.get(..len as usize)?, width, height)
        });
        Ok(TypeInfo {
            subtype: VideoSubtype::from_guid(&subtype),
            width,
            height,
            fps_num: hi32(rate),
            fps_den: lo32(rate),
            stride,
            aperture,
        })
    }
}

fn native_types(reader: &IMFSourceReader) -> Result<Vec<(NativeFormat, IMFMediaType)>, CaptureError> {
    let mut out = Vec::new();
    for index in 0..4096u32 {
        // SAFETY: plain getter; MF_E_NO_MORE_TYPES ends the enumeration.
        match unsafe { reader.GetNativeMediaType(VIDEO_STREAM, index) } {
            Ok(mt) => match type_info(&mt) {
                Ok(t) => out.push((t.native(index), mt)),
                Err(e) => debug!("skipping native type {index}: {e}"),
            },
            Err(e) if e.code() == MF_E_NO_MORE_TYPES => break,
            Err(e) => return Err(win_err("enumerating camera formats")(e)),
        }
    }
    Ok(out)
}

fn current_native(reader: &IMFSourceReader) -> Option<NativeFormat> {
    // SAFETY: plain getter with the documented "current type" index.
    let mt = unsafe { reader.GetNativeMediaType(VIDEO_STREAM, CURRENT_TYPE) }.ok()?;
    type_info(&mt).ok().map(|t| t.native(CURRENT_TYPE))
}

/// Selects the device format and a readable output format.
fn configure(
    reader: &IMFSourceReader,
    natives: &[(NativeFormat, IMFMediaType)],
    plan: Plan,
    pref: &CapturePreference,
) -> Result<(NativeFormat, OutputFormat), CaptureError> {
    match plan {
        Plan::KeepCurrent => {
            let native = current_native(reader).unwrap_or(natives[0].0);
            let out = set_output(reader, &native)?;
            Ok((native, out))
        }
        Plan::Preferred => {
            let formats: Vec<NativeFormat> = natives.iter().map(|(n, _)| *n).collect();
            let ranked = rank_formats(&formats, pref);
            if ranked.is_empty() {
                let list: Vec<String> = formats.iter().map(|f| f.to_string()).collect();
                return Err(CaptureError::UnsupportedFormat(format!("no usable format among {list:?}")));
            }
            let mut last_err = None;
            for &i in ranked.iter().take(MAX_FORMAT_ATTEMPTS) {
                let (native, mt) = &natives[i];
                // Step 1: put the device in this native format.
                // SAFETY: mt is a live media type obtained from this reader.
                if let Err(e) = unsafe { reader.SetCurrentMediaType(VIDEO_STREAM, None, mt) } {
                    warn!("camera rejected native format {native}: {e}");
                    last_err = Some(win_err("setting the camera format")(e));
                    continue;
                }
                // Step 2: ask the reader for something we can read (decoding if needed).
                match set_output(reader, native) {
                    Ok(out) => return Ok((*native, out)),
                    Err(e) => {
                        warn!("no readable output for {native}: {e}");
                        last_err = Some(e);
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| CaptureError::UnsupportedFormat("no format could be configured".into())))
        }
    }
}

/// Requests output subtypes in preference order and verifies what the reader reports.
fn set_output(reader: &IMFSourceReader, native: &NativeFormat) -> Result<OutputFormat, CaptureError> {
    let mut tried = Vec::new();
    for want in output_candidates(native.subtype) {
        if want != native.subtype {
            let Some(guid) = want.to_guid() else { continue };
            // SAFETY: creates and fills a fresh media type; pointers reference live statics/locals.
            let set = unsafe {
                let mt = MFCreateMediaType().map_err(win_err("MFCreateMediaType"))?;
                mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(win_err("building the output type"))?;
                mt.SetGUID(&MF_MT_SUBTYPE, &guid).map_err(win_err("building the output type"))?;
                // Same size and rate as the native format, so the processor never resizes or
                // converts frame rate.
                mt.SetUINT64(&MF_MT_FRAME_SIZE, pack(native.width, native.height))
                    .map_err(win_err("building the output type"))?;
                if native.fps_den != 0 {
                    mt.SetUINT64(&MF_MT_FRAME_RATE, pack(native.fps_num, native.fps_den))
                        .map_err(win_err("building the output type"))?;
                }
                reader.SetCurrentMediaType(VIDEO_STREAM, None, &mt)
            };
            if let Err(e) = set {
                debug!("reader cannot output {want} from {native}: {e}");
                tried.push(format!("{want}: {}", e.message()));
                continue;
            }
        }
        // Verify what we actually got.
        // SAFETY: plain getter on the live reader.
        let cur = unsafe { reader.GetCurrentMediaType(VIDEO_STREAM) }.map_err(win_err("reading the output format"))?;
        let t = type_info(&cur)?;
        match t.subtype.luma_layout() {
            Some(layout) if t.width > 0 && t.height > 0 => {
                if t.subtype != want || t.width != native.width || t.height != native.height {
                    info!("requested {want} {}x{}, reader delivers {} {}x{}", native.width, native.height, t.subtype, t.width, t.height);
                }
                return Ok(t.output(layout));
            }
            _ => tried.push(format!("{want}: reader reports unreadable {} {}x{}", t.subtype, t.width, t.height)),
        }
    }
    Err(CaptureError::UnsupportedFormat(format!("cannot get a readable output from {native}: {}", tried.join("; "))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing() {
        assert_eq!(pack(1920, 1080), (1920u64 << 32) | 1080);
        assert_eq!(hi32(pack(30000, 1001)), 30000);
        assert_eq!(lo32(pack(30000, 1001)), 1001);
    }

    #[test]
    fn stream_constants() {
        assert_eq!(VIDEO_STREAM, 0xFFFF_FFFC);
        assert_eq!(ALL_STREAMS, 0xFFFF_FFFE);
        assert_eq!(CURRENT_TYPE, 0xFFFF_FFFF);
    }

    fn area(x: i16, y: i16, w: i32, h: i32) -> Vec<u8> {
        let mut v = Vec::new();
        for part in [0u16.to_le_bytes(), x.to_le_bytes(), 0u16.to_le_bytes(), y.to_le_bytes()] {
            v.extend(part);
        }
        v.extend(w.to_le_bytes());
        v.extend(h.to_le_bytes());
        v
    }

    #[test]
    fn aperture_parsing() {
        assert_eq!(std::mem::size_of::<windows::Win32::Media::MediaFoundation::MFVideoArea>(), 16);
        let a = Aperture::parse(&area(0, 0, 1920, 1080), 1920, 1088);
        assert_eq!(a, Some(Aperture { x: 0, y: 0, width: 1920, height: 1080 }));
        assert_eq!(Aperture::parse(&area(2, 4, 10, 10), 12, 14), Some(Aperture { x: 2, y: 4, width: 10, height: 10 }));
        assert_eq!(Aperture::parse(&area(0, 0, 1920, 1090), 1920, 1088), None); // outside the frame
        assert_eq!(Aperture::parse(&area(-1, 0, 10, 10), 20, 20), None);
        assert_eq!(Aperture::parse(&area(0, 0, 0, 10), 20, 20), None);
        assert_eq!(Aperture::parse(&area(0, 0, -5, 10), 20, 20), None);
        assert_eq!(Aperture::parse(&area(0, 0, 10, 10)[..12], 20, 20), None);
    }

    fn out_format(layout: LumaLayout, aperture: Option<Aperture>, w: u32, h: u32) -> OutputFormat {
        TypeInfo { subtype: VideoSubtype::Nv12, width: w, height: h, fps_num: 30, fps_den: 1, stride: None, aperture }
            .output(layout)
    }

    #[test]
    fn display_aperture_crops_frames() {
        // 4x4 coded frame, visible 2x2 at (1, 2); pixel value = 10 * row + column.
        let coded: Vec<u8> = (0..4).flat_map(|y| (0..4).map(move |x| (10 * y + x) as u8)).collect();
        let f = out_format(LumaLayout::Planar8, Some(Aperture { x: 1, y: 2, width: 2, height: 2 }), 4, 4);
        assert_eq!((f.width, f.height, f.coded_width, f.coded_height), (2, 2, 4, 4));
        let mut out = Vec::new();
        let top_down = visible_plane(PlaneLayout { offset: 0, stride: 4 }, &f).unwrap();
        luma_into(f.layout, &coded, f.width, f.height, top_down, &mut out).unwrap();
        assert_eq!(out, vec![21, 22, 31, 32]);
        // Same image stored bottom-up: the coded top row is the last memory row.
        let bottom_up: Vec<u8> = coded.chunks(4).rev().flatten().copied().collect();
        let plane = visible_plane(PlaneLayout::from_stride(-4, f.coded_height).unwrap(), &f).unwrap();
        luma_into(f.layout, &bottom_up, f.width, f.height, plane, &mut out).unwrap();
        assert_eq!(out, vec![21, 22, 31, 32]);
        // Padding-only aperture (the common decoder case) is a plain height change.
        let f = out_format(LumaLayout::Planar8, Some(Aperture { x: 0, y: 0, width: 4, height: 3 }), 4, 4);
        let plane = visible_plane(PlaneLayout { offset: 0, stride: 4 }, &f).unwrap();
        luma_into(f.layout, &coded, f.width, f.height, plane, &mut out).unwrap();
        assert_eq!(out, (0..3).flat_map(|y| (0..4).map(move |x| (10 * y + x) as u8)).collect::<Vec<_>>());
        // Odd x cannot start a YUY2 macropixel: the whole frame is used instead.
        let f = out_format(LumaLayout::Yuyv, Some(Aperture { x: 1, y: 0, width: 2, height: 2 }), 4, 4);
        assert_eq!((f.width, f.height, f.crop_x), (4, 4, 0));
        // A crop that would start before the buffer is an error, not a wrap-around.
        let f = out_format(LumaLayout::Planar8, Some(Aperture { x: 0, y: 2, width: 4, height: 2 }), 4, 4);
        assert!(visible_plane(PlaneLayout { offset: 4, stride: -4 }, &f).is_err());
    }

    #[test]
    fn mid_stream_windows_errors_become_device_lost() {
        let e = mid_stream(CaptureError::Windows { context: "x", hresult: 0x8000_4005, message: "E_FAIL".into() });
        assert!(matches!(e, CaptureError::DeviceLost { hresult: Some(0x8000_4005), .. }));
        assert!(e.is_retryable());
        let e = mid_stream(CaptureError::AccessDenied { hresult: 0x8007_0005 });
        assert!(matches!(e, CaptureError::AccessDenied { .. }));
    }

    fn frame(seq: u64) -> Frame {
        let now = Instant::now();
        Frame {
            image: GrayImage::new(2, 2),
            timestamp: 0.0,
            captured_at: now,
            arrived_at: now,
            device_time_hns: None,
            sequence: seq,
            dropped: 0,
            chroma: None,
        }
    }

    #[test]
    fn chroma_follows_the_aperture_crop() {
        // Coded NV12 4x4 (stride 4) with UV pairs (U = 100 + 10r + x, V = 200 + 10r + x); visible
        // 2x2 at (2, 2) -> the chroma sample of UV row 1, pair 1.
        let mut bytes = vec![7u8; 16];
        for r in 0..2u8 {
            for x in 0..2u8 {
                bytes.extend([100 + 10 * r + x, 200 + 10 * r + x]);
            }
        }
        let f = out_format(LumaLayout::Planar8, Some(Aperture { x: 2, y: 2, width: 2, height: 2 }), 4, 4);
        let c = chroma_from(&f, &bytes, PlaneLayout { offset: 0, stride: 4 }).unwrap().unwrap();
        assert_eq!((c.u.width, c.u.height, c.u.data.clone(), c.v.data.clone()), (1, 1, vec![111], vec![211]));
        // Whole frame.
        let f = out_format(LumaLayout::Planar8, None, 4, 4);
        let c = chroma_from(&f, &bytes, PlaneLayout { offset: 0, stride: 4 }).unwrap().unwrap();
        assert_eq!(c.u.data, vec![100, 101, 110, 111]);
        // An odd crop offset cannot be honoured for chroma: an error (the frame keeps its luma).
        let f = out_format(LumaLayout::Planar8, Some(Aperture { x: 1, y: 0, width: 2, height: 2 }), 4, 4);
        assert!(chroma_from(&f, &bytes, PlaneLayout { offset: 0, stride: 4 }).is_err());
        // A buffer holding only the luma rows: an error, not a panic.
        let f = out_format(LumaLayout::Planar8, None, 4, 4);
        assert!(chroma_from(&f, &bytes[..16], PlaneLayout { offset: 0, stride: 4 }).is_err());
        // RGB outputs have no chroma to give.
        let f = TypeInfo { subtype: VideoSubtype::Rgb32, width: 2, height: 2, fps_num: 30, fps_den: 1, stride: None, aperture: None }
            .output(LumaLayout::Bgrx32);
        assert_eq!(chroma_from(&f, &[0; 16], PlaneLayout { offset: 0, stride: 8 }).unwrap(), None);
    }

    #[test]
    fn mailbox_reclaims_luma_buffers_of_frames_with_chroma() {
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        let mut f = frame(1);
        f.chroma = Some(ChromaPlanes { u: GrayImage::new(1, 1), v: GrayImage::new(1, 1) });
        assert!(shared.publish(f).is_none());
        assert_eq!(shared.publish(frame(2)).map(|v| v.len()), Some(4));
        assert_eq!(cam.try_frame().unwrap().unwrap().sequence, 2);
        shared.finish();
    }

    fn camera_without_device(shared: Arc<Shared>) -> Camera {
        Camera {
            shared,
            worker: None,
            info: CameraInfo {
                device: CameraDevice { index: 0, name: "test".into(), symbolic_link: String::new() },
                format: CaptureFormat {
                    width: 2,
                    height: 2,
                    fps_num: 30,
                    fps_den: 1,
                    native_subtype: VideoSubtype::Nv12,
                    output_subtype: VideoSubtype::Nv12,
                },
                native_formats: vec![],
                used_current_format: false,
            },
        }
    }

    #[test]
    fn mailbox_is_latest_frame_wins() {
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        assert!(shared.publish(frame(1)).is_none());
        let reclaimed = shared.publish(frame(2));
        assert_eq!(reclaimed.map(|v| v.len()), Some(4)); // frame 1's buffer comes back for reuse
        shared.publish(frame(3));
        let f = cam.try_frame().unwrap().unwrap();
        assert_eq!((f.sequence, f.dropped), (3, 2));
        assert!(cam.try_frame().unwrap().is_none());
        assert!(matches!(cam.next_frame(Duration::from_millis(20)), Err(CaptureError::Timeout { .. })));
        // Recycled buffer is handed to the next publish when nothing is replaced.
        cam.recycle(GrayImage::new(8, 8));
        assert_eq!(shared.publish(frame(4)).map(|v| v.len()), Some(64));
        shared.finish();
    }

    #[test]
    fn pending_frame_then_sticky_error() {
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        shared.publish(frame(1));
        shared.fail(CaptureError::DeviceLost { context: "t", hresult: None, message: "gone".into() });
        assert_eq!(cam.next_frame(Duration::ZERO).unwrap().sequence, 1);
        for _ in 0..2 {
            assert!(matches!(cam.next_frame(Duration::from_millis(5)), Err(CaptureError::DeviceLost { .. })));
        }
        shared.finish();
    }

    #[test]
    fn stop_handle_wakes_blocked_reader() {
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        let stop = cam.stop_handle();
        let t0 = Instant::now();
        let waiter = thread::spawn(move || {
            let r = cam.next_frame(Duration::from_secs(30));
            shared.finish(); // stands in for the capture thread so Drop returns at once
            r
        });
        thread::sleep(Duration::from_millis(50));
        stop.stop();
        let r = waiter.join().unwrap();
        assert!(matches!(r, Err(CaptureError::Stopped)), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn next_frame_accepts_unbounded_timeout() {
        // `Instant::now() + Duration::MAX` panics; an "infinite" wait must not.
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        shared.publish(frame(1));
        assert_eq!(cam.next_frame(Duration::MAX).unwrap().sequence, 1);
        let stop = cam.stop_handle();
        let waiter = thread::spawn(move || {
            let r = cam.next_frame(Duration::MAX);
            shared.finish();
            r
        });
        thread::sleep(Duration::from_millis(50));
        stop.stop();
        assert!(matches!(waiter.join().unwrap(), Err(CaptureError::Stopped)));
    }

    #[test]
    fn capture_thread_panic_is_reported_and_finishes() {
        let shared = Arc::new(Shared::default());
        let cam = camera_without_device(Arc::clone(&shared));
        let worker = {
            let shared = Arc::clone(&shared);
            thread::spawn(move || {
                let _finish = FinishOnExit(&shared);
                panic!("simulated capture-thread bug");
            })
        };
        assert!(worker.join().is_err());
        assert!(matches!(cam.next_frame(Duration::from_secs(5)), Err(CaptureError::Internal(_))));
        assert!(shared.lock().finished);
        // A normal exit only marks the thread finished.
        let shared = Shared::default();
        drop(FinishOnExit(&shared));
        let st = shared.lock();
        assert!(st.finished && st.terminal.is_none());
    }

    /// Writes `frames` NV12 frames of `w x h` as H.264 MP4 with the MF sink writer (software
    /// encoder). Frame `i`: luma `30 + 4i`, +20 in the right half, +40 in the bottom half.
    fn write_test_video(path: &std::path::Path, w: u32, h: u32, frames: u32) -> windows::core::Result<()> {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::Media::MediaFoundation::{
            IMFByteStream, MF_MT_AVG_BITRATE, MF_MT_INTERLACE_MODE, MF_MT_PIXEL_ASPECT_RATIO, MFCreateMemoryBuffer,
            MFCreateSample, MFCreateSinkWriterFromURL, MFVideoFormat_H264, MFVideoFormat_NV12,
            MFVideoInterlace_Progressive,
        };
        use windows::core::PCWSTR;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        // SAFETY: test-only MF calls with valid pointers; the locked buffer slice is used only
        // between Lock and Unlock.
        unsafe {
            let writer =
                MFCreateSinkWriterFromURL(PCWSTR(wide.as_ptr()), None::<&IMFByteStream>, None::<&IMFAttributes>)?;
            let video_type = |subtype| -> windows::core::Result<IMFMediaType> {
                let mt = MFCreateMediaType()?;
                mt.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
                mt.SetGUID(&MF_MT_SUBTYPE, subtype)?;
                mt.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
                mt.SetUINT64(&MF_MT_FRAME_SIZE, pack(w, h))?;
                mt.SetUINT64(&MF_MT_FRAME_RATE, pack(30, 1))?;
                mt.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pack(1, 1))?;
                Ok(mt)
            };
            let out = video_type(&MFVideoFormat_H264)?;
            out.SetUINT32(&MF_MT_AVG_BITRATE, 4_000_000)?;
            let stream = writer.AddStream(&out)?;
            writer.SetInputMediaType(stream, &video_type(&MFVideoFormat_NV12)?, None::<&IMFAttributes>)?;
            writer.BeginWriting()?;
            let (wu, hu) = (w as usize, h as usize);
            let len = wu * hu * 3 / 2;
            for i in 0..frames {
                let buf = MFCreateMemoryBuffer(len as u32)?;
                let mut p: *mut u8 = std::ptr::null_mut();
                buf.Lock(&mut p, None, None)?;
                let data = std::slice::from_raw_parts_mut(p, len);
                for y in 0..hu {
                    for x in 0..wu {
                        let v = 30 + 4 * i as usize + if x >= wu / 2 { 20 } else { 0 } + if y >= hu / 2 { 40 } else { 0 };
                        data[y * wu + x] = v as u8;
                    }
                }
                data[wu * hu..].fill(128);
                buf.Unlock()?;
                buf.SetCurrentLength(len as u32)?;
                let sample = MFCreateSample()?;
                sample.AddBuffer(&buf)?;
                sample.SetSampleTime(i as i64 * 333_333)?;
                sample.SetSampleDuration(333_333)?;
                writer.WriteSample(stream, &sample)?;
            }
            writer.Finalize()
        }
    }

    /// Drives the real source-reader code path (native-type enumeration, native + output type
    /// negotiation through a decoder, ReadSample flags, buffer locking, stride, end of stream)
    /// on a synthetic H.264 file instead of a camera. CPU-only; no device, no window.
    #[test]
    fn source_reader_pipeline_on_synthetic_h264_file() {
        synthetic_pipeline(320, 240, 30, false);
    }

    /// Same, with chroma requested: the encoded UV is a flat 128 (no colour).
    #[test]
    fn source_reader_pipeline_delivers_chroma_when_asked() {
        synthetic_pipeline(320, 180, 6, true);
    }

    /// 1080 is not a multiple of the decoder's 16-row macroblocks: the decoder pads its output
    /// (1088 rows for 1080p) and signals the visible area separately. Frames must still come out
    /// at the visible size, with the bottom quadrants in the right place.
    #[test]
    fn source_reader_pipeline_with_macroblock_padded_height() {
        synthetic_pipeline(320, 180, 12, false);
    }

    fn synthetic_pipeline(w: u32, h: u32, n: u32, chroma: bool) {
        use std::os::windows::ffi::OsStrExt;
        use windows::Win32::Media::MediaFoundation::MFCreateSourceReaderFromURL;
        use windows::core::PCWSTR;

        let _com = ComApartment::init_mta().unwrap();
        let _mf = MfRuntime::start().unwrap();
        let path = std::env::temp_dir().join(format!("gaze-capture-synth-{}-{w}x{h}-{chroma}.mp4", std::process::id()));
        if let Err(e) = write_test_video(&path, w, h, n) {
            let _ = std::fs::remove_file(&path);
            eprintln!("skipping: cannot encode H.264 on this system: {e}");
            return;
        }
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let attrs = reader_attributes().unwrap();
        // SAFETY: valid NUL-terminated path and live attributes.
        let reader = unsafe { MFCreateSourceReaderFromURL(PCWSTR(wide.as_ptr()), &attrs) }.unwrap();
        let device = CameraDevice { index: 0, name: "synthetic".into(), symbolic_link: String::new() };
        let shared = Shared::default();
        let mut spare = Vec::new();
        let (mut session, info, first) = Session::start_with_reader(
            reader,
            None,
            &device,
            &CameraRequest { capture_chroma: chroma, ..CameraRequest::default() },
            Plan::Preferred,
            &shared,
            &mut spare,
        )
        .unwrap();
        println!("negotiated: {}", info.format);
        assert_eq!(info.format.native_subtype, VideoSubtype::H264);
        assert_eq!(info.format.output_subtype, VideoSubtype::Nv12);
        assert_eq!((info.format.width, info.format.height), (w, h));
        assert_eq!(info.native_formats.len(), 1);

        let mut frames = vec![first];
        let end = loop {
            match session.read_frame(&mut spare) {
                Ok(Some(f)) => frames.push(f),
                Ok(None) => {}
                Err(e) => break e,
            }
        };
        assert!(matches!(end, CaptureError::DeviceLost { .. }), "expected end of stream, got {end:?}");
        assert_eq!(frames.len(), n as usize);

        let mut last_ts = f64::NEG_INFINITY;
        for f in &frames {
            assert_eq!((f.image.width, f.image.height), (w, h));
            match (&f.chroma, chroma) {
                (None, false) => {}
                (Some(c), true) => {
                    assert_eq!((c.u.width, c.u.height, c.v.width, c.v.height), (w / 2, h / 2, w / 2, h / 2));
                    let mean = |p: &GrayImage| p.data.iter().map(|&v| u32::from(v)).sum::<u32>() / p.data.len() as u32;
                    assert!(mean(&c.u).abs_diff(128) <= 3 && mean(&c.v).abs_diff(128) <= 3, "{} {}", mean(&c.u), mean(&c.v));
                }
                (c, _) => panic!("chroma requested: {chroma}, got {:?}", c.as_ref().map(|c| (c.u.width, c.u.height))),
            }
            assert!(f.timestamp > last_ts);
            last_ts = f.timestamp;
            // Index by sequence: the MP4 round trip gives the first two decoded frames the same
            // sample time 0 (an encoder/container quirk the timestamp mapper has to survive).
            let i = f.sequence as i32 - 1;
            // Mean of an 8x8 patch at each quadrant centre: orientation, stride and luma range.
            let patch = |cx: u32, cy: u32| {
                let mut s = 0u32;
                for y in cy - 4..cy + 4 {
                    for x in cx - 4..cx + 4 {
                        s += f.image.get(x, y).unwrap() as u32;
                    }
                }
                s as i32 / 64
            };
            let base = 30 + 4 * i;
            let (q_tl, q_tr, q_bl, q_br) = (patch(w / 4, h / 4), patch(3 * w / 4, h / 4), patch(w / 4, 3 * h / 4), patch(3 * w / 4, 3 * h / 4));
            for (got, want) in [(q_tl, base), (q_tr, base + 20), (q_bl, base + 40), (q_br, base + 60)] {
                assert!((got - want).abs() <= 3, "frame {i}: quadrants {q_tl} {q_tr} {q_bl} {q_br}, base {base}");
            }
        }
        drop(session);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn camera_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Camera>();
        assert_send_sync::<StopHandle>();
        assert_send_sync::<Frame>();
        assert_send_sync::<CaptureError>();
    }
}
