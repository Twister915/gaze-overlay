//! The encrypted body: a sequence of records (tag, length, value) and the messages built from
//! them (spec sections "Body" and "Messages").

use crate::geometry::Mat4;
use crate::wire::PacketType;

/// Record tags.
pub mod tag {
    pub const HELLO_INFO: u16 = 0x0001;
    pub const APP_VERSION: u16 = 0x0002;
    pub const DEVICE_MODEL: u16 = 0x0003;
    pub const OS_VERSION: u16 = 0x0004;
    pub const WELCOME_INFO: u16 = 0x0005;
    pub const BYE_INFO: u16 = 0x0006;
    pub const PHONE_CLOCK: u16 = 0x0010;
    pub const PC_CLOCK: u16 = 0x0011;
    pub const PC_STATUS: u16 = 0x0012;
    pub const FRAME_STATE: u16 = 0x0020;
    pub const FACE_POSE: u16 = 0x0021;
    pub const EYES: u16 = 0x0022;
    pub const BLENDSHAPES: u16 = 0x0023;
    pub const CAMERA: u16 = 0x0024;
    pub const LIGHT: u16 = 0x0025;
    pub const GRAVITY: u16 = 0x0026;
}

/// Longest string record value, in bytes of UTF-8.
pub const MAX_STRING: usize = 64;
/// Blendshape coefficients defined by version 1 (ARKit's 52), in [`BLENDSHAPE_NAMES`] order.
pub const BLENDSHAPE_COUNT: usize = 52;
/// Smallest datagram size either side must accept; also the version 1 sending limit.
pub const MIN_PEER_DATAGRAM: u16 = crate::wire::MAX_SEND_DATAGRAM as u16;

/// ARKit blendshape names (`ARFaceAnchor.BlendShapeLocation`), in wire order.
pub const BLENDSHAPE_NAMES: [&str; BLENDSHAPE_COUNT] = [
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

/// Index of a blendshape in [`BLENDSHAPE_NAMES`].
pub mod blendshape {
    pub const EYE_BLINK_LEFT: usize = 0;
    pub const EYE_LOOK_DOWN_LEFT: usize = 1;
    pub const EYE_LOOK_IN_LEFT: usize = 2;
    pub const EYE_LOOK_OUT_LEFT: usize = 3;
    pub const EYE_LOOK_UP_LEFT: usize = 4;
    pub const EYE_SQUINT_LEFT: usize = 5;
    pub const EYE_WIDE_LEFT: usize = 6;
    pub const EYE_BLINK_RIGHT: usize = 7;
    pub const EYE_LOOK_DOWN_RIGHT: usize = 8;
    pub const EYE_LOOK_IN_RIGHT: usize = 9;
    pub const EYE_LOOK_OUT_RIGHT: usize = 10;
    pub const EYE_LOOK_UP_RIGHT: usize = 11;
    pub const EYE_SQUINT_RIGHT: usize = 12;
    pub const EYE_WIDE_RIGHT: usize = 13;
}

/// HELLO_INFO capability bits.
pub mod capability {
    /// LIGHT records will be sent.
    pub const LIGHT: u32 = 1 << 0;
    /// GRAVITY records will be sent.
    pub const GRAVITY: u32 = 1 << 1;
    /// Reserved for a later version: the phone can send TrueDepth depth data.
    pub const DEPTH: u32 = 1 << 2;
    /// Reserved for a later version: the phone can send eye image crops.
    pub const EYE_CROPS: u32 = 1 << 3;
}

/// A body could not be decoded. The packet is dropped.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BodyError {
    #[error("record header or value runs past the end of the body")]
    Truncated,
    #[error("record tag 0 is not allowed")]
    ZeroTag,
    #[error("record 0x{0:04x} appears twice")]
    Duplicate(u16),
    #[error("required record 0x{0:04x} is missing")]
    Missing(u16),
    #[error("record 0x{0:04x} is shorter than its defined size")]
    Short(u16),
    #[error("record 0x{0:04x} holds a NaN or infinite number")]
    NonFinite(u16),
    #[error("record 0x{0:04x}: {1}")]
    Invalid(u16, &'static str),
    #[error("FACE_POSE, EYES and BLENDSHAPES must be present together")]
    FaceIncomplete,
    #[error("a body of type {0:?} cannot be decoded here")]
    WrongType(PacketType),
}

/// ARKit `worldAlignment` of the phone's session (HELLO_INFO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldAlignment(pub u8);
impl WorldAlignment {
    pub const GRAVITY: Self = Self(0);
    pub const GRAVITY_AND_HEADING: Self = Self(1);
    pub const CAMERA: Self = Self(2);
}

/// `ARCamera.TrackingState` (FRAME_STATE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CameraTracking(pub u8);
impl CameraTracking {
    pub const NOT_AVAILABLE: Self = Self(0);
    pub const LIMITED: Self = Self(1);
    pub const NORMAL: Self = Self(2);
}

/// `ARCamera.TrackingState.Reason` when limited (FRAME_STATE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrackingReason(pub u8);
impl TrackingReason {
    pub const NONE: Self = Self(0);
    pub const INITIALIZING: Self = Self(1);
    pub const RELOCALIZING: Self = Self(2);
    pub const EXCESSIVE_MOTION: Self = Self(3);
    pub const INSUFFICIENT_FEATURES: Self = Self(4);
    pub const OTHER: Self = Self(255);
}

/// What the PC is doing with the frames (PC_STATUS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcState(pub u8);
impl PcState {
    /// Connected, frames are received but not used right now.
    pub const CONNECTED: Self = Self(0);
    /// Frames drive the live gaze estimate.
    pub const LIVE: Self = Self(1);
    /// A calibration is collecting frames.
    pub const CALIBRATING: Self = Self(2);
}

/// Why a session ended (BYE_INFO).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByeReason(pub u8);
impl ByeReason {
    pub const UNSPECIFIED: Self = Self(0);
    pub const USER_STOPPED: Self = Self(1);
    pub const PC_STOPPED_LISTENING: Self = Self(2);
    pub const REPLACED: Self = Self(3);
    pub const UNPAIRED: Self = Self(4);
}

/// HELLO_INFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HelloInfo {
    pub min_version: u8,
    pub max_version: u8,
    /// Largest datagram the phone accepts (at least 1200).
    pub max_datagram: u16,
    pub capabilities: u32,
    /// Frames per second of the ARKit video format (0 = unknown).
    pub nominal_fps: u16,
    pub world_alignment: WorldAlignment,
}

/// PHONE_CLOCK: phone times are nanoseconds of the clock `ARFrame.timestamp` uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhoneClock {
    /// When this packet was sent (never 0).
    pub send_ns: u64,
    /// `pc_ns` of the newest WELCOME or STATUS received in this session; 0 if none yet.
    pub echo_pc_ns: u64,
    /// Phone time from receiving that packet to `send_ns`; 0 if none.
    pub echo_hold_ns: u64,
}

/// PC_CLOCK: PC times are nanoseconds of a PC monotonic clock with any origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcClock {
    /// When this packet was sent (never 0).
    pub pc_ns: u64,
    /// `send_ns` of the newest HELLO or FRAME accepted in this session.
    pub echo_phone_ns: u64,
    /// PC time from receiving that packet to `pc_ns`.
    pub echo_hold_ns: u64,
}

/// PC_STATUS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcStatus {
    pub state: PcState,
    /// FRAMEs accepted in this session (wraps).
    pub frames_received: u32,
    /// Counter of the newest FRAME accepted (0 if none).
    pub last_frame_counter: u64,
}

/// WELCOME_INFO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WelcomeInfo {
    /// Protocol version of the session (1).
    pub version: u8,
    /// Largest datagram the PC accepts (at least 1200).
    pub max_datagram: u16,
    /// The PC sends STATUS at least this often while the session lasts (100..=5000 ms).
    pub status_interval_ms: u16,
    /// The PC ends the session after this long without a FRAME (at least twice the status
    /// interval, at most 60000 ms).
    pub session_timeout_ms: u16,
    /// Optional data the PC asks for ([`capability`] bits; 0 in version 1).
    pub requested_features: u32,
}

/// FRAME_STATE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameState {
    /// `ARFrame.timestamp` in nanoseconds.
    pub capture_ns: u64,
    /// `ARFaceAnchor.isTracked`.
    pub face_tracked: bool,
    pub camera_tracking: CameraTracking,
    pub tracking_reason: TrackingReason,
}

/// FACE_POSE, EYES and BLENDSHAPES.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// Face anchor in ARKit camera space: `inverse(camera.transform) * anchor.transform`.
    pub pose: Mat4,
    /// `ARFaceAnchor.leftEyeTransform` (face space; the face's own left eye).
    pub left_eye: Mat4,
    /// `ARFaceAnchor.rightEyeTransform` (face space).
    pub right_eye: Mat4,
    /// `ARFaceAnchor.lookAtPoint` (face space).
    pub look_at: [f32; 3],
    /// The 52 coefficients in [`BLENDSHAPE_NAMES`] order, as sent (ARKit documents 0..1).
    pub blendshapes: [f32; BLENDSHAPE_COUNT],
}

impl Face {
    /// The face's left eye in camera space (`pose * left_eye`).
    pub fn left_eye_in_camera(&self) -> Mat4 {
        crate::geometry::mul(&self.pose, &self.left_eye)
    }

    /// The face's right eye in camera space (`pose * right_eye`).
    pub fn right_eye_in_camera(&self) -> Mat4 {
        crate::geometry::mul(&self.pose, &self.right_eye)
    }

    /// `look_at` in camera space (`pose * (look_at, 1)`).
    pub fn look_at_in_camera(&self) -> [f32; 3] {
        crate::geometry::transform_point(&self.pose, self.look_at)
    }
}

/// CAMERA.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    /// `ARCamera.intrinsics`, column-major (fx, 0, 0, 0, fy, 0, px, py, 1), pixels.
    pub intrinsics: [f32; 9],
    /// `ARCamera.imageResolution`, pixels.
    pub image_width: u32,
    pub image_height: u32,
    /// `ARCamera.exposureDuration`, seconds.
    pub exposure_duration_s: f32,
    /// `ARCamera.exposureOffset`.
    pub exposure_offset: f32,
    /// `ARCamera.transform` (camera in world space). Diagnostic only: depends on the session's
    /// world alignment; not needed for gaze.
    pub world_transform: Mat4,
}

/// LIGHT (`ARDirectionalLightEstimate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Light {
    /// Lumens.
    pub ambient_intensity: f32,
    /// Kelvin.
    pub ambient_color_temperature: f32,
    pub primary_direction: [f32; 3],
    /// Lumens.
    pub primary_intensity: f32,
}

/// HELLO body.
#[derive(Debug, Clone, PartialEq)]
pub struct Hello {
    pub info: HelloInfo,
    pub clock: PhoneClock,
    pub app_version: Option<String>,
    pub device_model: Option<String>,
    pub os_version: Option<String>,
}

/// WELCOME body.
#[derive(Debug, Clone, PartialEq)]
pub struct Welcome {
    pub info: WelcomeInfo,
    pub clock: PcClock,
    pub status: PcStatus,
    pub app_version: Option<String>,
}

/// STATUS body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Status {
    pub clock: PcClock,
    pub status: PcStatus,
}

/// BYE body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bye {
    pub reason: ByeReason,
}

/// FRAME body.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub clock: PhoneClock,
    pub state: FrameState,
    /// `None` when ARKit has no face anchor.
    pub face: Option<Face>,
    pub camera: Camera,
    pub light: Option<Light>,
    /// Gravity in ARKit camera space, in g (about 1.0 long); `None` when not available.
    pub gravity: Option<[f32; 3]>,
}

/// Any body.
#[derive(Debug, Clone, PartialEq)]
pub enum Body {
    Hello(Hello),
    Welcome(Welcome),
    Status(Status),
    Bye(Bye),
    Frame(Box<Frame>),
}

impl Body {
    /// The packet type this body travels in.
    pub fn packet_type(&self) -> PacketType {
        match self {
            Body::Hello(_) => PacketType::Hello,
            Body::Welcome(_) => PacketType::Welcome,
            Body::Status(_) => PacketType::Status,
            Body::Bye(_) => PacketType::Bye,
            Body::Frame(_) => PacketType::Frame,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Encoding

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn record(&mut self, tag: u16, value: impl FnOnce(&mut Vec<u8>)) {
        self.buf.extend_from_slice(&tag.to_le_bytes());
        let len_at = self.buf.len();
        self.buf.extend_from_slice(&[0, 0]);
        let start = self.buf.len();
        value(&mut self.buf);
        // Only a caller-supplied string can be this long; receivers reject strings over 64
        // bytes anyway, so cutting it keeps the body well-formed without a panic.
        if self.buf.len() - start > usize::from(u16::MAX) {
            self.buf.truncate(start + usize::from(u16::MAX));
        }
        let len = (self.buf.len() - start) as u16;
        self.buf[len_at..len_at + 2].copy_from_slice(&len.to_le_bytes());
    }

    fn string(&mut self, tag: u16, s: &Option<String>) {
        if let Some(s) = s {
            self.record(tag, |b| b.extend_from_slice(s.as_bytes()));
        }
    }
}

fn put_f32s(b: &mut Vec<u8>, values: &[f32]) {
    for v in values {
        b.extend_from_slice(&v.to_le_bytes());
    }
}

fn put_phone_clock(w: &mut Writer, c: &PhoneClock) {
    w.record(tag::PHONE_CLOCK, |b| {
        b.extend_from_slice(&c.send_ns.to_le_bytes());
        b.extend_from_slice(&c.echo_pc_ns.to_le_bytes());
        b.extend_from_slice(&c.echo_hold_ns.to_le_bytes());
    });
}

fn put_pc_clock(w: &mut Writer, c: &PcClock) {
    w.record(tag::PC_CLOCK, |b| {
        b.extend_from_slice(&c.pc_ns.to_le_bytes());
        b.extend_from_slice(&c.echo_phone_ns.to_le_bytes());
        b.extend_from_slice(&c.echo_hold_ns.to_le_bytes());
    });
}

fn put_pc_status(w: &mut Writer, s: &PcStatus) {
    w.record(tag::PC_STATUS, |b| {
        b.extend_from_slice(&[s.state.0, 0, 0, 0]);
        b.extend_from_slice(&s.frames_received.to_le_bytes());
        b.extend_from_slice(&s.last_frame_counter.to_le_bytes());
    });
}

/// Encodes a body: its records in ascending tag order. Values are written as given; use
/// [`decode`] on the result to check them.
pub fn encode(body: &Body) -> Vec<u8> {
    let mut w = Writer {
        buf: Vec::with_capacity(700),
    };
    match body {
        Body::Hello(h) => {
            w.record(tag::HELLO_INFO, |b| {
                b.push(h.info.min_version);
                b.push(h.info.max_version);
                b.extend_from_slice(&h.info.max_datagram.to_le_bytes());
                b.extend_from_slice(&h.info.capabilities.to_le_bytes());
                b.extend_from_slice(&h.info.nominal_fps.to_le_bytes());
                b.push(h.info.world_alignment.0);
                b.push(0);
            });
            w.string(tag::APP_VERSION, &h.app_version);
            w.string(tag::DEVICE_MODEL, &h.device_model);
            w.string(tag::OS_VERSION, &h.os_version);
            put_phone_clock(&mut w, &h.clock);
        }
        Body::Welcome(m) => {
            w.string(tag::APP_VERSION, &m.app_version);
            w.record(tag::WELCOME_INFO, |b| {
                b.push(m.info.version);
                b.push(0);
                b.extend_from_slice(&m.info.max_datagram.to_le_bytes());
                b.extend_from_slice(&m.info.status_interval_ms.to_le_bytes());
                b.extend_from_slice(&m.info.session_timeout_ms.to_le_bytes());
                b.extend_from_slice(&m.info.requested_features.to_le_bytes());
            });
            put_pc_clock(&mut w, &m.clock);
            put_pc_status(&mut w, &m.status);
        }
        Body::Status(s) => {
            put_pc_clock(&mut w, &s.clock);
            put_pc_status(&mut w, &s.status);
        }
        Body::Bye(b) => {
            w.record(tag::BYE_INFO, |v| {
                v.extend_from_slice(&[b.reason.0, 0, 0, 0])
            });
        }
        Body::Frame(f) => {
            put_phone_clock(&mut w, &f.clock);
            w.record(tag::FRAME_STATE, |b| {
                b.extend_from_slice(&f.state.capture_ns.to_le_bytes());
                b.push(u8::from(f.state.face_tracked));
                b.push(f.state.camera_tracking.0);
                b.push(f.state.tracking_reason.0);
                b.push(0);
            });
            if let Some(face) = &f.face {
                w.record(tag::FACE_POSE, |b| put_f32s(b, &face.pose));
                w.record(tag::EYES, |b| {
                    put_f32s(b, &face.left_eye);
                    put_f32s(b, &face.right_eye);
                    put_f32s(b, &face.look_at);
                });
                w.record(tag::BLENDSHAPES, |b| {
                    b.extend_from_slice(&[BLENDSHAPE_COUNT as u8, 0, 0, 0]);
                    put_f32s(b, &face.blendshapes);
                });
            }
            w.record(tag::CAMERA, |b| {
                put_f32s(b, &f.camera.intrinsics);
                b.extend_from_slice(&f.camera.image_width.to_le_bytes());
                b.extend_from_slice(&f.camera.image_height.to_le_bytes());
                put_f32s(b, &[f.camera.exposure_duration_s, f.camera.exposure_offset]);
                put_f32s(b, &f.camera.world_transform);
            });
            if let Some(l) = &f.light {
                w.record(tag::LIGHT, |b| {
                    put_f32s(b, &[l.ambient_intensity, l.ambient_color_temperature]);
                    put_f32s(b, &l.primary_direction);
                    put_f32s(b, &[l.primary_intensity]);
                });
            }
            if let Some(g) = &f.gravity {
                w.record(tag::GRAVITY, |b| put_f32s(b, g));
            }
        }
    }
    w.buf
}

// ---------------------------------------------------------------------------------------------
// Decoding

/// Splits a body into records. Checks lengths, tag 0 and duplicates; does not look at values.
pub fn split_records(body: &[u8]) -> Result<Vec<(u16, &[u8])>, BodyError> {
    let mut out: Vec<(u16, &[u8])> = Vec::new();
    let mut rest = body;
    while !rest.is_empty() {
        if rest.len() < 4 {
            return Err(BodyError::Truncated);
        }
        let tag = u16::from_le_bytes([rest[0], rest[1]]);
        let len = usize::from(u16::from_le_bytes([rest[2], rest[3]]));
        rest = &rest[4..];
        if rest.len() < len {
            return Err(BodyError::Truncated);
        }
        if tag == 0 {
            return Err(BodyError::ZeroTag);
        }
        if out.iter().any(|(t, _)| *t == tag) {
            return Err(BodyError::Duplicate(tag));
        }
        out.push((tag, &rest[..len]));
        rest = &rest[len..];
    }
    Ok(out)
}

/// Reads fixed-size fields from one record's value.
struct Fields<'a> {
    tag: u16,
    value: &'a [u8],
    at: usize,
}

impl<'a> Fields<'a> {
    /// `value` must hold at least `size` bytes (bytes beyond it are ignored).
    fn new(tag: u16, value: &'a [u8], size: usize) -> Result<Self, BodyError> {
        if value.len() < size {
            return Err(BodyError::Short(tag));
        }
        Ok(Self { tag, value, at: 0 })
    }

    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        // In bounds: `new` checked the record's defined size, and callers read exactly it.
        let mut out = [0u8; N];
        out.copy_from_slice(&self.value[self.at..self.at + N]);
        self.at += N;
        out
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn skip(&mut self, n: usize) {
        self.at += n;
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes())
    }
    fn f32(&mut self) -> Result<f32, BodyError> {
        let v = f32::from_le_bytes(self.bytes());
        if v.is_finite() {
            Ok(v)
        } else {
            Err(BodyError::NonFinite(self.tag))
        }
    }
    fn f32s<const N: usize>(&mut self) -> Result<[f32; N], BodyError> {
        let mut out = [0f32; N];
        for v in out.iter_mut() {
            *v = self.f32()?;
        }
        Ok(out)
    }
}

/// Records of one body by tag.
struct Records<'a>(Vec<(u16, &'a [u8])>);

impl<'a> Records<'a> {
    fn get(&self, tag: u16) -> Option<&'a [u8]> {
        self.0.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v)
    }
    fn require(&self, tag: u16) -> Result<&'a [u8], BodyError> {
        self.get(tag).ok_or(BodyError::Missing(tag))
    }
    fn string(&self, tag: u16) -> Result<Option<String>, BodyError> {
        let Some(v) = self.get(tag) else {
            return Ok(None);
        };
        if v.is_empty() || v.len() > MAX_STRING {
            return Err(BodyError::Invalid(
                tag,
                "string length must be 1 to 64 bytes",
            ));
        }
        let s = std::str::from_utf8(v).map_err(|_| BodyError::Invalid(tag, "not UTF-8"))?;
        if s.chars().any(char::is_control) {
            return Err(BodyError::Invalid(tag, "control character in string"));
        }
        Ok(Some(s.to_owned()))
    }
}

fn phone_clock(r: &Records) -> Result<PhoneClock, BodyError> {
    let mut f = Fields::new(tag::PHONE_CLOCK, r.require(tag::PHONE_CLOCK)?, 24)?;
    let c = PhoneClock {
        send_ns: f.u64(),
        echo_pc_ns: f.u64(),
        echo_hold_ns: f.u64(),
    };
    if c.send_ns == 0 {
        return Err(BodyError::Invalid(tag::PHONE_CLOCK, "send_ns is 0"));
    }
    if c.echo_pc_ns == 0 && c.echo_hold_ns != 0 {
        return Err(BodyError::Invalid(
            tag::PHONE_CLOCK,
            "hold time without an echo",
        ));
    }
    Ok(c)
}

fn pc_clock(r: &Records) -> Result<PcClock, BodyError> {
    let mut f = Fields::new(tag::PC_CLOCK, r.require(tag::PC_CLOCK)?, 24)?;
    let c = PcClock {
        pc_ns: f.u64(),
        echo_phone_ns: f.u64(),
        echo_hold_ns: f.u64(),
    };
    if c.pc_ns == 0 {
        return Err(BodyError::Invalid(tag::PC_CLOCK, "pc_ns is 0"));
    }
    if c.echo_phone_ns == 0 && c.echo_hold_ns != 0 {
        return Err(BodyError::Invalid(
            tag::PC_CLOCK,
            "hold time without an echo",
        ));
    }
    Ok(c)
}

fn pc_status(r: &Records) -> Result<PcStatus, BodyError> {
    let mut f = Fields::new(tag::PC_STATUS, r.require(tag::PC_STATUS)?, 16)?;
    let state = PcState(f.u8());
    f.skip(3);
    Ok(PcStatus {
        state,
        frames_received: f.u32(),
        last_frame_counter: f.u64(),
    })
}

fn hello(r: &Records) -> Result<Hello, BodyError> {
    let mut f = Fields::new(tag::HELLO_INFO, r.require(tag::HELLO_INFO)?, 12)?;
    let info = HelloInfo {
        min_version: f.u8(),
        max_version: f.u8(),
        max_datagram: f.u16(),
        capabilities: f.u32(),
        nominal_fps: f.u16(),
        world_alignment: WorldAlignment(f.u8()),
    };
    if info.min_version == 0 || info.min_version > info.max_version {
        return Err(BodyError::Invalid(tag::HELLO_INFO, "bad version range"));
    }
    if info.max_datagram < MIN_PEER_DATAGRAM {
        return Err(BodyError::Invalid(
            tag::HELLO_INFO,
            "max_datagram below 1200",
        ));
    }
    Ok(Hello {
        info,
        clock: phone_clock(r)?,
        app_version: r.string(tag::APP_VERSION)?,
        device_model: r.string(tag::DEVICE_MODEL)?,
        os_version: r.string(tag::OS_VERSION)?,
    })
}

fn welcome(r: &Records) -> Result<Welcome, BodyError> {
    let mut f = Fields::new(tag::WELCOME_INFO, r.require(tag::WELCOME_INFO)?, 12)?;
    let version = f.u8();
    f.skip(1);
    let info = WelcomeInfo {
        version,
        max_datagram: f.u16(),
        status_interval_ms: f.u16(),
        session_timeout_ms: f.u16(),
        requested_features: f.u32(),
    };
    if info.version == 0 {
        return Err(BodyError::Invalid(tag::WELCOME_INFO, "version 0"));
    }
    if info.max_datagram < MIN_PEER_DATAGRAM {
        return Err(BodyError::Invalid(
            tag::WELCOME_INFO,
            "max_datagram below 1200",
        ));
    }
    if !(100..=5000).contains(&info.status_interval_ms) {
        return Err(BodyError::Invalid(
            tag::WELCOME_INFO,
            "status interval outside 100..=5000 ms",
        ));
    }
    if u32::from(info.session_timeout_ms) < 2 * u32::from(info.status_interval_ms)
        || info.session_timeout_ms > 60_000
    {
        return Err(BodyError::Invalid(
            tag::WELCOME_INFO,
            "session timeout out of range",
        ));
    }
    Ok(Welcome {
        info,
        clock: pc_clock(r)?,
        status: pc_status(r)?,
        app_version: r.string(tag::APP_VERSION)?,
    })
}

fn frame(r: &Records) -> Result<Frame, BodyError> {
    let clock = phone_clock(r)?;

    let mut f = Fields::new(tag::FRAME_STATE, r.require(tag::FRAME_STATE)?, 12)?;
    let capture_ns = f.u64();
    let flags = f.u8();
    let state = FrameState {
        capture_ns,
        face_tracked: flags & 1 != 0,
        camera_tracking: CameraTracking(f.u8()),
        tracking_reason: TrackingReason(f.u8()),
    };
    if capture_ns == 0 {
        return Err(BodyError::Invalid(tag::FRAME_STATE, "capture_ns is 0"));
    }

    let face = match (
        r.get(tag::FACE_POSE),
        r.get(tag::EYES),
        r.get(tag::BLENDSHAPES),
    ) {
        (None, None, None) => None,
        (Some(pose), Some(eyes), Some(shapes)) => {
            let pose = Fields::new(tag::FACE_POSE, pose, 64)?.f32s::<16>()?;
            let mut e = Fields::new(tag::EYES, eyes, 140)?;
            let left_eye = e.f32s::<16>()?;
            let right_eye = e.f32s::<16>()?;
            let look_at = e.f32s::<3>()?;
            let mut b = Fields::new(tag::BLENDSHAPES, shapes, 4)?;
            let count = usize::from(b.u8());
            b.skip(3);
            if count < BLENDSHAPE_COUNT {
                return Err(BodyError::Invalid(
                    tag::BLENDSHAPES,
                    "fewer than 52 coefficients",
                ));
            }
            if shapes.len() < 4 + 4 * count {
                return Err(BodyError::Short(tag::BLENDSHAPES));
            }
            // Coefficients beyond the 52 known ones (a later version) are ignored, but must
            // still be finite.
            let all = {
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(b.f32()?);
                }
                v
            };
            let mut blendshapes = [0f32; BLENDSHAPE_COUNT];
            blendshapes.copy_from_slice(&all[..BLENDSHAPE_COUNT]);
            Some(Face {
                pose,
                left_eye,
                right_eye,
                look_at,
                blendshapes,
            })
        }
        _ => return Err(BodyError::FaceIncomplete),
    };
    if state.face_tracked && face.is_none() {
        return Err(BodyError::Invalid(
            tag::FRAME_STATE,
            "face tracked without face records",
        ));
    }

    let mut c = Fields::new(tag::CAMERA, r.require(tag::CAMERA)?, 116)?;
    let camera = Camera {
        intrinsics: c.f32s::<9>()?,
        image_width: c.u32(),
        image_height: c.u32(),
        exposure_duration_s: c.f32()?,
        exposure_offset: c.f32()?,
        world_transform: c.f32s::<16>()?,
    };
    if !(1..=16384).contains(&camera.image_width) || !(1..=16384).contains(&camera.image_height) {
        return Err(BodyError::Invalid(tag::CAMERA, "image size out of range"));
    }

    let light = match r.get(tag::LIGHT) {
        None => None,
        Some(v) => {
            let mut l = Fields::new(tag::LIGHT, v, 24)?;
            let [ambient_intensity, ambient_color_temperature] = l.f32s::<2>()?;
            let primary_direction = l.f32s::<3>()?;
            let primary_intensity = l.f32()?;
            Some(Light {
                ambient_intensity,
                ambient_color_temperature,
                primary_direction,
                primary_intensity,
            })
        }
    };
    let gravity = match r.get(tag::GRAVITY) {
        None => None,
        Some(v) => Some(Fields::new(tag::GRAVITY, v, 12)?.f32s::<3>()?),
    };
    Ok(Frame {
        clock,
        state,
        face,
        camera,
        light,
        gravity,
    })
}

/// Decodes the body of an authenticated packet of type `packet_type`. Unknown records are
/// skipped; known records may be longer than defined (the extra bytes are ignored).
pub fn decode(packet_type: PacketType, body: &[u8]) -> Result<Body, BodyError> {
    let r = Records(split_records(body)?);
    Ok(match packet_type {
        PacketType::Hello => Body::Hello(hello(&r)?),
        PacketType::Welcome => Body::Welcome(welcome(&r)?),
        PacketType::Status => Body::Status(Status {
            clock: pc_clock(&r)?,
            status: pc_status(&r)?,
        }),
        PacketType::Bye => {
            let mut f = Fields::new(tag::BYE_INFO, r.require(tag::BYE_INFO)?, 4)?;
            Body::Bye(Bye {
                reason: ByeReason(f.u8()),
            })
        }
        PacketType::Frame => Body::Frame(Box::new(frame(&r)?)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::IDENTITY;

    pub(crate) fn sample_frame() -> Frame {
        let mut blendshapes = [0f32; BLENDSHAPE_COUNT];
        for (i, b) in blendshapes.iter_mut().enumerate() {
            *b = i as f32 / 64.0;
        }
        Frame {
            clock: PhoneClock {
                send_ns: 10,
                echo_pc_ns: 5,
                echo_hold_ns: 1,
            },
            state: FrameState {
                capture_ns: 9,
                face_tracked: true,
                camera_tracking: CameraTracking::NORMAL,
                tracking_reason: TrackingReason::NONE,
            },
            face: Some(Face {
                pose: IDENTITY,
                left_eye: IDENTITY,
                right_eye: IDENTITY,
                look_at: [0.0, 0.0, 1.0],
                blendshapes,
            }),
            camera: Camera {
                intrinsics: [1000.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 640.0, 360.0, 1.0],
                image_width: 1280,
                image_height: 720,
                exposure_duration_s: 0.01,
                exposure_offset: 0.0,
                world_transform: IDENTITY,
            },
            light: Some(Light {
                ambient_intensity: 1000.0,
                ambient_color_temperature: 6500.0,
                primary_direction: [0.0, 0.0, -1.0],
                primary_intensity: 500.0,
            }),
            gravity: Some([1.0, 0.0, 0.0]),
        }
    }

    fn records(body: &[u8]) -> Vec<(u16, Vec<u8>)> {
        split_records(body)
            .unwrap()
            .into_iter()
            .map(|(t, v)| (t, v.to_vec()))
            .collect()
    }

    fn join(records: &[(u16, Vec<u8>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (t, v) in records {
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(&(v.len() as u16).to_le_bytes());
            out.extend_from_slice(v);
        }
        out
    }

    #[test]
    fn frame_round_trip_and_size() {
        let f = Body::Frame(Box::new(sample_frame()));
        let bytes = encode(&f);
        assert_eq!(decode(PacketType::Frame, &bytes).unwrap(), f);
        // The full frame fits the sending limit with room to spare.
        assert!(
            bytes.len() + crate::wire::MIN_DATAGRAM <= 800,
            "{}",
            bytes.len()
        );
        let mut no_face = sample_frame();
        no_face.face = None;
        no_face.state.face_tracked = false;
        no_face.light = None;
        no_face.gravity = None;
        let b = Body::Frame(Box::new(no_face));
        assert_eq!(decode(PacketType::Frame, &encode(&b)).unwrap(), b);
    }

    #[test]
    fn unknown_records_and_longer_records_are_tolerated() {
        let mut recs = records(&encode(&Body::Frame(Box::new(sample_frame()))));
        recs.push((0x0100, vec![1, 2, 3]));
        recs.push((0x8000, vec![]));
        for (t, v) in recs.iter_mut() {
            if *t == tag::CAMERA {
                v.extend_from_slice(&[9, 9, 9, 9]);
            }
        }
        assert_eq!(
            decode(PacketType::Frame, &join(&recs)).unwrap(),
            Body::Frame(Box::new(sample_frame()))
        );
    }

    #[test]
    fn malformed_bodies_are_rejected() {
        let good = encode(&Body::Frame(Box::new(sample_frame())));
        assert_eq!(
            decode(PacketType::Frame, &good[..good.len() - 1]),
            Err(BodyError::Truncated)
        );
        assert_eq!(
            decode(PacketType::Frame, &good[..2]),
            Err(BodyError::Truncated)
        );
        assert_eq!(
            decode(PacketType::Frame, &[]),
            Err(BodyError::Missing(tag::PHONE_CLOCK))
        );

        let recs = records(&good);
        let mut dup = recs.clone();
        dup.push(recs[0].clone());
        assert_eq!(
            decode(PacketType::Frame, &join(&dup)),
            Err(BodyError::Duplicate(recs[0].0))
        );

        let mut zero = recs.clone();
        zero.push((0, vec![]));
        assert_eq!(
            decode(PacketType::Frame, &join(&zero)),
            Err(BodyError::ZeroTag)
        );

        let without = |tag: u16| -> Vec<u8> {
            join(
                &recs
                    .iter()
                    .filter(|(t, _)| *t != tag)
                    .cloned()
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(
            decode(PacketType::Frame, &without(tag::CAMERA)),
            Err(BodyError::Missing(tag::CAMERA))
        );
        assert_eq!(
            decode(PacketType::Frame, &without(tag::EYES)),
            Err(BodyError::FaceIncomplete)
        );

        let with = |tag: u16, f: &dyn Fn(&mut Vec<u8>)| -> Vec<u8> {
            let mut r = recs.clone();
            for (t, v) in r.iter_mut() {
                if *t == tag {
                    f(v);
                }
            }
            join(&r)
        };
        assert_eq!(
            decode(
                PacketType::Frame,
                &with(tag::FACE_POSE, &|v| v.truncate(63))
            ),
            Err(BodyError::Short(tag::FACE_POSE))
        );
        assert_eq!(
            decode(
                PacketType::Frame,
                &with(tag::FACE_POSE, &|v| v[0..4]
                    .copy_from_slice(&f32::NAN.to_le_bytes()))
            ),
            Err(BodyError::NonFinite(tag::FACE_POSE))
        );
        assert_eq!(
            decode(
                PacketType::Frame,
                &with(tag::BLENDSHAPES, &|v| v[8..12]
                    .copy_from_slice(&f32::INFINITY.to_le_bytes()))
            ),
            Err(BodyError::NonFinite(tag::BLENDSHAPES))
        );
        assert!(matches!(
            decode(PacketType::Frame, &with(tag::BLENDSHAPES, &|v| v[0] = 51)),
            Err(BodyError::Invalid(tag::BLENDSHAPES, _))
        ));
        assert_eq!(
            decode(PacketType::Frame, &with(tag::BLENDSHAPES, &|v| v[0] = 53)),
            Err(BodyError::Short(tag::BLENDSHAPES))
        );
        // 53 coefficients with the extra one present: accepted, the extra ignored.
        let more = with(tag::BLENDSHAPES, &|v| {
            v[0] = 53;
            v.extend_from_slice(&0.5f32.to_le_bytes());
        });
        assert_eq!(
            decode(PacketType::Frame, &more).unwrap(),
            Body::Frame(Box::new(sample_frame()))
        );
        assert!(matches!(
            decode(
                PacketType::Frame,
                &with(tag::CAMERA, &|v| v[36..40]
                    .copy_from_slice(&0u32.to_le_bytes()))
            ),
            Err(BodyError::Invalid(tag::CAMERA, _))
        ));
        assert!(matches!(
            decode(
                PacketType::Frame,
                &with(tag::PHONE_CLOCK, &|v| v[0..8]
                    .copy_from_slice(&0u64.to_le_bytes()))
            ),
            Err(BodyError::Invalid(tag::PHONE_CLOCK, _))
        ));
        // Face tracked but no face records.
        let mut f = sample_frame();
        f.face = None;
        assert!(matches!(
            decode(PacketType::Frame, &encode(&Body::Frame(Box::new(f)))),
            Err(BodyError::Invalid(tag::FRAME_STATE, _))
        ));
    }

    #[test]
    fn strings_are_checked() {
        let hello = |model: &str| {
            Body::Hello(Hello {
                info: HelloInfo {
                    min_version: 1,
                    max_version: 1,
                    max_datagram: 1472,
                    capabilities: 0,
                    nominal_fps: 60,
                    world_alignment: WorldAlignment::GRAVITY,
                },
                clock: PhoneClock {
                    send_ns: 1,
                    echo_pc_ns: 0,
                    echo_hold_ns: 0,
                },
                app_version: None,
                device_model: Some(model.into()),
                os_version: None,
            })
        };
        let ok = hello("iPhone18,1");
        assert_eq!(decode(PacketType::Hello, &encode(&ok)).unwrap(), ok);
        assert!(matches!(
            decode(PacketType::Hello, &encode(&hello(""))),
            Err(BodyError::Invalid(tag::DEVICE_MODEL, _))
        ));
        assert!(matches!(
            decode(PacketType::Hello, &encode(&hello("a\nb"))),
            Err(BodyError::Invalid(tag::DEVICE_MODEL, _))
        ));
        assert!(matches!(
            decode(PacketType::Hello, &encode(&hello(&"x".repeat(65)))),
            Err(BodyError::Invalid(tag::DEVICE_MODEL, _))
        ));
        let mut bad_utf8 = encode(&hello("ab"));
        let at = bad_utf8.windows(2).position(|w| w == b"ab").unwrap();
        bad_utf8[at] = 0xff;
        assert!(matches!(
            decode(PacketType::Hello, &bad_utf8),
            Err(BodyError::Invalid(tag::DEVICE_MODEL, _))
        ));
    }

    #[test]
    fn welcome_limits() {
        let w = |interval: u16, timeout: u16| {
            Body::Welcome(Welcome {
                info: WelcomeInfo {
                    version: 1,
                    max_datagram: 1472,
                    status_interval_ms: interval,
                    session_timeout_ms: timeout,
                    requested_features: 0,
                },
                clock: PcClock {
                    pc_ns: 1,
                    echo_phone_ns: 1,
                    echo_hold_ns: 0,
                },
                status: PcStatus {
                    state: PcState::CONNECTED,
                    frames_received: 0,
                    last_frame_counter: 0,
                },
                app_version: Some("0.1.0".into()),
            })
        };
        assert!(decode(PacketType::Welcome, &encode(&w(500, 3000))).is_ok());
        assert!(decode(PacketType::Welcome, &encode(&w(50, 3000))).is_err());
        assert!(decode(PacketType::Welcome, &encode(&w(500, 999))).is_err());
        assert!(decode(PacketType::Welcome, &encode(&w(500, 60001))).is_err());
    }

    #[test]
    fn garbage_never_panics() {
        // Deterministic pseudo-random bodies of every length up to the receive limit.
        let mut x: u32 = 0x1234_5678;
        for len in 0..1400usize {
            let mut b = vec![0u8; len];
            for v in b.iter_mut() {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                *v = x as u8;
            }
            for t in [
                PacketType::Hello,
                PacketType::Welcome,
                PacketType::Status,
                PacketType::Bye,
                PacketType::Frame,
            ] {
                let _ = decode(t, &b);
            }
        }
    }
}
