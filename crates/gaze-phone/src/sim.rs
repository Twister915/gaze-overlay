//! A simulated phone for tests: the phone's side of the protocol (HELLO, WELCOME, STATUS,
//! FRAME, BYE) with the real codec and cryptography, but no ARKit and no socket, plus
//! synthetic faces that look at known points.
//!
//! Synthetic data can only show that the PC handles the format as this crate encodes it; it
//! cannot show that a real phone's numbers mean what the specification assumes (section 11 of
//! `docs/phone-protocol.md`).

use crate::body::{
    self, BLENDSHAPE_COUNT, BLENDSHAPE_NAMES, Body, Bye, ByeReason, Camera, CameraTracking, Face,
    Frame, FrameState, Hello, HelloInfo, PhoneClock, TrackingReason, WorldAlignment, capability,
};
use crate::cng::{AesGcmKey, CryptoError};
use crate::geometry::{IDENTITY, Mat4};
use crate::keys::{KeyId, PairingKey, SessionId};
use crate::replay::ReplayWindow;
use crate::wire::{self, Header, PacketType};

struct SimSession {
    pc: SessionId,
    up: AesGcmKey,
    down: AesGcmKey,
    up_counter: u64,
    down_replay: ReplayWindow,
}

/// One simulated phone session (see the module docs). Times passed in are the PC's clock in
/// nanoseconds; the phone's clock is that plus [`PhoneSim::set_clock_offset_ns`].
pub struct PhoneSim {
    key: PairingKey,
    key_id: KeyId,
    phone: SessionId,
    hello_key: AesGcmKey,
    hello_counter: u64,
    session: Option<SimSession>,
    offset_ns: i64,
    /// `pc_ns` of the newest WELCOME or STATUS, and when it arrived (phone clock).
    last_pc: Option<(u64, u64)>,
    gravity: Option<[f32; 3]>,
}

impl PhoneSim {
    /// A phone paired with `key`, with a new phone session ID.
    pub fn new(key: PairingKey) -> Result<Self, CryptoError> {
        let phone = SessionId::random()?;
        Ok(Self {
            key_id: key.key_id()?,
            hello_key: key.hello_key(&phone)?,
            key,
            phone,
            hello_counter: 0,
            session: None,
            offset_ns: 0,
            last_pc: None,
            gravity: Some([0.0, -1.0, 0.0]),
        })
    }

    /// The phone's clock runs this far ahead of the PC's.
    pub fn set_clock_offset_ns(&mut self, offset: i64) {
        self.offset_ns = offset;
    }

    /// GRAVITY sent with every frame (camera space, g).
    pub fn set_gravity(&mut self, gravity: Option<[f32; 3]>) {
        self.gravity = gravity;
    }

    /// A WELCOME was accepted.
    pub fn connected(&self) -> bool {
        self.session.is_some()
    }

    fn phone_ns(&self, pc_ns: u64) -> u64 {
        (i128::from(pc_ns) + i128::from(self.offset_ns)).clamp(1, i128::from(u64::MAX)) as u64
    }

    /// A HELLO sent at `now` (PC clock).
    pub fn hello(&mut self, now: u64) -> Vec<u8> {
        let body = Body::Hello(Hello {
            info: HelloInfo {
                min_version: 1,
                max_version: 1,
                max_datagram: 1200,
                capabilities: capability::GRAVITY,
                nominal_fps: 60,
                world_alignment: WorldAlignment::GRAVITY,
            },
            clock: PhoneClock { send_ns: self.phone_ns(now), echo_pc_ns: 0, echo_hold_ns: 0 },
            app_version: Some("simulator".into()),
            device_model: Some("simulated phone".into()),
            os_version: None,
        });
        let header = Header {
            packet_type: PacketType::Hello,
            key_id: self.key_id,
            phone_session: self.phone,
            pc_session: SessionId::ZERO,
            counter: self.hello_counter,
        };
        self.hello_counter += 1;
        wire::seal(&self.hello_key, &header, &body::encode(&body)).expect("a HELLO fits")
    }

    /// A datagram from the PC, received at `now` (PC clock): the decoded body if it was for
    /// this phone session and authenticated. A first WELCOME starts the session; a BYE ends it.
    pub fn receive(&mut self, datagram: &[u8], now: u64) -> Option<Body> {
        let header = Header::parse(datagram).ok()?;
        if !header.packet_type.sent_by_pc() || header.key_id != self.key_id || header.phone_session != self.phone {
            return None;
        }
        if self.session.is_none() {
            if header.packet_type != PacketType::Welcome {
                return None;
            }
            let keys = self.key.session_keys(&self.phone, &header.pc_session).ok()?;
            self.session = Some(SimSession {
                pc: header.pc_session,
                up: keys.phone_to_pc,
                down: keys.pc_to_phone,
                up_counter: 0,
                down_replay: ReplayWindow::new(),
            });
            let body = self.open(&header, datagram);
            if !matches!(body, Some(Body::Welcome(ref w)) if w.info.version == wire::VERSION) {
                self.session = None;
                return None;
            }
            return self.after(body, now);
        }
        if self.session.as_ref().is_some_and(|s| s.pc != header.pc_session) {
            return None;
        }
        let body = self.open(&header, datagram);
        self.after(body, now)
    }

    fn open(&mut self, header: &Header, datagram: &[u8]) -> Option<Body> {
        let s = self.session.as_mut()?;
        if !s.down_replay.check(header.counter) {
            return None;
        }
        let plain = wire::open(&s.down, header, datagram).ok()?;
        s.down_replay.accept(header.counter);
        body::decode(header.packet_type, &plain).ok()
    }

    fn after(&mut self, body: Option<Body>, now: u64) -> Option<Body> {
        match &body {
            Some(Body::Welcome(w)) => self.last_pc = Some((w.clock.pc_ns, self.phone_ns(now))),
            Some(Body::Status(s)) => self.last_pc = Some((s.clock.pc_ns, self.phone_ns(now))),
            Some(Body::Bye(_)) => self.session = None,
            _ => {}
        }
        body
    }

    fn clock(&self, send: u64) -> PhoneClock {
        let send_ns = self.phone_ns(send);
        match self.last_pc {
            Some((pc, received)) => PhoneClock { send_ns, echo_pc_ns: pc, echo_hold_ns: send_ns.saturating_sub(received) },
            None => PhoneClock { send_ns, echo_pc_ns: 0, echo_hold_ns: 0 },
        }
    }

    fn seal_up(&mut self, body: &Body) -> Option<Vec<u8>> {
        let s = self.session.as_mut()?;
        let header = Header {
            packet_type: body.packet_type(),
            key_id: self.key_id,
            phone_session: self.phone,
            pc_session: s.pc,
            counter: s.up_counter,
        };
        s.up_counter += 1;
        wire::seal(&s.up, &header, &body::encode(body)).ok()
    }

    /// A FRAME sent at `send` and captured at `capture` (both PC clock), with `face` (tracked)
    /// or without a face. `None` before a WELCOME.
    pub fn frame(&mut self, send: u64, capture: u64, face: Option<Face>) -> Option<Vec<u8>> {
        let body = Body::Frame(Box::new(Frame {
            clock: self.clock(send),
            state: FrameState {
                capture_ns: self.phone_ns(capture),
                face_tracked: face.is_some(),
                camera_tracking: CameraTracking::NORMAL,
                tracking_reason: TrackingReason::NONE,
            },
            face,
            camera: sim_camera(),
            light: None,
            gravity: self.gravity,
        }));
        self.seal_up(&body)
    }

    /// A BYE; `None` before a WELCOME.
    pub fn bye(&mut self, reason: ByeReason) -> Option<Vec<u8>> {
        let d = self.seal_up(&Body::Bye(Bye { reason }));
        self.session = None;
        d
    }
}

/// A plausible CAMERA record (TrueDepth camera at 640x480).
pub fn sim_camera() -> Camera {
    Camera {
        intrinsics: [600.0, 0.0, 0.0, 0.0, 600.0, 0.0, 320.0, 240.0, 1.0],
        image_width: 640,
        image_height: 480,
        exposure_duration_s: 1.0 / 60.0,
        exposure_offset: 0.0,
        world_transform: IDENTITY,
    }
}

/// Which way the simulated camera space points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZSign {
    /// The specification's camera space: the face is at positive z (section 10.1).
    Positive,
    /// The whole scene turned half a turn about the camera's x axis: the face is at negative
    /// z, as an ARKit camera looking along -z would report it.
    Negative,
}

/// A head and the point it looks at, in the specification's camera space (metres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gaze {
    /// Face anchor position.
    pub head: [f32; 3],
    /// Head turn left/right (radians, about the face's y axis).
    pub yaw: f32,
    /// Head nod (radians, about the face's x axis; positive = chin up).
    pub pitch: f32,
    /// The point both eyes look at.
    pub target: [f32; 3],
    /// How far each eye closes (blendshapes `eyeBlinkLeft` / `eyeBlinkRight`).
    pub blink: f32,
}

/// Eye centres in face space (metres): the face's left eye, then its right eye.
pub const EYE_CENTRES: [[f32; 3]; 2] = [[0.032, 0.025, 0.03], [-0.032, 0.025, 0.03]];

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Rotation (columns `x`, `y`, `z`) and translation `t` as a column-major matrix.
fn compose(x: [f32; 3], y: [f32; 3], z: [f32; 3], t: [f32; 3]) -> Mat4 {
    [x[0], x[1], x[2], 0.0, y[0], y[1], y[2], 0.0, z[0], z[1], z[2], 0.0, t[0], t[1], t[2], 1.0]
}

fn rot_apply_t(m: &Mat4, v: [f32; 3]) -> [f32; 3] {
    [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[4] * v[0] + m[5] * v[1] + m[6] * v[2], m[8] * v[0] + m[9] * v[1] + m[10] * v[2]]
}

/// The face records ARKit would report for `g`: the face anchor turned by `yaw` and `pitch`
/// from facing the camera (section 10.1: rotation columns (0, -1, 0), (-1, 0, 0), (0, 0, -1)),
/// each eye's +z axis pointing at the target, `lookAtPoint` at the target, and the eye
/// blendshapes following the eye rotation. With [`ZSign::Negative`] the pose is turned half a
/// turn about the camera x axis (face-space values are unchanged).
pub fn synthetic_face(g: &Gaze, z: ZSign) -> Face {
    let (sy, cy) = g.yaw.sin_cos();
    let (sp, cp) = g.pitch.sin_cos();
    // Face axes facing the camera, then yaw about face y and pitch about face x.
    let bx = [0.0, -1.0, 0.0];
    let by = [-1.0, 0.0, 0.0];
    let bz = [0.0, 0.0, -1.0];
    let comb = |a: [f32; 3], b: [f32; 3], ka: f32, kb: f32| [a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb];
    // Yaw: x' = cy x - sy z, z' = sy x + cy z.
    let (yx, yz) = (comb(bx, bz, cy, -sy), comb(bx, bz, sy, cy));
    // Pitch: y'' = cp y + sp z', z'' = -sp y + cp z'.
    let (py, pz) = (comb(by, yz, cp, sp), comb(by, yz, -sp, cp));
    let pose = compose(yx, py, pz, g.head);
    let target_face = rot_apply_t(&pose, sub(g.target, g.head));
    let mut eyes = [IDENTITY; 2];
    let mut shapes = [0.0f32; BLENDSHAPE_COUNT];
    let set = |shapes: &mut [f32; BLENDSHAPE_COUNT], name: &str, v: f32| {
        if let Some(i) = BLENDSHAPE_NAMES.iter().position(|n| *n == name) {
            shapes[i] = v.clamp(0.0, 1.0);
        }
    };
    for (i, c) in EYE_CENTRES.iter().enumerate() {
        let d = normalize(sub(target_face, *c));
        let x = normalize(cross([0.0, 1.0, 0.0], d));
        let y = cross(d, x);
        eyes[i] = compose(x, y, d, *c);
        let side = if i == 0 { "Left" } else { "Right" };
        let up = d[1].atan2(d[2]);
        let across = d[0].atan2(d[2]);
        set(&mut shapes, &format!("eyeLookUp{side}"), up / 0.5);
        set(&mut shapes, &format!("eyeLookDown{side}"), -up / 0.5);
        // The face's left eye looks "out" toward the face's +x.
        let out = if i == 0 { across } else { -across };
        set(&mut shapes, &format!("eyeLookOut{side}"), out / 0.6);
        set(&mut shapes, &format!("eyeLookIn{side}"), -out / 0.6);
        set(&mut shapes, &format!("eyeBlink{side}"), g.blink);
    }
    let pose = match z {
        ZSign::Positive => pose,
        // Half a turn about camera x: (x, y, z) -> (x, -y, -z), for the axes and the position.
        ZSign::Negative => {
            let f = |v: [f32; 3]| [v[0], -v[1], -v[2]];
            compose(f(yx), f(py), f(pz), f(g.head))
        }
    };
    Face { pose, left_eye: eyes[0], right_eye: eyes[1], look_at: target_face, blendshapes: shapes }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{transform_direction, transform_point};

    #[test]
    fn synthetic_eyes_point_at_the_target_in_camera_space() {
        let g = Gaze { head: [0.02, 0.1, 0.6], yaw: 0.1, pitch: -0.15, target: [0.1, 0.25, 0.0], blink: 0.0 };
        let f = synthetic_face(&g, ZSign::Positive);
        for eye in [f.left_eye_in_camera(), f.right_eye_in_camera()] {
            let centre = transform_point(&eye, [0.0; 3]);
            let dir = transform_direction(&eye, [0.0, 0.0, 1.0]);
            let want = normalize(sub(g.target, centre));
            for k in 0..3 {
                assert!((dir[k] - want[k]).abs() < 1e-4, "{dir:?} vs {want:?}");
            }
        }
        let l = f.look_at_in_camera();
        for k in 0..3 {
            assert!((l[k] - g.target[k]).abs() < 1e-4);
        }
        // The other sign: same face-space values, the face at -z.
        let n = synthetic_face(&g, ZSign::Negative);
        assert_eq!((n.left_eye, n.look_at, n.blendshapes), (f.left_eye, f.look_at, f.blendshapes));
        assert!((crate::geometry::translation(&n.pose)[2] + 0.6).abs() < 1e-6);
        let r = &n.pose;
        // Still a rotation: the third axis is the cross product of the first two.
        let c = cross([r[0], r[1], r[2]], [r[4], r[5], r[6]]);
        for k in 0..3 {
            assert!((c[k] - r[8 + k]).abs() < 1e-5);
        }
    }
}
