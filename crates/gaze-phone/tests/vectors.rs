//! The shared test vectors, `docs/phone-protocol-vectors.txt`.
//!
//! `vectors_file_is_current` rebuilds the whole file from fixed inputs and compares it with the
//! checked-in copy; set `GAZE_PHONE_WRITE_VECTORS=1` to rewrite it after a deliberate change.
//! `vectors_file_verifies` reads the file the way another implementation would: every packet
//! is parsed, authenticated, decoded and compared field by field, every reject vector must be
//! rejected at the stated stage.

use std::fmt::Write as _;
use std::path::PathBuf;

use gaze_phone::body::{
    self, Body, Bye, ByeReason, Camera, CameraTracking, Face, Frame, FrameState, Hello, HelloInfo,
    Light, PcClock, PcState, PcStatus, PhoneClock, Status, TrackingReason, Welcome, WelcomeInfo,
    WorldAlignment, capability, tag,
};
use gaze_phone::cng::{self, AesGcmKey};
use gaze_phone::geometry::{self, Mat4};
use gaze_phone::hex;
use gaze_phone::keys::{KeyId, PairingKey, SessionId};
use gaze_phone::pairing::{self, PairingInfo};
use gaze_phone::replay::ReplayWindow;
use gaze_phone::wire::{self, Header, PacketType};

const ENV_WRITE: &str = "GAZE_PHONE_WRITE_VECTORS";

fn vectors_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/phone-protocol-vectors.txt")
}

// ---------------------------------------------------------------------------------------------
// Fixed inputs

fn pairing_key() -> PairingKey {
    let mut b = [0u8; 32];
    for (i, x) in b.iter_mut().enumerate() {
        *x = i as u8;
    }
    PairingKey::from_bytes(b)
}

fn phone_session() -> SessionId {
    let mut b = [0u8; 16];
    for (i, x) in b.iter_mut().enumerate() {
        *x = 0xa0 + i as u8;
    }
    SessionId(b)
}

fn pc_session() -> SessionId {
    let mut b = [0u8; 16];
    for (i, x) in b.iter_mut().enumerate() {
        *x = 0xb0 + i as u8;
    }
    SessionId(b)
}

/// Rotation about y by the angle with cosine `c` and sine `s`, then translation `t`.
fn rot_y(c: f32, s: f32, t: [f32; 3]) -> Mat4 {
    [
        c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, t[0], t[1], t[2], 1.0,
    ]
}

/// Rotation of +90 degrees about z, then translation `t`.
fn rot_z90(t: [f32; 3]) -> Mat4 {
    [
        0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, t[0], t[1], t[2], 1.0,
    ]
}

fn no_negative_zero(m: Mat4) -> Mat4 {
    m.map(|v| v + 0.0)
}

/// `ARCamera.transform` of the example frame.
fn camera_world() -> Mat4 {
    rot_z90([0.5, 0.0, 0.25])
}

/// The face in camera space of the example frame (what FACE_POSE carries): a face 0.5 m in
/// front of an upright portrait phone (face x = -camera y, face y = -camera x, face z =
/// -camera z), turned a little about its own vertical axis.
fn face_in_camera() -> Mat4 {
    let facing: Mat4 = [
        0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0625, -0.125, 0.5, 1.0,
    ];
    no_negative_zero(geometry::mul(&facing, &rot_y(0.96, 0.28, [0.0, 0.0, 0.0])))
}

/// `ARFaceAnchor.transform` of the example frame: `camera_world * face_in_camera`.
fn anchor_world() -> Mat4 {
    no_negative_zero(geometry::mul(&camera_world(), &face_in_camera()))
}

fn hello_body() -> Hello {
    Hello {
        info: HelloInfo {
            min_version: 1,
            max_version: 1,
            max_datagram: 1472,
            capabilities: capability::LIGHT | capability::GRAVITY,
            nominal_fps: 60,
            world_alignment: WorldAlignment::GRAVITY,
        },
        clock: PhoneClock {
            send_ns: 1_000_000_000_000,
            echo_pc_ns: 0,
            echo_hold_ns: 0,
        },
        app_version: Some("1.0 (1)".into()),
        device_model: Some("iPhone99,9".into()),
        os_version: Some("26.0".into()),
    }
}

fn welcome_body() -> Welcome {
    Welcome {
        info: WelcomeInfo {
            version: 1,
            max_datagram: 1472,
            status_interval_ms: 500,
            session_timeout_ms: 3000,
            requested_features: 0,
        },
        clock: PcClock {
            pc_ns: 5_000_000_000,
            echo_phone_ns: 1_000_000_000_000,
            echo_hold_ns: 250_000,
        },
        status: PcStatus {
            state: PcState::CONNECTED,
            frames_received: 0,
            last_frame_counter: 0,
        },
        app_version: Some("0.1.0".into()),
    }
}

fn camera() -> Camera {
    Camera {
        intrinsics: [1000.5, 0.0, 0.0, 0.0, 1000.5, 0.0, 640.25, 360.75, 1.0],
        image_width: 1280,
        image_height: 720,
        exposure_duration_s: 17.0 / 1024.0,
        exposure_offset: -0.5,
        world_transform: camera_world(),
    }
}

fn frame_body() -> Frame {
    let mut blendshapes = [0f32; body::BLENDSHAPE_COUNT];
    for (i, b) in blendshapes.iter_mut().enumerate() {
        *b = i as f32 / 64.0;
    }
    Frame {
        clock: PhoneClock {
            send_ns: 1_000_050_000_000,
            echo_pc_ns: 5_000_000_000,
            echo_hold_ns: 20_000_000,
        },
        state: FrameState {
            capture_ns: 1_000_033_000_000,
            face_tracked: true,
            camera_tracking: CameraTracking::NORMAL,
            tracking_reason: TrackingReason::NONE,
        },
        face: Some(Face {
            pose: no_negative_zero(geometry::mul(
                &geometry::rigid_inverse(&camera_world()),
                &anchor_world(),
            )),
            left_eye: rot_y(0.96, 0.28, [0.032, 0.025, 0.02]),
            right_eye: rot_y(0.96, -0.28, [-0.032, 0.025, 0.02]),
            look_at: [0.25, -0.125, 2.0],
            blendshapes,
        }),
        camera: camera(),
        light: Some(Light {
            ambient_intensity: 1000.0,
            ambient_color_temperature: 6500.0,
            primary_direction: [0.0, -0.6, -0.8],
            primary_intensity: 750.0,
        }),
        gravity: Some(geometry::core_motion_gravity_to_camera([
            0.0, -0.96875, -0.25,
        ])),
    }
}

fn frame_no_face_body() -> Frame {
    Frame {
        clock: PhoneClock {
            send_ns: 1_000_066_000_000,
            echo_pc_ns: 5_000_000_000,
            echo_hold_ns: 36_000_000,
        },
        state: FrameState {
            capture_ns: 1_000_050_000_000,
            face_tracked: false,
            camera_tracking: CameraTracking::LIMITED,
            tracking_reason: TrackingReason::INITIALIZING,
        },
        face: None,
        camera: camera(),
        light: None,
        gravity: None,
    }
}

fn status_body() -> Status {
    Status {
        clock: PcClock {
            pc_ns: 5_500_000_000,
            echo_phone_ns: 1_000_066_000_000,
            echo_hold_ns: 1_000_000,
        },
        status: PcStatus {
            state: PcState::LIVE,
            frames_received: 2,
            last_frame_counter: 1,
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Rendering

fn f32s(v: &[f32]) -> String {
    v.iter()
        .map(|x| format!("{x}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn or_empty(hex: &str) -> String {
    if hex.is_empty() {
        "empty".into()
    } else {
        hex.into()
    }
}

fn opt_str(s: &Option<String>) -> String {
    s.clone().unwrap_or_default()
}

/// `field.*` lines of a decoded body. Absent optional records are listed as `absent`.
fn fields(b: &Body) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut put = |k: &str, v: String| out.push((format!("field.{k}"), v));
    match b {
        Body::Hello(h) => {
            put("hello_info.min_version", h.info.min_version.to_string());
            put("hello_info.max_version", h.info.max_version.to_string());
            put("hello_info.max_datagram", h.info.max_datagram.to_string());
            put("hello_info.capabilities", h.info.capabilities.to_string());
            put("hello_info.nominal_fps", h.info.nominal_fps.to_string());
            put(
                "hello_info.world_alignment",
                h.info.world_alignment.0.to_string(),
            );
            put("app_version", opt_str(&h.app_version));
            put("device_model", opt_str(&h.device_model));
            put("os_version", opt_str(&h.os_version));
            put("phone_clock.send_ns", h.clock.send_ns.to_string());
            put("phone_clock.echo_pc_ns", h.clock.echo_pc_ns.to_string());
            put("phone_clock.echo_hold_ns", h.clock.echo_hold_ns.to_string());
        }
        Body::Welcome(w) => {
            put("app_version", opt_str(&w.app_version));
            put("welcome_info.version", w.info.version.to_string());
            put("welcome_info.max_datagram", w.info.max_datagram.to_string());
            put(
                "welcome_info.status_interval_ms",
                w.info.status_interval_ms.to_string(),
            );
            put(
                "welcome_info.session_timeout_ms",
                w.info.session_timeout_ms.to_string(),
            );
            put(
                "welcome_info.requested_features",
                w.info.requested_features.to_string(),
            );
            put("pc_clock.pc_ns", w.clock.pc_ns.to_string());
            put("pc_clock.echo_phone_ns", w.clock.echo_phone_ns.to_string());
            put("pc_clock.echo_hold_ns", w.clock.echo_hold_ns.to_string());
            put("pc_status.state", w.status.state.0.to_string());
            put(
                "pc_status.frames_received",
                w.status.frames_received.to_string(),
            );
            put(
                "pc_status.last_frame_counter",
                w.status.last_frame_counter.to_string(),
            );
        }
        Body::Status(s) => {
            put("pc_clock.pc_ns", s.clock.pc_ns.to_string());
            put("pc_clock.echo_phone_ns", s.clock.echo_phone_ns.to_string());
            put("pc_clock.echo_hold_ns", s.clock.echo_hold_ns.to_string());
            put("pc_status.state", s.status.state.0.to_string());
            put(
                "pc_status.frames_received",
                s.status.frames_received.to_string(),
            );
            put(
                "pc_status.last_frame_counter",
                s.status.last_frame_counter.to_string(),
            );
        }
        Body::Bye(y) => put("bye_info.reason", y.reason.0.to_string()),
        Body::Frame(f) => {
            put("phone_clock.send_ns", f.clock.send_ns.to_string());
            put("phone_clock.echo_pc_ns", f.clock.echo_pc_ns.to_string());
            put("phone_clock.echo_hold_ns", f.clock.echo_hold_ns.to_string());
            put("frame_state.capture_ns", f.state.capture_ns.to_string());
            put("frame_state.face_tracked", f.state.face_tracked.to_string());
            put(
                "frame_state.camera_tracking",
                f.state.camera_tracking.0.to_string(),
            );
            put(
                "frame_state.tracking_reason",
                f.state.tracking_reason.0.to_string(),
            );
            match &f.face {
                Some(face) => {
                    put("face_pose", f32s(&face.pose));
                    put("eyes.left", f32s(&face.left_eye));
                    put("eyes.right", f32s(&face.right_eye));
                    put("eyes.look_at", f32s(&face.look_at));
                    put("blendshapes.count", body::BLENDSHAPE_COUNT.to_string());
                    put("blendshapes", f32s(&face.blendshapes));
                }
                None => {
                    put("face_pose", "absent".into());
                    put("eyes", "absent".into());
                    put("blendshapes", "absent".into());
                }
            }
            put("camera.intrinsics", f32s(&f.camera.intrinsics));
            put("camera.image_width", f.camera.image_width.to_string());
            put("camera.image_height", f.camera.image_height.to_string());
            put(
                "camera.exposure_duration_s",
                format!("{}", f.camera.exposure_duration_s),
            );
            put(
                "camera.exposure_offset",
                format!("{}", f.camera.exposure_offset),
            );
            put("camera.world_transform", f32s(&f.camera.world_transform));
            match &f.light {
                Some(l) => {
                    put(
                        "light.ambient_intensity",
                        format!("{}", l.ambient_intensity),
                    );
                    put(
                        "light.ambient_color_temperature",
                        format!("{}", l.ambient_color_temperature),
                    );
                    put("light.primary_direction", f32s(&l.primary_direction));
                    put(
                        "light.primary_intensity",
                        format!("{}", l.primary_intensity),
                    );
                }
                None => put("light", "absent".into()),
            }
            match &f.gravity {
                Some(g) => put("gravity", f32s(g)),
                None => put("gravity", "absent".into()),
            }
        }
    }
    out
}

struct Block {
    name: String,
    comment: Vec<String>,
    entries: Vec<(String, String)>,
}

impl Block {
    fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            comment: Vec::new(),
            entries: Vec::new(),
        }
    }
    fn note(mut self, text: &str) -> Self {
        self.comment.push(text.into());
        self
    }
    fn put(&mut self, k: &str, v: impl Into<String>) -> &mut Self {
        self.entries.push((k.into(), v.into()));
        self
    }
}

const FILE_HEADER: &str = "\
# Test vectors for the gaze-overlay phone protocol, version 1 (docs/phone-protocol.md).
#
# Generated by crates/gaze-phone/tests/vectors.rs; do not edit by hand. Both the Windows
# implementation (that test) and the iOS implementation check themselves against this file.
#
# Format:
# - UTF-8 text; lines end in LF or CRLF (accept both).
# - Lines starting with '#' and blank lines are comments.
# - '[name]' starts a block; 'key = value' lines follow (split at the first ' = ').
# - Byte strings are lowercase hex without separators; a zero-length one is written 'empty'.
#   Integers are decimal.
# - Floats are decimal, the shortest text that reads back as the same 32-bit float; lists
#   are comma-separated without spaces. Matrices are 16 floats in column-major order.
# - 'absent' marks an optional record that the body does not contain.
#
# Blocks:
# - primitive.*: published known-answer tests for the primitives (sources in each block).
# - pairing, pairing.reject.*: pairing code and pairing string.
# - keys: key ID and the derived session keys.
# - packet.*: complete datagrams. 'key' names the key that seals it (hello, phone_to_pc,
#   pc_to_phone, from the keys block); 'header.*' is the parsed header; 'body' is the
#   plaintext; 'field.*' is the decoded body. An encoder given the fields must produce exactly
#   'body', and sealing it with 'key' and the header must produce exactly 'packet'.
# - reject.*: datagrams a receiver must drop. 'receiver' is pc or phone, 'key' the key it
#   would try, 'stage' where it must be dropped: header (Header checks, before any
#   cryptography), key_id (unknown key ID), auth (AES-GCM tag fails), body (authenticates but
#   the body is invalid).
# - replay: a sequence of counters under one key and which are accepted.
# - clock: one offset calculation.
# - geometry: computing FACE_POSE from ARKit's transforms.
# - orientation.*: Core Motion gravity to camera-space gravity and the coarse orientation.
";

fn render(blocks: &[Block]) -> String {
    let mut s = String::from(FILE_HEADER);
    for b in blocks {
        s.push('\n');
        for c in &b.comment {
            let _ = writeln!(s, "# {c}");
        }
        let _ = writeln!(s, "[{}]", b.name);
        for (k, v) in &b.entries {
            let _ = writeln!(s, "{k} = {v}");
        }
    }
    s
}

// ---------------------------------------------------------------------------------------------
// Building

fn key_bytes(name: &str) -> [u8; 32] {
    let k = pairing_key();
    match name {
        "hello" => k.hello_key_bytes(&phone_session()).unwrap(),
        "phone_to_pc" => {
            k.session_key_bytes(&phone_session(), &pc_session())
                .unwrap()
                .0
        }
        "pc_to_phone" => {
            k.session_key_bytes(&phone_session(), &pc_session())
                .unwrap()
                .1
        }
        other => panic!("unknown key {other}"),
    }
}

fn header(t: PacketType, counter: u64) -> Header {
    Header {
        packet_type: t,
        key_id: pairing_key().key_id().unwrap(),
        phone_session: phone_session(),
        pc_session: if t == PacketType::Hello {
            SessionId::ZERO
        } else {
            pc_session()
        },
        counter,
    }
}

fn seal_raw(key: &str, h: &Header, body: &[u8]) -> Vec<u8> {
    wire::seal(&AesGcmKey::new(&key_bytes(key)).unwrap(), h, body).unwrap()
}

fn packet_block(name: &str, note: &str, key: &str, counter: u64, b: &Body) -> Block {
    let h = header(b.packet_type(), counter);
    let plaintext = body::encode(b);
    let packet = seal_raw(key, &h, &plaintext);
    let mut blk = Block::new(name).note(note);
    blk.put("key", key)
        .put("header.magic", hex::encode(&wire::MAGIC))
        .put("header.version", wire::VERSION.to_string())
        .put("header.type", (h.packet_type as u8).to_string())
        .put("header.key_id", hex::encode(&h.key_id.0))
        .put("header.phone_session", hex::encode(&h.phone_session.0))
        .put("header.pc_session", hex::encode(&h.pc_session.0))
        .put("header.counter", h.counter.to_string())
        .put("nonce", hex::encode(&wire::nonce(h.counter)))
        .put("body", hex::encode(&plaintext));
    for (k, v) in fields(b) {
        blk.put(&k, v);
    }
    blk.put("packet", hex::encode(&packet));
    blk
}

fn reject_block(
    name: &str,
    note: &str,
    receiver: &str,
    key: &str,
    stage: &str,
    packet: &[u8],
) -> Block {
    let mut blk = Block::new(name).note(note);
    blk.put("receiver", receiver)
        .put("key", key)
        .put("stage", stage)
        .put("packet", hex::encode(packet));
    blk
}

/// A FRAME body (as records) with one record changed by `edit`, or removed/duplicated.
fn frame_records_edit(edit: impl Fn(&mut Vec<(u16, Vec<u8>)>)) -> Vec<u8> {
    let plain = body::encode(&Body::Frame(Box::new(frame_body())));
    let mut recs: Vec<(u16, Vec<u8>)> = body::split_records(&plain)
        .unwrap()
        .into_iter()
        .map(|(t, v)| (t, v.to_vec()))
        .collect();
    edit(&mut recs);
    let mut out = Vec::new();
    for (t, v) in recs {
        out.extend_from_slice(&t.to_le_bytes());
        out.extend_from_slice(&(v.len() as u16).to_le_bytes());
        out.extend_from_slice(&v);
    }
    out
}

fn build() -> Vec<Block> {
    let mut blocks = Vec::new();

    // Primitives.
    let mut b = Block::new("primitive.sha256").note("FIPS 180-2 example: SHA-256(\"abc\").");
    b.put("input", hex::encode(b"abc"))
        .put("output", hex::encode(&cng::sha256(&[b"abc"]).unwrap()));
    blocks.push(b);
    let mut b = Block::new("primitive.hmac_sha256").note("RFC 4231 test case 2.");
    b.put("key", hex::encode(b"Jefe"))
        .put("data", hex::encode(b"what do ya want for nothing?"))
        .put(
            "output",
            hex::encode(&cng::hmac_sha256(b"Jefe", &[b"what do ya want for nothing?"]).unwrap()),
        );
    blocks.push(b);
    for (name, note, salt, info) in [
        (
            "primitive.hkdf_sha256_case1",
            "RFC 5869 test case 1.",
            "000102030405060708090a0b0c",
            "f0f1f2f3f4f5f6f7f8f9",
        ),
        (
            "primitive.hkdf_sha256_case3",
            "RFC 5869 test case 3 (empty salt and info).",
            "",
            "",
        ),
    ] {
        let ikm = [0x0bu8; 22];
        let mut okm = [0u8; 42];
        cng::hkdf_sha256(
            &ikm,
            &hex::decode(salt).unwrap(),
            &hex::decode(info).unwrap(),
            &mut okm,
        )
        .unwrap();
        let mut b = Block::new(name).note(note);
        b.put("ikm", hex::encode(&ikm))
            .put("salt", or_empty(salt))
            .put("info", or_empty(info))
            .put("length", "42")
            .put("okm", hex::encode(&okm));
        blocks.push(b);
    }
    {
        let key = hex::decode("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")
            .unwrap();
        let nonce = hex::decode("cafebabefacedbaddecaf888").unwrap();
        let pt = hex::decode("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39").unwrap();
        let aad = hex::decode("feedfacedeadbeeffeedfacedeadbeefabaddad2").unwrap();
        let k = AesGcmKey::new(&key.clone().try_into().unwrap()).unwrap();
        let mut sealed = Vec::new();
        k.seal(&nonce.clone().try_into().unwrap(), &aad, &pt, &mut sealed)
            .unwrap();
        let (ct, tg) = sealed.split_at(pt.len());
        let mut b = Block::new("primitive.aes256gcm").note(
            "\"The Galois/Counter Mode of Operation (GCM)\", McGrew and Viega, test case 16.",
        );
        b.put("key", hex::encode(&key))
            .put("nonce", hex::encode(&nonce))
            .put("aad", hex::encode(&aad))
            .put("plaintext", hex::encode(&pt))
            .put("ciphertext", hex::encode(ct))
            .put("tag", hex::encode(tg));
        blocks.push(b);
    }

    // Pairing.
    let key = pairing_key();
    let code = pairing::pairing_code(&key).unwrap();
    let info = PairingInfo {
        versions: vec![1],
        port: gaze_phone::DEFAULT_PORT,
        addresses: vec!["192.168.1.20".parse().unwrap(), "10.0.0.7".parse().unwrap()],
        key: key.clone(),
    };
    let mut b =
        Block::new("pairing").note("The pairing key 00 01 .. 1f, its code and a pairing string.");
    b.put("pairing_key", hex::encode(key.as_bytes()))
        .put("code_checksum", hex::encode(&key.code_checksum().unwrap()))
        .put("pairing_code", code.clone())
        .put("pairing_code_grouped", pairing::group_code(&code))
        .put(
            "pairing_code_typed",
            pairing::group_code(&code)
                .to_lowercase()
                .replace('o', "0")
                .replace('-', " "),
        )
        .put("pairing_string", info.to_pairing_string().unwrap())
        .put("versions", "1")
        .put("port", info.port.to_string())
        .put("addresses", "192.168.1.20,10.0.0.7");
    blocks.push(b);
    let typo = {
        let mut c = code.clone().into_bytes();
        c[10] = if c[10] == b'A' { b'B' } else { b'A' };
        String::from_utf8(c).unwrap()
    };
    for (name, s, reason) in [
        (
            "pairing.reject.public_address",
            format!("GZPAIR1;v=1;p=47474;a=192.168.1.20,203.0.113.5;k={code}"),
            "not_local",
        ),
        (
            "pairing.reject.ipv6_global",
            format!("GZPAIR1;v=1;p=47474;a=2001:db8::1;k={code}"),
            "not_local",
        ),
        (
            "pairing.reject.ipv6_link_local",
            format!("GZPAIR1;v=1;p=47474;a=fe80::1;k={code}"),
            "not_local",
        ),
        (
            "pairing.reject.cgnat",
            format!("GZPAIR1;v=1;p=47474;a=100.64.0.1;k={code}"),
            "not_local",
        ),
        (
            "pairing.reject.code_typo",
            format!("GZPAIR1;v=1;p=47474;a=192.168.1.20;k={typo}"),
            "checksum",
        ),
        (
            "pairing.reject.code_short",
            format!("GZPAIR1;v=1;p=47474;a=192.168.1.20;k={}", &code[..55]),
            "code_length",
        ),
        (
            "pairing.reject.port_zero",
            format!("GZPAIR1;v=1;p=0;a=192.168.1.20;k={code}"),
            "port",
        ),
        (
            "pairing.reject.missing_key",
            "GZPAIR1;v=1;p=47474;a=192.168.1.20".to_string(),
            "missing_field",
        ),
        (
            "pairing.reject.duplicate_field",
            format!("GZPAIR1;v=1;p=47474;p=47475;a=192.168.1.20;k={code}"),
            "duplicate_field",
        ),
        (
            "pairing.reject.prefix",
            format!("GZPAIR2;v=1;p=47474;a=192.168.1.20;k={code}"),
            "prefix",
        ),
    ] {
        assert!(PairingInfo::parse(&s).is_err(), "{name} must be rejected");
        let mut b = Block::new(name);
        b.put("pairing_string", s).put("reason", reason);
        blocks.push(b);
    }

    // Keys.
    let (up, down) = key
        .session_key_bytes(&phone_session(), &pc_session())
        .unwrap();
    let mut b =
        Block::new("keys").note("Derived from the pairing key above and two fixed session IDs.");
    b.put("pairing_key", hex::encode(key.as_bytes()))
        .put("key_id", hex::encode(&key.key_id().unwrap().0))
        .put("phone_session", hex::encode(&phone_session().0))
        .put("pc_session", hex::encode(&pc_session().0))
        .put(
            "hello",
            hex::encode(&key.hello_key_bytes(&phone_session()).unwrap()),
        )
        .put("phone_to_pc", hex::encode(&up))
        .put("pc_to_phone", hex::encode(&down));
    blocks.push(b);

    // Packets.
    blocks.push(packet_block(
        "packet.hello",
        "Phone to PC, first HELLO of the session.",
        "hello",
        0,
        &Body::Hello(hello_body()),
    ));
    blocks.push(packet_block(
        "packet.welcome",
        "PC to phone, answering packet.hello.",
        "pc_to_phone",
        0,
        &Body::Welcome(welcome_body()),
    ));
    blocks.push(packet_block(
        "packet.frame",
        "Phone to PC, a frame with a face, light and gravity.",
        "phone_to_pc",
        0,
        &Body::Frame(Box::new(frame_body())),
    ));
    blocks.push(packet_block(
        "packet.frame_no_face",
        "Phone to PC, a frame without a face anchor.",
        "phone_to_pc",
        1,
        &Body::Frame(Box::new(frame_no_face_body())),
    ));
    blocks.push(packet_block(
        "packet.status",
        "PC to phone.",
        "pc_to_phone",
        1,
        &Body::Status(status_body()),
    ));
    blocks.push(packet_block(
        "packet.bye_from_pc",
        "PC to phone: the PC stops listening.",
        "pc_to_phone",
        2,
        &Body::Bye(Bye {
            reason: ByeReason::PC_STOPPED_LISTENING,
        }),
    ));
    blocks.push(packet_block(
        "packet.bye_from_phone",
        "Phone to PC: the user stopped streaming.",
        "phone_to_pc",
        2,
        &Body::Bye(Bye {
            reason: ByeReason::USER_STOPPED,
        }),
    ));

    // Rejects.
    let frame_h = header(PacketType::Frame, 0);
    let good_frame = seal_raw(
        "phone_to_pc",
        &frame_h,
        &body::encode(&Body::Frame(Box::new(frame_body()))),
    );
    let edited = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut p = good_frame.clone();
        f(&mut p);
        p
    };
    blocks.push(reject_block(
        "reject.tag_changed",
        "packet.frame with the last tag byte changed.",
        "pc",
        "phone_to_pc",
        "auth",
        &edited(&|p| *p.last_mut().unwrap() ^= 1),
    ));
    blocks.push(reject_block(
        "reject.ciphertext_changed",
        "packet.frame with one body byte changed.",
        "pc",
        "phone_to_pc",
        "auth",
        &edited(&|p| p[100] ^= 0x80),
    ));
    blocks.push(reject_block(
        "reject.header_changed",
        "packet.frame with a phone session byte changed (the header is authenticated).",
        "pc",
        "phone_to_pc",
        "auth",
        &edited(&|p| p[20] ^= 1),
    ));
    blocks.push(reject_block(
        "reject.truncated",
        "packet.frame without its last byte.",
        "pc",
        "phone_to_pc",
        "auth",
        &edited(&|p| {
            p.pop();
        }),
    ));
    blocks.push(reject_block(
        "reject.too_short",
        "71 bytes: shorter than header and tag.",
        "pc",
        "phone_to_pc",
        "header",
        &good_frame[..71],
    ));
    blocks.push(reject_block(
        "reject.too_long",
        "1473 bytes.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p.resize(1473, 0)),
    ));
    blocks.push(reject_block(
        "reject.magic",
        "packet.frame with magic GZPX.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[3] = b'X'),
    ));
    blocks.push(reject_block(
        "reject.version",
        "packet.frame with version 2.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[4] = 2),
    ));
    blocks.push(reject_block(
        "reject.unknown_type",
        "packet.frame with type 0x7f.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[5] = 0x7f),
    ));
    blocks.push(reject_block(
        "reject.reserved",
        "packet.frame with reserved byte 6 set.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[6] = 1),
    ));
    blocks.push(reject_block(
        "reject.counter_too_high",
        "packet.frame with counter 2^32.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[52] = 1),
    ));
    blocks.push(reject_block(
        "reject.hello_with_pc_session",
        "packet.frame relabelled as HELLO (HELLO must have an all-zero PC session).",
        "pc",
        "hello",
        "header",
        &edited(&|p| p[5] = PacketType::Hello as u8),
    ));
    blocks.push(reject_block(
        "reject.frame_without_pc_session",
        "packet.frame with the PC session zeroed.",
        "pc",
        "phone_to_pc",
        "header",
        &edited(&|p| p[32..48].fill(0)),
    ));
    {
        let other = PairingKey::from_bytes([0xff; 32]);
        let mut h = frame_h;
        h.key_id = other.key_id().unwrap();
        let (other_up, _) = other
            .session_key_bytes(&phone_session(), &pc_session())
            .unwrap();
        let p = wire::seal(
            &AesGcmKey::new(&other_up).unwrap(),
            &h,
            &body::encode(&Body::Frame(Box::new(frame_body()))),
        )
        .unwrap();
        blocks.push(reject_block(
            "reject.other_pairing",
            "A frame sealed under another pairing key (ff ff .. ff): unknown key ID.",
            "pc",
            "phone_to_pc",
            "key_id",
            &p,
        ));
        let mut h2 = frame_h;
        h2.key_id = KeyId([0; 8]);
        let p2 = seal_raw(
            "phone_to_pc",
            &h2,
            &body::encode(&Body::Frame(Box::new(frame_body()))),
        );
        blocks.push(reject_block(
            "reject.zero_key_id",
            "A frame with key ID 00..00.",
            "pc",
            "phone_to_pc",
            "key_id",
            &p2,
        ));
    }
    {
        let h = header(PacketType::Status, 3);
        let p = seal_raw(
            "phone_to_pc",
            &h,
            &body::encode(&Body::Status(status_body())),
        );
        blocks.push(reject_block(
            "reject.wrong_direction_key",
            "A STATUS sealed with the phone-to-PC key; the phone opens STATUS with pc_to_phone.",
            "phone",
            "pc_to_phone",
            "auth",
            &p,
        ));
    }
    let body_reject = |name: &str, note: &str, counter: u64, plain: Vec<u8>| {
        let p = seal_raw("phone_to_pc", &header(PacketType::Frame, counter), &plain);
        reject_block(name, note, "pc", "phone_to_pc", "body", &p)
    };
    blocks.push(body_reject(
        "reject.nan",
        "FRAME whose FACE_POSE starts with a NaN.",
        3,
        frame_records_edit(|r| {
            for (t, v) in r.iter_mut() {
                if *t == tag::FACE_POSE {
                    v[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
                }
            }
        }),
    ));
    blocks.push(body_reject(
        "reject.infinity",
        "FRAME with an infinite blendshape.",
        4,
        frame_records_edit(|r| {
            for (t, v) in r.iter_mut() {
                if *t == tag::BLENDSHAPES {
                    v[4..8].copy_from_slice(&f32::INFINITY.to_le_bytes());
                }
            }
        }),
    ));
    blocks.push(body_reject(
        "reject.duplicate_record",
        "FRAME with PHONE_CLOCK twice.",
        5,
        frame_records_edit(|r| {
            let first = r[0].clone();
            r.push(first);
        }),
    ));
    blocks.push(body_reject(
        "reject.missing_camera",
        "FRAME without CAMERA.",
        6,
        frame_records_edit(|r| r.retain(|(t, _)| *t != tag::CAMERA)),
    ));
    blocks.push(body_reject(
        "reject.face_incomplete",
        "FRAME with FACE_POSE and BLENDSHAPES but no EYES.",
        7,
        frame_records_edit(|r| r.retain(|(t, _)| *t != tag::EYES)),
    ));
    blocks.push(body_reject(
        "reject.short_record",
        "FRAME whose FACE_POSE is 60 bytes.",
        8,
        frame_records_edit(|r| {
            for (t, v) in r.iter_mut() {
                if *t == tag::FACE_POSE {
                    v.truncate(60);
                }
            }
        }),
    ));
    blocks.push(body_reject(
        "reject.record_overrun",
        "FRAME whose last record claims 4 more bytes than remain.",
        9,
        {
            let mut plain = body::encode(&Body::Frame(Box::new(frame_body())));
            // The last record is GRAVITY (12 bytes); its length field sits 14 bytes from the end.
            let at = plain.len() - 14;
            plain[at..at + 2].copy_from_slice(&16u16.to_le_bytes());
            plain
        },
    ));
    blocks.push(body_reject(
        "reject.too_few_blendshapes",
        "FRAME whose BLENDSHAPES count is 51.",
        10,
        frame_records_edit(|r| {
            for (t, v) in r.iter_mut() {
                if *t == tag::BLENDSHAPES {
                    v[0] = 51;
                    v.truncate(4 + 4 * 51);
                }
            }
        }),
    ));
    blocks.push(body_reject(
        "reject.zero_tag",
        "FRAME with an extra record of tag 0.",
        11,
        frame_records_edit(|r| r.push((0, vec![]))),
    ));

    // Accepted variations: unknown records are skipped, known records may be longer.
    {
        let plain = frame_records_edit(|r| {
            r.push((0x0100, vec![1, 2, 3, 4, 5]));
            r.push((0x8001, vec![]));
            for (t, v) in r.iter_mut() {
                if *t == tag::CAMERA {
                    v.extend_from_slice(&[0xee; 8]);
                }
            }
            r.reverse();
        });
        let h = header(PacketType::Frame, 12);
        let p = seal_raw("phone_to_pc", &h, &plain);
        let mut b = Block::new("accept.extended_frame").note(
            "Must be accepted and decode to the same fields as packet.frame: records in reverse order, \
             two unknown records (0x0100, 0x8001) and 8 extra bytes at the end of CAMERA.",
        );
        b.put("receiver", "pc")
            .put("key", "phone_to_pc")
            .put("same_fields_as", "packet.frame")
            .put("packet", hex::encode(&p));
        blocks.push(b);
    }

    // Replay window.
    {
        let counters = [10u64, 5, 7, 5, 100, 37, 36, 10, 101, 99, 99, 1000, 937, 936];
        let mut w = ReplayWindow::new();
        let accepted: Vec<String> = counters
            .iter()
            .map(|c| if w.accept(*c) { "1" } else { "0" }.to_string())
            .collect();
        let mut b = Block::new("replay")
            .note("Counters arriving in this order under one key (all authentic); 1 = accepted.");
        b.put(
            "counters",
            counters
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
        .put("accepted", accepted.join(","));
        blocks.push(b);
    }

    // Clock.
    {
        let clock = PhoneClock {
            send_ns: 1_000_050_000_000,
            echo_pc_ns: 5_000_000_000,
            echo_hold_ns: 20_000_000,
        };
        let arrival = 5_026_000_000u64;
        let s = gaze_phone::clock::sample(&clock, arrival).unwrap();
        let mut b = Block::new("clock")
            .note("packet.frame's PHONE_CLOCK, arriving at PC time 5026000000 ns.");
        b.put("send_ns", clock.send_ns.to_string())
            .put("echo_pc_ns", clock.echo_pc_ns.to_string())
            .put("echo_hold_ns", clock.echo_hold_ns.to_string())
            .put("arrival_pc_ns", arrival.to_string())
            .put("offset_ns", s.offset_ns.to_string())
            .put("delay_ns", s.delay_ns.to_string())
            .put("capture_ns", "1000033000000")
            .put(
                "capture_pc_ns",
                (1_000_033_000_000i64 - s.offset_ns).to_string(),
            );
        blocks.push(b);
    }

    // Geometry.
    {
        let mut b = Block::new("geometry").note(
            "FACE_POSE = inverse(ARCamera.transform) * ARFaceAnchor.transform; matches packet.frame.",
        );
        let pose = match &frame_body().face {
            Some(f) => f.pose,
            None => unreachable!(),
        };
        b.put("camera_transform", f32s(&camera_world()))
            .put("anchor_transform", f32s(&anchor_world()))
            .put("face_pose", f32s(&pose))
            .put(
                "face_position_in_camera",
                f32s(&geometry::translation(&pose)),
            );
        blocks.push(b);
    }

    // Orientation.
    for (name, device) in [
        ("orientation.portrait", [0.0f32, -1.0, 0.0]),
        ("orientation.portrait_upside_down", [0.0, 1.0, 0.0]),
        ("orientation.landscape_camera_left", [-1.0, 0.0, 0.0]),
        ("orientation.landscape_camera_right", [1.0, 0.0, 0.0]),
        ("orientation.face_up", [0.0, 0.0, -1.0]),
        ("orientation.tilted_portrait", [0.0, -0.96875, -0.25]),
    ] {
        let cam = geometry::core_motion_gravity_to_camera(device);
        let o = geometry::coarse_orientation(cam)
            .map(|o| o.name().to_string())
            .unwrap_or("none".into());
        let mut b = Block::new(name);
        b.put("core_motion_gravity", f32s(&device))
            .put("camera_gravity", f32s(&cam))
            .put("coarse", o);
        blocks.push(b);
    }

    blocks
}

// ---------------------------------------------------------------------------------------------
// Reading the file

type Parsed = Vec<(String, Vec<(String, String)>)>;

fn parse_file(text: &str) -> Parsed {
    let mut out: Parsed = Vec::new();
    for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            out.push((name.to_string(), Vec::new()));
            continue;
        }
        let (k, v) = line
            .split_once(" = ")
            .unwrap_or_else(|| panic!("bad line {line:?}"));
        out.last_mut()
            .expect("entry before first block")
            .1
            .push((k.to_string(), v.to_string()));
    }
    out
}

fn get<'a>(entries: &'a [(String, String)], key: &str) -> &'a str {
    entries
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .unwrap_or_else(|| panic!("missing {key}"))
}

fn block<'a>(file: &'a Parsed, name: &str) -> &'a [(String, String)] {
    &file
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("missing block {name}"))
        .1
}

fn bytes(s: &str) -> Vec<u8> {
    hex::decode(s).expect("hex")
}

/// Runs a receiver's checks in order and returns the stage that dropped the datagram, or the
/// decoded body.
fn receive(file: &Parsed, receiver: &str, key: &str, packet: &[u8]) -> Result<Body, &'static str> {
    let keys = block(file, "keys");
    let h = Header::parse(packet).map_err(|_| "header")?;
    let direction_ok = match receiver {
        "pc" => h.packet_type.sent_by_phone(),
        "phone" => h.packet_type.sent_by_pc(),
        _ => panic!("receiver"),
    };
    if !direction_ok {
        return Err("header");
    }
    if hex::encode(&h.key_id.0) != get(keys, "key_id") {
        return Err("key_id");
    }
    let k: [u8; 32] = bytes(get(keys, key)).try_into().unwrap();
    let plain = wire::open(&AesGcmKey::new(&k).unwrap(), &h, packet).map_err(|_| "auth")?;
    body::decode(h.packet_type, &plain).map_err(|_| "body")
}

#[test]
fn vectors_file_is_current() {
    let generated = render(&build());
    let path = vectors_path();
    if std::env::var_os(ENV_WRITE).is_some() {
        std::fs::write(&path, &generated).unwrap();
        return;
    }
    let on_disk = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| {
            panic!(
                "{}: {e}; run with {ENV_WRITE}=1 to create it",
                path.display()
            )
        })
        .replace("\r\n", "\n");
    assert!(
        on_disk == generated,
        "{} differs from what the code produces; if the change is deliberate, run with {ENV_WRITE}=1",
        path.display()
    );
}

#[test]
fn vectors_file_verifies() {
    let text = std::fs::read_to_string(vectors_path()).expect("vectors file");
    let file = parse_file(&text);

    // Primitives.
    let b = block(&file, "primitive.aes256gcm");
    let k = AesGcmKey::new(&bytes(get(b, "key")).try_into().unwrap()).unwrap();
    let mut sealed = Vec::new();
    k.seal(
        &bytes(get(b, "nonce")).try_into().unwrap(),
        &bytes(get(b, "aad")),
        &bytes(get(b, "plaintext")),
        &mut sealed,
    )
    .unwrap();
    assert_eq!(
        hex::encode(&sealed),
        format!("{}{}", get(b, "ciphertext"), get(b, "tag"))
    );
    // The published values, independently of the generator.
    assert_eq!(get(b, "tag"), "76fc6ece0f4e1768cddf8853bb2d551b");
    assert_eq!(
        get(block(&file, "primitive.hkdf_sha256_case1"), "okm"),
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
    );

    // Pairing.
    let p = block(&file, "pairing");
    let info = PairingInfo::parse(get(p, "pairing_string")).unwrap();
    assert_eq!(hex::encode(info.key.as_bytes()), get(p, "pairing_key"));
    assert_eq!(info.port.to_string(), get(p, "port"));
    assert_eq!(
        pairing::parse_pairing_code(get(p, "pairing_code_grouped")).unwrap(),
        info.key
    );
    assert_eq!(
        pairing::parse_pairing_code(get(p, "pairing_code_typed")).unwrap(),
        info.key
    );
    for (name, entries) in file
        .iter()
        .filter(|(n, _)| n.starts_with("pairing.reject."))
    {
        assert!(
            PairingInfo::parse(get(entries, "pairing_string")).is_err(),
            "{name}"
        );
    }

    // Keys.
    let keys = block(&file, "keys");
    let pk = PairingKey::from_bytes(bytes(get(keys, "pairing_key")).try_into().unwrap());
    assert_eq!(hex::encode(&pk.key_id().unwrap().0), get(keys, "key_id"));
    let ps = SessionId(bytes(get(keys, "phone_session")).try_into().unwrap());
    let cs = SessionId(bytes(get(keys, "pc_session")).try_into().unwrap());
    assert_eq!(
        hex::encode(&pk.hello_key_bytes(&ps).unwrap()),
        get(keys, "hello")
    );
    let (up, down) = pk.session_key_bytes(&ps, &cs).unwrap();
    assert_eq!(hex::encode(&up), get(keys, "phone_to_pc"));
    assert_eq!(hex::encode(&down), get(keys, "pc_to_phone"));

    // Packets.
    let mut packets = 0;
    for (name, entries) in file.iter().filter(|(n, _)| n.starts_with("packet.")) {
        packets += 1;
        let packet = bytes(get(entries, "packet"));
        let receiver = if get(entries, "key") == "pc_to_phone" {
            "phone"
        } else {
            "pc"
        };
        let decoded = receive(&file, receiver, get(entries, "key"), &packet)
            .unwrap_or_else(|s| panic!("{name}: {s}"));
        assert_eq!(
            hex::encode(&body::encode(&decoded)),
            get(entries, "body"),
            "{name}: re-encoding"
        );
        for (k, v) in fields(&decoded) {
            assert_eq!(get(entries, &k), v, "{name}: {k}");
        }
        let h = Header::parse(&packet).unwrap();
        assert_eq!(h.counter.to_string(), get(entries, "header.counter"));
        assert_eq!(hex::encode(&wire::nonce(h.counter)), get(entries, "nonce"));
    }
    assert_eq!(packets, 7);

    // Rejects.
    let mut rejects = 0;
    for (name, entries) in file.iter().filter(|(n, _)| n.starts_with("reject.")) {
        rejects += 1;
        let got = receive(
            &file,
            get(entries, "receiver"),
            get(entries, "key"),
            &bytes(get(entries, "packet")),
        );
        assert_eq!(got.err(), Some(get(entries, "stage")), "{name}");
    }
    assert!(rejects >= 20, "{rejects}");

    // Accepted variation.
    let a = block(&file, "accept.extended_frame");
    let got = receive(&file, "pc", "phone_to_pc", &bytes(get(a, "packet"))).expect("accepted");
    let reference = block(&file, get(a, "same_fields_as"));
    for (k, v) in fields(&got) {
        assert_eq!(get(reference, &k), v, "{k}");
    }

    // Replay.
    let r = block(&file, "replay");
    let mut w = ReplayWindow::new();
    let got: Vec<&str> = get(r, "counters")
        .split(',')
        .map(|c| {
            if w.accept(c.parse().unwrap()) {
                "1"
            } else {
                "0"
            }
        })
        .collect();
    assert_eq!(got.join(","), get(r, "accepted"));
    assert_eq!(get(r, "accepted"), "1,1,1,0,1,1,0,0,1,1,0,1,1,0");

    // Clock.
    let c = block(&file, "clock");
    let n = |k: &str| get(c, k).parse::<u64>().unwrap();
    let s = gaze_phone::clock::sample(
        &PhoneClock {
            send_ns: n("send_ns"),
            echo_pc_ns: n("echo_pc_ns"),
            echo_hold_ns: n("echo_hold_ns"),
        },
        n("arrival_pc_ns"),
    )
    .unwrap();
    assert_eq!(s.offset_ns.to_string(), get(c, "offset_ns"));
    assert_eq!(s.delay_ns.to_string(), get(c, "delay_ns"));

    // Geometry.
    let g = block(&file, "geometry");
    let m = |k: &str| -> Mat4 {
        get(g, k)
            .split(',')
            .map(|v| v.parse::<f32>().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    };
    let pose = geometry::mul(
        &geometry::rigid_inverse(&m("camera_transform")),
        &m("anchor_transform"),
    );
    assert_eq!(f32s(&no_negative_zero(pose)), get(g, "face_pose"));
    assert_eq!(
        get(g, "face_pose"),
        get(block(&file, "packet.frame"), "field.face_pose")
    );
}

#[test]
fn frame_fits_the_send_limit() {
    let p = seal_raw(
        "phone_to_pc",
        &header(PacketType::Frame, 0),
        &body::encode(&Body::Frame(Box::new(frame_body()))),
    );
    assert!(p.len() <= wire::MAX_SEND_DATAGRAM, "{}", p.len());
}
