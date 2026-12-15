//! The PC's side of the session layer (specification sections 5.1, 8.2 and 9) as a state
//! machine: a datagram, its source and the time go in; the replies to send and what happened
//! come out. There is no socket and no clock here, so every rule is tested without a network;
//! the app's receiver thread owns the socket and feeds [`Receiver`].
//!
//! * Every datagram goes through the receive order of section 5.1, and anything that fails a
//!   step is dropped without a reply ([`Dropped`] says which step).
//! * One sender: at most one active session; up to [`MAX_PENDING`] welcomed sessions wait for
//!   their first FRAME, and only that FRAME ends a previous active session.
//! * Rate limits: HELLO decryptions, WELCOMEs per session and WELCOMEs in total.
//! * STATUS every [`STATUS_INTERVAL_MS`] to the newest authenticated source of the active
//!   session; the session ends after [`SESSION_TIMEOUT_MS`] without a valid FRAME.
//! * Capture times are moved to the PC clock with the round-trip offset of section 9.
//!
//! Times are nanoseconds of the caller's monotonic clock (any origin); 0 is not used as a
//! time on the wire, so callers start their clock at 1 or later.

use std::collections::VecDeque;
use std::net::SocketAddr;

use crate::body::{
    self, Body, BodyError, Bye, ByeReason, Frame, PcClock, PcState, PcStatus, Status, Welcome,
    WelcomeInfo,
};
use crate::clock::OffsetEstimator;
use crate::cng::{AesGcmKey, CryptoError};
use crate::keys::{KeyId, PairingKey, SessionId};
use crate::pairing::is_local_source;
use crate::replay::ReplayWindow;
use crate::wire::{self, Header, MAX_COUNTER, MAX_DATAGRAM, PacketType, WireError};

/// How often the PC sends STATUS to the active session (WELCOME_INFO).
pub const STATUS_INTERVAL_MS: u16 = 500;
/// A session without a valid FRAME for this long is over (WELCOME_INFO).
pub const SESSION_TIMEOUT_MS: u16 = 3000;
/// A HELLO of a new phone session is answered only if the active session has been without a
/// valid FRAME for at least this long.
pub const TAKEOVER_QUIET_MS: u64 = 1000;
/// Welcomed sessions waiting for their first FRAME.
pub const MAX_PENDING: usize = 4;
/// HELLO decryptions (each needs a key derivation) per second.
pub const MAX_HELLO_OPENS_PER_SECOND: usize = 20;
/// WELCOMEs per second, all sessions together.
pub const MAX_WELCOMES_PER_SECOND: usize = 8;
/// Smallest spacing of two WELCOMEs to one phone session.
pub const WELCOME_SPACING_MS: u64 = 250;
/// Largest plausible time from capture to sending on the phone (section 9).
pub const MAX_PHONE_LATENCY_NS: u64 = 1_000_000_000;
/// Clock samples are kept for this long; the one with the smallest delay is used.
pub const CLOCK_WINDOW_NS: u64 = 10_000_000_000;

const MS: u64 = 1_000_000;
const SECOND: u64 = 1_000_000_000;

/// Why a datagram was dropped (each is a step of section 5.1, or a rule of section 8.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dropped {
    /// Step 1: the source address is not on the local network.
    NotLocal,
    /// Steps 2, 3 and 5: size, magic, version, reserved bytes, type, counter or session IDs.
    Header(WireError),
    /// Step 4: a type the PC does not receive.
    Direction(PacketType),
    /// Step 6: there is no pairing.
    NotPaired,
    /// Step 6: another pairing's key ID.
    KeyId,
    /// Step 7: too many HELLO decryptions this second.
    HelloRateLimit,
    /// Section 8.2: a new phone session while the active one is live.
    Busy,
    /// Step 7: not a session this process created.
    UnknownSession,
    /// Steps 8 and 10: a counter the replay window refuses.
    Replay,
    /// Step 9: did not authenticate.
    Auth,
    /// Step 11: the body does not decode.
    Body(BodyError),
    /// A HELLO whose version range does not include version 1.
    Unsupported,
    /// A cryptographic primitive failed (CNG error).
    Crypto(CryptoError),
}

impl Dropped {
    /// Short label for logs and counters.
    pub fn label(&self) -> &'static str {
        match self {
            Self::NotLocal => "not from the local network",
            Self::Header(_) => "malformed header",
            Self::Direction(_) => "wrong direction",
            Self::NotPaired => "not paired",
            Self::KeyId => "another pairing",
            Self::HelloRateLimit => "HELLO rate limit",
            Self::Busy => "another phone is streaming",
            Self::UnknownSession => "unknown session",
            Self::Replay => "replayed or too old",
            Self::Auth => "did not authenticate",
            Self::Body(_) => "invalid body",
            Self::Unsupported => "unsupported version",
            Self::Crypto(_) => "crypto failure",
        }
    }

    fn index(&self) -> usize {
        match self {
            Self::NotLocal => 0,
            Self::Header(_) => 1,
            Self::Direction(_) => 2,
            Self::NotPaired => 3,
            Self::KeyId => 4,
            Self::HelloRateLimit => 5,
            Self::Busy => 6,
            Self::UnknownSession => 7,
            Self::Replay => 8,
            Self::Auth => 9,
            Self::Body(_) => 10,
            Self::Unsupported => 11,
            Self::Crypto(_) => 12,
        }
    }
}

/// Number of [`Dropped`] kinds.
pub const DROP_KINDS: usize = 13;

/// What the phone said about itself in HELLO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhoneInfo {
    /// Source of its newest authenticated packet (where replies go).
    pub peer: SocketAddr,
    /// APP_VERSION, if sent.
    pub app_version: Option<String>,
    /// DEVICE_MODEL, if sent.
    pub device_model: Option<String>,
    /// OS_VERSION, if sent.
    pub os_version: Option<String>,
    /// Frames per second of the phone's video format (0 = unknown).
    pub nominal_fps: u16,
    /// HELLO_INFO capability bits.
    pub capabilities: u32,
}

/// Where a frame's PC time came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeSource {
    /// Capture time moved to the PC clock with the round-trip offset (section 9).
    Corrected,
    /// No offset yet: arrival time minus the phone's own capture-to-send time.
    Estimated,
    /// The phone's two times are not on one clock: arrival time.
    Arrival,
}

/// A FRAME of the active session, newer than every FRAME used before.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameEvent {
    /// The decoded frame.
    pub frame: Box<Frame>,
    /// Its counter.
    pub counter: u64,
    /// When it arrived (caller's clock, ns).
    pub arrival_ns: u64,
    /// When it was captured, on the caller's clock (ns); never after `arrival_ns`.
    pub capture_pc_ns: u64,
    /// How `capture_pc_ns` was found.
    pub time: TimeSource,
}

/// Why the active session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    /// No valid FRAME for [`SESSION_TIMEOUT_MS`].
    Timeout,
    /// The phone sent BYE.
    Bye(ByeReason),
    /// Another session of the same pairing sent its first FRAME.
    Replaced,
    /// The PC stopped listening ([`Receiver::close`]).
    Closed,
    /// The pairing was removed or replaced ([`Receiver::set_key`]).
    Unpaired,
}

/// Something the caller should know about.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A session became the active one (its first FRAME arrived).
    Connected(PhoneInfo),
    /// A FRAME to use.
    Frame(FrameEvent),
    /// The active session ended.
    Ended(EndReason),
    /// The active session's capture and send times are not on one clock; arrival times are
    /// used from now on (reported once per session).
    ClockUnusable,
}

/// A datagram to send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    /// Destination.
    pub to: SocketAddr,
    /// The datagram.
    pub datagram: Vec<u8>,
}

/// What one call produced.
#[derive(Debug, Default)]
pub struct Output {
    /// Datagrams to send, in order.
    pub replies: Vec<Reply>,
    /// Events, in order.
    pub events: Vec<Event>,
}

/// Datagrams dropped, by kind ([`Dropped::label`] names them).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DropCounts {
    counts: [u64; DROP_KINDS],
    labels: [&'static str; DROP_KINDS],
}

impl DropCounts {
    fn add(&mut self, d: &Dropped) {
        let i = d.index();
        self.counts[i] += 1;
        self.labels[i] = d.label();
    }

    /// Total dropped.
    pub fn total(&self) -> u64 {
        self.counts.iter().sum()
    }

    /// `(label, count)` for every kind seen.
    pub fn nonzero(&self) -> Vec<(&'static str, u64)> {
        self.counts.iter().zip(self.labels).filter(|(c, _)| **c > 0).map(|(c, l)| (l, *c)).collect()
    }
}

struct Session {
    phone: SessionId,
    pc: SessionId,
    hello_key: AesGcmKey,
    up: AesGcmKey,
    down: AesGcmKey,
    hello_replay: ReplayWindow,
    up_replay: ReplayWindow,
    down_counter: u64,
    info: PhoneInfo,
    /// Pending: when it was created or last said HELLO.
    refreshed_ns: u64,
    /// Active: the newest valid FRAME.
    last_frame_ns: u64,
    last_welcome_ns: Option<u64>,
    newest_used: Option<u64>,
    frames_received: u32,
    /// `send_ns` of the newest accepted HELLO or FRAME, and when it arrived.
    echo: Option<(u64, u64)>,
    clock: OffsetEstimator,
    clock_unusable: bool,
    next_status_ns: u64,
}

impl Session {
    fn pc_clock(&self, now: u64) -> PcClock {
        let (echo_phone_ns, echo_hold_ns) = match self.echo {
            Some((send, arrival)) => (send, now.saturating_sub(arrival)),
            None => (0, 0),
        };
        PcClock { pc_ns: now.max(1), echo_phone_ns, echo_hold_ns }
    }

    fn seal(&mut self, key_id: KeyId, body: &Body) -> Option<Vec<u8>> {
        let header = Header {
            packet_type: body.packet_type(),
            key_id,
            phone_session: self.phone,
            pc_session: self.pc,
            counter: self.down_counter,
        };
        let datagram = wire::seal(&self.down, &header, &body::encode(body)).ok()?;
        self.down_counter += 1;
        Some(datagram)
    }
}

/// The PC side of the protocol for one pairing (see the module docs).
pub struct Receiver {
    key: Option<(PairingKey, KeyId)>,
    active: Option<Session>,
    pending: VecDeque<Session>,
    hello_opens: VecDeque<u64>,
    welcomes: VecDeque<u64>,
    state: PcState,
    app_version: Option<String>,
    drops: DropCounts,
}

impl Receiver {
    /// A receiver without a pairing; `app_version` goes into WELCOME.
    pub fn new(app_version: Option<String>) -> Self {
        Self {
            key: None,
            active: None,
            pending: VecDeque::new(),
            hello_opens: VecDeque::new(),
            welcomes: VecDeque::new(),
            state: PcState::CONNECTED,
            app_version,
            drops: DropCounts::default(),
        }
    }

    /// Uses `key` from now on (`None`: unpaired). A different key (or none) ends every
    /// session; the active one is told with BYE reason UNPAIRED first (section 3.6).
    pub fn set_key(&mut self, key: Option<PairingKey>, out: &mut Output) -> Result<(), CryptoError> {
        let new = match key {
            Some(k) => {
                let id = k.key_id()?;
                Some((k, id))
            }
            None => None,
        };
        let same = match (&self.key, &new) {
            (Some((_, a)), Some((_, b))) => a == b,
            (None, None) => true,
            _ => false,
        };
        if !same {
            self.end_all(ByeReason::UNPAIRED, EndReason::Unpaired, out);
        }
        self.key = new;
        Ok(())
    }

    /// Whether a pairing key is set.
    pub fn is_paired(&self) -> bool {
        self.key.is_some()
    }

    /// The state reported in WELCOME and STATUS.
    pub fn set_state(&mut self, state: PcState) {
        self.state = state;
    }

    /// The active session's phone, if any.
    pub fn active(&self) -> Option<&PhoneInfo> {
        self.active.as_ref().map(|s| &s.info)
    }

    /// Welcomed sessions without a FRAME yet.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Dropped datagrams so far.
    pub fn drops(&self) -> &DropCounts {
        &self.drops
    }

    /// Ends every session before the socket closes: BYE reason PC_STOPPED_LISTENING to the
    /// active one.
    pub fn close(&mut self, out: &mut Output) {
        self.end_all(ByeReason::PC_STOPPED_LISTENING, EndReason::Closed, out);
    }

    fn end_all(&mut self, reason: ByeReason, end: EndReason, out: &mut Output) {
        if let Some(mut s) = self.active.take() {
            if let Some((_, key_id)) = &self.key
                && let Some(d) = s.seal(*key_id, &Body::Bye(Bye { reason }))
            {
                out.replies.push(Reply { to: s.info.peer, datagram: d });
            }
            out.events.push(Event::Ended(end));
        }
        self.pending.clear();
    }

    /// The next time [`Self::tick`] has something to do.
    pub fn next_deadline(&self) -> Option<u64> {
        let timeout = u64::from(SESSION_TIMEOUT_MS) * MS;
        let active = self.active.as_ref().map(|s| s.next_status_ns.min(s.last_frame_ns + timeout));
        let pending = self.pending.iter().map(|s| s.refreshed_ns + timeout).min();
        [active, pending].into_iter().flatten().min()
    }

    /// Timers: expires pending sessions, ends a silent active session (silently, section 8.2)
    /// and sends STATUS when due.
    pub fn tick(&mut self, now: u64, out: &mut Output) {
        let timeout = u64::from(SESSION_TIMEOUT_MS) * MS;
        self.pending.retain(|s| now < s.refreshed_ns + timeout);
        let expired = self.active.as_ref().is_some_and(|s| now >= s.last_frame_ns + timeout || s.down_counter > MAX_COUNTER);
        if expired {
            self.active = None;
            out.events.push(Event::Ended(EndReason::Timeout));
        }
        let state = self.state;
        if let (Some(s), Some((_, key_id))) = (self.active.as_mut(), &self.key)
            && now >= s.next_status_ns
        {
            s.next_status_ns = now + u64::from(STATUS_INTERVAL_MS) * MS;
            let status = Body::Status(Status {
                clock: s.pc_clock(now),
                status: PcStatus { state, frames_received: s.frames_received, last_frame_counter: s.newest_used.unwrap_or(0) },
            });
            if let Some(d) = s.seal(*key_id, &status) {
                out.replies.push(Reply { to: s.info.peer, datagram: d });
            }
        }
    }

    /// One received datagram from `from` at `now`. `Err` says why it was dropped (nothing was
    /// sent for it); replies and events go to `out`.
    pub fn handle(&mut self, datagram: &[u8], from: SocketAddr, now: u64, out: &mut Output) -> Result<(), Dropped> {
        let r = self.handle_inner(datagram, from, now, out);
        if let Err(d) = &r {
            self.drops.add(d);
        }
        r
    }

    fn handle_inner(&mut self, datagram: &[u8], from: SocketAddr, now: u64, out: &mut Output) -> Result<(), Dropped> {
        // 1. Local source.
        if !is_local_source(from.ip()) {
            return Err(Dropped::NotLocal);
        }
        // 2, 3, 5. Size, magic, version, reserved, type, counter, session IDs.
        let header = Header::parse(datagram).map_err(Dropped::Header)?;
        // 4. Direction.
        if !header.packet_type.sent_by_phone() {
            return Err(Dropped::Direction(header.packet_type));
        }
        // 6. Key ID.
        let Some((_, key_id)) = &self.key else { return Err(Dropped::NotPaired) };
        if header.key_id != *key_id {
            return Err(Dropped::KeyId);
        }
        match header.packet_type {
            PacketType::Hello => self.on_hello(datagram, &header, from, now, out),
            _ => self.on_session_packet(datagram, &header, from, now, out),
        }
    }

    fn on_hello(&mut self, datagram: &[u8], header: &Header, from: SocketAddr, now: u64, out: &mut Output) -> Result<(), Dropped> {
        let key_id = self.key.as_ref().map(|(_, id)| *id).ok_or(Dropped::NotPaired)?;
        let known = self.active.as_ref().is_some_and(|s| s.phone == header.phone_session)
            || self.pending.iter().any(|s| s.phone == header.phone_session);
        if known {
            let s = self.session_by_phone(&header.phone_session).ok_or(Dropped::UnknownSession)?;
            // 8.
            if !s.hello_replay.check(header.counter) {
                return Err(Dropped::Replay);
            }
            // 9.
            let body = wire::open(&s.hello_key, header, datagram).map_err(|_| Dropped::Auth)?;
            // 10.
            if !s.hello_replay.accept(header.counter) {
                return Err(Dropped::Replay);
            }
            // 11.
            let hello = match body::decode(PacketType::Hello, &body).map_err(Dropped::Body)? {
                Body::Hello(h) => h,
                _ => return Err(Dropped::Body(BodyError::WrongType(PacketType::Hello))),
            };
            if !(hello.info.min_version..=hello.info.max_version).contains(&wire::VERSION) {
                return Err(Dropped::Unsupported);
            }
            s.info.peer = from;
            s.echo = Some((hello.clock.send_ns, now));
            s.refreshed_ns = now;
            self.welcome(&header.phone_session, key_id, now, out);
            return Ok(());
        }
        // A new phone session: only while no session is live (section 8.2).
        if self.active.as_ref().is_some_and(|s| now < s.last_frame_ns + TAKEOVER_QUIET_MS * MS) {
            return Err(Dropped::Busy);
        }
        // 7. The hello key, rate-limited.
        while self.hello_opens.front().is_some_and(|t| *t + SECOND <= now) {
            self.hello_opens.pop_front();
        }
        if self.hello_opens.len() >= MAX_HELLO_OPENS_PER_SECOND {
            return Err(Dropped::HelloRateLimit);
        }
        self.hello_opens.push_back(now);
        let (key, _) = self.key.as_ref().ok_or(Dropped::NotPaired)?;
        let hello_key = key.hello_key(&header.phone_session).map_err(Dropped::Crypto)?;
        // 8 (nothing seen under this key yet), 9.
        let body = wire::open(&hello_key, header, datagram).map_err(|_| Dropped::Auth)?;
        // 10.
        let mut hello_replay = ReplayWindow::new();
        hello_replay.accept(header.counter);
        // 11.
        let hello = match body::decode(PacketType::Hello, &body).map_err(Dropped::Body)? {
            Body::Hello(h) => h,
            _ => return Err(Dropped::Body(BodyError::WrongType(PacketType::Hello))),
        };
        if !(hello.info.min_version..=hello.info.max_version).contains(&wire::VERSION) {
            return Err(Dropped::Unsupported);
        }
        let pc = SessionId::random().map_err(Dropped::Crypto)?;
        let keys = key.session_keys(&header.phone_session, &pc).map_err(Dropped::Crypto)?;
        let session = Session {
            phone: header.phone_session,
            pc,
            hello_key,
            up: keys.phone_to_pc,
            down: keys.pc_to_phone,
            hello_replay,
            up_replay: ReplayWindow::new(),
            down_counter: 0,
            info: PhoneInfo {
                peer: from,
                app_version: hello.app_version,
                device_model: hello.device_model,
                os_version: hello.os_version,
                nominal_fps: hello.info.nominal_fps,
                capabilities: hello.info.capabilities,
            },
            refreshed_ns: now,
            last_frame_ns: now,
            last_welcome_ns: None,
            newest_used: None,
            frames_received: 0,
            echo: Some((hello.clock.send_ns, now)),
            clock: OffsetEstimator::new(CLOCK_WINDOW_NS, 1024),
            clock_unusable: false,
            next_status_ns: now,
        };
        if self.pending.len() >= MAX_PENDING {
            self.pending.pop_front();
        }
        self.pending.push_back(session);
        self.welcome(&header.phone_session, key_id, now, out);
        Ok(())
    }

    fn session_by_phone(&mut self, phone: &SessionId) -> Option<&mut Session> {
        if self.active.as_ref().is_some_and(|s| s.phone == *phone) {
            return self.active.as_mut();
        }
        self.pending.iter_mut().find(|s| s.phone == *phone)
    }

    /// Sends WELCOME to the session of `phone` unless a rate limit says no.
    fn welcome(&mut self, phone: &SessionId, key_id: KeyId, now: u64, out: &mut Output) {
        while self.welcomes.front().is_some_and(|t| *t + SECOND <= now) {
            self.welcomes.pop_front();
        }
        if self.welcomes.len() >= MAX_WELCOMES_PER_SECOND {
            return;
        }
        let state = self.state;
        let app_version = self.app_version.clone();
        let Some(s) = self.session_by_phone(phone) else { return };
        if s.last_welcome_ns.is_some_and(|t| now < t + WELCOME_SPACING_MS * MS) {
            return;
        }
        let welcome = Body::Welcome(Welcome {
            info: WelcomeInfo {
                version: wire::VERSION,
                max_datagram: MAX_DATAGRAM as u16,
                status_interval_ms: STATUS_INTERVAL_MS,
                session_timeout_ms: SESSION_TIMEOUT_MS,
                requested_features: 0,
            },
            clock: s.pc_clock(now),
            status: PcStatus { state, frames_received: s.frames_received, last_frame_counter: s.newest_used.unwrap_or(0) },
            app_version,
        });
        if let Some(d) = s.seal(key_id, &welcome) {
            s.last_welcome_ns = Some(now);
            out.replies.push(Reply { to: s.info.peer, datagram: d });
            self.welcomes.push_back(now);
        }
    }

    fn on_session_packet(&mut self, datagram: &[u8], header: &Header, from: SocketAddr, now: u64, out: &mut Output) -> Result<(), Dropped> {
        let key_id = self.key.as_ref().map(|(_, id)| *id).ok_or(Dropped::NotPaired)?;
        let is_active = self.active.as_ref().is_some_and(|s| s.phone == header.phone_session && s.pc == header.pc_session);
        let pending_at = if is_active { None } else { self.pending.iter().position(|s| s.phone == header.phone_session && s.pc == header.pc_session) };
        // 7. Only sessions this process created.
        let s = match (is_active, pending_at) {
            (true, _) => self.active.as_mut().ok_or(Dropped::UnknownSession)?,
            (false, Some(i)) => &mut self.pending[i],
            (false, None) => return Err(Dropped::UnknownSession),
        };
        // 8.
        if !s.up_replay.check(header.counter) {
            return Err(Dropped::Replay);
        }
        // 9.
        let body = wire::open(&s.up, header, datagram).map_err(|_| Dropped::Auth)?;
        // 10.
        if !s.up_replay.accept(header.counter) {
            return Err(Dropped::Replay);
        }
        // 11.
        let body = body::decode(header.packet_type, &body).map_err(Dropped::Body)?;
        s.info.peer = from;
        match body {
            Body::Bye(b) if is_active => {
                let reason = b.reason;
                self.active = None;
                out.events.push(Event::Ended(EndReason::Bye(reason)));
            }
            Body::Bye(_) => {
                if let Some(i) = pending_at {
                    self.pending.remove(i);
                }
            }
            Body::Frame(frame) => {
                if let Some(i) = pending_at {
                    // The first FRAME: this session becomes the one sender.
                    let Some(new) = self.pending.remove(i) else { return Err(Dropped::UnknownSession) };
                    if let Some(mut old) = self.active.take() {
                        if let Some(d) = old.seal(key_id, &Body::Bye(Bye { reason: ByeReason::REPLACED })) {
                            out.replies.push(Reply { to: old.info.peer, datagram: d });
                        }
                        out.events.push(Event::Ended(EndReason::Replaced));
                    }
                    out.events.push(Event::Connected(new.info.clone()));
                    self.active = Some(new);
                }
                let s = self.active.as_mut().ok_or(Dropped::UnknownSession)?;
                s.last_frame_ns = now;
                s.frames_received = s.frames_received.wrapping_add(1);
                s.echo = Some((frame.clock.send_ns, now));
                s.clock.add(&frame.clock, now);
                if s.newest_used.is_some_and(|n| header.counter <= n) {
                    // Reordered: counted, not used (section 4.5).
                    return Ok(());
                }
                s.newest_used = Some(header.counter);
                let (capture_pc_ns, time) = capture_time(s, &frame, now, out);
                out.events.push(Event::Frame(FrameEvent { frame, counter: header.counter, arrival_ns: now, capture_pc_ns, time }));
            }
            other => return Err(Dropped::Body(BodyError::WrongType(other.packet_type()))),
        }
        Ok(())
    }
}

/// The capture time of `frame` on the PC clock (section 9).
fn capture_time(s: &mut Session, frame: &Frame, now: u64, out: &mut Output) -> (u64, TimeSource) {
    let latency = i128::from(frame.clock.send_ns) - i128::from(frame.state.capture_ns);
    if !s.clock_unusable && !(0..=i128::from(MAX_PHONE_LATENCY_NS)).contains(&latency) {
        s.clock_unusable = true;
        out.events.push(Event::ClockUnusable);
    }
    if s.clock_unusable {
        return (now, TimeSource::Arrival);
    }
    let earliest = i128::from(now.saturating_sub(MAX_PHONE_LATENCY_NS));
    let clamp = |t: i128| t.clamp(earliest, i128::from(now)) as u64;
    match s.clock.to_pc_ns(frame.state.capture_ns) {
        Some(t) => (clamp(t), TimeSource::Corrected),
        None => (clamp(i128::from(now) - latency), TimeSource::Estimated),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::PhoneSim;
    use std::net::{IpAddr, Ipv4Addr};

    const PHONE: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 20)), 50000);

    fn key() -> PairingKey {
        PairingKey::from_bytes([7; 32])
    }

    fn receiver() -> Receiver {
        let mut r = Receiver::new(Some("test".into()));
        r.set_key(Some(key()), &mut Output::default()).unwrap();
        r
    }

    /// HELLO → WELCOME → first FRAME: the phone is connected at `t` ms.
    fn connect(r: &mut Receiver, sim: &mut PhoneSim, t: u64) {
        let mut out = Output::default();
        r.handle(&sim.hello(t * MS), PHONE, t * MS, &mut out).unwrap();
        assert_eq!(out.replies.len(), 1);
        assert!(matches!(sim.receive(&out.replies[0].datagram, t * MS + 1), Some(Body::Welcome(_))));
        let mut out = Output::default();
        r.handle(&sim.frame(t * MS + 2, t * MS, None).unwrap(), PHONE, t * MS + 3, &mut out).unwrap();
        assert!(matches!(out.events[0], Event::Connected(_)), "{:?}", out.events);
    }

    #[test]
    fn handshake_frames_status_and_timeout() {
        let mut r = receiver();
        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 10);
        assert!(r.active().is_some());
        // STATUS at once (first tick), then every 500 ms.
        let mut out = Output::default();
        r.tick(20 * MS, &mut out);
        assert_eq!(out.replies.len(), 1);
        assert!(matches!(sim.receive(&out.replies[0].datagram, 21 * MS), Some(Body::Status(_))));
        let mut out = Output::default();
        r.tick(300 * MS, &mut out);
        assert!(out.replies.is_empty());
        // Frames arrive; a reordered one is not used.
        let f1 = sim.frame(400 * MS, 390 * MS, None).unwrap();
        let f2 = sim.frame(410 * MS, 400 * MS, None).unwrap();
        let mut out = Output::default();
        r.handle(&f2, PHONE, 420 * MS, &mut out).unwrap();
        r.handle(&f1, PHONE, 421 * MS, &mut out).unwrap();
        assert_eq!(out.events.iter().filter(|e| matches!(e, Event::Frame(_))).count(), 1);
        // A replay of f2 is dropped.
        assert_eq!(r.handle(&f2, PHONE, 422 * MS, &mut Output::default()), Err(Dropped::Replay));
        // A PC-direction type with a session ID: dropped at the direction step.
        let mut wrong = f2.clone();
        wrong[5] = PacketType::Status as u8;
        assert_eq!(r.handle(&wrong, PHONE, 422 * MS, &mut Output::default()), Err(Dropped::Direction(PacketType::Status)));
        // Silence: the session ends silently after 3 s.
        let mut out = Output::default();
        // (the reordered frame at 421 ms was valid, so it counts as the newest).
        r.tick(3420 * MS, &mut out);
        assert!(r.active().is_some());
        r.tick(3421 * MS, &mut out);
        assert!(r.active().is_none());
        assert!(out.events.contains(&Event::Ended(EndReason::Timeout)));
        assert!(out.replies.iter().all(|d| !matches!(sim.receive(&d.datagram, 0), Some(Body::Bye(_)))));
    }

    #[test]
    fn drops_follow_the_receive_order() {
        let mut r = Receiver::new(None);
        let mut sim = PhoneSim::new(key()).unwrap();
        let hello = sim.hello(MS);
        let mut out = Output::default();
        // Not paired.
        assert_eq!(r.handle(&hello, PHONE, MS, &mut out), Err(Dropped::NotPaired));
        r.set_key(Some(key()), &mut out).unwrap();
        // Public source first, whatever the content.
        let public: SocketAddr = "8.8.8.8:5000".parse().unwrap();
        assert_eq!(r.handle(&hello, public, MS, &mut out), Err(Dropped::NotLocal));
        assert_eq!(r.handle(b"garbage", public, MS, &mut out), Err(Dropped::NotLocal));
        // Size.
        assert!(matches!(r.handle(&[0u8; 10], PHONE, MS, &mut out), Err(Dropped::Header(WireError::Size(10)))));
        assert!(matches!(r.handle(&[0u8; 1473], PHONE, MS, &mut out), Err(Dropped::Header(WireError::Size(1473)))));
        // Garbage of a valid size.
        assert!(matches!(r.handle(&[0x55u8; 100], PHONE, MS, &mut out), Err(Dropped::Header(WireError::Magic))));
        // Truncated HELLO (header intact, tag cut).
        assert_eq!(r.handle(&hello[..hello.len() - 1], PHONE, MS, &mut out), Err(Dropped::Auth));
        // A modified byte.
        let mut bad = hello.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert_eq!(r.handle(&bad, PHONE, MS, &mut out), Err(Dropped::Auth));
        // Another pairing.
        let mut other = PhoneSim::new(PairingKey::from_bytes([9; 32])).unwrap();
        assert_eq!(r.handle(&other.hello(MS), PHONE, MS, &mut out), Err(Dropped::KeyId));
        // A PC-direction type from the phone side.
        let mut wrong = hello.clone();
        wrong[5] = PacketType::Status as u8;
        assert!(matches!(r.handle(&wrong, PHONE, MS, &mut out), Err(Dropped::Header(WireError::SessionIds))));
        assert!(out.replies.is_empty(), "nothing is answered");
        // The real one is answered, and a replay of it is not.
        r.handle(&hello, PHONE, MS, &mut out).unwrap();
        assert_eq!(out.replies.len(), 1);
        assert_eq!(r.handle(&hello, PHONE, MS, &mut out), Err(Dropped::Replay));
        assert!(r.drops().total() >= 9);
    }

    #[test]
    fn a_frame_for_a_session_this_process_did_not_create_is_dropped() {
        let mut r = receiver();
        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 10);
        // A second receiver (another process) knows the key but not the session.
        let mut r2 = receiver();
        let f = sim.frame(20 * MS, 15 * MS, None).unwrap();
        assert_eq!(r2.handle(&f, PHONE, 20 * MS, &mut Output::default()), Err(Dropped::UnknownSession));
    }

    #[test]
    fn one_sender_pending_sessions_and_takeover() {
        let mut r = receiver();
        let mut a = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut a, 10);
        // Keep A live.
        r.handle(&a.frame(500 * MS, 490 * MS, None).unwrap(), PHONE, 500 * MS, &mut Output::default()).unwrap();
        // B says HELLO while A is live: ignored.
        let mut b = PhoneSim::new(key()).unwrap();
        let other: SocketAddr = "192.168.1.30:50001".parse().unwrap();
        assert_eq!(r.handle(&b.hello(900 * MS), other, 900 * MS, &mut Output::default()), Err(Dropped::Busy));
        // A goes quiet for 1 s: B is welcomed but A stays active until B's first FRAME.
        let mut out = Output::default();
        r.handle(&b.hello(1600 * MS), other, 1600 * MS, &mut out).unwrap();
        assert_eq!(r.pending_count(), 1);
        assert!(b.receive(&out.replies[0].datagram, 1601 * MS).is_some());
        assert_eq!(r.active().unwrap().peer, PHONE);
        // A replayed HELLO can never end A: only B's FRAME does, and A is told.
        let mut out = Output::default();
        r.handle(&b.frame(1700 * MS, 1690 * MS, None).unwrap(), other, 1700 * MS, &mut out).unwrap();
        assert_eq!(r.active().unwrap().peer, other);
        assert!(out.events.contains(&Event::Ended(EndReason::Replaced)));
        let late = a.frame(1800 * MS, 1790 * MS, None).unwrap();
        let bye = out.replies.iter().find(|d| d.to == PHONE).expect("BYE to A");
        assert!(matches!(a.receive(&bye.datagram, 0), Some(Body::Bye(Bye { reason: ByeReason::REPLACED }))));
        // A's frames are no longer accepted.
        assert_eq!(r.handle(&late, PHONE, 1800 * MS, &mut Output::default()), Err(Dropped::UnknownSession));
    }

    #[test]
    fn at_most_four_pending_and_they_expire() {
        let mut r = receiver();
        let mut out = Output::default();
        let mut sims: Vec<PhoneSim> = (0..6).map(|_| PhoneSim::new(key()).unwrap()).collect();
        for (i, s) in sims.iter_mut().enumerate() {
            r.handle(&s.hello((i as u64 + 1) * 100 * MS), PHONE, (i as u64 + 1) * 100 * MS, &mut out).unwrap();
        }
        assert_eq!(r.pending_count(), MAX_PENDING);
        r.tick(3650 * MS, &mut out);
        assert!(r.pending_count() < MAX_PENDING);
        r.tick(10_000 * MS, &mut out);
        assert_eq!(r.pending_count(), 0);
    }

    #[test]
    fn rate_limits() {
        let mut r = receiver();
        let mut out = Output::default();
        let mut limited = 0;
        for i in 0..30 {
            let mut s = PhoneSim::new(key()).unwrap();
            match r.handle(&s.hello(MS), PHONE, MS + i, &mut out) {
                Err(Dropped::HelloRateLimit) => limited += 1,
                Ok(()) => {}
                Err(e) => panic!("{e:?}"),
            }
        }
        assert_eq!(limited, 30 - MAX_HELLO_OPENS_PER_SECOND);
        assert!(out.replies.len() <= MAX_WELCOMES_PER_SECOND);
        // One session's repeated HELLOs: at most one WELCOME per 250 ms.
        let mut r = receiver();
        let mut s = PhoneSim::new(key()).unwrap();
        let mut out = Output::default();
        for t in 0..10u64 {
            r.handle(&s.hello(MS + t * 20 * MS), PHONE, MS + t * 20 * MS, &mut out).unwrap();
        }
        assert_eq!(out.replies.len(), 1);
    }

    #[test]
    fn bye_close_and_unpair() {
        let mut r = receiver();
        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 10);
        let mut out = Output::default();
        r.handle(&sim.bye(ByeReason::USER_STOPPED).unwrap(), PHONE, 50 * MS, &mut out).unwrap();
        assert_eq!(out.events, vec![Event::Ended(EndReason::Bye(ByeReason::USER_STOPPED))]);

        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 100);
        let mut out = Output::default();
        r.close(&mut out);
        assert!(matches!(sim.receive(&out.replies[0].datagram, 0), Some(Body::Bye(Bye { reason: ByeReason::PC_STOPPED_LISTENING }))));

        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 300);
        let mut out = Output::default();
        r.set_key(None, &mut out).unwrap();
        assert!(matches!(sim.receive(&out.replies[0].datagram, 0), Some(Body::Bye(Bye { reason: ByeReason::UNPAIRED }))));
        assert_eq!(out.events, vec![Event::Ended(EndReason::Unpaired)]);
        assert!(!r.is_paired());
    }

    #[test]
    fn capture_times_move_to_the_pc_clock() {
        let mut r = receiver();
        let mut sim = PhoneSim::new(key()).unwrap();
        // The phone's clock is 5 s ahead of the PC's.
        sim.set_clock_offset_ns(5 * SECOND as i64);
        connect(&mut r, &mut sim, 1000);
        // A STATUS gives the phone an echo; the next frame carries the round trip.
        let mut out = Output::default();
        r.tick(1010 * MS, &mut out);
        sim.receive(&out.replies[0].datagram, 1012 * MS);
        let mut out = Output::default();
        // Captured at PC 1015 ms, sent at 1020, arrives 1022.
        r.handle(&sim.frame(1020 * MS, 1015 * MS, None).unwrap(), PHONE, 1022 * MS, &mut out).unwrap();
        let Some(Event::Frame(f)) = out.events.last() else { panic!("{:?}", out.events) };
        assert_eq!(f.time, TimeSource::Corrected);
        let err = f.capture_pc_ns as i64 - (1015 * MS) as i64;
        assert!(err.abs() <= 2 * MS as i64, "{err}");
        // A phone whose capture time is on another clock: arrival times.
        let mut r = receiver();
        let mut sim = PhoneSim::new(key()).unwrap();
        connect(&mut r, &mut sim, 10);
        let mut out = Output::default();
        r.handle(&sim.frame(100 * MS, 100 * MS + 5 * SECOND, None).unwrap(), PHONE, 101 * MS, &mut out).unwrap();
        assert!(out.events.contains(&Event::ClockUnusable));
        let Some(Event::Frame(f)) = out.events.last() else { panic!() };
        assert_eq!((f.time, f.capture_pc_ns), (TimeSource::Arrival, 101 * MS));
    }
}
