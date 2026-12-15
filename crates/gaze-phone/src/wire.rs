//! The packet: a 56-byte cleartext header, authenticated as AES-GCM associated data, then the
//! encrypted body and the 16-byte tag (spec sections "Packet" and "Encryption").

use crate::cng::{AesGcmKey, CryptoError, NONCE_LEN, TAG_LEN};
use crate::keys::{KEY_ID_LEN, KeyId, SESSION_ID_LEN, SessionId};

/// First four bytes of every packet.
pub const MAGIC: [u8; 4] = *b"GZPH";
/// The protocol version this crate speaks.
pub const VERSION: u8 = 1;
/// Header length in bytes.
pub const HEADER_LEN: usize = 56;
/// Smallest valid datagram: header and tag around an empty body.
pub const MIN_DATAGRAM: usize = HEADER_LEN + TAG_LEN;
/// Largest datagram a receiver accepts (Ethernet MTU 1500 minus IPv4 and UDP headers).
pub const MAX_DATAGRAM: usize = 1472;
/// Largest datagram a version 1 sender sends.
pub const MAX_SEND_DATAGRAM: usize = 1200;
/// Largest body (plaintext) a version 1 sender sends.
pub const MAX_SEND_BODY: usize = MAX_SEND_DATAGRAM - MIN_DATAGRAM;
/// Highest counter a sender may use under one key; a session ends before it.
pub const MAX_COUNTER: u64 = (1 << 32) - 1;

/// Packet types and the direction each travels in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PacketType {
    /// Phone to PC: opens a session (HELLO key).
    Hello = 0x01,
    /// PC to phone: accepts a session (PC-to-phone key).
    Welcome = 0x02,
    /// PC to phone: periodic liveness and clock (PC-to-phone key).
    Status = 0x03,
    /// Either direction: ends the session (the sender's direction key).
    Bye = 0x04,
    /// Phone to PC: one ARKit frame (phone-to-PC key).
    Frame = 0x10,
}

impl PacketType {
    /// The type for a wire byte; `None` for an unknown value.
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0x01 => Self::Hello,
            0x02 => Self::Welcome,
            0x03 => Self::Status,
            0x04 => Self::Bye,
            0x10 => Self::Frame,
            _ => return None,
        })
    }

    /// Whether the PC accepts this type (phone-to-PC direction).
    pub fn sent_by_phone(self) -> bool {
        matches!(self, Self::Hello | Self::Frame | Self::Bye)
    }

    /// Whether the phone accepts this type (PC-to-phone direction).
    pub fn sent_by_pc(self) -> bool {
        matches!(self, Self::Welcome | Self::Status | Self::Bye)
    }
}

/// Why a datagram was dropped before or during authentication.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    #[error("datagram of {0} bytes is outside {MIN_DATAGRAM}..={MAX_DATAGRAM}")]
    Size(usize),
    #[error("wrong magic")]
    Magic,
    #[error("unsupported protocol version {0}")]
    Version(u8),
    #[error("reserved header bytes are not zero")]
    Reserved,
    #[error("unknown packet type 0x{0:02x}")]
    UnknownType(u8),
    #[error("counter {0} is above the maximum")]
    Counter(u64),
    #[error("session IDs do not fit the packet type")]
    SessionIds,
    #[error("body of {0} bytes is too large to send")]
    BodyTooLarge(usize),
    #[error(transparent)]
    Crypto(#[from] CryptoError),
}

/// The cleartext header. All of it is authenticated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub packet_type: PacketType,
    pub key_id: KeyId,
    pub phone_session: SessionId,
    /// All zeros in HELLO; the PC's session ID otherwise.
    pub pc_session: SessionId,
    pub counter: u64,
}

impl Header {
    /// The 56 header bytes.
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut h = [0u8; HEADER_LEN];
        h[0..4].copy_from_slice(&MAGIC);
        h[4] = VERSION;
        h[5] = self.packet_type as u8;
        // h[6], h[7]: reserved, zero.
        h[8..16].copy_from_slice(&self.key_id.0);
        h[16..32].copy_from_slice(&self.phone_session.0);
        h[32..48].copy_from_slice(&self.pc_session.0);
        h[48..56].copy_from_slice(&self.counter.to_le_bytes());
        h
    }

    /// Parses and checks the header of a received datagram, without any cryptography: size,
    /// magic, version, reserved bytes, packet type, counter range and that the PC session ID
    /// is zero exactly in HELLO. The caller still checks the key ID, the direction and the
    /// session, then authenticates with [`open`].
    pub fn parse(datagram: &[u8]) -> Result<Header, WireError> {
        if datagram.len() < MIN_DATAGRAM || datagram.len() > MAX_DATAGRAM {
            return Err(WireError::Size(datagram.len()));
        }
        if datagram[0..4] != MAGIC {
            return Err(WireError::Magic);
        }
        if datagram[4] != VERSION {
            return Err(WireError::Version(datagram[4]));
        }
        let packet_type =
            PacketType::from_u8(datagram[5]).ok_or(WireError::UnknownType(datagram[5]))?;
        if datagram[6] != 0 || datagram[7] != 0 {
            return Err(WireError::Reserved);
        }
        let mut key_id = [0u8; KEY_ID_LEN];
        key_id.copy_from_slice(&datagram[8..16]);
        let mut phone = [0u8; SESSION_ID_LEN];
        phone.copy_from_slice(&datagram[16..32]);
        let mut pc = [0u8; SESSION_ID_LEN];
        pc.copy_from_slice(&datagram[32..48]);
        let mut counter = [0u8; 8];
        counter.copy_from_slice(&datagram[48..56]);
        let header = Header {
            packet_type,
            key_id: KeyId(key_id),
            phone_session: SessionId(phone),
            pc_session: SessionId(pc),
            counter: u64::from_le_bytes(counter),
        };
        header.check()?;
        Ok(header)
    }

    fn check(&self) -> Result<(), WireError> {
        if self.counter > MAX_COUNTER {
            return Err(WireError::Counter(self.counter));
        }
        let hello = self.packet_type == PacketType::Hello;
        if self.phone_session.is_zero() || self.pc_session.is_zero() != hello {
            return Err(WireError::SessionIds);
        }
        Ok(())
    }
}

/// The AES-GCM nonce for `counter`: the counter as 8 little-endian bytes, then 4 zero bytes.
pub fn nonce(counter: u64) -> [u8; NONCE_LEN] {
    let mut n = [0u8; NONCE_LEN];
    n[..8].copy_from_slice(&counter.to_le_bytes());
    n
}

/// Builds a datagram: header, then `body` encrypted under `key` with the header as associated
/// data and [`nonce`]`(header.counter)`, then the tag.
pub fn seal(key: &AesGcmKey, header: &Header, body: &[u8]) -> Result<Vec<u8>, WireError> {
    header.check()?;
    if body.len() > MAX_SEND_BODY {
        return Err(WireError::BodyTooLarge(body.len()));
    }
    let h = header.encode();
    let mut out = Vec::with_capacity(HEADER_LEN + body.len() + TAG_LEN);
    out.extend_from_slice(&h);
    key.seal(&nonce(header.counter), &h, body, &mut out)?;
    Ok(out)
}

/// Authenticates and decrypts a datagram whose header [`Header::parse`] accepted. Returns the
/// body.
pub fn open(key: &AesGcmKey, header: &Header, datagram: &[u8]) -> Result<Vec<u8>, WireError> {
    if datagram.len() < MIN_DATAGRAM || datagram.len() > MAX_DATAGRAM {
        return Err(WireError::Size(datagram.len()));
    }
    let (h, sealed) = datagram.split_at(HEADER_LEN);
    Ok(key.open(&nonce(header.counter), h, sealed)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(t: PacketType) -> Header {
        Header {
            packet_type: t,
            key_id: KeyId([1; 8]),
            phone_session: SessionId([2; 16]),
            pc_session: if t == PacketType::Hello {
                SessionId::ZERO
            } else {
                SessionId([3; 16])
            },
            counter: 7,
        }
    }

    #[test]
    fn seal_open_round_trip() {
        let key = AesGcmKey::new(&[9; 32]).unwrap();
        let h = header(PacketType::Frame);
        let d = seal(&key, &h, b"body").unwrap();
        assert_eq!(d.len(), HEADER_LEN + 4 + TAG_LEN);
        let parsed = Header::parse(&d).unwrap();
        assert_eq!(parsed, h);
        assert_eq!(open(&key, &parsed, &d).unwrap(), b"body");
    }

    #[test]
    fn header_checks() {
        let key = AesGcmKey::new(&[9; 32]).unwrap();
        let d = seal(&key, &header(PacketType::Status), b"x").unwrap();
        assert_eq!(
            Header::parse(&d[..MIN_DATAGRAM - 1]),
            Err(WireError::Size(MIN_DATAGRAM - 1))
        );
        assert_eq!(
            Header::parse(&vec![0u8; MAX_DATAGRAM + 1]),
            Err(WireError::Size(MAX_DATAGRAM + 1))
        );
        let mut bad = d.clone();
        bad[0] = b'X';
        assert_eq!(Header::parse(&bad), Err(WireError::Magic));
        let mut bad = d.clone();
        bad[4] = 2;
        assert_eq!(Header::parse(&bad), Err(WireError::Version(2)));
        let mut bad = d.clone();
        bad[5] = 0x7f;
        assert_eq!(Header::parse(&bad), Err(WireError::UnknownType(0x7f)));
        let mut bad = d.clone();
        bad[7] = 1;
        assert_eq!(Header::parse(&bad), Err(WireError::Reserved));
        let mut bad = d.clone();
        bad[52] = 1; // counter 2^32 + 7
        assert_eq!(Header::parse(&bad), Err(WireError::Counter((1 << 32) + 7)));
        // HELLO with a PC session, or another type without one.
        let mut bad = d.clone();
        bad[5] = PacketType::Hello as u8;
        assert_eq!(Header::parse(&bad), Err(WireError::SessionIds));
        let mut h = header(PacketType::Frame);
        h.pc_session = SessionId::ZERO;
        assert_eq!(seal(&key, &h, b"x"), Err(WireError::SessionIds));
        let mut h = header(PacketType::Hello);
        h.phone_session = SessionId::ZERO;
        assert_eq!(seal(&key, &h, b"x"), Err(WireError::SessionIds));
        // A changed header byte that still parses fails authentication.
        let mut bad = d.clone();
        bad[20] ^= 1;
        let parsed = Header::parse(&bad).unwrap();
        assert_eq!(
            open(&key, &parsed, &bad),
            Err(WireError::Crypto(CryptoError::AuthFailed))
        );
    }

    #[test]
    fn body_size_limit() {
        let key = AesGcmKey::new(&[9; 32]).unwrap();
        let h = header(PacketType::Frame);
        assert!(seal(&key, &h, &vec![0u8; MAX_SEND_BODY]).is_ok());
        assert_eq!(
            seal(&key, &h, &vec![0u8; MAX_SEND_BODY + 1]),
            Err(WireError::BodyTooLarge(MAX_SEND_BODY + 1))
        );
    }

    #[test]
    fn nonce_layout() {
        assert_eq!(
            nonce(0x0102_0304_0506_0708),
            [8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0]
        );
    }
}
