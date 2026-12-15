//! The pairing key and everything derived from it (spec section "Keys").

use crate::cng::{self, AesGcmKey, CryptoError};

/// Length of the pairing key in bytes.
pub const PAIRING_KEY_LEN: usize = 32;
/// Length of a key ID in bytes.
pub const KEY_ID_LEN: usize = 8;
/// Length of a session ID in bytes.
pub const SESSION_ID_LEN: usize = 16;

/// HKDF `info` for the key ID.
pub const INFO_KEY_ID: &[u8] = b"gaze-overlay phone v1 key id";
/// HKDF `info` for the HELLO key.
pub const INFO_HELLO: &[u8] = b"gaze-overlay phone v1 hello";
/// HKDF `info` for the phone-to-PC session key.
pub const INFO_PHONE_TO_PC: &[u8] = b"gaze-overlay phone v1 phone to pc";
/// HKDF `info` for the PC-to-phone session key.
pub const INFO_PC_TO_PHONE: &[u8] = b"gaze-overlay phone v1 pc to phone";
/// Prefix hashed before the key for the pairing code's checksum.
pub const CODE_CHECKSUM_PREFIX: &[u8] = b"gaze-overlay phone v1 pairing code";

/// The 256-bit secret shared by the PC and the phone at pairing. Wiped when dropped; its
/// `Debug` output never shows the bytes.
#[derive(Clone, PartialEq, Eq)]
pub struct PairingKey([u8; PAIRING_KEY_LEN]);

impl std::fmt::Debug for PairingKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PairingKey(..)")
    }
}

impl Drop for PairingKey {
    fn drop(&mut self) {
        cng::wipe(&mut self.0);
    }
}

impl PairingKey {
    /// A new random key from the system's cryptographic random number generator.
    pub fn generate() -> Result<Self, CryptoError> {
        let mut bytes = [0u8; PAIRING_KEY_LEN];
        cng::random_bytes(&mut bytes)?;
        Ok(Self(bytes))
    }

    /// Wraps existing key bytes (a stored pairing, or a test vector).
    pub fn from_bytes(bytes: [u8; PAIRING_KEY_LEN]) -> Self {
        Self(bytes)
    }

    /// The raw key, for storing it (protected) and for the pairing code.
    pub fn as_bytes(&self) -> &[u8; PAIRING_KEY_LEN] {
        &self.0
    }

    /// `HKDF-SHA256(ikm = key, salt = empty, info = INFO_KEY_ID, L = 8)`.
    pub fn key_id(&self) -> Result<KeyId, CryptoError> {
        let mut id = [0u8; KEY_ID_LEN];
        cng::hkdf_sha256(&self.0, &[], INFO_KEY_ID, &mut id)?;
        Ok(KeyId(id))
    }

    /// First 3 bytes of `SHA-256(CODE_CHECKSUM_PREFIX || key)`, appended to the key in the
    /// pairing code so that typing mistakes are caught.
    pub fn code_checksum(&self) -> Result<[u8; 3], CryptoError> {
        let digest = cng::sha256(&[CODE_CHECKSUM_PREFIX, &self.0])?;
        Ok([digest[0], digest[1], digest[2]])
    }

    /// Raw bytes of the HELLO key: `HKDF-SHA256(key, salt = phone_session, INFO_HELLO, 32)`.
    pub fn hello_key_bytes(&self, phone: &SessionId) -> Result<[u8; 32], CryptoError> {
        let mut k = [0u8; 32];
        cng::hkdf_sha256(&self.0, &phone.0, INFO_HELLO, &mut k)?;
        Ok(k)
    }

    /// Raw bytes of the two session keys `(phone_to_pc, pc_to_phone)`:
    /// `HKDF-SHA256(key, salt = phone_session || pc_session, info, 32)`.
    pub fn session_key_bytes(
        &self,
        phone: &SessionId,
        pc: &SessionId,
    ) -> Result<([u8; 32], [u8; 32]), CryptoError> {
        let mut salt = [0u8; 2 * SESSION_ID_LEN];
        salt[..SESSION_ID_LEN].copy_from_slice(&phone.0);
        salt[SESSION_ID_LEN..].copy_from_slice(&pc.0);
        let mut up = [0u8; 32];
        let mut down = [0u8; 32];
        cng::hkdf_sha256(&self.0, &salt, INFO_PHONE_TO_PC, &mut up)?;
        cng::hkdf_sha256(&self.0, &salt, INFO_PC_TO_PHONE, &mut down)?;
        Ok((up, down))
    }

    /// The AES-GCM key for HELLO packets of the session `phone`.
    pub fn hello_key(&self, phone: &SessionId) -> Result<AesGcmKey, CryptoError> {
        let mut raw = self.hello_key_bytes(phone)?;
        let key = AesGcmKey::new(&raw);
        cng::wipe(&mut raw);
        key
    }

    /// The AES-GCM keys of the session `(phone, pc)`.
    pub fn session_keys(
        &self,
        phone: &SessionId,
        pc: &SessionId,
    ) -> Result<SessionKeys, CryptoError> {
        let (mut up, mut down) = self.session_key_bytes(phone, pc)?;
        let keys = AesGcmKey::new(&up).and_then(|phone_to_pc| {
            Ok(SessionKeys {
                phone_to_pc,
                pc_to_phone: AesGcmKey::new(&down)?,
            })
        });
        cng::wipe(&mut up);
        cng::wipe(&mut down);
        keys
    }
}

/// The two directional keys of one session.
#[derive(Debug)]
pub struct SessionKeys {
    /// Seals FRAME and the phone's BYE.
    pub phone_to_pc: AesGcmKey,
    /// Seals WELCOME, STATUS and the PC's BYE.
    pub pc_to_phone: AesGcmKey,
}

/// Identifies a pairing key on the wire (not secret).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyId(pub [u8; KEY_ID_LEN]);

/// A random 128-bit session identifier. The phone picks one per session, the PC one per
/// accepted session. All zeros is reserved (it marks "no PC session yet" in HELLO).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionId(pub [u8; SESSION_ID_LEN]);

impl SessionId {
    /// The reserved all-zero value.
    pub const ZERO: SessionId = SessionId([0u8; SESSION_ID_LEN]);

    /// A new random, non-zero session ID.
    pub fn random() -> Result<Self, CryptoError> {
        loop {
            let mut id = [0u8; SESSION_ID_LEN];
            cng::random_bytes(&mut id)?;
            if id != [0u8; SESSION_ID_LEN] {
                return Ok(Self(id));
            }
        }
    }

    /// Whether this is the reserved all-zero value.
    pub fn is_zero(&self) -> bool {
        self.0 == [0u8; SESSION_ID_LEN]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_keys_are_distinct_and_deterministic() {
        let k = PairingKey::from_bytes([3u8; 32]);
        let p = SessionId([1u8; 16]);
        let c = SessionId([2u8; 16]);
        let hello = k.hello_key_bytes(&p).unwrap();
        let (up, down) = k.session_key_bytes(&p, &c).unwrap();
        assert_ne!(hello, up);
        assert_ne!(up, down);
        assert_eq!(k.session_key_bytes(&p, &c).unwrap(), (up, down));
        // Swapping the session IDs gives different keys (salt order matters).
        assert_ne!(k.session_key_bytes(&c, &p).unwrap().0, up);
        assert_ne!(
            k.key_id().unwrap(),
            PairingKey::from_bytes([4u8; 32]).key_id().unwrap()
        );
    }

    #[test]
    fn random_session_ids_are_nonzero_and_differ() {
        let a = SessionId::random().unwrap();
        let b = SessionId::random().unwrap();
        assert!(!a.is_zero());
        assert_ne!(a, b);
        assert!(SessionId::ZERO.is_zero());
    }

    #[test]
    fn debug_hides_the_key() {
        let k = PairingKey::from_bytes([0xab; 32]);
        assert_eq!(format!("{k:?}"), "PairingKey(..)");
    }
}
