//! The cryptographic primitives the protocol uses, all from Windows CNG (`bcrypt.dll`):
//! random bytes, SHA-256, HMAC-SHA-256, HKDF-SHA-256 (RFC 5869, written on top of CNG's
//! HMAC) and AES-256-GCM with a 96-bit nonce and a 128-bit tag.
//!
//! The CNG pseudo-handles (`BCRYPT_*_ALG_HANDLE`, Windows 10 and later) are used, so no
//! algorithm provider is opened or cached.

use std::ffi::c_void;
use std::sync::atomic::{Ordering, compiler_fence};

use windows::Win32::Foundation::NTSTATUS;
use windows::Win32::Security::Cryptography::{
    BCRYPT_AES_GCM_ALG_HANDLE, BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO,
    BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION, BCRYPT_FLAGS, BCRYPT_HASH_HANDLE,
    BCRYPT_HMAC_SHA256_ALG_HANDLE, BCRYPT_KEY_HANDLE, BCRYPT_SHA256_ALG_HANDLE,
    BCRYPT_USE_SYSTEM_PREFERRED_RNG, BCryptCreateHash, BCryptDecrypt, BCryptDestroyHash,
    BCryptDestroyKey, BCryptEncrypt, BCryptFinishHash, BCryptGenRandom, BCryptGenerateSymmetricKey,
    BCryptHash, BCryptHashData,
};

/// AES-256 key length in bytes.
pub const AES_KEY_LEN: usize = 32;
/// AES-GCM nonce length in bytes (96 bits).
pub const NONCE_LEN: usize = 12;
/// AES-GCM tag length in bytes (128 bits).
pub const TAG_LEN: usize = 16;
/// SHA-256 output length in bytes.
pub const SHA256_LEN: usize = 32;

/// `STATUS_AUTH_TAG_MISMATCH`: what `BCryptDecrypt` returns for a wrong GCM tag.
const STATUS_AUTH_TAG_MISMATCH: u32 = 0xC000_A002;

/// Largest buffer handed to CNG in one call. Packets are far smaller; the limit keeps every
/// length conversion to `u32` (which the `windows` wrappers would otherwise `unwrap`) safe.
const MAX_CNG_BUFFER: usize = 1 << 20;

/// A CNG call failed, or a message did not authenticate.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CryptoError {
    /// A CNG function returned a failure status.
    #[error("{op} failed (NTSTATUS 0x{status:08X})")]
    Cng { op: &'static str, status: u32 },
    /// The AES-GCM tag did not match: wrong key, wrong nonce, or modified data.
    #[error("message did not authenticate")]
    AuthFailed,
    /// A buffer was too large or too short for the operation.
    #[error("invalid buffer length")]
    Length,
}

fn check(op: &'static str, status: NTSTATUS) -> Result<(), CryptoError> {
    if status.0 >= 0 {
        Ok(())
    } else {
        Err(CryptoError::Cng {
            op,
            status: status.0 as u32,
        })
    }
}

/// Overwrites `buf` with zeros in a way the optimiser does not remove.
pub fn wipe(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        // SAFETY: `b` is a valid, aligned, exclusive reference to a `u8`.
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Fills `buf` from the system's preferred cryptographic random number generator.
pub fn random_bytes(buf: &mut [u8]) -> Result<(), CryptoError> {
    if buf.len() > MAX_CNG_BUFFER {
        return Err(CryptoError::Length);
    }
    // SAFETY: the wrapper passes `buf`'s pointer and length; no algorithm handle is needed
    // with BCRYPT_USE_SYSTEM_PREFERRED_RNG.
    let status = unsafe { BCryptGenRandom(None, buf, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    check("BCryptGenRandom", status)
}

/// SHA-256 of the concatenation of `parts`.
pub fn sha256(parts: &[&[u8]]) -> Result<[u8; SHA256_LEN], CryptoError> {
    if parts.len() == 1 {
        let data = parts[0];
        if data.len() > MAX_CNG_BUFFER {
            return Err(CryptoError::Length);
        }
        let mut out = [0u8; SHA256_LEN];
        // SAFETY: pseudo-handle, valid input and output slices.
        let status = unsafe { BCryptHash(BCRYPT_SHA256_ALG_HANDLE, None, data, &mut out) };
        check("BCryptHash(SHA256)", status)?;
        return Ok(out);
    }
    multi_part_hash(HashAlg::Sha256, None, parts)
}

/// HMAC-SHA-256 of the concatenation of `parts` under `key`.
///
/// An empty key is replaced by 32 zero bytes. HMAC pads its key with zeros to the block
/// size, so the two are the same function; the substitution only avoids handing CNG a
/// zero-length secret.
pub fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> Result<[u8; SHA256_LEN], CryptoError> {
    const ZERO_KEY: [u8; SHA256_LEN] = [0u8; SHA256_LEN];
    let key = if key.is_empty() { &ZERO_KEY[..] } else { key };
    multi_part_hash(HashAlg::HmacSha256, Some(key), parts)
}

/// Which pseudo-handle [`multi_part_hash`] uses.
#[derive(Clone, Copy)]
enum HashAlg {
    Sha256,
    HmacSha256,
}

/// Hash object that is destroyed when dropped.
struct HashHandle(BCRYPT_HASH_HANDLE);

impl Drop for HashHandle {
    fn drop(&mut self) {
        // SAFETY: the handle was created by BCryptCreateHash and is destroyed once.
        unsafe {
            let _ = BCryptDestroyHash(self.0);
        }
    }
}

fn multi_part_hash(
    alg: HashAlg,
    secret: Option<&[u8]>,
    parts: &[&[u8]],
) -> Result<[u8; SHA256_LEN], CryptoError> {
    if secret.is_some_and(|s| s.len() > MAX_CNG_BUFFER)
        || parts.iter().any(|p| p.len() > MAX_CNG_BUFFER)
    {
        return Err(CryptoError::Length);
    }
    let handle = match alg {
        HashAlg::Sha256 => BCRYPT_SHA256_ALG_HANDLE,
        HashAlg::HmacSha256 => BCRYPT_HMAC_SHA256_ALG_HANDLE,
    };
    let mut raw = BCRYPT_HASH_HANDLE::default();
    // SAFETY: pseudo-handle; CNG allocates the hash object itself (pbHashObject = NULL);
    // `secret` outlives the call (CNG copies it).
    let status = unsafe { BCryptCreateHash(handle, &mut raw, None, secret, 0) };
    check("BCryptCreateHash", status)?;
    let hash = HashHandle(raw);
    for part in parts {
        if part.is_empty() {
            continue;
        }
        // SAFETY: valid hash handle and input slice.
        let status = unsafe { BCryptHashData(hash.0, part, 0) };
        check("BCryptHashData", status)?;
    }
    let mut out = [0u8; SHA256_LEN];
    // SAFETY: valid hash handle; output is exactly the digest length.
    let status = unsafe { BCryptFinishHash(hash.0, &mut out, 0) };
    check("BCryptFinishHash", status)?;
    Ok(out)
}

/// HKDF-SHA-256 (RFC 5869): extract with `salt` (empty means "not provided", which RFC 5869
/// defines as 32 zero bytes), then expand with `info` into `out` (at most 255 * 32 bytes).
pub fn hkdf_sha256(
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
    out: &mut [u8],
) -> Result<(), CryptoError> {
    if out.is_empty() || out.len() > 255 * SHA256_LEN {
        return Err(CryptoError::Length);
    }
    let mut prk = hmac_sha256(salt, &[ikm])?;
    let mut previous = [0u8; SHA256_LEN];
    let mut previous_len = 0usize;
    let mut result = Ok(());
    for (i, chunk) in out.chunks_mut(SHA256_LEN).enumerate() {
        let counter = [(i + 1) as u8];
        match hmac_sha256(&prk, &[&previous[..previous_len], info, &counter]) {
            Ok(mut block) => {
                chunk.copy_from_slice(&block[..chunk.len()]);
                previous = block;
                previous_len = SHA256_LEN;
                wipe(&mut block);
            }
            Err(e) => {
                result = Err(e);
                break;
            }
        }
    }
    wipe(&mut prk);
    wipe(&mut previous);
    if result.is_err() {
        wipe(out);
    }
    result
}

/// An AES-256-GCM key held by CNG. The raw key bytes are not kept.
pub struct AesGcmKey {
    handle: BCRYPT_KEY_HANDLE,
}

// SAFETY: a CNG key handle may be used from any thread; it is only used through `&self` for
// one-shot (non-chained) GCM calls, which keep no state in the key object between calls.
// It is deliberately not `Sync`, so one key is never used by two threads at the same time.
unsafe impl Send for AesGcmKey {}

impl std::fmt::Debug for AesGcmKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AesGcmKey(..)")
    }
}

impl AesGcmKey {
    /// Imports a 256-bit key.
    pub fn new(key: &[u8; AES_KEY_LEN]) -> Result<Self, CryptoError> {
        let mut handle = BCRYPT_KEY_HANDLE::default();
        // SAFETY: pseudo-handle; CNG allocates the key object (pbKeyObject = NULL) and copies
        // the secret.
        let status = unsafe {
            BCryptGenerateSymmetricKey(BCRYPT_AES_GCM_ALG_HANDLE, &mut handle, None, key, 0)
        };
        check("BCryptGenerateSymmetricKey", status)?;
        Ok(Self { handle })
    }

    /// Encrypts `plaintext` and authenticates it together with `aad`. Appends the ciphertext
    /// (same length as `plaintext`) and then the 16-byte tag to `out`.
    pub fn seal(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        plaintext: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), CryptoError> {
        if plaintext.len() > MAX_CNG_BUFFER || aad.len() > MAX_CNG_BUFFER {
            return Err(CryptoError::Length);
        }
        let start = out.len();
        out.resize(start + plaintext.len() + TAG_LEN, 0);
        let (ciphertext, tag) = out[start..].split_at_mut(plaintext.len());
        let info = BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO {
            cbSize: size_of::<BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO>() as u32,
            dwInfoVersion: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
            // CNG only reads the nonce and the associated data.
            pbNonce: nonce.as_ptr().cast_mut(),
            cbNonce: NONCE_LEN as u32,
            pbAuthData: if aad.is_empty() {
                std::ptr::null_mut()
            } else {
                aad.as_ptr().cast_mut()
            },
            cbAuthData: aad.len() as u32,
            pbTag: tag.as_mut_ptr(),
            cbTag: TAG_LEN as u32,
            ..Default::default()
        };
        let mut written = 0u32;
        let (input, output) = if plaintext.is_empty() {
            (None, None)
        } else {
            (Some(plaintext), Some(&mut ciphertext[..]))
        };
        // SAFETY: `info` points at buffers that outlive the call; output has room for the
        // whole ciphertext (GCM does not pad).
        let status = unsafe {
            BCryptEncrypt(
                self.handle,
                input,
                Some((&raw const info).cast::<c_void>()),
                None,
                output,
                &mut written,
                BCRYPT_FLAGS(0),
            )
        };
        if let Err(e) = check("BCryptEncrypt", status) {
            out.truncate(start);
            return Err(e);
        }
        if written as usize != plaintext.len() {
            out.truncate(start);
            return Err(CryptoError::Length);
        }
        Ok(())
    }

    /// Checks the tag at the end of `sealed` (ciphertext then 16-byte tag) against `aad` and
    /// returns the plaintext. Nothing is returned for data that does not authenticate.
    pub fn open(
        &self,
        nonce: &[u8; NONCE_LEN],
        aad: &[u8],
        sealed: &[u8],
    ) -> Result<Vec<u8>, CryptoError> {
        if sealed.len() < TAG_LEN || sealed.len() > MAX_CNG_BUFFER || aad.len() > MAX_CNG_BUFFER {
            return Err(CryptoError::Length);
        }
        let (ciphertext, tag) = sealed.split_at(sealed.len() - TAG_LEN);
        let mut plaintext = vec![0u8; ciphertext.len()];
        let info = BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO {
            cbSize: size_of::<BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO>() as u32,
            dwInfoVersion: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
            pbNonce: nonce.as_ptr().cast_mut(),
            cbNonce: NONCE_LEN as u32,
            pbAuthData: if aad.is_empty() {
                std::ptr::null_mut()
            } else {
                aad.as_ptr().cast_mut()
            },
            cbAuthData: aad.len() as u32,
            // CNG reads the expected tag when decrypting.
            pbTag: tag.as_ptr().cast_mut(),
            cbTag: TAG_LEN as u32,
            ..Default::default()
        };
        let mut written = 0u32;
        let (input, output) = if ciphertext.is_empty() {
            (None, None)
        } else {
            (Some(ciphertext), Some(&mut plaintext[..]))
        };
        // SAFETY: as in `seal`; the output buffer has the ciphertext's length.
        let status = unsafe {
            BCryptDecrypt(
                self.handle,
                input,
                Some((&raw const info).cast::<c_void>()),
                None,
                output,
                &mut written,
                BCRYPT_FLAGS(0),
            )
        };
        if status.0 < 0 {
            wipe(&mut plaintext);
            return Err(if status.0 as u32 == STATUS_AUTH_TAG_MISMATCH {
                CryptoError::AuthFailed
            } else {
                CryptoError::Cng {
                    op: "BCryptDecrypt",
                    status: status.0 as u32,
                }
            });
        }
        if written as usize != ciphertext.len() {
            wipe(&mut plaintext);
            return Err(CryptoError::Length);
        }
        Ok(plaintext)
    }
}

impl Drop for AesGcmKey {
    fn drop(&mut self) {
        // SAFETY: the handle came from BCryptGenerateSymmetricKey and is destroyed once.
        unsafe {
            let _ = BCryptDestroyKey(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        crate::hex::decode(s).expect("valid hex")
    }

    #[test]
    fn sha256_known_answers() {
        // FIPS 180-2 examples.
        assert_eq!(
            sha256(&[b"abc"]).unwrap().to_vec(),
            hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(
            sha256(&[b""]).unwrap().to_vec(),
            hex("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        // Multi-part equals one-shot.
        assert_eq!(
            sha256(&[b"a", b"", b"bc"]).unwrap(),
            sha256(&[b"abc"]).unwrap()
        );
    }

    #[test]
    fn hmac_rfc4231_case2() {
        let mac = hmac_sha256(b"Jefe", &[b"what do ya want ", b"for nothing?"]).unwrap();
        assert_eq!(
            mac.to_vec(),
            hex("5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")
        );
    }

    #[test]
    fn hmac_empty_key_equals_zero_key() {
        let a = hmac_sha256(&[], &[b"x"]).unwrap();
        let b = hmac_sha256(&[0u8; 32], &[b"x"]).unwrap();
        let c = hmac_sha256(&[0u8; 64], &[b"x"]).unwrap();
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn hkdf_rfc5869_case1() {
        let ikm = [0x0bu8; 22];
        let salt = hex("000102030405060708090a0b0c");
        let info = hex("f0f1f2f3f4f5f6f7f8f9");
        let mut okm = [0u8; 42];
        hkdf_sha256(&ikm, &salt, &info, &mut okm).unwrap();
        assert_eq!(
            okm.to_vec(),
            hex(
                "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
            )
        );
    }

    #[test]
    fn hkdf_rfc5869_case3_empty_salt_and_info() {
        let ikm = [0x0bu8; 22];
        let mut okm = [0u8; 42];
        hkdf_sha256(&ikm, &[], &[], &mut okm).unwrap();
        assert_eq!(
            okm.to_vec(),
            hex(
                "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d9d201395faa4b61a96c8"
            )
        );
    }

    #[test]
    fn hkdf_rejects_bad_lengths() {
        let mut empty = [0u8; 0];
        assert_eq!(
            hkdf_sha256(b"k", b"", b"", &mut empty),
            Err(CryptoError::Length)
        );
        let mut big = vec![0u8; 255 * 32 + 1];
        assert_eq!(
            hkdf_sha256(b"k", b"", b"", &mut big),
            Err(CryptoError::Length)
        );
    }

    #[test]
    fn aes_gcm_mcgrew_viega_cases() {
        // "The Galois/Counter Mode of Operation (GCM)", McGrew and Viega, test cases 13 and 14
        // (AES-256, zero key and IV).
        let zero_key = AesGcmKey::new(&[0u8; 32]).unwrap();
        let mut out = Vec::new();
        zero_key.seal(&[0u8; 12], &[], &[], &mut out).unwrap();
        assert_eq!(out, hex("530f8afbc74536b9a963b4f1c4cb738b"));
        out.clear();
        zero_key
            .seal(&[0u8; 12], &[], &[0u8; 16], &mut out)
            .unwrap();
        assert_eq!(
            out,
            hex("cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919")
        );
        assert_eq!(zero_key.open(&[0u8; 12], &[], &out).unwrap(), vec![0u8; 16]);
    }

    #[test]
    fn aes_gcm_mcgrew_viega_case16_with_aad() {
        let key: [u8; 32] = hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")
            .try_into()
            .unwrap();
        let nonce: [u8; 12] = hex("cafebabefacedbaddecaf888").try_into().unwrap();
        let plaintext = hex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let aad = hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let expected = hex(
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
             8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662\
             76fc6ece0f4e1768cddf8853bb2d551b",
        );
        let k = AesGcmKey::new(&key).unwrap();
        let mut out = Vec::new();
        k.seal(&nonce, &aad, &plaintext, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(k.open(&nonce, &aad, &out).unwrap(), plaintext);
    }

    #[test]
    fn aes_gcm_rejects_any_change() {
        let k = AesGcmKey::new(&[7u8; 32]).unwrap();
        let nonce = [1u8; 12];
        let mut sealed = Vec::new();
        k.seal(&nonce, b"header", b"payload", &mut sealed).unwrap();
        for i in 0..sealed.len() {
            let mut bad = sealed.clone();
            bad[i] ^= 0x01;
            assert_eq!(
                k.open(&nonce, b"header", &bad),
                Err(CryptoError::AuthFailed),
                "byte {i}"
            );
        }
        assert_eq!(
            k.open(&nonce, b"headex", &sealed),
            Err(CryptoError::AuthFailed)
        );
        assert_eq!(
            k.open(&[2u8; 12], b"header", &sealed),
            Err(CryptoError::AuthFailed)
        );
        let other = AesGcmKey::new(&[8u8; 32]).unwrap();
        assert_eq!(
            other.open(&nonce, b"header", &sealed),
            Err(CryptoError::AuthFailed)
        );
        assert_eq!(
            k.open(&nonce, b"header", &sealed[..15]),
            Err(CryptoError::Length)
        );
    }

    #[test]
    fn random_bytes_differ() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        random_bytes(&mut a).unwrap();
        random_bytes(&mut b).unwrap();
        assert_ne!(a, b);
        assert_ne!(a, [0u8; 32]);
    }
}
