//! The optional iPhone input's protocol, version 1: wire format, pairing and cryptography.
//! The specification is `docs/phone-protocol.md`; its test vectors are
//! `docs/phone-protocol-vectors.txt`, checked by `tests/vectors.rs`.
//!
//! - [`cng`]: AES-256-GCM, SHA-256, HMAC-SHA-256, HKDF-SHA-256 and random bytes from Windows CNG.
//! - [`keys`]: the pairing key, key ID and per-session keys.
//! - [`pairing`]: the pairing code and pairing string (QR code), and which addresses are local.
//! - [`wire`]: the cleartext header, the nonce, sealing and opening packets.
//! - [`body`]: the records and messages inside a packet.
//! - [`replay`]: the replay window.
//! - [`clock`]: phone-to-PC clock offset.
//! - [`geometry`]: column-major transforms and the phone's orientation.
//!
//! This crate does no networking; the receiver that uses it lives in the app.

pub mod body;
pub mod clock;
pub mod cng;
pub mod geometry;
pub mod hex;
pub mod keys;
pub mod pairing;
pub mod replay;
pub mod wire;

/// UDP port the PC listens on unless the user picks another.
pub const DEFAULT_PORT: u16 = 47474;
