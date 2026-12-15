//! Pairing: the pairing code (the key as text, with a checksum), the pairing string the QR
//! code carries, and which network addresses the protocol may use at all.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use crate::cng::CryptoError;
use crate::keys::{PAIRING_KEY_LEN, PairingKey};

/// RFC 4648 base32 alphabet.
const BASE32: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
/// Bytes behind a pairing code: the key and a 3-byte checksum.
const CODE_BYTES: usize = PAIRING_KEY_LEN + 3;
/// Characters of a pairing code (35 bytes = 280 bits = 56 base32 characters, no padding).
pub const CODE_CHARS: usize = 56;
/// The pairing string starts with this, then `;`.
pub const PAIRING_PREFIX: &str = "GZPAIR1";
/// Longest pairing string accepted.
pub const MAX_PAIRING_STRING: usize = 512;
/// Most addresses a pairing string may list.
pub const MAX_PAIRING_ADDRESSES: usize = 4;

/// Why a pairing code or pairing string was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PairingError {
    #[error("the pairing code must have {CODE_CHARS} letters and digits (found {0})")]
    CodeLength(usize),
    #[error("the pairing code contains {0:?}, which is not one of A-Z and 2-7")]
    CodeCharacter(char),
    #[error("the pairing code has a typing mistake (checksum does not match)")]
    CodeChecksum,
    #[error("this is not a gaze-overlay pairing code")]
    Prefix,
    #[error("the pairing string is too long")]
    TooLong,
    #[error("malformed field {0:?} in the pairing string")]
    Field(String),
    #[error("field {0:?} appears twice in the pairing string")]
    DuplicateField(String),
    #[error("field {0:?} is missing from the pairing string")]
    MissingField(&'static str),
    #[error("invalid port {0:?}")]
    Port(String),
    #[error("invalid protocol version list {0:?}")]
    Versions(String),
    #[error("invalid address {0:?}")]
    Address(String),
    #[error(
        "address {0} is not on the local network (only private, link-local and loopback addresses are allowed)"
    )]
    NotLocal(IpAddr),
    #[error("too many addresses (at most {MAX_PAIRING_ADDRESSES})")]
    TooManyAddresses,
    #[error(transparent)]
    Crypto(#[from] CryptoError),
}

fn base32_encode(bytes: &[u8; CODE_BYTES]) -> String {
    let mut out = String::with_capacity(CODE_CHARS);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    for &b in bytes {
        acc = (acc << 8) | u32::from(b);
        bits += 8;
        while bits >= 5 {
            bits -= 5;
            out.push(BASE32[((acc >> bits) & 0x1f) as usize] as char);
        }
        acc &= (1 << bits) - 1;
    }
    // 280 bits is a multiple of 5: nothing left over.
    debug_assert_eq!(bits, 0);
    out
}

fn base32_value(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'2'..=b'7' => Some(c - b'2' + 26),
        _ => None,
    }
}

/// The pairing code of `key`: 56 characters of base32 (RFC 4648 alphabet, no padding) of
/// `key || checksum`, where the checksum is [`PairingKey::code_checksum`].
pub fn pairing_code(key: &PairingKey) -> Result<String, CryptoError> {
    let mut bytes = [0u8; CODE_BYTES];
    bytes[..PAIRING_KEY_LEN].copy_from_slice(key.as_bytes());
    bytes[PAIRING_KEY_LEN..].copy_from_slice(&key.code_checksum()?);
    let code = base32_encode(&bytes);
    crate::cng::wipe(&mut bytes);
    Ok(code)
}

/// `code` in 14 groups of 4 characters separated by `-`, for display.
pub fn group_code(code: &str) -> String {
    let mut out = String::with_capacity(code.len() + code.len() / 4);
    for (i, c) in code.chars().enumerate() {
        if i > 0 && i % 4 == 0 {
            out.push('-');
        }
        out.push(c);
    }
    out
}

/// Parses a pairing code as typed: spaces, tabs and `-` are ignored, lower case is accepted,
/// and the look-alike digits `0`, `1` and `8` are read as `O`, `I` and `B`. The checksum must
/// match.
pub fn parse_pairing_code(input: &str) -> Result<PairingKey, PairingError> {
    let mut values = Vec::with_capacity(CODE_CHARS);
    for c in input.chars() {
        if matches!(c, ' ' | '\t' | '-') {
            continue;
        }
        let upper = match c.to_ascii_uppercase() {
            '0' => 'O',
            '1' => 'I',
            '8' => 'B',
            u => u,
        };
        let v = if upper.is_ascii() {
            base32_value(upper as u8)
        } else {
            None
        };
        match v {
            Some(v) => values.push(v),
            None => return Err(PairingError::CodeCharacter(c)),
        }
        if values.len() > CODE_CHARS {
            // Keep counting without storing the rest.
            let rest = input
                .chars()
                .filter(|c| !matches!(c, ' ' | '\t' | '-'))
                .count();
            return Err(PairingError::CodeLength(rest));
        }
    }
    if values.len() != CODE_CHARS {
        return Err(PairingError::CodeLength(values.len()));
    }
    let mut bytes = [0u8; CODE_BYTES];
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut n = 0usize;
    for v in &values {
        acc = (acc << 5) | u32::from(*v);
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            bytes[n] = (acc >> bits) as u8;
            n += 1;
            acc &= (1 << bits) - 1;
        }
    }
    values.iter_mut().for_each(|v| *v = 0);
    let mut key_bytes = [0u8; PAIRING_KEY_LEN];
    key_bytes.copy_from_slice(&bytes[..PAIRING_KEY_LEN]);
    let checksum = [bytes[32], bytes[33], bytes[34]];
    crate::cng::wipe(&mut bytes);
    let key = PairingKey::from_bytes(key_bytes);
    crate::cng::wipe(&mut key_bytes);
    if key.code_checksum()? != checksum {
        return Err(PairingError::CodeChecksum);
    }
    Ok(key)
}

/// Whether a packet from `addr` may be processed at all: IPv4 private (10/8, 172.16/12,
/// 192.168/16), link-local (169.254/16) or loopback (127/8); IPv6 loopback (::1), link-local
/// (fe80::/10) or unique local (fc00::/7); or an IPv4-mapped IPv6 address (::ffff:a.b.c.d)
/// whose IPv4 address qualifies.
pub fn is_local_source(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => is_local_v4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_local_v4(v4);
            }
            let first = v6.segments()[0];
            v6 == Ipv6Addr::LOCALHOST || (first & 0xffc0) == 0xfe80 || (first & 0xfe00) == 0xfc00
        }
    }
}

fn is_local_v4(v4: Ipv4Addr) -> bool {
    v4.is_private() || v4.is_link_local() || v4.is_loopback()
}

/// Whether `addr` may appear in a pairing string: as [`is_local_source`], except IPv6
/// link-local (it cannot be used without an interface zone, which the string cannot carry)
/// and IPv4-mapped IPv6 (write the IPv4 address instead).
pub fn is_pairable_address(addr: IpAddr) -> bool {
    match addr {
        IpAddr::V4(v4) => is_local_v4(v4),
        IpAddr::V6(v6) => {
            if v6.to_ipv4_mapped().is_some() {
                return false;
            }
            v6 == Ipv6Addr::LOCALHOST || (v6.segments()[0] & 0xfe00) == 0xfc00
        }
    }
}

/// Everything the phone needs to reach and trust the PC; what the QR code carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PairingInfo {
    /// Protocol versions the PC speaks (`v`), ascending, no duplicates.
    pub versions: Vec<u8>,
    /// UDP port the PC listens on (`p`).
    pub port: u16,
    /// The PC's addresses (`a`), in the PC's order of preference.
    pub addresses: Vec<IpAddr>,
    /// The pairing key (`k`, as a pairing code).
    pub key: PairingKey,
}

impl PairingInfo {
    /// The pairing string: `GZPAIR1;v=<versions>;p=<port>;a=<addresses>;k=<code>`.
    pub fn to_pairing_string(&self) -> Result<String, PairingError> {
        if self.addresses.is_empty() {
            return Err(PairingError::MissingField("a"));
        }
        if self.addresses.len() > MAX_PAIRING_ADDRESSES {
            return Err(PairingError::TooManyAddresses);
        }
        if let Some(bad) = self.addresses.iter().find(|a| !is_pairable_address(**a)) {
            return Err(PairingError::NotLocal(*bad));
        }
        if self.port == 0 {
            return Err(PairingError::Port("0".into()));
        }
        let versions: Vec<String> = self.versions.iter().map(|v| v.to_string()).collect();
        let addresses: Vec<String> = self.addresses.iter().map(|a| a.to_string()).collect();
        Ok(format!(
            "{PAIRING_PREFIX};v={};p={};a={};k={}",
            versions.join(","),
            self.port,
            addresses.join(","),
            pairing_code(&self.key)?
        ))
    }

    /// Parses a pairing string (surrounding whitespace is ignored). Unknown fields are
    /// ignored; every known field must appear exactly once.
    pub fn parse(input: &str) -> Result<Self, PairingError> {
        let s = input.trim();
        if s.len() > MAX_PAIRING_STRING {
            return Err(PairingError::TooLong);
        }
        let mut fields = s.split(';');
        if fields.next() != Some(PAIRING_PREFIX) {
            return Err(PairingError::Prefix);
        }
        let mut seen: Vec<&str> = Vec::new();
        let mut versions = None;
        let mut port = None;
        let mut addresses = None;
        let mut key = None;
        for field in fields {
            let Some((name, value)) = field.split_once('=') else {
                return Err(PairingError::Field(field.into()));
            };
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase()) {
                return Err(PairingError::Field(field.into()));
            }
            if seen.contains(&name) {
                return Err(PairingError::DuplicateField(name.into()));
            }
            seen.push(name);
            match name {
                "v" => versions = Some(parse_versions(value)?),
                "p" => port = Some(parse_port(value)?),
                "a" => addresses = Some(parse_addresses(value)?),
                "k" => key = Some(parse_pairing_code(value)?),
                _ => {}
            }
        }
        Ok(Self {
            versions: versions.ok_or(PairingError::MissingField("v"))?,
            port: port.ok_or(PairingError::MissingField("p"))?,
            addresses: addresses.ok_or(PairingError::MissingField("a"))?,
            key: key.ok_or(PairingError::MissingField("k"))?,
        })
    }
}

fn parse_decimal(value: &str, max_digits: usize) -> Option<u32> {
    if value.is_empty() || value.len() > max_digits || !value.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if value.len() > 1 && value.starts_with('0') {
        return None;
    }
    value.parse().ok()
}

fn parse_versions(value: &str) -> Result<Vec<u8>, PairingError> {
    let mut out: Vec<u8> = Vec::new();
    for part in value.split(',') {
        match parse_decimal(part, 3) {
            Some(v @ 1..=255) if !out.contains(&(v as u8)) => out.push(v as u8),
            _ => return Err(PairingError::Versions(value.into())),
        }
        if out.len() > 16 {
            return Err(PairingError::Versions(value.into()));
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn parse_port(value: &str) -> Result<u16, PairingError> {
    match parse_decimal(value, 5) {
        Some(p @ 1..=65535) => Ok(p as u16),
        _ => Err(PairingError::Port(value.into())),
    }
}

fn parse_addresses(value: &str) -> Result<Vec<IpAddr>, PairingError> {
    let mut out = Vec::new();
    for part in value.split(',') {
        if out.len() == MAX_PAIRING_ADDRESSES {
            return Err(PairingError::TooManyAddresses);
        }
        let addr: IpAddr = part
            .parse()
            .map_err(|_| PairingError::Address(part.into()))?;
        if !is_pairable_address(addr) {
            return Err(PairingError::NotLocal(addr));
        }
        out.push(addr);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> PairingKey {
        let mut b = [0u8; 32];
        for (i, x) in b.iter_mut().enumerate() {
            *x = i as u8;
        }
        PairingKey::from_bytes(b)
    }

    #[test]
    fn code_round_trips_and_is_lenient_about_typing() {
        let code = pairing_code(&key()).unwrap();
        assert_eq!(code.len(), CODE_CHARS);
        assert!(code.bytes().all(|b| BASE32.contains(&b)));
        assert_eq!(parse_pairing_code(&code).unwrap(), key());
        let grouped = group_code(&code);
        assert_eq!(grouped.len(), 56 + 13);
        assert_eq!(parse_pairing_code(&grouped.to_lowercase()).unwrap(), key());
        let spaced = grouped.replace('-', " ");
        assert_eq!(parse_pairing_code(&spaced).unwrap(), key());
        // Look-alike digits.
        let with_o = code.replacen('O', "0", 1);
        if with_o != code {
            assert_eq!(parse_pairing_code(&with_o).unwrap(), key());
        }
    }

    #[test]
    fn code_errors() {
        let code = pairing_code(&key()).unwrap();
        assert_eq!(
            parse_pairing_code(&code[..55]),
            Err(PairingError::CodeLength(55))
        );
        assert_eq!(
            parse_pairing_code(&format!("{code}A")),
            Err(PairingError::CodeLength(57))
        );
        assert_eq!(
            parse_pairing_code("@"),
            Err(PairingError::CodeCharacter('@'))
        );
        assert_eq!(
            parse_pairing_code("é"),
            Err(PairingError::CodeCharacter('é'))
        );
        // Every single-character substitution is caught by the checksum or decodes to another
        // key whose checksum does not match.
        let mut caught = 0;
        for i in 0..CODE_CHARS {
            let mut bytes = code.clone().into_bytes();
            bytes[i] = if bytes[i] == b'A' { b'B' } else { b'A' };
            let typo = String::from_utf8(bytes).unwrap();
            if parse_pairing_code(&typo) == Err(PairingError::CodeChecksum) {
                caught += 1;
            }
        }
        assert_eq!(caught, CODE_CHARS);
    }

    #[test]
    fn pairing_string_round_trip() {
        let info = PairingInfo {
            versions: vec![1],
            port: 47474,
            addresses: vec!["192.168.1.20".parse().unwrap(), "fd00::5".parse().unwrap()],
            key: key(),
        };
        let s = info.to_pairing_string().unwrap();
        assert!(s.starts_with("GZPAIR1;v=1;p=47474;a=192.168.1.20,fd00::5;k="));
        assert_eq!(PairingInfo::parse(&format!("  {s}\n")).unwrap(), info);
        // Unknown fields are ignored, order is free.
        let reordered = format!(
            "GZPAIR1;x=whatever;k={};a=10.0.0.7;p=1;v=2,1",
            pairing_code(&key()).unwrap()
        );
        let parsed = PairingInfo::parse(&reordered).unwrap();
        assert_eq!(parsed.versions, vec![1, 2]);
        assert_eq!(parsed.port, 1);
    }

    #[test]
    fn pairing_string_errors() {
        let k = pairing_code(&key()).unwrap();
        let ok = |a: &str| format!("GZPAIR1;v=1;p=47474;a={a};k={k}");
        assert!(PairingInfo::parse(&ok("10.1.2.3")).is_ok());
        assert!(PairingInfo::parse(&ok("172.31.0.1")).is_ok());
        assert!(PairingInfo::parse(&ok("169.254.3.4")).is_ok());
        assert!(matches!(
            PairingInfo::parse(&ok("8.8.8.8")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("172.32.0.1")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("100.64.0.1")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("2001:db8::1")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("fe80::1")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("::ffff:192.168.1.2")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("239.1.1.1")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("255.255.255.255")),
            Err(PairingError::NotLocal(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("192.168.1.256")),
            Err(PairingError::Address(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("fe80::1%3")),
            Err(PairingError::Address(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("host.local")),
            Err(PairingError::Address(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&ok("10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4,10.0.0.5")),
            Err(PairingError::TooManyAddresses)
        ));
        assert_eq!(PairingInfo::parse("GZPAIR2;v=1"), Err(PairingError::Prefix));
        assert_eq!(PairingInfo::parse("hello"), Err(PairingError::Prefix));
        assert!(matches!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;p=0;a=10.0.0.1;k={k}")),
            Err(PairingError::Port(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;p=65536;a=10.0.0.1;k={k}")),
            Err(PairingError::Port(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;p=047;a=10.0.0.1;k={k}")),
            Err(PairingError::Port(_))
        ));
        assert!(matches!(
            PairingInfo::parse(&format!("GZPAIR1;v=0;p=1;a=10.0.0.1;k={k}")),
            Err(PairingError::Versions(_))
        ));
        assert_eq!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;v=1;p=1;a=10.0.0.1;k={k}")),
            Err(PairingError::DuplicateField("v".into()))
        );
        assert_eq!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;a=10.0.0.1;k={k}")),
            Err(PairingError::MissingField("p"))
        );
        assert!(matches!(
            PairingInfo::parse(&format!("GZPAIR1;v=1;p=1;a=10.0.0.1;k={k};")),
            Err(PairingError::Field(_))
        ));
        assert_eq!(
            PairingInfo::parse(&"x".repeat(600)),
            Err(PairingError::TooLong)
        );
    }

    #[test]
    fn local_source_classes() {
        let yes = [
            "10.0.0.1",
            "172.16.0.1",
            "192.168.0.1",
            "169.254.1.1",
            "127.0.0.1",
            "::1",
            "fe80::1",
            "fd12::1",
            "fc00::1",
            "::ffff:192.168.1.1",
        ];
        let no = [
            "8.8.8.8",
            "100.64.0.1",
            "172.32.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "0.0.0.0",
            "::",
            "2001:db8::1",
            "ff02::1",
            "::ffff:8.8.8.8",
            "fec0::1",
        ];
        for a in yes {
            assert!(is_local_source(a.parse().unwrap()), "{a}");
        }
        for a in no {
            assert!(!is_local_source(a.parse().unwrap()), "{a}");
        }
    }
}
