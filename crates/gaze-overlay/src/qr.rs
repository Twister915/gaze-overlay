//! A QR code encoder for the iPhone pairing screen: byte mode, error correction level M,
//! versions 1 to 10 (ISO/IEC 18004), which holds up to 213 bytes, enough for any pairing
//! string (at most 4 addresses: about 150 bytes). The workspace allows no extra crates, so it
//! is written here; it follows the standard's construction:
//!
//! 1. the smallest version that fits; mode indicator `0100`, the byte count, the bytes, a
//!    terminator, zero bits to a byte boundary, then the pad bytes `EC 11` alternately;
//! 2. the data codewords split into the version's blocks, each block's Reed-Solomon error
//!    correction codewords over GF(256) with the polynomial `x^8 + x^4 + x^3 + x^2 + 1`, and
//!    the blocks interleaved codeword by codeword;
//! 3. finder, separator, timing and alignment patterns, the dark module and (version 7 and up)
//!    the version information; the codewords placed in the two-column zigzag;
//! 4. each of the eight masks tried, the one with the lowest penalty (the standard's four
//!    rules) kept, and its format information written.
//!
//! The tests check the parts against the standard's published tables and a worked example,
//! and decode every symbol with an independent decoder. Only a real phone scanning the code
//! on screen proves that phones read it.

/// Largest version made.
pub const MAX_VERSION: usize = 10;

/// Error correction level M: codewords per block and the block groups `(blocks, data
/// codewords per block)`, by version (ISO/IEC 18004 table 9).
const BLOCKS_M: [(usize, [(usize, usize); 2]); MAX_VERSION] = [
    (10, [(1, 16), (0, 0)]),
    (16, [(1, 28), (0, 0)]),
    (26, [(1, 44), (0, 0)]),
    (18, [(2, 32), (0, 0)]),
    (24, [(2, 43), (0, 0)]),
    (16, [(4, 27), (0, 0)]),
    (18, [(4, 31), (0, 0)]),
    (22, [(2, 38), (2, 39)]),
    (22, [(3, 36), (2, 37)]),
    (26, [(4, 43), (1, 44)]),
];

/// Alignment pattern centre coordinates by version (ISO/IEC 18004 annex E).
const ALIGNMENT: [&[usize]; MAX_VERSION] =
    [&[], &[6, 18], &[6, 22], &[6, 26], &[6, 30], &[6, 34], &[6, 22, 38], &[6, 24, 42], &[6, 26, 46], &[6, 28, 50]];

/// Format information mask (ISO/IEC 18004 7.9.1).
const FORMAT_MASK: u16 = 0x5412;
/// Format information BCH(15, 5) generator.
const FORMAT_GENERATOR: u16 = 0x537;
/// Version information BCH(18, 6) generator.
const VERSION_GENERATOR: u32 = 0x1F25;
/// Error correction level M's two bits in the format information.
const LEVEL_M_BITS: u16 = 0b00;

/// The data does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{0} bytes do not fit in a version {MAX_VERSION} QR code at level M (at most {max})", max = capacity(MAX_VERSION))]
pub struct TooLong(pub usize);

/// A finished symbol: `size` x `size` modules, `true` = dark. No quiet zone (draw four light
/// modules around it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QrCode {
    version: usize,
    size: usize,
    mask: u8,
    modules: Vec<bool>,
}

/// Bytes that fit in `version` at level M in byte mode.
pub const fn capacity(version: usize) -> usize {
    let (_, groups) = BLOCKS_M[version - 1];
    let data = groups[0].0 * groups[0].1 + groups[1].0 * groups[1].1;
    (data * 8 - 4 - count_bits(version)) / 8
}

const fn count_bits(version: usize) -> usize {
    if version <= 9 { 8 } else { 16 }
}

fn data_codewords(version: usize) -> usize {
    let (_, g) = BLOCKS_M[version - 1];
    g[0].0 * g[0].1 + g[1].0 * g[1].1
}

// ---- GF(256) and Reed-Solomon -------------------------------------------------------------

/// `a * b` in GF(256) with the QR polynomial 0x11D.
fn gf_mul(a: u8, b: u8) -> u8 {
    let (mut a, mut b, mut r) = (u16::from(a), b, 0u16);
    while b != 0 {
        if b & 1 != 0 {
            r ^= a;
        }
        a <<= 1;
        if a & 0x100 != 0 {
            a ^= 0x11D;
        }
        b >>= 1;
    }
    r as u8
}

/// The generator polynomial of degree `n`, `(x - a^0)(x - a^1)...(x - a^(n-1))`, coefficients
/// from the highest power down, leading 1 omitted.
fn generator(n: usize) -> Vec<u8> {
    let mut g = vec![0u8; n];
    g[n - 1] = 1;
    let mut root = 1u8;
    for _ in 0..n {
        for j in 0..n {
            g[j] = gf_mul(g[j], root) ^ g.get(j + 1).copied().unwrap_or(0);
        }
        root = gf_mul(root, 2);
    }
    g
}

/// The `n` error correction codewords of `data`.
fn reed_solomon(data: &[u8], n: usize) -> Vec<u8> {
    let g = generator(n);
    let mut rem = vec![0u8; n];
    for &d in data {
        let factor = d ^ rem[0];
        rem.remove(0);
        rem.push(0);
        for (r, &c) in rem.iter_mut().zip(&g) {
            *r ^= gf_mul(c, factor);
        }
    }
    rem
}

// ---- codewords ------------------------------------------------------------------------------

/// The data codewords of `data` for `version` (mode, count, bytes, terminator, padding).
fn data_bits(data: &[u8], version: usize) -> Vec<u8> {
    let capacity_bits = data_codewords(version) * 8;
    let mut bits: Vec<bool> = Vec::with_capacity(capacity_bits);
    let mut put = |v: u32, n: usize| {
        for i in (0..n).rev() {
            bits.push((v >> i) & 1 != 0);
        }
    };
    put(0b0100, 4);
    put(data.len() as u32, count_bits(version));
    for &b in data {
        put(u32::from(b), 8);
    }
    let terminator = (capacity_bits - bits.len()).min(4);
    bits.extend(std::iter::repeat_n(false, terminator));
    while bits.len() % 8 != 0 {
        bits.push(false);
    }
    let mut bytes: Vec<u8> = bits.chunks(8).map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | u8::from(b))).collect();
    for pad in [0xEC, 0x11].into_iter().cycle() {
        if bytes.len() >= data_codewords(version) {
            break;
        }
        bytes.push(pad);
    }
    bytes
}

/// Data and error correction codewords, interleaved.
fn codewords(data: &[u8], version: usize) -> Vec<u8> {
    let (ec, groups) = BLOCKS_M[version - 1];
    let bytes = data_bits(data, version);
    let mut blocks: Vec<(&[u8], Vec<u8>)> = Vec::new();
    let mut at = 0;
    for (count, len) in groups {
        for _ in 0..count {
            let block = &bytes[at..at + len];
            at += len;
            blocks.push((block, reed_solomon(block, ec)));
        }
    }
    let longest = groups.iter().map(|g| g.1).max().unwrap_or(0);
    let mut out = Vec::with_capacity(bytes.len() + ec * blocks.len());
    for i in 0..longest {
        out.extend(blocks.iter().filter_map(|(d, _)| d.get(i)));
    }
    for i in 0..ec {
        out.extend(blocks.iter().map(|(_, e)| e[i]));
    }
    out
}

// ---- the symbol ---------------------------------------------------------------------------

struct Grid {
    size: usize,
    dark: Vec<bool>,
    function: Vec<bool>,
}

impl Grid {
    fn new(size: usize) -> Self {
        Self { size, dark: vec![false; size * size], function: vec![false; size * size] }
    }

    fn set(&mut self, x: usize, y: usize, dark: bool) {
        let i = y * self.size + x;
        self.dark[i] = dark;
        self.function[i] = true;
    }

    fn finder(&mut self, cx: usize, cy: usize) {
        // The 7x7 pattern and its one-module light separator, clipped at the edges.
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                let (x, y) = (cx as i32 + dx, cy as i32 + dy);
                if x < 0 || y < 0 || x >= self.size as i32 || y >= self.size as i32 {
                    continue;
                }
                let d = dx.abs().max(dy.abs());
                self.set(x as usize, y as usize, d != 2 && d != 4);
            }
        }
    }

    fn alignment(&mut self, cx: usize, cy: usize) {
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let d = dx.abs().max(dy.abs());
                self.set((cx as i32 + dx) as usize, (cy as i32 + dy) as usize, d != 1);
            }
        }
    }

    fn function_patterns(&mut self, version: usize) {
        let s = self.size;
        for i in 0..s {
            self.set(6, i, i % 2 == 0);
            self.set(i, 6, i % 2 == 0);
        }
        self.finder(3, 3);
        self.finder(s - 4, 3);
        self.finder(3, s - 4);
        let centres = ALIGNMENT[version - 1];
        let last = centres.len().saturating_sub(1);
        for (i, &x) in centres.iter().enumerate() {
            for (j, &y) in centres.iter().enumerate() {
                // Not over the three finders.
                if (i == 0 && j == 0) || (i == 0 && j == last) || (i == last && j == 0) {
                    continue;
                }
                self.alignment(x, y);
            }
        }
        // Reserve the format areas (written per mask) and the dark module.
        self.format(0);
        self.version_info(version);
    }

    /// Format information for `mask` at level M, both copies, and the dark module.
    fn format(&mut self, mask: u8) {
        let bits = format_bits(mask);
        let bit = |i: usize| (bits >> i) & 1 != 0;
        let s = self.size;
        for i in 0..=5 {
            self.set(8, i, bit(i));
        }
        self.set(8, 7, bit(6));
        self.set(8, 8, bit(7));
        self.set(7, 8, bit(8));
        for i in 9..15 {
            self.set(14 - i, 8, bit(i));
        }
        for i in 0..8 {
            self.set(s - 1 - i, 8, bit(i));
        }
        for i in 8..15 {
            self.set(8, s - 15 + i, bit(i));
        }
        self.set(8, s - 8, true);
    }

    fn version_info(&mut self, version: usize) {
        if version < 7 {
            return;
        }
        let bits = version_bits(version);
        for i in 0..18 {
            let dark = (bits >> i) & 1 != 0;
            let a = self.size - 11 + i % 3;
            let b = i / 3;
            self.set(a, b, dark);
            self.set(b, a, dark);
        }
    }

    /// Places the codewords in the zigzag over every non-function module; leftover modules
    /// (remainder bits) stay light.
    fn place(&mut self, words: &[u8]) {
        let s = self.size;
        let total_bits = words.len() * 8;
        let mut i = 0;
        let mut right = s as i32 - 1;
        while right >= 1 {
            if right == 6 {
                right = 5;
            }
            for vert in 0..s {
                for j in 0..2 {
                    let x = right as usize - j;
                    let upward = ((right + 1) & 2) == 0;
                    let y = if upward { s - 1 - vert } else { vert };
                    let k = y * s + x;
                    if !self.function[k] && i < total_bits {
                        self.dark[k] = (words[i >> 3] >> (7 - (i & 7))) & 1 != 0;
                        i += 1;
                    }
                }
            }
            right -= 2;
        }
    }

    fn apply_mask(&mut self, mask: u8) {
        let s = self.size;
        for y in 0..s {
            for x in 0..s {
                let k = y * s + x;
                if !self.function[k] && mask_bit(mask, x, y) {
                    self.dark[k] ^= true;
                }
            }
        }
    }

    fn penalty(&self) -> u32 {
        let s = self.size;
        let at = |x: usize, y: usize| self.dark[y * s + x];
        let mut score = 0u32;
        // Rules 1 and 3 on rows and columns.
        for horizontal in [true, false] {
            for a in 0..s {
                let line: Vec<bool> = (0..s).map(|b| if horizontal { at(b, a) } else { at(a, b) }).collect();
                let mut run = 1;
                for b in 1..=s {
                    if b < s && line[b] == line[b - 1] {
                        run += 1;
                    } else {
                        if run >= 5 {
                            score += 3 + (run - 5) as u32;
                        }
                        run = 1;
                    }
                }
                // 1:1:3:1:1 finder-like patterns with four light modules on one side (outside
                // the symbol counts as light).
                let get = |i: i32| i >= 0 && (i as usize) < s && line[i as usize];
                for b in -4i32..s as i32 {
                    let core = get(b) && !get(b + 1) && get(b + 2) && get(b + 3) && get(b + 4) && !get(b + 5) && get(b + 6);
                    if core && ((1..=4).all(|k| !get(b - k)) || (7..=10).all(|k| !get(b + k))) {
                        score += 40;
                    }
                }
            }
        }
        // Rule 2: 2x2 blocks of one colour.
        for y in 0..s - 1 {
            for x in 0..s - 1 {
                let c = at(x, y);
                if c == at(x + 1, y) && c == at(x, y + 1) && c == at(x + 1, y + 1) {
                    score += 3;
                }
            }
        }
        // Rule 4: balance of dark and light.
        let dark = self.dark.iter().filter(|d| **d).count() as i64;
        let total = (s * s) as i64;
        let k = ((dark * 20 - total * 10).abs() + total - 1) / total - 1;
        score + (k.max(0) as u32) * 10
    }
}

/// The 15 format bits for level M and `mask`, masked.
fn format_bits(mask: u8) -> u16 {
    let data = (LEVEL_M_BITS << 3) | u16::from(mask);
    let mut rem = data << 10;
    for i in (0..5).rev() {
        if rem & (1 << (i + 10)) != 0 {
            rem ^= FORMAT_GENERATOR << i;
        }
    }
    ((data << 10) | rem) ^ FORMAT_MASK
}

/// The 18 version information bits.
fn version_bits(version: usize) -> u32 {
    let v = version as u32;
    let mut rem = v << 12;
    for i in (0..6).rev() {
        if rem & (1 << (i + 12)) != 0 {
            rem ^= VERSION_GENERATOR << i;
        }
    }
    (v << 12) | rem
}

fn mask_bit(mask: u8, x: usize, y: usize) -> bool {
    match mask {
        0 => (x + y) % 2 == 0,
        1 => y % 2 == 0,
        2 => x % 3 == 0,
        3 => (x + y) % 3 == 0,
        4 => (x / 3 + y / 2) % 2 == 0,
        5 => (x * y) % 2 + (x * y) % 3 == 0,
        6 => ((x * y) % 2 + (x * y) % 3) % 2 == 0,
        _ => ((x + y) % 2 + (x * y) % 3) % 2 == 0,
    }
}

impl QrCode {
    /// Encodes `data` in byte mode at level M, in the smallest version that holds it.
    pub fn encode(data: &[u8]) -> Result<Self, TooLong> {
        let version = (1..=MAX_VERSION).find(|&v| data.len() <= capacity(v)).ok_or(TooLong(data.len()))?;
        let size = 17 + 4 * version;
        let words = codewords(data, version);
        let mut base = Grid::new(size);
        base.function_patterns(version);
        base.place(&words);
        let mut best: Option<(u32, u8, Grid)> = None;
        for mask in 0..8u8 {
            let mut g = Grid { size, dark: base.dark.clone(), function: base.function.clone() };
            g.apply_mask(mask);
            g.format(mask);
            let p = g.penalty();
            if best.as_ref().is_none_or(|(b, _, _)| p < *b) {
                best = Some((p, mask, g));
            }
        }
        let (_, mask, g) = best.expect("eight masks tried");
        Ok(Self { version, size, mask, modules: g.dark })
    }

    /// Modules per side.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The version (1 to [`MAX_VERSION`]).
    pub fn version(&self) -> usize {
        self.version
    }

    /// The mask chosen (0 to 7).
    pub fn mask(&self) -> u8 {
        self.mask
    }

    /// Whether module `(x, y)` (column, row from the top left) is dark; outside is light.
    pub fn dark(&self, x: usize, y: usize) -> bool {
        x < self.size && y < self.size && self.modules[y * self.size + x]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn reed_solomon_matches_the_worked_example() {
        // "HELLO WORLD" as version 1-M (alphanumeric mode): its 16 data codewords and the 10
        // error correction codewords of the widely published worked example.
        let data = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17];
        assert_eq!(reed_solomon(&data, 10), [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]);
    }

    #[test]
    fn generator_polynomial_matches_the_table() {
        // Degree 10, as exponents of alpha: x^10 + a^251 x^9 + a^67 x^8 + a^46 x^7 + a^61 x^6
        // + a^118 x^5 + a^70 x^4 + a^64 x^3 + a^94 x^2 + a^32 x + a^45.
        let exponents = [251, 67, 46, 61, 118, 70, 64, 94, 32, 45];
        let pow = |e: usize| (0..e).fold(1u8, |a, _| gf_mul(a, 2));
        let want: Vec<u8> = exponents.iter().map(|&e| pow(e)).collect();
        assert_eq!(generator(10), want);
    }

    #[test]
    fn format_and_version_bits_match_the_tables() {
        // Level M, masks 0 to 7 (ISO/IEC 18004 annex C, table C.1).
        let m = [
            0b101010000010010,
            0b101000100100101,
            0b101111001111100,
            0b101101101001011,
            0b100010111111001,
            0b100000011001110,
            0b100111110010111,
            0b100101010100000,
        ];
        for (mask, want) in m.iter().enumerate() {
            assert_eq!(format_bits(mask as u8), *want, "mask {mask}");
        }
        // Annex D, table D.1.
        assert_eq!(version_bits(7), 0b000111110010010100);
        assert_eq!(version_bits(8), 0b001000010110111100);
        assert_eq!(version_bits(9), 0b001001101010011001);
        assert_eq!(version_bits(10), 0b001010010011010011);
    }

    #[test]
    fn capacities_match_the_table() {
        // Byte mode, level M (ISO/IEC 18004 table 7).
        let want = [14, 26, 42, 62, 84, 106, 122, 152, 180, 213];
        for v in 1..=MAX_VERSION {
            assert_eq!(capacity(v), want[v - 1], "version {v}");
        }
        // Total codewords per version (table 1) = data + error correction.
        let total = [26, 44, 70, 100, 134, 172, 196, 242, 292, 346];
        for v in 1..=MAX_VERSION {
            let (ec, g) = BLOCKS_M[v - 1];
            assert_eq!(data_codewords(v) + ec * (g[0].0 + g[1].0), total[v - 1], "version {v}");
        }
        assert_eq!(QrCode::encode(&[0u8; 214]), Err(TooLong(214)));
    }

    /// An independent decoder: it shares no code with the encoder above (its own GF(256)
    /// arithmetic, format and version checks, function-pattern map, zigzag reader, block
    /// table and byte-mode parser), so a mistake would have to be made twice the same way.
    pub(crate) mod decoder {
        /// GF(256) exp and log tables, polynomial 0x11D.
        fn tables() -> ([u8; 512], [u8; 256]) {
            let mut exp = [0u8; 512];
            let mut log = [0u8; 256];
            let mut x: u16 = 1;
            for (i, e) in exp.iter_mut().take(255).enumerate() {
                *e = x as u8;
                log[x as usize] = i as u8;
                x <<= 1;
                if x >= 256 {
                    x ^= 0x11D;
                }
            }
            for i in 255..512 {
                exp[i] = exp[i - 255];
            }
            (exp, log)
        }

        /// Whether every syndrome of the received block is zero.
        fn syndromes_zero(block: &[u8], ec: usize) -> bool {
            let (exp, log) = tables();
            (0..ec).all(|j| {
                // Evaluate the block polynomial at alpha^j (Horner).
                block.iter().fold(0u8, |acc, &c| {
                    let m = if acc == 0 { 0 } else { exp[log[acc as usize] as usize + j] };
                    m ^ c
                }) == 0
            })
        }

        /// Remainder of the polynomial division of `v` by `generator` over GF(2).
        fn bch_remainder(mut v: u32, generator: u32) -> u32 {
            let glen = 32 - generator.leading_zeros();
            while v != 0 && 32 - v.leading_zeros() >= glen {
                v ^= generator << (32 - v.leading_zeros() - glen);
            }
            v
        }

        /// What the decoder found.
        #[derive(Debug)]
        pub struct Decoded {
            pub version: usize,
            pub mask: u8,
            pub data: Vec<u8>,
        }

        /// (error correction codewords per block, [(blocks, data codewords)]) at level M,
        /// typed in again from the standard rather than shared with the encoder.
        fn level_m(version: usize) -> (usize, Vec<(usize, usize)>) {
            match version {
                1 => (10, vec![(1, 16)]),
                2 => (16, vec![(1, 28)]),
                3 => (26, vec![(1, 44)]),
                4 => (18, vec![(2, 32)]),
                5 => (24, vec![(2, 43)]),
                6 => (16, vec![(4, 27)]),
                7 => (18, vec![(4, 31)]),
                8 => (22, vec![(2, 38), (2, 39)]),
                9 => (22, vec![(3, 36), (2, 37)]),
                10 => (26, vec![(4, 43), (1, 44)]),
                _ => panic!("version {version}"),
            }
        }

        /// Decodes a symbol given as rows of modules (true = dark).
        pub fn decode(m: &[Vec<bool>]) -> Result<Decoded, String> {
            let n = m.len();
            if n < 21 || (n - 17) % 4 != 0 || m.iter().any(|r| r.len() != n) {
                return Err(format!("bad size {n}"));
            }
            let version = (n - 17) / 4;
            let px = |row: usize, col: usize| m[row][col];
            // Finder patterns, timing patterns and the dark module.
            for (r0, c0) in [(0, 0), (0, n - 7), (n - 7, 0)] {
                for r in 0..7 {
                    for c in 0..7 {
                        let ring = r.min(c).min(6 - r).min(6 - c);
                        if px(r0 + r, c0 + c) != (ring != 1) {
                            return Err(format!("finder at ({r0}, {c0}) broken"));
                        }
                    }
                }
            }
            for i in 8..n - 8 {
                if px(6, i) != (i % 2 == 0) || px(i, 6) != (i % 2 == 0) {
                    return Err("timing pattern broken".into());
                }
            }
            if !px(n - 8, 8) {
                return Err("no dark module".into());
            }
            // Format information: bit i of the copy around the top-left finder, and of the copy
            // split between the other two finders.
            let pos1 = |i: usize| -> (usize, usize) {
                match i {
                    0..=5 => (i, 8),
                    6 => (7, 8),
                    7 => (8, 8),
                    8 => (8, 7),
                    _ => (8, 14 - i),
                }
            };
            let pos2 = |i: usize| if i < 8 { (8, n - 1 - i) } else { (n - 15 + i, 8) };
            let read_format = |pos: &dyn Fn(usize) -> (usize, usize)| {
                (0..15).fold(0u32, |a, i| {
                    let (r, c) = pos(i);
                    a | (u32::from(px(r, c)) << i)
                }) ^ 0x5412
            };
            let fmt = read_format(&pos1);
            if bch_remainder(fmt, 0x537) != 0 {
                return Err(format!("format information {fmt:015b} is not a codeword"));
            }
            if read_format(&pos2) != fmt {
                return Err("the two format copies differ".into());
            }
            let level = fmt >> 13;
            if level != 0 {
                return Err(format!("level bits {level:02b}, not M"));
            }
            let mask = ((fmt >> 10) & 7) as u8;
            // Version information, both copies.
            if version >= 7 {
                let (mut a, mut b) = (0u32, 0u32);
                for i in 0..18 {
                    a |= u32::from(px(i / 3, n - 11 + i % 3)) << i;
                    b |= u32::from(px(n - 11 + i % 3, i / 3)) << i;
                }
                if a != b || (a >> 12) as usize != version || bch_remainder(a, 0x1F25) != 0 {
                    return Err("version information wrong".into());
                }
            }
            // Which modules are function patterns.
            let mut function = vec![vec![false; n]; n];
            let mut mark = |r0: usize, c0: usize, h: usize, w: usize| {
                for row in function.iter_mut().take((r0 + h).min(n)).skip(r0) {
                    row[c0..(c0 + w).min(n)].fill(true);
                }
            };
            mark(0, 0, 9, 9);
            mark(0, n - 8, 9, 8);
            mark(n - 8, 0, 8, 9);
            mark(6, 0, 1, n);
            mark(0, 6, n, 1);
            if version >= 2 {
                let last = n - 7;
                let centres: Vec<usize> = if version < 7 { vec![6, last] } else { vec![6, (6 + last) / 2, last] };
                for &r in &centres {
                    for &c in &centres {
                        let on_finder = (r == 6 && c == 6) || (r == 6 && c == last) || (r == last && c == 6);
                        if !on_finder {
                            mark(r - 2, c - 2, 5, 5);
                        }
                    }
                }
            }
            if version >= 7 {
                mark(0, n - 11, 6, 3);
                mark(n - 11, 0, 3, 6);
            }
            let unmask = |r: usize, c: usize| -> bool {
                let (i, j) = (r, c);
                let flip = match mask {
                    0 => (i + j) % 2 == 0,
                    1 => i % 2 == 0,
                    2 => j % 3 == 0,
                    3 => (i + j) % 3 == 0,
                    4 => (i / 2 + j / 3) % 2 == 0,
                    5 => (i * j) % 2 + (i * j) % 3 == 0,
                    6 => ((i * j) % 2 + (i * j) % 3) % 2 == 0,
                    _ => ((i + j) % 2 + (i * j) % 3) % 2 == 0,
                };
                px(r, c) ^ flip
            };
            // Read the zigzag: column pairs from the right, skipping the timing column.
            let mut bits = Vec::new();
            let mut col = n as i64 - 1;
            let mut up = true;
            while col > 0 {
                if col == 6 {
                    col -= 1;
                }
                for k in 0..n {
                    let r = if up { n - 1 - k } else { k };
                    for c in [col as usize, col as usize - 1] {
                        if !function[r][c] {
                            bits.push(unmask(r, c));
                        }
                    }
                }
                up = !up;
                col -= 2;
            }
            let words: Vec<u8> = bits.as_chunks::<8>().0.iter().map(|b| b.iter().fold(0u8, |a, &x| (a << 1) | u8::from(x))).collect();
            // Deinterleave.
            let (ec, groups) = level_m(version);
            let lens: Vec<usize> = groups.iter().flat_map(|&(k, l)| std::iter::repeat_n(l, k)).collect();
            let nblocks = lens.len();
            let data_total: usize = lens.iter().sum();
            if words.len() < data_total + ec * nblocks {
                return Err(format!("only {} codewords", words.len()));
            }
            let mut blocks: Vec<Vec<u8>> = vec![Vec::new(); nblocks];
            let mut it = words.iter();
            let longest = *lens.iter().max().unwrap();
            for i in 0..longest {
                for (b, &l) in lens.iter().enumerate() {
                    if i < l {
                        blocks[b].push(*it.next().unwrap());
                    }
                }
            }
            for _ in 0..ec {
                for block in blocks.iter_mut() {
                    block.push(*it.next().unwrap());
                }
            }
            for (b, block) in blocks.iter().enumerate() {
                if !syndromes_zero(block, ec) {
                    return Err(format!("block {b} has errors"));
                }
            }
            let data: Vec<u8> = blocks.iter().zip(&lens).flat_map(|(b, &l)| b[..l].to_vec()).collect();
            // Byte mode.
            let bit = |i: usize| (data[i / 8] >> (7 - i % 8)) & 1;
            let read = |from: usize, len: usize| (from..from + len).fold(0usize, |a, i| (a << 1) | bit(i) as usize);
            if read(0, 4) != 0b0100 {
                return Err("not byte mode".into());
            }
            let cb = if version <= 9 { 8 } else { 16 };
            let count = read(4, cb);
            if 4 + cb + count * 8 > data.len() * 8 {
                return Err("count too large".into());
            }
            let bytes = (0..count).map(|k| read(4 + cb + 8 * k, 8) as u8).collect();
            Ok(Decoded { version, mask, data: bytes })
        }
    }

    fn rows(q: &QrCode) -> Vec<Vec<bool>> {
        (0..q.size()).map(|y| (0..q.size()).map(|x| q.dark(x, y)).collect()).collect()
    }

    #[test]
    fn every_symbol_decodes_independently() {
        let pairing = "GZPAIR1;v=1;p=47474;a=192.168.178.23,10.0.0.5,172.16.200.201,169.254.10.20;k=ABCDEFGHIJKLMNOPQRSTUVWXYZ234567ABCDEFGHIJKLMNOPQRSTUVWX";
        let mut inputs: Vec<Vec<u8>> = vec![b"".to_vec(), b"A".to_vec(), pairing.as_bytes().to_vec()];
        for v in 1..=MAX_VERSION {
            // The fullest and the emptiest message of each version.
            let full: Vec<u8> = (0..capacity(v)).map(|i| (i * 37 + v) as u8).collect();
            inputs.push(full);
            if v > 1 {
                inputs.push((0..capacity(v - 1) + 1).map(|i| (255 - i) as u8).collect());
            }
        }
        let mut masks = [false; 8];
        for data in inputs {
            let q = QrCode::encode(&data).unwrap();
            let d = decoder::decode(&rows(&q)).unwrap_or_else(|e| panic!("{} bytes, version {}: {e}", data.len(), q.version()));
            assert_eq!(d.data, data);
            assert_eq!((d.version, d.mask), (q.version(), q.mask()));
            assert_eq!(q.size(), 17 + 4 * q.version());
            assert!(data.len() <= capacity(q.version()) && (q.version() == 1 || data.len() > capacity(q.version() - 1)));
            masks[q.mask() as usize] = true;
        }
        // The pairing string of four addresses fits comfortably.
        assert!(QrCode::encode(pairing.as_bytes()).unwrap().version() <= 8);
        assert!(masks.iter().filter(|m| **m).count() >= 2, "mask selection always picks the same mask: {masks:?}");
    }

    #[test]
    fn a_damaged_symbol_is_noticed() {
        let q = QrCode::encode(b"GZPAIR1;v=1;p=47474;a=192.168.1.2;k=AAAA").unwrap();
        let mut m = rows(&q);
        // Flip a data module in the bottom right corner.
        let n = m.len();
        m[n - 1][n - 1] ^= true;
        assert!(decoder::decode(&m).is_err());
    }

    #[test]
    fn penalty_prefers_balanced_symbols() {
        // An all-dark grid scores far worse than a checkerboard.
        let mut g = Grid::new(21);
        g.dark.iter_mut().for_each(|d| *d = true);
        let all_dark = g.penalty();
        for (i, d) in g.dark.iter_mut().enumerate() {
            *d = (i / 21 + i % 21) % 2 == 0;
        }
        assert!(g.penalty() < all_dark);
    }
}
