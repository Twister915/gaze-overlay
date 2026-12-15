//! Hand-rolled, versioned, little-endian serialisation of [`Calibration`].
//!
//! Layout (version 1):
//! ```text
//! magic    8 bytes  "GAZECAL\0"
//! version  u32      1
//! length   u32      payload length in bytes
//! payload  ...      see `write_payload`
//! checksum u64      FNV-1a 64 of the payload
//! ```
//! Every float must be finite, every size is bounded and cross-checked, the stored
//! head-reference id must match its recomputed content hash, and no trailing bytes
//! are allowed.

use crate::anchor::Template;
use crate::calibration::{Calibration, Domain, LinearModel};
use crate::features::{FeatureSet, HeadReference};

const MAGIC: &[u8; 8] = b"GAZECAL\0";
/// Current format version.
pub const FORMAT_VERSION: u32 = 1;
const MAX_TEMPLATE_SIDE: u32 = 256;

/// Why a calibration blob could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// Not a calibration blob.
    #[error("not a gaze calibration (bad magic)")]
    BadMagic,
    /// Written by an incompatible (older or newer) version.
    #[error("unsupported calibration format version {found} (this build reads {supported})")]
    UnsupportedVersion {
        /// Version found in the data.
        found: u32,
        /// Version this build reads.
        supported: u32,
    },
    /// Data ended early.
    #[error("calibration data truncated")]
    Truncated,
    /// Payload checksum does not match (corruption).
    #[error("calibration checksum mismatch (corrupt data)")]
    ChecksumMismatch,
    /// Structurally invalid content.
    #[error("invalid calibration data: {0}")]
    Invalid(&'static str),
}

fn fnv1a(data: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        v.iter().for_each(|&x| self.f32(x));
    }
    fn f64s(&mut self, v: &[f64]) {
        v.iter().for_each(|&x| self.f64(x));
    }
    fn template(&mut self, t: &Template) {
        self.u32(t.width as u32);
        self.u32(t.height as u32);
        self.f32(t.spacing);
        self.f32s(&t.data);
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::Truncated)?;
        let s = self.buf.get(self.pos..end).ok_or(DecodeError::Truncated)?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, DecodeError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }
    fn u64(&mut self) -> Result<u64, DecodeError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }
    fn f32(&mut self) -> Result<f32, DecodeError> {
        let v = f32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes"));
        v.is_finite().then_some(v).ok_or(DecodeError::Invalid("non-finite value"))
    }
    fn f64(&mut self) -> Result<f64, DecodeError> {
        let v = f64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes"));
        v.is_finite().then_some(v).ok_or(DecodeError::Invalid("non-finite value"))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, DecodeError> {
        (0..n).map(|_| self.f32()).collect()
    }
    fn f64s(&mut self, n: usize) -> Result<Vec<f64>, DecodeError> {
        (0..n).map(|_| self.f64()).collect()
    }
    fn f32x2(&mut self) -> Result<[f32; 2], DecodeError> {
        Ok([self.f32()?, self.f32()?])
    }
    fn template(&mut self) -> Result<Template, DecodeError> {
        let w = self.u32()?;
        let h = self.u32()?;
        if !(4..=MAX_TEMPLATE_SIDE).contains(&w) || !(4..=MAX_TEMPLATE_SIDE).contains(&h) {
            return Err(DecodeError::Invalid("template size"));
        }
        let spacing = self.f32()?;
        if !(spacing > 0.0 && spacing < 1.0) {
            return Err(DecodeError::Invalid("template spacing"));
        }
        let data = self.f32s((w * h) as usize)?;
        let norm: f32 = data.iter().map(|v| v * v).sum();
        if (norm - 1.0).abs() > 1e-2 {
            return Err(DecodeError::Invalid("template not normalised"));
        }
        Ok(Template {
            width: w as usize,
            height: h as usize,
            spacing,
            data,
        })
    }
    fn cov(&mut self) -> Result<[[f64; 2]; 2], DecodeError> {
        let c = [[self.f64()?, self.f64()?], [self.f64()?, self.f64()?]];
        let ok = c[0][0] > 0.0
            && c[1][1] > 0.0
            && (c[0][1] - c[1][0]).abs() <= 1e-9 * (c[0][0] + c[1][1])
            && c[0][0] * c[1][1] - c[0][1] * c[1][0] > 0.0;
        ok.then_some(c).ok_or(DecodeError::Invalid("covariance not positive definite"))
    }
}

fn write_payload(c: &Calibration, w: &mut Writer) {
    let r = &c.reference;
    w.u64(r.id);
    w.u32(r.frame_size[0]);
    w.u32(r.frame_size[1]);
    w.u8(u8::from(r.provisional));
    w.f32s(&r.anchor_pos);
    w.f32(r.unit);
    w.f32(r.roll);
    w.f32s(&r.eye_offsets[0]);
    w.f32s(&r.eye_offsets[1]);
    w.f32s(&r.nose_offset);
    w.f32s(&r.box_offset);
    w.f32(r.box_unit_ratio);
    w.template(&r.bridge);
    match &r.nose {
        Some(t) => {
            w.u8(1);
            w.template(t);
        }
        None => w.u8(0),
    }
    w.u8(c.feature_set as u8);
    w.f64(c.lambda);
    let m = &c.model;
    w.u32(m.mean.len() as u32);
    w.f64s(&m.mean);
    w.f64s(&m.scale);
    w.f64s(&m.intercept);
    for row in &m.coef {
        w.f64s(row);
    }
    let d = &c.domain;
    w.u32(d.mean.len() as u32);
    w.f64s(&d.mean);
    w.f64s(&d.scale);
    w.f64s(&d.minv);
    w.f64(d.noise_leverage);
    for row in c.cov_bias.iter().chain(&c.cov_noise) {
        w.f64s(row);
    }
    w.f32(c.mean_error);
    w.u32(c.target_count);
}

fn read_payload(r: &mut Reader) -> Result<Calibration, DecodeError> {
    let id = r.u64()?;
    let frame_size = [r.u32()?, r.u32()?];
    if frame_size[0] == 0 || frame_size[1] == 0 || frame_size[0] > 16384 || frame_size[1] > 16384 {
        return Err(DecodeError::Invalid("frame size"));
    }
    let provisional = match r.u8()? {
        0 => false,
        1 => true,
        _ => return Err(DecodeError::Invalid("flag")),
    };
    let anchor_pos = r.f32x2()?;
    let unit = r.f32()?;
    if !(unit > 0.0 && unit < 2.0) {
        return Err(DecodeError::Invalid("reference unit"));
    }
    let roll = r.f32()?;
    let eye_offsets = [r.f32x2()?, r.f32x2()?];
    let nose_offset = r.f32x2()?;
    let box_offset = r.f32x2()?;
    let box_unit_ratio = r.f32()?;
    if box_unit_ratio <= 0.0 {
        return Err(DecodeError::Invalid("box ratio"));
    }
    let bridge = r.template()?;
    let nose = match r.u8()? {
        0 => None,
        1 => Some(r.template()?),
        _ => return Err(DecodeError::Invalid("flag")),
    };
    let reference = HeadReference {
        id,
        frame_size,
        bridge,
        nose,
        anchor_pos,
        unit,
        roll,
        eye_offsets,
        nose_offset,
        box_offset,
        box_unit_ratio,
        provisional,
    };
    if reference.compute_id() != id {
        return Err(DecodeError::Invalid("head reference id does not match its content"));
    }
    let feature_set = FeatureSet::from_u8(r.u8()?).ok_or(DecodeError::Invalid("feature set"))?;
    let lambda = r.f64()?;
    if lambda <= 0.0 {
        return Err(DecodeError::Invalid("lambda"));
    }
    let p = r.u32()? as usize;
    if p != feature_set.dim() {
        return Err(DecodeError::Invalid("model dimension"));
    }
    let mean = r.f64s(p)?;
    let scale = r.f64s(p)?;
    if scale.iter().any(|&s| s <= 0.0) {
        return Err(DecodeError::Invalid("feature scale"));
    }
    let intercept = [r.f64()?, r.f64()?];
    let mut coef = Vec::with_capacity(p);
    for _ in 0..p {
        coef.push([r.f64()?, r.f64()?]);
    }
    let q = r.u32()? as usize;
    if q != FeatureSet::EyesHead.dim() {
        return Err(DecodeError::Invalid("domain dimension"));
    }
    let dmean = r.f64s(q)?;
    let dscale = r.f64s(q)?;
    if dscale.iter().any(|&s| s <= 0.0) {
        return Err(DecodeError::Invalid("domain scale"));
    }
    let minv = r.f64s(q * q)?;
    if (0..q).any(|i| minv[i * q + i] <= 0.0) {
        return Err(DecodeError::Invalid("domain matrix"));
    }
    let noise_leverage = r.f64()?;
    if noise_leverage < 0.0 {
        return Err(DecodeError::Invalid("leverage"));
    }
    let cov_bias = r.cov()?;
    let cov_noise = r.cov()?;
    let mean_error = r.f32()?;
    let target_count = r.u32()?;
    if mean_error < 0.0 || target_count == 0 {
        return Err(DecodeError::Invalid("statistics"));
    }
    Ok(Calibration {
        reference,
        feature_set,
        lambda,
        model: LinearModel {
            mean,
            scale,
            intercept,
            coef,
        },
        domain: Domain {
            mean: dmean,
            scale: dscale,
            minv,
            noise_leverage,
        },
        cov_bias,
        cov_noise,
        mean_error,
        target_count,
    })
}

impl Calibration {
    /// Serialises the calibration (including head-reference templates and all
    /// normalisation statistics) into a self-validating blob.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut p = Writer(Vec::with_capacity(8192));
        write_payload(self, &mut p);
        let payload = p.0;
        let mut out = Vec::with_capacity(payload.len() + 24);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(&fnv1a(&payload).to_le_bytes());
        out
    }

    /// Parses a blob written by [`Calibration::to_bytes`], rejecting anything
    /// corrupt, truncated or from another format version.
    pub fn from_bytes(data: &[u8]) -> Result<Calibration, DecodeError> {
        let mut r = Reader { buf: data, pos: 0 };
        if r.take(8).map_err(|_| DecodeError::BadMagic)? != MAGIC {
            return Err(DecodeError::BadMagic);
        }
        let version = r.u32()?;
        if version != FORMAT_VERSION {
            return Err(DecodeError::UnsupportedVersion {
                found: version,
                supported: FORMAT_VERSION,
            });
        }
        let len = r.u32()? as usize;
        let payload = r.take(len)?;
        let checksum = r.u64()?;
        if r.pos != data.len() {
            return Err(DecodeError::Invalid("trailing bytes"));
        }
        if fnv1a(payload) != checksum {
            return Err(DecodeError::ChecksumMismatch);
        }
        let mut pr = Reader { buf: payload, pos: 0 };
        let cal = read_payload(&mut pr)?;
        if pr.pos != payload.len() {
            return Err(DecodeError::Invalid("payload length"));
        }
        Ok(cal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::tests::dummy_reference;
    use crate::calibration::{default_targets, CalibrationBuilder, CalibrationConfig};
    use crate::features::Features;
    use crate::synth::Rng;
    use crate::tracker::{Observation, Quality};

    fn sample_calibration(set: Option<FeatureSet>) -> Calibration {
        let reference = dummy_reference();
        let cfg = CalibrationConfig {
            feature_sets: set.map_or(FeatureSet::ALL.to_vec(), |s| vec![s]),
            ..CalibrationConfig::default()
        };
        let mut b = CalibrationBuilder::new(reference.clone(), cfg);
        let mut rng = Rng::new(8);
        for t in default_targets() {
            for _ in 0..8 {
                let f = Features {
                    gaze_offset: [(t[0] - 0.5) / 6.0 + 0.002 * rng.normal(), (t[1] - 0.5) / 8.0 + 0.002 * rng.normal()],
                    head_position: [rng.range(-0.1, 0.1), 0.0],
                    appearance: (0..crate::features::APPEARANCE_LEN).map(|_| rng.normal()).collect(),
                    ..Features::default()
                };
                let o = Observation {
                    timestamp: 0.0,
                    reference_id: reference.id,
                    features: f,
                    quality: Quality {
                        confidence: 1.0,
                        ..Quality::default()
                    },
                };
                b.add_sample(t, &o).unwrap();
            }
        }
        b.fit().unwrap().0
    }

    #[test]
    fn roundtrip_is_exact() {
        for set in [None, Some(FeatureSet::EyesHeadAppearance)] {
            let c = sample_calibration(set);
            let bytes = c.to_bytes();
            let back = Calibration::from_bytes(&bytes).unwrap();
            assert_eq!(back, c);
            assert_eq!(back.to_bytes(), bytes);
        }
    }

    #[test]
    fn corruption_is_rejected() {
        let c = sample_calibration(None);
        let bytes = c.to_bytes();
        assert_eq!(Calibration::from_bytes(&[]), Err(DecodeError::BadMagic));
        assert_eq!(Calibration::from_bytes(b"NOTACAL!xxxxxxxxxxxx"), Err(DecodeError::BadMagic));
        let mut v = bytes.clone();
        v[8] = 2;
        assert_eq!(
            Calibration::from_bytes(&v),
            Err(DecodeError::UnsupportedVersion { found: 2, supported: 1 })
        );
        // Every truncation fails.
        for cut in [9, 16, 40, bytes.len() / 2, bytes.len() - 1] {
            assert!(Calibration::from_bytes(&bytes[..cut]).is_err(), "cut {cut}");
        }
        // Every single-byte flip in the payload or checksum fails.
        for i in (16..bytes.len()).step_by(7) {
            let mut v = bytes.clone();
            v[i] ^= 0x10;
            assert!(Calibration::from_bytes(&v).is_err(), "flip at {i}");
        }
        // Trailing garbage fails.
        let mut v = bytes.clone();
        v.push(0);
        assert!(Calibration::from_bytes(&v).is_err());
        // A payload that passes the checksum but is semantically wrong still fails:
        // rewrite a NaN into the first float and fix the checksum.
        let mut v = bytes.clone();
        let len = u32::from_le_bytes(v[12..16].try_into().unwrap()) as usize;
        let nan = f32::NAN.to_le_bytes();
        v[16 + 17..16 + 21].copy_from_slice(&nan);
        let sum = fnv1a(&v[16..16 + len]);
        let n = v.len();
        v[n - 8..].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(Calibration::from_bytes(&v), Err(DecodeError::Invalid("non-finite value")));
    }
}
