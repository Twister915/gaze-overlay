//! The iPhone input's files, next to the webcam's (which they never touch):
//!
//! * `phone-pairing.bin`: the pairing key, encrypted with the Windows data-protection API
//!   (DPAPI, current user), so another Windows account or a copy of the file on another PC
//!   cannot read it.
//! * `phone-calibration.bin`: the iPhone calibration and the runs it was fitted on (so a later
//!   calibration can be combined with them).
//!
//! Both are written atomically ([`crate::saved::save_atomic`]). Resetting the calibration
//! deletes only the second.

use std::io;
use std::net::IpAddr;
use std::path::{Path, PathBuf};

use gaze_landmarks::ridge::LinearModel;
use gaze_phone::keys::{PAIRING_KEY_LEN, PairingKey};

use super::features::{FeatureSet, PhoneSample};
use super::fit::{DotFrames, PhoneCalibration, PhoneRun};

/// Pairing key file name.
pub const PAIRING_FILE: &str = "phone-pairing.bin";
/// Calibration file name.
pub const CALIBRATION_FILE: &str = "phone-calibration.bin";

const PAIRING_MAGIC: &[u8; 4] = b"GZPK";
const CALIBRATION_MAGIC: &[u8; 4] = b"GZPC";
/// Format written (2: each run carries the id of the webcam run recorded with it; 1 is still
/// read, its runs without one).
const FORMAT: u32 = 2;
/// Most runs kept in the calibration file.
pub const MAX_RUNS: usize = 5;
const MAX_DOTS: usize = 64;
const MAX_FRAMES: usize = 4000;
const MAX_DIM: usize = 64;

/// Where the iPhone files live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhoneFiles {
    /// The folder (the app's data folder in normal use).
    pub dir: PathBuf,
}

impl PhoneFiles {
    /// The app's data folder.
    pub fn default_location() -> Self {
        Self { dir: crate::config::app_data_dir() }
    }

    /// The pairing key file.
    pub fn pairing(&self) -> PathBuf {
        self.dir.join(PAIRING_FILE)
    }

    /// The calibration file.
    pub fn calibration(&self) -> PathBuf {
        self.dir.join(CALIBRATION_FILE)
    }

    /// The saved pairing key: `Ok(None)` when there is none.
    pub fn load_key(&self) -> Result<Option<PairingKey>, String> {
        let bytes = match std::fs::read(self.pairing()) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", self.pairing().display())),
        };
        let blob = bytes.strip_prefix(PAIRING_MAGIC.as_slice()).ok_or("the pairing file is not a gaze-overlay pairing file")?;
        let mut plain = dpapi::unprotect(blob).map_err(|e| format!("cannot decrypt the pairing key (was it made by another Windows user?): {e}"))?;
        if plain.len() != PAIRING_KEY_LEN {
            gaze_phone::cng::wipe(&mut plain);
            return Err("the pairing file has the wrong size".into());
        }
        let mut k = [0u8; PAIRING_KEY_LEN];
        k.copy_from_slice(&plain);
        gaze_phone::cng::wipe(&mut plain);
        let key = PairingKey::from_bytes(k);
        gaze_phone::cng::wipe(&mut k);
        Ok(Some(key))
    }

    /// Saves `key` (atomically).
    pub fn save_key(&self, key: &PairingKey) -> Result<(), String> {
        let blob = dpapi::protect(key.as_bytes()).map_err(|e| format!("cannot encrypt the pairing key: {e}"))?;
        let mut bytes = PAIRING_MAGIC.to_vec();
        bytes.extend_from_slice(&blob);
        crate::saved::save_atomic(&self.pairing(), &bytes).map_err(|e| format!("cannot write {}: {e}", self.pairing().display()))
    }

    /// Deletes the pairing key (unpair). Missing is fine.
    pub fn delete_key(&self) -> io::Result<bool> {
        remove(&self.pairing())
    }

    /// A new pairing for the pairing screen: a fresh key (pairing again always makes a new key,
    /// which ends the old pairing: specification sections 3.1 and 3.6), the QR code of its
    /// pairing string for `port` and `addresses`, and its grouped code. The key is saved only
    /// once all of that succeeded, so a failure (no address, say) leaves the current pairing
    /// as it was.
    pub fn new_pairing(&self, port: u16, addresses: &[IpAddr]) -> Result<(crate::qr::QrCode, String), String> {
        use gaze_phone::pairing::{PairingInfo, group_code, pairing_code};
        let key = PairingKey::generate().map_err(|e| e.to_string())?;
        let info = PairingInfo { versions: vec![gaze_phone::wire::VERSION], port, addresses: addresses.to_vec(), key };
        let text = info.to_pairing_string().map_err(|e| e.to_string())?;
        let qr = crate::qr::QrCode::encode(text.as_bytes()).map_err(|e| e.to_string())?;
        let code = group_code(&pairing_code(&info.key).map_err(|e| e.to_string())?);
        self.save_key(&info.key)?;
        Ok((qr, code))
    }

    /// The saved calibration and its runs: `Ok(None)` when there is none.
    pub fn load_calibration(&self) -> Result<Option<(PhoneCalibration, Vec<PhoneRun>)>, String> {
        let bytes = match std::fs::read(self.calibration()) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("cannot read {}: {e}", self.calibration().display())),
        };
        decode_calibration(&bytes).map(Some).ok_or_else(|| format!("{} is damaged or from another version; calibrate again", self.calibration().display()))
    }

    /// Saves the calibration and up to [`MAX_RUNS`] (the newest) of `runs` (atomically).
    pub fn save_calibration(&self, cal: &PhoneCalibration, runs: &[PhoneRun]) -> io::Result<()> {
        let keep = &runs[runs.len().saturating_sub(MAX_RUNS)..];
        crate::saved::save_atomic(&self.calibration(), &encode_calibration(cal, keep))
    }

    /// Deletes the calibration (reset). Missing is fine.
    pub fn delete_calibration(&self) -> io::Result<bool> {
        remove(&self.calibration())
    }
}

fn remove(path: &Path) -> io::Result<bool> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

// ---- calibration file ----

struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64s(&mut self, v: &[f64]) {
        v.iter().for_each(|x| self.f64(*x));
    }
    fn f32s(&mut self, v: &[f32]) {
        v.iter().for_each(|x| self.f32(*x));
    }
    fn opt_f32(&mut self, v: Option<f32>) {
        self.u8(u8::from(v.is_some()));
        self.f32(v.unwrap_or(0.0));
    }
    fn opt_vec3(&mut self, v: Option<[f32; 3]>) {
        self.u8(u8::from(v.is_some()));
        self.f32s(&v.unwrap_or([0.0; 3]));
    }
    fn opt_u64(&mut self, v: Option<u64>) {
        self.u8(u8::from(v.is_some()));
        self.0.extend_from_slice(&v.unwrap_or(0).to_le_bytes());
    }
}

struct In<'a>(&'a [u8]);

impl In<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn count(&mut self, max: usize) -> Option<usize> {
        let n = self.u32()? as usize;
        (n <= max).then_some(n)
    }
    fn f32(&mut self) -> Option<f32> {
        self.take(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).filter(|v| v.is_finite())
    }
    fn f64(&mut self) -> Option<f64> {
        let b = self.take(8)?;
        let v = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        v.is_finite().then_some(v)
    }
    fn f64s(&mut self, n: usize) -> Option<Vec<f64>> {
        (0..n).map(|_| self.f64()).collect()
    }
    fn vec3(&mut self) -> Option<[f32; 3]> {
        Some([self.f32()?, self.f32()?, self.f32()?])
    }
    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn opt_f32(&mut self) -> Option<Option<f32>> {
        let some = self.flag()?;
        let v = self.f32()?;
        Some(some.then_some(v))
    }
    fn opt_u64(&mut self) -> Option<Option<u64>> {
        let some = self.flag()?;
        let b = self.take(8)?;
        let v = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        Some(some.then_some(v))
    }
    fn opt_vec3(&mut self) -> Option<Option<[f32; 3]>> {
        let some = self.flag()?;
        let v = self.vec3()?;
        Some(some.then_some(v))
    }
    fn mat2(&mut self) -> Option<[[f64; 2]; 2]> {
        Some([[self.f64()?, self.f64()?], [self.f64()?, self.f64()?]])
    }
}

fn put_sample(o: &mut Out, s: &PhoneSample) {
    o.f64(s.t);
    o.f32s(&s.eye_dir);
    o.f32s(&s.look_dir);
    o.f32s(&s.head_pos);
    o.f32s(&s.head_fwd);
    o.f32s(&s.eye_shapes);
    o.f32(s.blink);
    o.u8(u8::from(s.tracked));
    o.opt_vec3(s.gravity);
}

fn get_sample(i: &mut In<'_>) -> Option<PhoneSample> {
    let t = i.f64()?;
    let (eye_dir, look_dir, head_pos, head_fwd) = (i.vec3()?, i.vec3()?, i.vec3()?, i.vec3()?);
    let mut eye_shapes = [0.0; 8];
    for v in &mut eye_shapes {
        *v = i.f32()?;
    }
    Some(PhoneSample { t, eye_dir, look_dir, head_pos, head_fwd, eye_shapes, blink: i.f32()?, tracked: i.flag()?, gravity: i.opt_vec3()? })
}

/// The calibration file's bytes.
pub fn encode_calibration(c: &PhoneCalibration, runs: &[PhoneRun]) -> Vec<u8> {
    let mut o = Out(CALIBRATION_MAGIC.to_vec());
    o.u32(FORMAT);
    o.u8(c.set.code());
    o.f64(c.lambda);
    o.u32(c.model.dim() as u32);
    o.f64s(&c.model.mean);
    o.f64s(&c.model.scale);
    o.f64s(&c.model.intercept);
    for row in &c.model.coef {
        o.f64s(row);
    }
    o.f64s(&c.offset);
    for m in [c.cov_bias, c.cov_noise] {
        o.f64s(&[m[0][0], m[0][1], m[1][0], m[1][1]]);
    }
    o.f32(c.held_out_error);
    o.f32(c.loto_error);
    o.opt_f32(c.nested_error);
    o.opt_f32(c.run_out_error);
    o.u32(c.runs);
    o.u32(c.dots_used);
    o.opt_vec3(c.gravity);
    o.u32(runs.len() as u32);
    for r in runs {
        o.opt_u64(r.webcam_run);
        o.u32(r.dots.len() as u32);
        for d in &r.dots {
            o.f32s(&d.target);
            o.u8(u8::from(d.head_movement));
            o.u32(d.frames.len() as u32);
            for s in &d.frames {
                put_sample(&mut o, s);
            }
        }
    }
    o.0
}

/// Reads [`encode_calibration`]'s bytes; `None` for anything malformed.
pub fn decode_calibration(bytes: &[u8]) -> Option<(PhoneCalibration, Vec<PhoneRun>)> {
    let mut i = In(bytes.strip_prefix(CALIBRATION_MAGIC.as_slice())?);
    let format = i.u32()?;
    if !(1..=FORMAT).contains(&format) {
        return None;
    }
    let set = FeatureSet::from_code(i.u8()?)?;
    let lambda = i.f64()?;
    let dim = i.count(MAX_DIM)?;
    if dim != set.dim() {
        return None;
    }
    let mean = i.f64s(dim)?;
    let scale = i.f64s(dim)?;
    if scale.iter().any(|s| *s <= 0.0) {
        return None;
    }
    let intercept = [i.f64()?, i.f64()?];
    let coef = (0..dim).map(|_| Some([i.f64()?, i.f64()?])).collect::<Option<Vec<_>>>()?;
    let offset = [i.f64()?, i.f64()?];
    let cov_bias = i.mat2()?;
    let cov_noise = i.mat2()?;
    let cal = PhoneCalibration {
        set,
        lambda,
        model: LinearModel { mean, scale, intercept, coef },
        offset,
        cov_bias,
        cov_noise,
        held_out_error: i.f32()?,
        loto_error: i.f32()?,
        nested_error: i.opt_f32()?,
        run_out_error: i.opt_f32()?,
        runs: i.u32()?,
        dots_used: i.u32()?,
        gravity: i.opt_vec3()?,
    };
    let n_runs = i.count(MAX_RUNS)?;
    let mut runs = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        let webcam_run = if format >= 2 { i.opt_u64()? } else { None };
        let n_dots = i.count(MAX_DOTS)?;
        let mut dots = Vec::with_capacity(n_dots);
        for _ in 0..n_dots {
            let target = [i.f32()?, i.f32()?];
            let head_movement = i.flag()?;
            let n = i.count(MAX_FRAMES)?;
            let frames = (0..n).map(|_| get_sample(&mut i)).collect::<Option<Vec<_>>>()?;
            dots.push(DotFrames { target, head_movement, frames });
        }
        runs.push(PhoneRun { dots, webcam_run });
    }
    i.0.is_empty().then_some((cal, runs))
}

// ---- DPAPI ----

mod dpapi {
    use windows::Win32::Foundation::{HLOCAL, LocalFree};
    use windows::Win32::Security::Cryptography::{CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData, CryptUnprotectData};
    use windows::core::w;

    /// Extra entropy, so another program using DPAPI for the same user cannot be tricked into
    /// decrypting the file by accident.
    const ENTROPY: &[u8] = b"gaze-overlay phone pairing key v1";

    fn blob(data: &[u8]) -> CRYPT_INTEGER_BLOB {
        CRYPT_INTEGER_BLOB { cbData: data.len() as u32, pbData: data.as_ptr().cast_mut() }
    }

    /// Copies and frees a DPAPI output blob (wiping the copy's source).
    fn take(out: CRYPT_INTEGER_BLOB) -> Vec<u8> {
        if out.pbData.is_null() {
            return Vec::new();
        }
        // SAFETY: on success DPAPI returns `cbData` bytes at `pbData`, allocated with
        // LocalAlloc; they are copied, wiped and freed exactly once.
        unsafe {
            let s = std::slice::from_raw_parts_mut(out.pbData, out.cbData as usize);
            let v = s.to_vec();
            gaze_phone::cng::wipe(s);
            LocalFree(Some(HLOCAL(out.pbData.cast())));
            v
        }
    }

    pub(super) fn protect(data: &[u8]) -> windows::core::Result<Vec<u8>> {
        let input = blob(data);
        let entropy = blob(ENTROPY);
        let mut out = CRYPT_INTEGER_BLOB::default();
        // SAFETY: the input blobs point at live slices for the duration of the call; `out`
        // is a valid out-pointer.
        unsafe { CryptProtectData(&input, w!("gaze-overlay phone pairing"), Some(&entropy), None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut out)? };
        Ok(take(out))
    }

    pub(super) fn unprotect(data: &[u8]) -> windows::core::Result<Vec<u8>> {
        let input = blob(data);
        let entropy = blob(ENTROPY);
        let mut out = CRYPT_INTEGER_BLOB::default();
        // SAFETY: as in `protect`.
        unsafe { CryptUnprotectData(&input, None, Some(&entropy), None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut out)? };
        Ok(take(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phone::fit::{FitConfig, fit_runs, tests::run};
    use gaze_phone::sim::ZSign;

    fn temp(name: &str) -> PhoneFiles {
        let dir = std::env::temp_dir().join(format!("gaze-overlay-phone-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        PhoneFiles { dir }
    }

    #[test]
    fn pairing_key_round_trips_encrypted() {
        let f = temp("key");
        assert_eq!(f.load_key(), Ok(None));
        let key = PairingKey::from_bytes([7u8; PAIRING_KEY_LEN]);
        f.save_key(&key).unwrap();
        let raw = std::fs::read(f.pairing()).unwrap();
        assert!(raw.starts_with(PAIRING_MAGIC));
        assert!(!raw.windows(PAIRING_KEY_LEN).any(|w| w == key.as_bytes()), "the key is stored in the clear");
        assert_eq!(f.load_key().unwrap(), Some(key.clone()));
        // A damaged file is an error, not a different key.
        let mut bad = raw.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        std::fs::write(f.pairing(), &bad).unwrap();
        assert!(f.load_key().is_err());
        std::fs::write(f.pairing(), b"nonsense").unwrap();
        assert!(f.load_key().is_err());
        assert!(f.delete_key().unwrap());
        assert!(!f.delete_key().unwrap());
        assert_eq!(f.load_key(), Ok(None));
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    /// Pairing again makes a new key every time (specification section 3.1): a code that was
    /// shown before, and may have been seen, stops working. A pairing that cannot be shown
    /// leaves the saved one alone.
    #[test]
    fn every_new_pairing_has_a_new_key() {
        use gaze_phone::pairing::{PairingInfo, parse_pairing_code};
        let f = temp("new-pairing");
        let addresses: Vec<IpAddr> = vec!["192.168.1.20".parse().unwrap()];
        let qr_text = |qr: &crate::qr::QrCode| {
            let grid: Vec<Vec<bool>> = (0..qr.size()).map(|r| (0..qr.size()).map(|c| qr.dark(c, r)).collect()).collect();
            String::from_utf8(crate::qr::tests::decoder::decode(&grid).unwrap().data).unwrap()
        };
        let (qr1, code1) = f.new_pairing(47474, &addresses).unwrap();
        let first = f.load_key().unwrap().expect("saved");
        let info = PairingInfo::parse(&qr_text(&qr1)).unwrap();
        assert_eq!((info.key.clone(), info.port, info.addresses.clone()), (first.clone(), 47474, addresses.clone()));
        assert_eq!(parse_pairing_code(&code1).unwrap(), first);
        let (qr2, code2) = f.new_pairing(47474, &addresses).unwrap();
        let second = f.load_key().unwrap().expect("saved");
        assert_ne!(first, second, "showing the code again must not show the old key");
        assert_ne!(code1, code2);
        assert_eq!(PairingInfo::parse(&qr_text(&qr2)).unwrap().key, second);
        // No address: nothing to show, and the pairing in use stays.
        assert!(f.new_pairing(47474, &[]).is_err());
        assert_eq!(f.load_key().unwrap(), Some(second));
        let _ = std::fs::remove_dir_all(&f.dir);
    }

    #[test]
    fn calibration_round_trips_and_reset_leaves_the_pairing() {
        let f = temp("cal");
        assert_eq!(f.load_calibration(), Ok(None));
        let runs = vec![run([0.0, 0.15, 0.6], 0.01, ZSign::Positive, 11)];
        let cal = fit_runs(&runs, &FitConfig::default()).unwrap().calibration;
        f.save_calibration(&cal, &runs).unwrap();
        f.save_key(&PairingKey::from_bytes([1u8; PAIRING_KEY_LEN])).unwrap();
        // A webcam calibration file in the same folder is not touched.
        let webcam = f.dir.join(crate::saved::FILE_NAME);
        std::fs::write(&webcam, b"webcam").unwrap();
        let (c2, r2) = f.load_calibration().unwrap().unwrap();
        assert_eq!(c2, cal);
        assert_eq!(r2, runs);
        // Truncation anywhere, or trailing bytes, is refused.
        let bytes = encode_calibration(&cal, &runs);
        for cut in [0, 3, 8, 40, bytes.len() / 2, bytes.len() - 1] {
            assert!(decode_calibration(&bytes[..cut]).is_none(), "cut at {cut}");
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_calibration(&longer).is_none());
        // A NaN is refused.
        let mut nan = bytes.clone();
        nan[9..17].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(decode_calibration(&nan).is_none());
        // The webcam run id travels with each run.
        let mut tagged = runs.clone();
        tagged[0].webcam_run = Some(0x0123_4567_89AB_CDEF);
        assert_eq!(decode_calibration(&encode_calibration(&cal, &tagged)).unwrap().1, tagged);
        // Format 1 (no ids) is still read: its runs have none.
        let header = encode_calibration(&cal, &[]).len();
        let mut v1 = bytes.clone();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        v1.drain(header..header + 9);
        assert_eq!(decode_calibration(&v1).unwrap().1, runs);
        let mut v3 = bytes.clone();
        v3[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert!(decode_calibration(&v3).is_none());
        // Only the newest runs are kept.
        let many: Vec<PhoneRun> = (0..7).map(|_| runs[0].clone()).collect();
        f.save_calibration(&cal, &many).unwrap();
        assert_eq!(f.load_calibration().unwrap().unwrap().1.len(), MAX_RUNS);
        assert!(f.delete_calibration().unwrap());
        assert_eq!(f.load_calibration(), Ok(None));
        assert!(f.load_key().unwrap().is_some(), "reset must keep the pairing");
        assert_eq!(std::fs::read(&webcam).unwrap(), b"webcam");
        let _ = std::fs::remove_dir_all(&f.dir);
    }
}
