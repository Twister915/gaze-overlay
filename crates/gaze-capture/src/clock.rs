//! The crate's monotonic clock and the device-time → `Instant` mapping.
//!
//! All `f64` timestamps produced by this crate are **seconds since [`clock_epoch`]**, a
//! process-wide [`Instant`] fixed the first time anything in this crate asks for it. On Windows
//! `Instant` is QueryPerformanceCounter, so these timestamps are directly comparable with
//! `Instant::now()` taken anywhere in the process: use [`seconds_since_epoch`] (or [`now_seconds`])
//! to put your own `Instant`s on the same axis.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

static EPOCH: OnceLock<Instant> = OnceLock::new();

/// The process-wide zero of every `f64` timestamp this crate produces.
pub fn clock_epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

/// Converts an `Instant` to seconds since [`clock_epoch`] (negative if earlier).
pub fn seconds_since_epoch(t: Instant) -> f64 {
    let epoch = clock_epoch();
    match t.checked_duration_since(epoch) {
        Some(d) => d.as_secs_f64(),
        None => -(epoch.duration_since(t).as_secs_f64()),
    }
}

/// `seconds_since_epoch(Instant::now())`.
pub fn now_seconds() -> f64 {
    seconds_since_epoch(Instant::now())
}

/// Maps device sample times (100-ns units, arbitrary epoch) onto the arrival clock.
///
/// Arrival time = capture time + pipeline latency + scheduling jitter. The mapper tracks the
/// smallest `arrival - device` offset seen (the jitter-free latency floor) and reports
/// `device_time + floor`: i.e. device-accurate spacing, aligned so the least-delayed frame's
/// timestamp equals its arrival. The floor may creep upward by [`Self::DRIFT`] seconds per second so
/// a device clock that runs slow relative to QPC cannot pin it forever.
///
/// The mapping is reset (timestamp = arrival) when the device time is missing, goes backwards,
/// jumps relative to arrival by more than [`Self::JUMP`], or when a frame would be back-dated by
/// more than [`Self::MAX_EXCESS`]. Output is strictly increasing and never later than arrival.
#[derive(Debug, Clone, Default)]
pub(crate) struct TimestampMapper {
    floor: Option<f64>,
    last_device: f64,
    last_arrival: f64,
    last_out: Option<f64>,
}

impl TimestampMapper {
    pub const DRIFT: f64 = 1e-3;
    pub const JUMP: f64 = 0.5;
    pub const MAX_EXCESS: f64 = 1.0;

    /// Returns the mapped capture time (same axis as `arrival`, seconds).
    pub fn map(&mut self, device_hns: Option<i64>, arrival: f64) -> f64 {
        let mapped = match device_hns {
            None => {
                self.floor = None;
                arrival
            }
            Some(hns) => {
                let dev = hns as f64 * 1e-7;
                let raw = arrival - dev;
                let floor = match self.floor {
                    Some(floor)
                        if dev > self.last_device
                            && ((dev - self.last_device) - (arrival - self.last_arrival)).abs() < Self::JUMP =>
                    {
                        let allowed = floor + Self::DRIFT * (dev - self.last_device);
                        let f = raw.min(allowed);
                        if raw - f > Self::MAX_EXCESS { raw } else { f }
                    }
                    _ => raw,
                };
                self.floor = Some(floor);
                self.last_device = dev;
                dev + floor
            }
        };
        self.last_arrival = arrival;
        let mut out = mapped.min(arrival);
        if let Some(prev) = self.last_out
            && out <= prev
        {
            // Only reachable when device time maps onto/before the previous frame; keep order.
            out = prev + 1e-6;
        }
        self.last_out = Some(out);
        out
    }
}

/// `arrival` moved back by `excess` seconds (clamped to `[0, 10 s]`).
pub(crate) fn backdate(arrival: Instant, excess: f64) -> Instant {
    let excess = if excess.is_finite() { excess.clamp(0.0, 10.0) } else { 0.0 };
    arrival.checked_sub(Duration::from_secs_f64(excess)).unwrap_or(arrival)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HNS: f64 = 1e7;

    #[test]
    fn removes_jitter_using_latency_floor() {
        let mut m = TimestampMapper::default();
        // Device at 30 fps starting at device time 1000 s; latency 50 ms + jitter.
        let jitter = [0.010, 0.0, 0.030, 0.005, 0.020, 0.0, 0.012];
        let base = 5.0; // arrival clock offset
        let mut outs = Vec::new();
        for (i, j) in jitter.iter().enumerate() {
            let dev = 1000.0 + i as f64 / 30.0;
            let arrival = base + i as f64 / 30.0 + 0.050 + j;
            outs.push(m.map(Some((dev * HNS) as i64), arrival));
        }
        // After the first zero-jitter frame (i=1), outputs are device spacing + floor, up to the
        // allowed floor creep (DRIFT * elapsed device time).
        for (i, out) in outs.iter().enumerate().skip(1) {
            let expect = base + i as f64 / 30.0 + 0.050;
            // 1e-6 slack: device times are truncated to 100 ns.
            let creep = TimestampMapper::DRIFT * i as f64 / 30.0 + 1e-6;
            assert!(*out >= expect - 1e-6 && *out <= expect + creep, "frame {i}: {out} vs {expect}");
        }
        // First frame had 10 ms jitter that could not be known yet: reported at arrival.
        assert!((outs[0] - (base + 0.060)).abs() < 1e-6);
    }

    #[test]
    fn never_later_than_arrival_and_monotonic() {
        let mut m = TimestampMapper::default();
        let mut prev = f64::NEG_INFINITY;
        for i in 0..100 {
            let arrival = i as f64 * 0.033 + if i % 7 == 0 { 0.02 } else { 0.0 };
            let dev = (i as f64 * 0.0331 * HNS) as i64; // device clock slightly fast
            let out = m.map(Some(dev), arrival);
            assert!(out <= arrival + 1e-9, "{out} > {arrival}");
            assert!(out > prev);
            prev = out;
        }
    }

    #[test]
    fn missing_or_backwards_device_time_falls_back_to_arrival() {
        let mut m = TimestampMapper::default();
        assert_eq!(m.map(None, 1.0), 1.0);
        let a = m.map(Some(100 * HNS as i64), 2.0);
        assert_eq!(a, 2.0);
        // Device time goes backwards (stream restart): reset to arrival.
        let b = m.map(Some(50 * HNS as i64), 2.5);
        assert_eq!(b, 2.5);
        // Device jumps 10 s while arrival moved 0.033 s: reset.
        let c = m.map(Some(60 * HNS as i64), 2.533);
        assert_eq!(c, 2.533);
    }

    #[test]
    fn slow_device_clock_floor_creeps() {
        let mut m = TimestampMapper::default();
        // Device clock runs 0.05% slow: raw offset grows by 0.5 ms/s, below DRIFT (1 ms/s).
        let mut last = 0.0;
        for i in 0..600 {
            let t = i as f64 * 0.1;
            let dev = t * (1.0 - 5e-4);
            last = m.map(Some((dev * HNS) as i64), t + 0.04);
        }
        let arrival = 599.0 * 0.1 + 0.04;
        assert!(arrival - last < 0.005, "lag {}", arrival - last);
    }

    #[test]
    fn epoch_conversions() {
        let e = clock_epoch();
        assert_eq!(seconds_since_epoch(e), 0.0);
        assert!((seconds_since_epoch(e + Duration::from_millis(1500)) - 1.5).abs() < 1e-9);
        if let Some(before) = e.checked_sub(Duration::from_secs(2)) {
            assert!((seconds_since_epoch(before) + 2.0).abs() < 1e-9);
        }
        assert!(now_seconds() >= 0.0);
        let now = Instant::now();
        assert_eq!(backdate(now, -1.0), now);
        assert_eq!(backdate(now, f64::NAN), now);
        assert!(backdate(now, 0.5) < now);
    }
}
