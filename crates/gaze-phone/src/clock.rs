//! Offset between the phone's clock and the PC's, from the four timestamps of one exchange
//! (the NTP on-wire calculation, RFC 5905 section 8), filtered by keeping the sample with the
//! smallest round-trip delay in a recent window.

use std::collections::VecDeque;

use crate::body::PhoneClock;

/// One offset measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockSample {
    /// Phone clock minus PC clock, nanoseconds.
    pub offset_ns: i64,
    /// Round-trip network and processing delay, nanoseconds (not counting the hold times).
    pub delay_ns: i64,
}

/// The sample from a phone packet carrying `clock`, received at `arrival_pc_ns` (PC clock).
///
/// The four times are: t1 = `echo_pc_ns` (the PC sent a STATUS or WELCOME), t2 = `send_ns -
/// echo_hold_ns` (the phone received it), t3 = `send_ns` (the phone sent this packet), t4 =
/// `arrival_pc_ns`. Offset = ((t2 - t1) + (t3 - t4)) / 2, delay = (t4 - t1) - (t3 - t2).
/// `None` when the packet carries no echo or the times are inconsistent.
pub fn sample(clock: &PhoneClock, arrival_pc_ns: u64) -> Option<ClockSample> {
    if clock.echo_pc_ns == 0 || clock.echo_hold_ns > clock.send_ns {
        return None;
    }
    let t1 = i128::from(clock.echo_pc_ns);
    let t3 = i128::from(clock.send_ns);
    let t2 = t3 - i128::from(clock.echo_hold_ns);
    let t4 = i128::from(arrival_pc_ns);
    let delay = (t4 - t1) - (t3 - t2);
    if delay < 0 {
        return None;
    }
    let offset = ((t2 - t1) + (t3 - t4)) / 2;
    Some(ClockSample {
        offset_ns: i64::try_from(offset).ok()?,
        delay_ns: i64::try_from(delay).ok()?,
    })
}

/// Keeps recent samples and reports the one with the smallest delay, whose offset error is at
/// most half its delay.
#[derive(Debug, Clone)]
pub struct OffsetEstimator {
    window_ns: u64,
    capacity: usize,
    /// (PC arrival time, sample), oldest first.
    samples: VecDeque<(u64, ClockSample)>,
}

impl OffsetEstimator {
    /// Keeps samples from the last `window_ns` of PC time, at most `capacity` of them.
    pub fn new(window_ns: u64, capacity: usize) -> Self {
        Self {
            window_ns,
            capacity: capacity.max(1),
            samples: VecDeque::new(),
        }
    }

    /// Adds the sample of a phone packet that arrived at `arrival_pc_ns`, if it carries one.
    pub fn add(&mut self, clock: &PhoneClock, arrival_pc_ns: u64) {
        if let Some(s) = sample(clock, arrival_pc_ns) {
            if self.samples.len() == self.capacity {
                self.samples.pop_front();
            }
            self.samples.push_back((arrival_pc_ns, s));
        }
        let oldest = arrival_pc_ns.saturating_sub(self.window_ns);
        while self.samples.front().is_some_and(|(t, _)| *t < oldest) {
            self.samples.pop_front();
        }
    }

    /// The minimum-delay sample in the window.
    pub fn best(&self) -> Option<ClockSample> {
        self.samples
            .iter()
            .map(|(_, s)| *s)
            .min_by_key(|s| s.delay_ns)
    }

    /// A phone time (for example `capture_ns`) on the PC clock, with the best offset.
    pub fn to_pc_ns(&self, phone_ns: u64) -> Option<i128> {
        self.best()
            .map(|s| i128::from(phone_ns) - i128::from(s.offset_ns))
    }

    /// Forgets every sample (new session).
    pub fn clear(&mut self) {
        self.samples.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Phone clock = PC clock + `offset`; one-way delays `up` (phone to PC) and `down`.
    fn exchange(offset: i64, pc_send: u64, down: u64, hold: u64, up: u64) -> (PhoneClock, u64) {
        let phone_recv = (pc_send + down) as i64 + offset;
        let send = phone_recv as u64 + hold;
        let arrival = pc_send + down + hold + up;
        (
            PhoneClock {
                send_ns: send,
                echo_pc_ns: pc_send,
                echo_hold_ns: hold,
            },
            arrival,
        )
    }

    #[test]
    fn symmetric_delay_gives_exact_offset() {
        let offset = 7_000_000_000_123;
        let (c, arrival) = exchange(offset, 5_000_000_000, 2_000_000, 16_000_000, 2_000_000);
        let s = sample(&c, arrival).unwrap();
        assert_eq!(s.offset_ns, offset);
        assert_eq!(s.delay_ns, 4_000_000);
    }

    #[test]
    fn asymmetric_delay_error_is_bounded_by_half_the_delay() {
        let offset = -3_000_000_000;
        let (c, arrival) = exchange(offset, 9_000_000_000, 1_000_000, 5_000_000, 9_000_000);
        let s = sample(&c, arrival).unwrap();
        assert!((s.offset_ns - offset).abs() <= s.delay_ns / 2);
    }

    #[test]
    fn estimator_prefers_the_fastest_exchange_and_forgets_old_ones() {
        let offset = 1_000_000_000_000;
        let mut e = OffsetEstimator::new(10_000_000_000, 64);
        let (slow, t_slow) = exchange(offset, 1_000_000_000, 30_000_000, 1_000_000, 1_000_000);
        let (fast, t_fast) = exchange(offset, 2_000_000_000, 1_000_000, 1_000_000, 1_000_000);
        e.add(&slow, t_slow);
        e.add(&fast, t_fast);
        assert_eq!(e.best().unwrap().delay_ns, 2_000_000);
        assert_eq!(e.best().unwrap().offset_ns, offset);
        assert_eq!(e.to_pc_ns(offset as u64 + 42), Some(42));
        // 20 s later only a slow sample remains in the window.
        let (late, t_late) = exchange(offset, 22_000_000_000, 10_000_000, 1_000_000, 10_000_000);
        e.add(&late, t_late);
        assert_eq!(e.best().unwrap().delay_ns, 20_000_000);
        e.clear();
        assert!(e.best().is_none());
    }

    #[test]
    fn rejects_inconsistent_times() {
        let none = PhoneClock {
            send_ns: 10,
            echo_pc_ns: 0,
            echo_hold_ns: 0,
        };
        assert!(sample(&none, 100).is_none());
        let hold_too_long = PhoneClock {
            send_ns: 10,
            echo_pc_ns: 5,
            echo_hold_ns: 11,
        };
        assert!(sample(&hold_too_long, 100).is_none());
        // Arrived before the STATUS was sent: negative delay.
        let early = PhoneClock {
            send_ns: 1_000,
            echo_pc_ns: 500,
            echo_hold_ns: 0,
        };
        assert!(sample(&early, 400).is_none());
        // Extreme values do not overflow.
        let extreme = PhoneClock {
            send_ns: u64::MAX,
            echo_pc_ns: 1,
            echo_hold_ns: 0,
        };
        let _ = sample(&extreme, u64::MAX);
    }
}
