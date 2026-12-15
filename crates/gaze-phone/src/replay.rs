//! Replay protection: a 64-packet sliding window over the counters received under one key
//! (the scheme of RFC 4303 section 3.4.3 and RFC 6347 section 4.1.2.6).

/// Width of the window: counters this far below the highest one received are still accepted
/// once each.
pub const WINDOW: u64 = 64;

/// Counters seen under one key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReplayWindow {
    /// Highest counter accepted so far.
    highest: Option<u64>,
    /// Bit `i` set: counter `highest - i` was accepted.
    seen: u64,
}

impl ReplayWindow {
    /// An empty window.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `counter` would be accepted: newer than everything so far, or inside the
    /// window and not seen before. Call before decrypting, to skip obvious replays cheaply.
    pub fn check(&self, counter: u64) -> bool {
        match self.highest {
            None => true,
            Some(h) if counter > h => true,
            Some(h) => {
                let age = h - counter;
                age < WINDOW && self.seen & (1u64 << age) == 0
            }
        }
    }

    /// Records `counter` after the packet authenticated. Returns `false` (and changes
    /// nothing) if it is a replay or too old.
    pub fn accept(&mut self, counter: u64) -> bool {
        if !self.check(counter) {
            return false;
        }
        match self.highest {
            None => {
                self.highest = Some(counter);
                self.seen = 1;
            }
            Some(h) if counter > h => {
                let shift = counter - h;
                self.seen = if shift >= WINDOW {
                    1
                } else {
                    (self.seen << shift) | 1
                };
                self.highest = Some(counter);
            }
            Some(h) => self.seen |= 1u64 << (h - counter),
        }
        true
    }

    /// Highest counter accepted, if any.
    pub fn highest(&self) -> Option<u64> {
        self.highest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_order_and_duplicates() {
        let mut w = ReplayWindow::new();
        for c in 0..200 {
            assert!(w.accept(c));
            assert!(!w.accept(c));
        }
        assert_eq!(w.highest(), Some(199));
    }

    #[test]
    fn reordering_inside_the_window() {
        let mut w = ReplayWindow::new();
        assert!(w.accept(10));
        assert!(w.accept(5));
        assert!(w.accept(7));
        assert!(!w.accept(5));
        assert!(w.accept(100));
        assert!(w.accept(37)); // age 63: last slot
        assert!(!w.accept(36)); // age 64: too old
        assert!(!w.accept(10));
        assert!(!w.check(37));
        assert!(w.check(38));
    }

    #[test]
    fn big_jump_clears_the_window() {
        let mut w = ReplayWindow::new();
        assert!(w.accept(0));
        assert!(w.accept(1000));
        assert!(!w.accept(0));
        assert!(w.accept(999));
        assert!(w.accept(u64::MAX));
        assert!(!w.accept(u64::MAX));
    }

    #[test]
    fn check_does_not_change_state() {
        let mut w = ReplayWindow::new();
        assert!(w.check(3));
        assert!(w.check(3));
        assert!(w.accept(3));
        assert!(!w.check(3));
    }
}
