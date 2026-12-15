//! Colormaps for the heatmap, baked into a 256-entry RGBA8 lookup table on the CPU.
//!
//! Colours are straight (non-premultiplied) sRGB-encoded values; the composite shader
//! premultiplies by its computed alpha. The swapchain is a non-sRGB 8-bit format, so these
//! values go to DWM unchanged.

/// Number of entries in a LUT.
pub const LUT_SIZE: usize = 256;

/// Which colormap to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColormapKind {
    /// Black-purple-orange-yellow (matplotlib "inferno"-like). Reads well over most games.
    #[default]
    Inferno,
    /// Blue-green-yellow ("viridis"-like).
    Viridis,
    /// Single-hue cyan glow fading to white at the hottest point.
    Glow,
}

impl ColormapKind {
    /// Config-file name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Inferno => "inferno",
            Self::Viridis => "viridis",
            Self::Glow => "glow",
        }
    }

    /// Parses a config-file name (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "inferno" => Some(Self::Inferno),
            "viridis" => Some(Self::Viridis),
            "glow" => Some(Self::Glow),
            _ => None,
        }
    }

    /// All variants, for help text.
    pub const ALL: [Self; 3] = [Self::Inferno, Self::Viridis, Self::Glow];

    /// Evenly-spaced anchor colours from 0.0 to 1.0.
    fn anchors(self) -> &'static [[u8; 3]] {
        match self {
            Self::Inferno => &[
                [0, 0, 4],
                [31, 12, 72],
                [85, 15, 109],
                [136, 34, 106],
                [186, 54, 85],
                [227, 89, 51],
                [249, 140, 10],
                [249, 201, 50],
                [252, 255, 164],
            ],
            Self::Viridis => &[
                [68, 1, 84],
                [71, 44, 122],
                [59, 81, 139],
                [44, 113, 142],
                [33, 144, 141],
                [39, 173, 129],
                [92, 200, 99],
                [170, 220, 50],
                [253, 231, 37],
            ],
            Self::Glow => &[
                [0, 40, 90],
                [0, 90, 170],
                [0, 150, 235],
                [40, 200, 255],
                [150, 235, 255],
                [255, 255, 255],
            ],
        }
    }

    /// Colour at `t` in `[0, 1]` (clamped), linearly interpolated between anchors.
    pub fn sample(self, t: f32) -> [u8; 3] {
        let anchors = self.anchors();
        let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
        let segs = (anchors.len() - 1) as f32;
        let x = t * segs;
        let i = (x.floor() as usize).min(anchors.len() - 2);
        let f = x - i as f32;
        let a = anchors[i];
        let b = anchors[i + 1];
        let mut out = [0u8; 3];
        for c in 0..3 {
            let v = f32::from(a[c]) + (f32::from(b[c]) - f32::from(a[c])) * f;
            out[c] = v.round().clamp(0.0, 255.0) as u8;
        }
        out
    }

    /// Bakes a `LUT_SIZE x 1` RGBA8 lookup table (alpha = 255).
    pub fn lut_rgba8(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LUT_SIZE * 4);
        for i in 0..LUT_SIZE {
            let [r, g, b] = self.sample(i as f32 / (LUT_SIZE - 1) as f32);
            out.extend_from_slice(&[r, g, b, 255]);
        }
        out
    }
}

/// Rec. 709 luma of an sRGB-encoded colour, 0..=255 scale (approximate, for tests/ordering).
pub fn luma(c: [u8; 3]) -> f32 {
    0.2126 * f32::from(c[0]) + 0.7152 * f32::from(c[1]) + 0.0722 * f32::from(c[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_match_anchors() {
        for kind in ColormapKind::ALL {
            let a = kind.anchors();
            assert_eq!(kind.sample(0.0), a[0], "{kind:?} start");
            assert_eq!(kind.sample(1.0), a[a.len() - 1], "{kind:?} end");
            assert_eq!(kind.sample(-3.0), a[0]);
            assert_eq!(kind.sample(7.0), a[a.len() - 1]);
            assert_eq!(kind.sample(f32::NAN), a[0]);
            let lut = kind.lut_rgba8();
            assert_eq!(lut.len(), LUT_SIZE * 4);
            assert_eq!(&lut[0..3], &a[0]);
            assert_eq!(&lut[(LUT_SIZE - 1) * 4..(LUT_SIZE - 1) * 4 + 3], &a[a.len() - 1]);
            assert!(lut.chunks(4).all(|p| p[3] == 255));
        }
    }

    #[test]
    fn anchors_hit_exactly_at_their_positions() {
        let a = ColormapKind::Inferno.anchors();
        let n = (a.len() - 1) as f32;
        for (i, c) in a.iter().enumerate() {
            assert_eq!(ColormapKind::Inferno.sample(i as f32 / n), *c);
        }
    }

    #[test]
    fn luminance_increases() {
        for kind in ColormapKind::ALL {
            let lut = kind.lut_rgba8();
            let lumas: Vec<f32> = lut.chunks(4).map(|p| luma([p[0], p[1], p[2]])).collect();
            // Monotone within rounding (allow 1.0 luma unit of jitter), and strongly increasing overall.
            for w in lumas.windows(2) {
                assert!(w[1] + 1.0 >= w[0], "{kind:?}: {} -> {}", w[0], w[1]);
            }
            assert!(lumas[LUT_SIZE - 1] - lumas[0] > 100.0, "{kind:?}");
        }
    }

    #[test]
    fn adjacent_entries_are_smooth() {
        // No banding source in the LUT itself: neighbours differ by at most a few levels.
        for kind in ColormapKind::ALL {
            let lut = kind.lut_rgba8();
            for i in 1..LUT_SIZE {
                for c in 0..3 {
                    let d = (i32::from(lut[i * 4 + c]) - i32::from(lut[(i - 1) * 4 + c])).abs();
                    assert!(d <= 12, "{kind:?} entry {i} channel {c} jumps by {d}");
                }
            }
        }
    }

    #[test]
    fn names_round_trip() {
        for kind in ColormapKind::ALL {
            assert_eq!(ColormapKind::from_name(kind.name()), Some(kind));
            assert_eq!(ColormapKind::from_name(&kind.name().to_uppercase()), Some(kind));
        }
        assert_eq!(ColormapKind::from_name("jet"), None);
    }
}
