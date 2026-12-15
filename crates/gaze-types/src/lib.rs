//! Frozen shared types for the gaze-overlay workspace.
//!
//! These types form the contract between `gaze-capture`, `gaze-core` and
//! `gaze-overlay`. Do not rename or remove fields; coordinate any change with
//! every crate owner. This crate must stay dependency-free.

#![forbid(unsafe_code)]

/// 8-bit grayscale image, row-major, tightly packed (data.len() == width*height).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrayImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Pixel data, row-major, `width * height` bytes.
    pub data: Vec<u8>,
}

impl GrayImage {
    /// Creates a black (all-zero) image of the given size.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            data: vec![0; width as usize * height as usize],
        }
    }

    /// Wraps existing pixel data. Returns `None` if `data.len() != width * height`.
    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        (data.len() == width as usize * height as usize).then_some(Self {
            width,
            height,
            data,
        })
    }

    /// Returns the pixel at `(x, y)`, or `None` if out of bounds.
    #[inline]
    pub fn get(&self, x: u32, y: u32) -> Option<u8> {
        if x < self.width && y < self.height {
            self.data
                .get(y as usize * self.width as usize + x as usize)
                .copied()
        } else {
            None
        }
    }

    /// Returns `true` if the image has zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Axis-aligned face rectangle in image pixel coordinates (origin top-left).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FaceBox {
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    /// Width.
    pub w: f32,
    /// Height.
    pub h: f32,
}

impl FaceBox {
    /// Center point `[x, y]` of the box.
    #[inline]
    pub fn center(&self) -> [f32; 2] {
        [self.x + self.w * 0.5, self.y + self.h * 0.5]
    }
}

/// One gaze estimate. `pos` is in normalized screen coordinates of the target monitor:
/// (0,0) top-left, (1,1) bottom-right; may fall slightly outside [0,1].
/// `cov` is the 2x2 covariance of `pos` in normalized units squared (row-major [[xx,xy],[yx,yy]]).
/// `confidence` is 0..=1 (0 = no usable tracking this frame). `timestamp` is seconds on a monotonic clock.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GazeEstimate {
    /// Normalized screen position `[x, y]`.
    pub pos: [f32; 2],
    /// Covariance of `pos`, row-major `[[xx, xy], [yx, yy]]`, normalized units squared.
    pub cov: [[f32; 2]; 2],
    /// Tracking confidence in `0..=1`; 0 means no usable tracking this frame.
    pub confidence: f32,
    /// Seconds on a monotonic clock.
    pub timestamp: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_image_basics() {
        let mut img = GrayImage::new(3, 2);
        assert_eq!(img.data.len(), 6);
        img.data[5] = 7; // (x=2, y=1) in a 3-wide image

        assert_eq!(img.get(2, 1), Some(7));
        assert_eq!(img.get(3, 0), None);
        assert_eq!(img.get(0, 2), None);
        assert!(GrayImage::from_raw(2, 2, vec![0; 3]).is_none());
        assert!(GrayImage::new(0, 5).is_empty());
    }

    #[test]
    fn face_box_center() {
        let b = FaceBox { x: 10.0, y: 20.0, w: 4.0, h: 6.0 };
        assert_eq!(b.center(), [12.0, 23.0]);
    }
}
