//! Builds the per-frame list of 2D draw items (banners, calibration visuals, gaze ring, camera
//! preview) from app state. Pure apart from text measurement, which goes through
//! [`TextMeasurer`] so layout can be unit-tested without GDI.
//!
//! All positions are physical pixels of the overlay (origin top-left). Colours are straight
//! (non-premultiplied) RGBA; the renderer premultiplies.

use crate::backend::{CalibrationGrade, CalibrationSummary, PreviewMarker};
use crate::calibration::{CalibrationView, ease_in_out};

/// Identifies a rasterized string (also the text-cache key).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextKey {
    /// The string; `\n` separates lines, long lines wrap at `max_width`.
    pub text: String,
    /// Font size in physical pixels (em height).
    pub size_px: u32,
    /// Semibold instead of regular.
    pub bold: bool,
    /// Wrap width in physical pixels.
    pub max_width: u32,
}

impl TextKey {
    /// Convenience constructor.
    pub fn new(text: impl Into<String>, size_px: f32, bold: bool, max_width: f32) -> Self {
        Self {
            text: text.into(),
            size_px: size_px.round().clamp(6.0, 400.0) as u32,
            bold,
            max_width: max_width.round().clamp(16.0, 16384.0) as u32,
        }
    }
}

/// Measures text (rasterizing and caching it as a side effect in the real implementation).
pub trait TextMeasurer {
    /// Size in pixels of the rendered string, or `None` if it cannot be rendered.
    fn measure(&mut self, key: &TextKey) -> Option<(u32, u32)>;
}

/// Shape primitive drawn with a signed-distance function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    /// Rounded rectangle (filled, or outline when `thickness > 0`).
    RoundRect,
    /// Circle outline, optionally a partial arc.
    Ring,
    /// Filled circle.
    Disc,
}

/// One SDF shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// Primitive.
    pub kind: ShapeKind,
    /// Quad bounds `[x0, y0, x1, y1]`.
    pub rect: [f32; 4],
    /// Straight RGBA.
    pub color: [f32; 4],
    /// Corner radius (RoundRect) or circle radius (Ring/Disc).
    pub radius: f32,
    /// Outline/ring thickness (0 = filled RoundRect).
    pub thickness: f32,
    /// Ring arc fraction 0..=1 (1 = full circle).
    pub progress: f32,
    /// Ring arc start angle in radians, 0 = 12 o'clock, clockwise.
    pub start_angle: f32,
}

impl Shape {
    /// Filled rounded rectangle.
    pub fn round_rect(rect: [f32; 4], radius: f32, color: [f32; 4]) -> Self {
        Self { kind: ShapeKind::RoundRect, rect, color, radius, thickness: 0.0, progress: 1.0, start_angle: 0.0 }
    }

    /// Rounded-rectangle outline drawn inside `rect`.
    pub fn outline(rect: [f32; 4], radius: f32, thickness: f32, color: [f32; 4]) -> Self {
        Self { kind: ShapeKind::RoundRect, rect, color, radius, thickness: thickness.max(0.5), progress: 1.0, start_angle: 0.0 }
    }

    /// Ring (or arc) centred at `c`.
    pub fn ring(c: [f32; 2], radius: f32, thickness: f32, color: [f32; 4], progress: f32, start_angle: f32) -> Self {
        let e = radius + thickness + 2.0;
        Self {
            kind: ShapeKind::Ring,
            rect: [c[0] - e, c[1] - e, c[0] + e, c[1] + e],
            color,
            radius,
            thickness,
            progress: progress.clamp(0.0, 1.0),
            start_angle,
        }
    }

    /// Filled circle centred at `c`.
    pub fn disc(c: [f32; 2], radius: f32, color: [f32; 4]) -> Self {
        let e = radius + 2.0;
        Self { kind: ShapeKind::Disc, rect: [c[0] - e, c[1] - e, c[0] + e, c[1] + e], color, radius, thickness: 0.0, progress: 1.0, start_angle: 0.0 }
    }
}

/// One thing to draw, in order (later items on top).
#[derive(Debug, Clone, PartialEq)]
pub enum DrawItem {
    /// SDF shape.
    Shape(Shape),
    /// Cached text, top-left at `pos` (integer pixels).
    Text {
        /// Which string.
        key: TextKey,
        /// Top-left.
        pos: [f32; 2],
        /// Straight RGBA tint.
        color: [f32; 4],
    },
    /// The camera preview texture stretched over `rect`.
    Preview {
        /// Destination `[x0, y0, x1, y1]`.
        rect: [f32; 4],
        /// Opacity.
        alpha: f32,
    },
}

/// Severity of a banner (affects its accent colour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BannerKind {
    /// Neutral.
    Info,
    /// Something needs attention.
    Warning,
    /// Something failed.
    Error,
}

/// A transient message at the top of the screen.
#[derive(Debug, Clone, PartialEq)]
pub struct Banner {
    /// Text.
    pub text: String,
    /// Severity.
    pub kind: BannerKind,
    /// Creation time (s).
    pub created: f64,
    /// Total lifetime including fades (s).
    pub duration: f64,
    /// Banners with the same key replace each other.
    pub key: Option<&'static str>,
}

/// Fade-in time for banners.
pub const BANNER_FADE_IN: f64 = 0.25;
/// Fade-out time for banners.
pub const BANNER_FADE_OUT: f64 = 0.8;

/// Opacity of a banner `age` seconds after creation with total lifetime `duration`.
pub fn banner_alpha(age: f64, duration: f64) -> f32 {
    if age.is_nan() || age < 0.0 || age >= duration {
        return 0.0;
    }
    let fade_in = (age / BANNER_FADE_IN).min(1.0);
    let fade_out = ((duration - age) / BANNER_FADE_OUT).min(1.0);
    ease_in_out(fade_in.min(fade_out) as f32)
}

/// The list of live banners.
#[derive(Debug, Clone, Default)]
pub struct Banners {
    list: Vec<Banner>,
    revision: u64,
}

impl Banners {
    /// Maximum banners shown at once; older ones are dropped.
    pub const MAX: usize = 4;

    /// Adds a banner, replacing one with the same key.
    pub fn push(&mut self, text: impl Into<String>, kind: BannerKind, now: f64, duration: f64, key: Option<&'static str>) {
        if let Some(k) = key {
            self.list.retain(|b| b.key != Some(k));
        }
        self.revision += 1;
        self.list.push(Banner { text: text.into(), kind, created: now, duration, key });
        while self.list.len() > Self::MAX {
            self.list.remove(0);
        }
    }

    /// Removes banners with this key.
    pub fn remove_key(&mut self, key: &'static str) {
        let n = self.list.len();
        self.list.retain(|b| b.key != Some(key));
        if self.list.len() != n {
            self.revision += 1;
        }
    }

    /// Drops expired banners.
    pub fn prune(&mut self, now: f64) {
        let n = self.list.len();
        self.list.retain(|b| now - b.created < b.duration);
        if self.list.len() != n {
            self.revision += 1;
        }
    }

    /// Live banners, oldest first.
    pub fn list(&self) -> &[Banner] {
        &self.list
    }

    /// True if none are live.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Changes whenever a banner is added or removed (so the app knows to redraw).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// True while any banner is fading in or out (needs per-frame redraws).
    pub fn animating(&self, now: f64) -> bool {
        self.list.iter().any(|b| {
            // Same expression as `next_fade`, so waking at that deadline counts as fading.
            now - b.created < BANNER_FADE_IN || now >= b.created + b.duration - BANNER_FADE_OUT
        })
    }

    /// Earliest future time a steady banner starts fading out (wake up then), if any.
    pub fn next_fade(&self, now: f64) -> Option<f64> {
        self.list.iter().map(|b| b.created + b.duration - BANNER_FADE_OUT).filter(|&t| t > now).min_by(f64::total_cmp)
    }
}

/// What the camera-preview panel shows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewUi<'a> {
    /// Size of the uploaded preview texture, if a frame has arrived.
    pub image_size: Option<(u32, u32)>,
    /// Markers for the current frame (image pixel coordinates).
    pub markers: &'a [PreviewMarker],
    /// Status line under the panel.
    pub status: &'a str,
}

/// Inputs to [`build`].
#[derive(Debug, Clone)]
pub struct UiState<'a> {
    /// Overlay size in physical pixels.
    pub screen: [f32; 2],
    /// DPI scale (1.0 at 96 DPI).
    pub scale: f32,
    /// Current time (s).
    pub now: f64,
    /// Live banners.
    pub banners: &'a [Banner],
    /// Calibration view, if calibrating.
    pub calibration: Option<CalibrationView<'a>>,
    /// Calibration backdrop opacity.
    pub backdrop_alpha: f32,
    /// Name of the cancel key, for instructions.
    pub cancel_hint: &'a str,
    /// Latest gaze position (normalized) for the ring, if it should be drawn.
    pub gaze_ring: Option<[f32; 2]>,
    /// Camera preview, if enabled.
    pub preview: Option<PreviewUi<'a>>,
}

impl UiState<'_> {
    /// Rounds to integer pixels.
    fn px(&self, v: f32) -> f32 {
        (v * self.scale).round()
    }
}

const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const PANEL: [f32; 4] = [0.05, 0.05, 0.07, 0.82];
const ACCENT: [f32; 4] = [0.35, 0.85, 1.0, 0.95];

fn with_alpha(c: [f32; 4], a: f32) -> [f32; 4] {
    [c[0], c[1], c[2], c[3] * a.clamp(0.0, 1.0)]
}

/// Rectangle of size `w x h` centred at `c`, snapped to whole pixels.
pub fn centered_rect(c: [f32; 2], w: f32, h: f32) -> [f32; 4] {
    let x0 = (c[0] - w * 0.5).round();
    let y0 = (c[1] - h * 0.5).round();
    [x0, y0, x0 + w, y0 + h]
}

/// Moves `rect` so it lies inside `[0, screen]` with `margin` (if it fits).
pub fn clamp_rect_to_screen(rect: [f32; 4], screen: [f32; 2], margin: f32) -> [f32; 4] {
    let w = rect[2] - rect[0];
    let h = rect[3] - rect[1];
    let x0 = rect[0].min(screen[0] - margin - w).max(margin);
    let y0 = rect[1].min(screen[1] - margin - h).max(margin);
    [x0, y0, x0 + w, y0 + h]
}

/// Vertical stack of centred boxes starting at `top`, separated by `spacing`. Returns the
/// top-left of each box.
pub fn stack_layout(screen_w: f32, top: f32, sizes: &[(f32, f32)], spacing: f32) -> Vec<[f32; 2]> {
    let mut y = top;
    sizes
        .iter()
        .map(|&(w, h)| {
            let p = [((screen_w - w) * 0.5).round(), y.round()];
            y += h + spacing;
            p
        })
        .collect()
}

/// Bottom-right preview panel for an image of `img` size (4:3 if unknown).
pub fn preview_rect(screen: [f32; 2], scale: f32, img: Option<(u32, u32)>) -> [f32; 4] {
    let margin = (24.0 * scale).round();
    let w = (320.0 * scale).min(screen[0] * 0.3).max(64.0).round();
    let aspect = match img {
        Some((iw, ih)) if iw > 0 && ih > 0 => ih as f32 / iw as f32,
        _ => 0.75,
    };
    let h = (w * aspect).min(screen[1] * 0.5).round();
    let x1 = screen[0] - margin;
    let y1 = screen[1] - margin - (28.0 * scale).round(); // leave room for the status line
    [x1 - w, y1 - h, x1, y1]
}

/// Maps an image-pixel point into the preview rectangle.
pub fn map_to_preview(rect: [f32; 4], img: (u32, u32), p: [f32; 2]) -> [f32; 2] {
    let sx = (rect[2] - rect[0]) / img.0.max(1) as f32;
    let sy = (rect[3] - rect[1]) / img.1.max(1) as f32;
    [rect[0] + p[0] * sx, rect[1] + p[1] * sy]
}

/// Builds the draw list for this frame.
pub fn build(state: &UiState<'_>, text: &mut dyn TextMeasurer) -> Vec<DrawItem> {
    let mut out = Vec::new();
    let calibrating = state.calibration.as_ref().is_some_and(|v| *v != CalibrationView::Done);

    if !calibrating && let Some(p) = state.gaze_ring {
        let c = [p[0] * state.screen[0], p[1] * state.screen[1]];
        let r = state.px(13.0);
        out.push(DrawItem::Shape(Shape::ring(c, r, state.px(4.0), [0.0, 0.0, 0.0, 0.35], 1.0, 0.0)));
        out.push(DrawItem::Shape(Shape::ring(c, r, state.px(2.0), [1.0, 1.0, 1.0, 0.8], 1.0, 0.0)));
    }

    if let Some(p) = &state.preview
        && !calibrating
    {
        build_preview(state, p, text, &mut out);
    }

    if let Some(view) = &state.calibration {
        build_calibration(state, view, text, &mut out);
    }

    build_banners(state, text, &mut out);
    out
}

fn text_item(text: &mut dyn TextMeasurer, key: TextKey, center_x: f32, top: f32, color: [f32; 4]) -> Option<(DrawItem, (u32, u32))> {
    let (w, h) = text.measure(&key)?;
    if w == 0 || h == 0 {
        return None;
    }
    let pos = [(center_x - w as f32 * 0.5).round(), top.round()];
    Some((DrawItem::Text { key, pos, color }, (w, h)))
}

fn build_banners(state: &UiState<'_>, text: &mut dyn TextMeasurer, out: &mut Vec<DrawItem>) {
    if state.banners.is_empty() {
        return;
    }
    let pad_x = state.px(16.0);
    let pad_y = state.px(9.0);
    let max_w = (state.screen[0] * 0.6).max(200.0);
    let mut measured = Vec::new();
    for b in state.banners {
        let alpha = banner_alpha(state.now - b.created, b.duration);
        if alpha <= 0.0 {
            continue;
        }
        let key = TextKey::new(b.text.clone(), state.px(18.0), false, max_w - 2.0 * pad_x);
        if let Some((w, h)) = text.measure(&key)
            && w > 0
            && h > 0
        {
            measured.push((b, key, alpha, (w as f32 + 2.0 * pad_x, h as f32 + 2.0 * pad_y)));
        }
    }
    let sizes: Vec<(f32, f32)> = measured.iter().map(|m| m.3).collect();
    let positions = stack_layout(state.screen[0], state.px(28.0), &sizes, state.px(8.0));
    for ((b, key, alpha, (w, h)), p) in measured.into_iter().zip(positions) {
        let rect = [p[0], p[1], p[0] + w, p[1] + h];
        let radius = state.px(10.0);
        out.push(DrawItem::Shape(Shape::round_rect(rect, radius, with_alpha(PANEL, alpha))));
        let accent = match b.kind {
            BannerKind::Info => None,
            BannerKind::Warning => Some([1.0, 0.75, 0.2, 0.9]),
            BannerKind::Error => Some([1.0, 0.35, 0.3, 0.9]),
        };
        if let Some(c) = accent {
            out.push(DrawItem::Shape(Shape::outline(rect, radius, state.px(1.5), with_alpha(c, alpha))));
        }
        out.push(DrawItem::Text { key, pos: [p[0] + pad_x, p[1] + pad_y], color: with_alpha(WHITE, alpha) });
    }
}

/// A centred card with a title and body; returns nothing if text cannot be measured.
fn card(state: &UiState<'_>, text: &mut dyn TextMeasurer, title: &str, body: &str, alpha: f32, center: [f32; 2], out: &mut Vec<DrawItem>) {
    let max_w = (state.screen[0] * 0.7).max(240.0);
    let pad = state.px(28.0);
    let gap = state.px(12.0);
    let title_key = TextKey::new(title, state.px(32.0), true, max_w);
    let body_key = TextKey::new(body, state.px(20.0), false, max_w);
    let Some((tw, th)) = text.measure(&title_key) else { return };
    let (bw, bh) = if body.is_empty() { (0, 0) } else { text.measure(&body_key).unwrap_or((0, 0)) };
    let inner_w = tw.max(bw) as f32;
    let inner_h = th as f32 + if bh > 0 { gap + bh as f32 } else { 0.0 };
    let rect = centered_rect(center, inner_w + 2.0 * pad, inner_h + 2.0 * pad);
    let rect = clamp_rect_to_screen(rect, state.screen, state.px(8.0));
    out.push(DrawItem::Shape(Shape::round_rect(rect, state.px(16.0), with_alpha(PANEL, alpha))));
    let cx = 0.5 * (rect[0] + rect[2]);
    if let Some((item, _)) = text_item(text, title_key, cx, rect[1] + pad, with_alpha(WHITE, alpha)) {
        out.push(item);
    }
    if bh > 0
        && let Some((item, _)) = text_item(text, body_key, cx, rect[1] + pad + th as f32 + gap, with_alpha([0.85, 0.88, 0.92, 1.0], alpha))
    {
        out.push(item);
    }
}

/// Human-readable calibration result text `(title, body)`.
pub fn result_text(result: &Result<CalibrationSummary, String>, screen: [f32; 2]) -> (String, String) {
    match result {
        Ok(s) => {
            let pct = s.mean_error * 100.0;
            // Normalized units span width on x and height on y; quote pixels against the diagonal-ish
            // average of the two dimensions.
            let px = s.mean_error * 0.5 * (screen[0] + screen[1]);
            let mut body = format!(
                "Typical error: about {} of the screen ({pct:.1}%, about {px:.0} px).\n{}",
                crate::messages::fraction_of_screen(s.mean_error),
                crate::messages::grade_meaning(s.grade)
            );
            if s.points_used < s.points_total {
                body.push_str(&format!("\n{} of {} dots usable.", s.points_used, s.points_total));
            }
            if matches!(s.grade, CalibrationGrade::Fair | CalibrationGrade::Poor) {
                body.push_str("\nTo improve: ");
                body.push_str(crate::messages::ADVICE);
            }
            (format!("Calibration: {}", s.grade.label()), body)
        }
        Err(e) => ("Calibration failed".to_string(), e.clone()),
    }
}

fn build_calibration(state: &UiState<'_>, view: &CalibrationView<'_>, text: &mut dyn TextMeasurer, out: &mut Vec<DrawItem>) {
    let [w, h] = state.screen;
    let center = [w * 0.5, h * 0.5];
    let backdrop = |alpha: f32, out: &mut Vec<DrawItem>| {
        if state.backdrop_alpha > 0.0 && alpha > 0.0 {
            out.push(DrawItem::Shape(Shape::round_rect([0.0, 0.0, w, h], 0.0, [0.0, 0.0, 0.0, state.backdrop_alpha * alpha])));
        }
    };
    match view {
        CalibrationView::Intro { t } => {
            let fade = (t * 8.0).min(1.0);
            backdrop(fade, out);
            // Not "keep your head still": a still head during calibration leaves the head-pose
            // terms unfitted, and gaze then drifts once the head moves while playing.
            let body = format!(
                "Look at each dot until it fills.\nLet your head turn toward it a little, as when playing.\nSit at your normal distance. {} to cancel.",
                state.cancel_hint
            );
            card(state, text, "Calibration", &body, fade, center, out);
        }
        CalibrationView::Target { index, total, pos, collecting, progress, travel } => {
            backdrop(1.0, out);
            let c = [(pos[0] * w).round(), (pos[1] * h).round()];
            let r0 = state.px(34.0);
            let r_end = state.px(9.0);
            if *collecting {
                let k = ease_in_out(*progress);
                let r = r0 + (r_end - r0) * k;
                out.push(DrawItem::Shape(Shape::ring(c, r0 + state.px(9.0), state.px(3.0), [1.0, 1.0, 1.0, 0.18], 1.0, 0.0)));
                out.push(DrawItem::Shape(Shape::ring(c, r0 + state.px(9.0), state.px(3.0), ACCENT, *progress, 0.0)));
                out.push(DrawItem::Shape(Shape::ring(c, r, state.px(3.0), [1.0, 1.0, 1.0, 0.95], 1.0, 0.0)));
            } else {
                // Arriving: ring fades in as the target settles.
                let a = 0.35 + 0.6 * ease_in_out(*travel);
                out.push(DrawItem::Shape(Shape::ring(c, r0, state.px(3.0), [1.0, 1.0, 1.0, a], 1.0, 0.0)));
            }
            out.push(DrawItem::Shape(Shape::disc(c, state.px(8.0), [0.0, 0.0, 0.0, 0.55])));
            out.push(DrawItem::Shape(Shape::disc(c, state.px(5.0), WHITE)));
            let label = format!("Point {} of {}   ·   {} to cancel", index + 1, total, state.cancel_hint);
            let key = TextKey::new(label, state.px(17.0), false, w * 0.8);
            if let Some((item, _)) = text_item(text, key, center[0], h - state.px(64.0), [1.0, 1.0, 1.0, 0.85]) {
                out.push(item);
            }
        }
        CalibrationView::Computing { elapsed } => {
            backdrop(1.0, out);
            card(state, text, "Computing calibration…", "", 1.0, center, out);
            let spinner_c = [center[0], center[1] + state.px(80.0)];
            out.push(DrawItem::Shape(Shape::ring(spinner_c, state.px(16.0), state.px(3.5), ACCENT, 0.28, elapsed * 5.0)));
        }
        CalibrationView::Result { result, t } => {
            let fade = ((1.0 - t) / 0.15).min(1.0);
            backdrop(fade, out);
            let (title, body) = result_text(result, state.screen);
            card(state, text, &title, &body, fade, center, out);
        }
        CalibrationView::Done => {}
    }
}

fn build_preview(state: &UiState<'_>, p: &PreviewUi<'_>, text: &mut dyn TextMeasurer, out: &mut Vec<DrawItem>) {
    let rect = preview_rect(state.screen, state.scale, p.image_size);
    let border = state.px(2.0);
    let frame = [rect[0] - border, rect[1] - border, rect[2] + border, rect[3] + border];
    out.push(DrawItem::Shape(Shape::round_rect(frame, state.px(6.0), PANEL)));
    match p.image_size {
        Some(img) => {
            out.push(DrawItem::Preview { rect, alpha: 1.0 });
            let thick = state.px(1.5).max(1.0);
            for m in p.markers {
                match m {
                    PreviewMarker::Rect { rect: r, color } => {
                        let a = map_to_preview(rect, img, [r.x, r.y]);
                        let b = map_to_preview(rect, img, [r.x + r.w, r.y + r.h]);
                        if b[0] > a[0] && b[1] > a[1] {
                            out.push(DrawItem::Shape(Shape::outline([a[0], a[1], b[0], b[1]], 2.0, thick, color.rgba())));
                        }
                    }
                    PreviewMarker::Point { pos, color } => {
                        let c = map_to_preview(rect, img, *pos);
                        out.push(DrawItem::Shape(Shape::disc(c, state.px(2.5), color.rgba())));
                    }
                }
            }
        }
        None => {
            let key = TextKey::new("Waiting for camera…", state.px(16.0), false, rect[2] - rect[0]);
            let cy = 0.5 * (rect[1] + rect[3]) - state.px(10.0);
            if let Some((item, _)) = text_item(text, key, 0.5 * (rect[0] + rect[2]), cy, [1.0, 1.0, 1.0, 0.8]) {
                out.push(item);
            }
        }
    }
    let key = TextKey::new(p.status, state.px(15.0), false, rect[2] - rect[0]);
    if let Some((item, _)) = text_item(text, key, 0.5 * (rect[0] + rect[2]), rect[3] + state.px(6.0), [1.0, 1.0, 1.0, 0.85]) {
        out.push(item);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::{CalibrationGrade, MarkerColor};
    use gaze_types::FaceBox;

    /// Fake measurer: 0.5 em per char, 1.3 em per line.
    pub(crate) struct FakeText;
    impl TextMeasurer for FakeText {
        fn measure(&mut self, key: &TextKey) -> Option<(u32, u32)> {
            let lines: Vec<&str> = key.text.split('\n').collect();
            let longest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0) as f32;
            let w = (longest * key.size_px as f32 * 0.5).min(key.max_width as f32).ceil() as u32;
            let h = (lines.len() as f32 * key.size_px as f32 * 1.3).ceil() as u32;
            Some((w.max(1), h))
        }
    }

    fn state<'a>(banners: &'a [Banner]) -> UiState<'a> {
        UiState {
            screen: [1920.0, 1080.0],
            scale: 1.0,
            now: 10.0,
            banners,
            calibration: None,
            backdrop_alpha: 0.6,
            cancel_hint: "Esc",
            gaze_ring: None,
            preview: None,
        }
    }

    #[test]
    fn banner_alpha_fades() {
        assert_eq!(banner_alpha(-1.0, 5.0), 0.0);
        assert_eq!(banner_alpha(0.0, 5.0), 0.0);
        assert_eq!(banner_alpha(2.0, 5.0), 1.0);
        assert!(banner_alpha(BANNER_FADE_IN * 0.5, 5.0) > 0.0 && banner_alpha(BANNER_FADE_IN * 0.5, 5.0) < 1.0);
        assert!(banner_alpha(4.8, 5.0) < 1.0);
        assert_eq!(banner_alpha(5.0, 5.0), 0.0);
        assert_eq!(banner_alpha(f64::NAN, 5.0), 0.0);
    }

    #[test]
    fn banners_replace_by_key_prune_and_cap() {
        let mut b = Banners::default();
        b.push("a", BannerKind::Info, 0.0, 5.0, Some("k"));
        b.push("b", BannerKind::Info, 1.0, 5.0, Some("k"));
        assert_eq!(b.list().len(), 1);
        assert_eq!(b.list()[0].text, "b");
        for i in 0..10 {
            b.push(format!("n{i}"), BannerKind::Info, 1.0, 2.0, None);
        }
        assert_eq!(b.list().len(), Banners::MAX);
        assert_eq!(b.list().last().unwrap().text, "n9");
        b.prune(3.5);
        assert!(b.is_empty());
        b.push("x", BannerKind::Error, 0.0, 9.0, Some("err"));
        b.remove_key("err");
        assert!(b.is_empty());
    }

    #[test]
    fn layout_helpers() {
        assert_eq!(centered_rect([100.0, 50.0], 40.0, 20.0), [80.0, 40.0, 120.0, 60.0]);
        assert_eq!(clamp_rect_to_screen([-10.0, 5.0, 30.0, 25.0], [100.0, 100.0], 4.0), [4.0, 5.0, 44.0, 25.0]);
        assert_eq!(clamp_rect_to_screen([90.0, 95.0, 110.0, 105.0], [100.0, 100.0], 0.0), [80.0, 90.0, 100.0, 100.0]);
        let p = stack_layout(1000.0, 20.0, &[(200.0, 40.0), (100.0, 30.0)], 10.0);
        assert_eq!(p, vec![[400.0, 20.0], [450.0, 70.0]]);
    }

    #[test]
    fn preview_rect_and_mapping() {
        let r = preview_rect([1920.0, 1080.0], 1.0, Some((160, 120)));
        assert_eq!(r[2], 1920.0 - 24.0);
        assert!((r[2] - r[0] - 320.0).abs() < 0.5);
        assert!((r[3] - r[1] - 240.0).abs() < 0.5);
        assert!(r[3] <= 1080.0 - 24.0);
        // HiDPI scales, but never exceeds 30% of the width.
        let r2 = preview_rect([1280.0, 720.0], 2.0, None);
        assert!(r2[2] - r2[0] <= 1280.0 * 0.3 + 0.5);
        assert_eq!(map_to_preview([100.0, 200.0, 420.0, 440.0], (160, 120), [80.0, 60.0]), [260.0, 320.0]);
        assert_eq!(map_to_preview([100.0, 200.0, 420.0, 440.0], (160, 120), [0.0, 0.0]), [100.0, 200.0]);
    }

    #[test]
    fn banners_are_centred_and_stacked() {
        let banners = vec![
            Banner { text: "Hello".into(), kind: BannerKind::Info, created: 8.0, duration: 6.0, key: None },
            Banner { text: "World wide".into(), kind: BannerKind::Warning, created: 8.0, duration: 6.0, key: None },
            Banner { text: "expired".into(), kind: BannerKind::Info, created: 0.0, duration: 1.0, key: None },
        ];
        let s = state(&banners);
        let items = build(&s, &mut FakeText);
        let panels: Vec<[f32; 4]> = items
            .iter()
            .filter_map(|i| match i {
                DrawItem::Shape(sh) if sh.kind == ShapeKind::RoundRect && sh.thickness == 0.0 => Some(sh.rect),
                _ => None,
            })
            .collect();
        assert_eq!(panels.len(), 2);
        for p in &panels {
            let cx = 0.5 * (p[0] + p[2]);
            assert!((cx - 960.0).abs() <= 1.0, "{p:?}");
        }
        assert!(panels[1][1] >= panels[0][3], "second banner below the first");
        // Warning banner gets an outline.
        assert!(items.iter().any(|i| matches!(i, DrawItem::Shape(sh) if sh.thickness > 0.0)));
        let texts = items.iter().filter(|i| matches!(i, DrawItem::Text { .. })).count();
        assert_eq!(texts, 2);
    }

    #[test]
    fn calibration_target_draws_backdrop_and_target() {
        let view = CalibrationView::Target { index: 2, total: 13, pos: [0.25, 0.75], collecting: true, progress: 0.5, travel: 1.0 };
        let mut s = state(&[]);
        s.calibration = Some(view);
        s.gaze_ring = Some([0.5, 0.5]);
        let items = build(&s, &mut FakeText);
        // Backdrop first and full-screen.
        match &items[0] {
            DrawItem::Shape(sh) => {
                assert_eq!(sh.rect, [0.0, 0.0, 1920.0, 1080.0]);
                assert!((sh.color[3] - 0.6).abs() < 1e-6);
            }
            other => panic!("{other:?}"),
        }
        // Target centre disc at the target position; no gaze ring while calibrating.
        let discs: Vec<&Shape> = items.iter().filter_map(|i| if let DrawItem::Shape(s) = i { (s.kind == ShapeKind::Disc).then_some(s) } else { None }).collect();
        assert_eq!(discs.len(), 2);
        let c = [0.5 * (discs[1].rect[0] + discs[1].rect[2]), 0.5 * (discs[1].rect[1] + discs[1].rect[3])];
        assert_eq!(c, [480.0, 810.0]);
        let rings: Vec<&Shape> = items.iter().filter_map(|i| if let DrawItem::Shape(s) = i { (s.kind == ShapeKind::Ring).then_some(s) } else { None }).collect();
        assert_eq!(rings.len(), 3);
        assert!(rings.iter().any(|r| (r.progress - 0.5).abs() < 1e-6));
        assert!(items.iter().any(|i| matches!(i, DrawItem::Text { key, .. } if key.text.starts_with("Point 3 of 13"))));
    }

    #[test]
    fn banners_animate_only_while_fading() {
        let mut b = Banners::default();
        let r0 = b.revision();
        assert!(!b.animating(0.0) && b.next_fade(0.0).is_none());
        b.push("hi", BannerKind::Info, 10.0, 4.0, Some("k"));
        assert_ne!(b.revision(), r0);
        assert!(b.animating(10.1), "fading in");
        assert!(!b.animating(10.0 + BANNER_FADE_IN + 0.01), "steady");
        assert_eq!(b.next_fade(11.0), Some(14.0 - BANNER_FADE_OUT));
        assert!(b.animating(14.0 - BANNER_FADE_OUT), "fading out");
        assert_eq!(b.next_fade(13.5), None);
        let r1 = b.revision();
        b.prune(13.9);
        assert_eq!(b.revision(), r1, "nothing expired");
        b.prune(14.0);
        assert!(b.is_empty() && b.revision() != r1);
        let r2 = b.revision();
        b.remove_key("k");
        assert_eq!(b.revision(), r2);
    }

    #[test]
    fn result_card_text() {
        let ok = Ok(CalibrationSummary { mean_error: 0.025, grade: CalibrationGrade::Excellent, points_used: 12, points_total: 13 });
        let (title, body) = result_text(&ok, [1920.0, 1080.0]);
        assert_eq!(title, "Calibration: Excellent");
        assert!(body.contains("2.5%") && body.contains("about 1/40 of the screen") && body.contains("12 of 13"), "{body}");
        assert!(body.contains("about 38 px"), "{body}");
        assert!(!body.contains("To improve"), "{body}");
        let poor = Ok(CalibrationSummary { mean_error: 0.1, grade: CalibrationGrade::Poor, points_used: 13, points_total: 13 });
        let (title, body) = result_text(&poor, [1920.0, 1080.0]);
        assert_eq!(title, "Calibration: Poor");
        assert!(body.contains("1/10") && body.contains("To improve") && body.contains("eye level") && !body.contains("dots usable"), "{body}");
        let err: Result<CalibrationSummary, String> = Err("no face".into());
        assert_eq!(result_text(&err, [1.0, 1.0]), ("Calibration failed".to_string(), "no face".to_string()));
        let mut s = state(&[]);
        s.calibration = Some(CalibrationView::Result { result: &ok, t: 0.5 });
        let items = build(&s, &mut FakeText);
        assert!(items.iter().filter(|i| matches!(i, DrawItem::Text { .. })).count() == 2);
    }

    #[test]
    fn intro_card_asks_for_natural_head_movement_and_fits() {
        let mut s = state(&[]);
        s.screen = [1280.0, 720.0];
        s.cancel_hint = "Ctrl+Alt+C";
        s.calibration = Some(CalibrationView::Intro { t: 0.5 });
        let items = build(&s, &mut FakeText);
        let body = items
            .iter()
            .find_map(|i| match i {
                DrawItem::Text { key, .. } if key.text.starts_with("Look at each dot") => Some(key.text.clone()),
                _ => None,
            })
            .expect("intro body");
        assert!(!body.to_lowercase().contains("still"), "{body}");
        assert!(body.contains("head turn toward it") && body.contains("normal distance") && body.contains("Ctrl+Alt+C to cancel"), "{body}");
        // Three short lines: no wrapping at 20 px on a 1280 px screen (card max 70% wide).
        assert_eq!(body.lines().count(), 3, "{body}");
        assert!(body.lines().all(|l| l.chars().count() as f32 * 20.0 * 0.5 <= 0.7 * 1280.0 - 2.0 * 28.0), "{body}");
        // The card stays on screen.
        let panel = items
            .iter()
            .find_map(|i| match i {
                DrawItem::Shape(sh) if sh.kind == ShapeKind::RoundRect && sh.rect != [0.0, 0.0, 1280.0, 720.0] => Some(sh.rect),
                _ => None,
            })
            .expect("card");
        assert!(panel[0] >= 0.0 && panel[1] >= 0.0 && panel[2] <= 1280.0 && panel[3] <= 720.0, "{panel:?}");
    }

    #[test]
    fn preview_markers_and_waiting_state() {
        let markers = vec![
            PreviewMarker::Rect { rect: FaceBox { x: 10.0, y: 10.0, w: 50.0, h: 60.0 }, color: MarkerColor::Green },
            PreviewMarker::Point { pos: [30.0, 30.0], color: MarkerColor::Red },
        ];
        let mut s = state(&[]);
        s.preview = Some(PreviewUi { image_size: Some((160, 120)), markers: &markers, status: "Tracking" });
        let items = build(&s, &mut FakeText);
        assert!(items.iter().any(|i| matches!(i, DrawItem::Preview { .. })));
        assert!(items.iter().any(|i| matches!(i, DrawItem::Shape(sh) if sh.kind == ShapeKind::Disc)));
        assert!(items.iter().any(|i| matches!(i, DrawItem::Shape(sh) if sh.kind == ShapeKind::RoundRect && sh.thickness > 0.0)));
        s.preview = Some(PreviewUi { image_size: None, markers: &[], status: "Starting" });
        let items = build(&s, &mut FakeText);
        assert!(!items.iter().any(|i| matches!(i, DrawItem::Preview { .. })));
        assert!(items.iter().any(|i| matches!(i, DrawItem::Text { key, .. } if key.text.starts_with("Waiting"))));
    }

    #[test]
    fn nothing_to_draw_is_empty() {
        let s = state(&[]);
        assert!(build(&s, &mut FakeText).is_empty());
    }

    #[test]
    fn text_key_rounding_and_limits() {
        let k = TextKey::new("x", 17.6, false, 5.0);
        assert_eq!(k.size_px, 18);
        assert_eq!(k.max_width, 16);
    }
}
