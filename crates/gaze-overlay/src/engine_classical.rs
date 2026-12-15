//! [`ClassicalEngine`]: gaze-core's [`GazeTracker`] behind the [`GazeEngine`] seam. Behaviour
//! is exactly what the pipeline did with the tracker directly before the seam existed.

use std::time::Instant;

use gaze_core::{
    Calibration, CalibrationBuilder, CalibrationConfig, FrameDebug, GazeTracker, HeadReference, Observation, Quality, RotRect,
    TrackerConfig, TrackingState,
};
use gaze_types::FaceBox;

use crate::backend::{MarkerColor, PreviewMarker};
use crate::engine::{EngineFit, EngineFrame, EngineInput, EngineKind, FitFailure, GazeEngine};
use crate::pipeline::PipelineConfig;
use crate::recorder::FeatureRow;

/// Longest the nested error estimate may be expected to take on the worker thread (it is about
/// one fit per usable dot, estimated from the time the fit itself took). Beyond this it is
/// skipped and the fit's own error is shown: the shell is waiting with a timeout
/// (`[calibration] compute_timeout_seconds`, 20 s by default) and frames are not processed
/// meanwhile.
pub const NESTED_BUDGET_SECONDS: f64 = 2.0;

/// gaze-core's tracker, its calibration builder and what the last frame left for the preview.
pub struct ClassicalEngine {
    tracker_config: TrackerConfig,
    calibration_config: CalibrationConfig,
    tracker: GazeTracker,
    /// The reference captured on the last frame that completed a capture (since the last
    /// `begin_reference_capture`).
    reference: Option<HeadReference>,
    builder: Option<CalibrationBuilder>,
    /// The last frame's measurement (for `add_sample`) and preview data.
    observation: Option<Observation>,
    state: TrackingState,
    quality: Quality,
    debug: FrameDebug,
}

impl ClassicalEngine {
    /// From the pipeline settings (`tracker`, `calibration`).
    pub fn new(cfg: &PipelineConfig) -> Self {
        Self {
            tracker: GazeTracker::new(cfg.tracker.clone()),
            tracker_config: cfg.tracker.clone(),
            calibration_config: cfg.calibration.clone(),
            reference: None,
            builder: None,
            observation: None,
            state: TrackingState::NoFace,
            quality: Quality::default(),
            debug: FrameDebug::default(),
        }
    }
}

impl GazeEngine for ClassicalEngine {
    fn kind(&self) -> EngineKind {
        EngineKind::Classical
    }

    fn reset(&mut self) {
        self.tracker.reset();
    }

    fn set_temporal(&mut self, temporal: gaze_core::TemporalConfig) {
        // Also for the tracker rebuilt after a calibration run.
        self.tracker_config.temporal = temporal;
        self.tracker.set_temporal(temporal);
    }

    fn process(&mut self, frame: EngineInput<'_>, face: Option<FaceBox>, t: f64) -> EngineFrame {
        let out = self.tracker.process(frame.gray, face, t);
        let reference_captured = out.new_reference.is_some();
        if let Some(r) = out.new_reference {
            self.reference = Some(r);
        }
        let features = out.observation.as_ref().map(|o| FeatureRow {
            eye_offset: o.features.eye_offset,
            gaze_offset: o.features.gaze_offset,
            head_position: o.features.head_position,
            log_scale: o.features.log_scale,
            roll: o.features.roll,
            parallax: o.features.parallax,
        });
        self.observation = out.observation;
        self.state = out.state;
        self.quality = out.quality;
        self.debug = out.debug;
        EngineFrame {
            state: out.state,
            gaze: out.gaze,
            reference_captured,
            quality: out.quality,
            features,
            landmarks: None,
            raw_gaze: out.debug.raw_gaze,
            failure: None,
        }
    }

    fn preview_overlay(&self, s: f32, markers: &mut Vec<PreviewMarker>) -> String {
        let rect = |r: &RotRect, color| {
            let b = rot_rect_bounds(r);
            PreviewMarker::Rect { rect: FaceBox { x: b.x * s, y: b.y * s, w: b.w * s, h: b.h * s }, color }
        };
        let d = &self.debug;
        for (i, roi) in d.eye_rois.iter().enumerate() {
            if let Some(r) = roi {
                markers.push(rect(r, if self.quality.eye_valid[i] { MarkerColor::Yellow } else { MarkerColor::Red }));
            }
        }
        for r in [d.anchor, d.nose_anchor].iter().flatten() {
            markers.push(rect(r, MarkerColor::White));
        }
        for p in d.pupils.into_iter().flatten() {
            markers.push(PreviewMarker::Point { pos: [p[0] * s, p[1] * s], color: MarkerColor::Cyan });
        }
        let q = &self.quality;
        if self.state == TrackingState::NoFace {
            "looking for a face".to_string()
        } else {
            format!(
                "anchor {:.2} · eyes {:.2}/{:.2} · conf {:.2}{}",
                q.anchor_ncc,
                q.eye_quality[0],
                q.eye_quality[1],
                q.confidence,
                if q.blink { " · blink" } else { "" }
            )
        }
    }

    fn begin_reference_capture(&mut self) {
        self.tracker.begin_reference_capture();
        self.reference = None;
        self.builder = None;
    }

    fn start_samples(&mut self) -> bool {
        match self.reference.take() {
            Some(r) => {
                self.builder = Some(CalibrationBuilder::new(r, self.calibration_config.clone()));
                true
            }
            None => false,
        }
    }

    fn add_sample(&mut self, target: [f32; 2]) -> bool {
        match (self.builder.as_mut(), self.observation.as_ref()) {
            // Frames still measured against the previous reference are refused.
            (Some(b), Some(obs)) => b.add_sample(target, obs).is_ok(),
            _ => false,
        }
    }

    fn fit(&mut self) -> Result<EngineFit, FitFailure> {
        let Some(b) = self.builder.take() else { return Err(FitFailure::NoSamples) };
        let started = Instant::now();
        match b.fit() {
            Ok((cal, report)) => {
                let fit_seconds = started.elapsed().as_secs_f64();
                let used = report.targets.iter().filter(|t| t.used).count();
                let nested = nested_error(&b, fit_seconds, used);
                Ok(EngineFit {
                    calibration: cal.to_bytes(),
                    frame_size: cal.reference().frame_size,
                    model: report.feature_set.name().to_string(),
                    loto_error: report.mean_error,
                    median_error: report.median_error,
                    max_error: report.max_error,
                    nested_error: nested,
                    dots_used: used,
                    fit_seconds,
                    pool: None,
                    comparison: None,
                    head_movement: None,
                })
            }
            Err(e) => Err(FitFailure::from(&e)),
        }
    }

    /// gaze-core cannot abort a reference capture in progress (it would complete later and
    /// replace the reference under the restored calibration), so the tracker is rebuilt.
    fn abandon_run(&mut self) {
        self.tracker = GazeTracker::new(self.tracker_config.clone());
        self.reference = None;
        self.builder = None;
        self.observation = None;
        self.state = TrackingState::NoFace;
    }

    fn decode_calibration(&self, bytes: &[u8]) -> Result<[u32; 2], String> {
        Calibration::from_bytes(bytes).map(|c| c.reference().frame_size).map_err(|e| e.to_string())
    }

    fn install_calibration(&mut self, bytes: &[u8]) -> Result<(), String> {
        let cal = Calibration::from_bytes(bytes).map_err(|e| e.to_string())?;
        self.tracker.set_calibration(cal);
        Ok(())
    }

    fn clear_calibration(&mut self) {
        self.tracker.clear_calibration();
    }

    fn calibration_bytes(&self) -> Option<Vec<u8>> {
        self.tracker.calibration().map(Calibration::to_bytes)
    }
}

/// [`CalibrationBuilder::nested_loto_error`] when its expected cost (about one fit per usable
/// dot, from the time the fit took) is within [`NESTED_BUDGET_SECONDS`]; `None` otherwise.
fn nested_error(b: &CalibrationBuilder, fit_seconds: f64, used: usize) -> Option<f32> {
    let expected = fit_seconds * used as f64;
    if expected > NESTED_BUDGET_SECONDS {
        tracing::info!("nested calibration error skipped: would take about {expected:.1} s ({fit_seconds:.2} s per fit x {used} dots)");
        return None;
    }
    let started = Instant::now();
    let e = b.nested_loto_error().filter(|e| e.is_finite());
    tracing::info!("nested calibration error computed in {:.2} s", started.elapsed().as_secs_f64());
    e
}

/// Axis-aligned bounds of a rotated rectangle.
pub fn rot_rect_bounds(r: &RotRect) -> FaceBox {
    let (sin, cos) = r.angle.sin_cos();
    let hx = cos.abs() * r.half_size[0] + sin.abs() * r.half_size[1];
    let hy = sin.abs() * r.half_size[0] + cos.abs() * r.half_size[1];
    FaceBox { x: r.center[0] - hx, y: r.center[1] - hy, w: 2.0 * hx, h: 2.0 * hy }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaze_types::GrayImage;

    #[test]
    fn nothing_to_fit_or_sample_without_a_reference() {
        let mut e = ClassicalEngine::new(&PipelineConfig::default());
        assert_eq!(e.kind(), EngineKind::Classical);
        assert!(!e.accepts_color());
        let gray = GrayImage::new(64, 48);
        let f = e.process(EngineInput { gray: &gray, chroma: None }, None, 0.0);
        assert_eq!(f.state, TrackingState::NoFace);
        assert!(!f.reference_captured && f.gaze.is_none() && f.features.is_none());
        assert!(!e.start_samples() && !e.add_sample([0.5, 0.5]));
        assert_eq!(e.fit(), Err(FitFailure::NoSamples));
        let mut markers = Vec::new();
        assert_eq!(e.preview_overlay(1.0, &mut markers), "looking for a face");
        assert!(markers.is_empty());
        assert!(e.decode_calibration(b"junk").is_err() && e.install_calibration(b"junk").is_err());
        assert_eq!(e.calibration_bytes(), None);
    }
}
