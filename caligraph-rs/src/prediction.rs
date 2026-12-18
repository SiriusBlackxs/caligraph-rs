//! Kinematic 1-frame stroke prediction & velocity-based synthetic pressure fallback
//! for Linux Wayland compositors that omit zwp_tablet_v2 pressure.

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct StrokePoint {
    pub x: f64,
    pub y: f64,
    /// Normalized pen pressure in [0.05, 1.0].
    pub pressure: f32,
    /// Timestamp in seconds relative to stroke/app start.
    pub t_s: f64,
}

#[derive(Debug, Clone)]
pub struct VelocityPressureEstimator {
    /// Reference speed (world units / sec) at which stroke thins down.
    pub v_ref: f64,
    pub min_pressure: f32,
    pub max_pressure: f32,
    smoothed_pressure: f32,
}

impl VelocityPressureEstimator {
    pub fn new() -> Self {
        Self {
            v_ref: 680.0,
            min_pressure: 0.24,
            max_pressure: 0.92,
            smoothed_pressure: 0.65,
        }
    }

    pub fn reset(&mut self) {
        self.smoothed_pressure = 0.65;
    }

    /// Computes pressure from native pressure if available (> 0.0 and non-flat),
    /// otherwise synthesizes calligraphic pressure from pen speed:
    /// slow strokes -> thicker, fast strokes -> thinner.
    pub fn resolve_pressure(
        &mut self,
        native_pressure: Option<f32>,
        prev: Option<StrokePoint>,
        x: f64,
        y: f64,
        t_s: f64,
    ) -> (f32, bool) {
        if let Some(p) = native_pressure {
            if p > 0.001 && (p - 0.5).abs() > 0.0005 {
                let clamped = p.clamp(0.08, 1.0);
                self.smoothed_pressure = clamped;
                return (clamped, false);
            }
        }

        let speed = match prev {
            Some(p0) => {
                let dt = (t_s - p0.t_s).max(1.0 / 480.0);
                let dist = ((x - p0.x).powi(2) + (y - p0.y).powi(2)).sqrt();
                dist / dt
            }
            None => 0.0,
        };

        // Smooth inverse-exponential curve mapping speed -> synthetic pressure
        let ratio = (speed / self.v_ref).clamp(0.0, 2.5);
        let raw = self.min_pressure
            + (self.max_pressure - self.min_pressure) * (-1.35 * ratio).exp() as f32;
        self.smoothed_pressure = self.smoothed_pressure * 0.68 + raw * 0.32;
        (self.smoothed_pressure.clamp(self.min_pressure, self.max_pressure), true)
    }
}

/// Predicts a short 1-frame kinematic lookahead point along gentle trajectories
/// while suppressing spikes on tight turns or stationary pauses.
pub fn predict_next_frame(points: &[StrokePoint], frame_dt_s: f64) -> Option<StrokePoint> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    let p2 = points[n - 1];
    let p1 = points[n - 2];
    let dt12 = p2.t_s - p1.t_s;
    if !(0.001..=0.06).contains(&dt12) {
        return None;
    }

    let seg_dx = p2.x - p1.x;
    let seg_dy = p2.y - p1.y;
    let seg_len = seg_dx.hypot(seg_dy);
    if seg_len < 1.2 {
        return None;
    }

    if n >= 3 {
        let p0 = points[n - 3];
        let prev_dx = p1.x - p0.x;
        let prev_dy = p1.y - p0.y;
        let prev_len = prev_dx.hypot(prev_dy);
        if prev_len > 0.4 {
            let cos_turn = (prev_dx * seg_dx + prev_dy * seg_dy) / (prev_len * seg_len);
            if cos_turn < 0.45 {
                return None;
            }
        }
    }

    let vx2 = seg_dx / dt12;
    let vy2 = seg_dy / dt12;
    let horizon = frame_dt_s.clamp(0.002, 0.009);
    let raw_dx = vx2 * horizon;
    let raw_dy = vy2 * horizon;
    let pred_len = raw_dx.hypot(raw_dy);
    let max_step = 6.5;
    let scale = if pred_len > max_step { max_step / pred_len } else { 1.0 };

    Some(StrokePoint {
        x: p2.x + raw_dx * scale,
        y: p2.y + raw_dy * scale,
        pressure: (p2.pressure * 0.92).max(0.14),
        t_s: p2.t_s + horizon,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_stroke_produces_higher_synthetic_pressure_than_fast_stroke() {
        let mut est_slow = VelocityPressureEstimator::new();
        let mut est_fast = VelocityPressureEstimator::new();
        let origin = StrokePoint { x: 0.0, y: 0.0, pressure: 0.5, t_s: 0.0 };
        let (p_slow, synth_s) = est_slow.resolve_pressure(None, Some(origin), 1.0, 0.0, 0.02);
        let (p_fast, synth_f) = est_fast.resolve_pressure(None, Some(origin), 30.0, 0.0, 0.02);
        assert!(synth_s && synth_f);
        assert!(p_slow > p_fast, "slow={p_slow} should exceed fast={p_fast}");
    }

    #[test]
    fn kinematic_prediction_advances_along_trajectory() {
        let pts = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.6, t_s: 0.000 },
            StrokePoint { x: 10.0, y: 0.0, pressure: 0.6, t_s: 0.007 },
            StrokePoint { x: 22.0, y: 0.0, pressure: 0.6, t_s: 0.014 },
        ];
        let pred = predict_next_frame(&pts, 1.0 / 144.0).unwrap();
        assert!(pred.x > 22.0 && pred.x < 48.0);
    }
}
