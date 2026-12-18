//! Kinematic 1-frame stroke prediction with smooth corner damping, monotonic
//! timestamp helpers, and zoom-/rate-invariant velocity-based pressure fallback
//! for Linux Wayland/XWayland sessions that omit zwp_tablet_v2 pressure.

const MIN_DT_S: f64 = 1.0 / 480.0;
const MAX_DT_S: f64 = 0.15;
const PAUSE_RESET_DT_S: f64 = 0.25;
const BURST_MIN_DT_S: f64 = 0.001;
const MIN_MONOTONIC_STEP_S: f64 = 0.0005;

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct StrokePoint {
    pub x: f64,
    pub y: f64,
    /// Normalized pen pressure in [0.05, 1.0].
    pub pressure: f32,
    /// Timestamp in seconds relative to stroke/app start.
    pub t_s: f64,
}

/// Ensures sample timestamps advance monotonically without jumping far ahead
/// when Wayland/XWayland delivers coalesced events within the same frame.
#[allow(dead_code)]
#[inline]
pub fn ensure_monotonic_time(prev_t: f64, candidate_t: f64) -> f64 {
    if !prev_t.is_finite() {
        return if candidate_t.is_finite() {
            candidate_t
        } else {
            0.0
        };
    }
    if !candidate_t.is_finite() || candidate_t <= prev_t {
        prev_t + MIN_MONOTONIC_STEP_S
    } else {
        candidate_t
    }
}

#[derive(Debug, Clone)]
pub struct VelocityPressureEstimator {
    /// Reference speed (screen pixels / sec) at which stroke thins down.
    pub v_ref: f64,
    pub min_pressure: f32,
    pub max_pressure: f32,
    smoothed_pressure: f32,
    smoothed_speed: f64,
    saw_native_pressure: bool,
    initialized: bool,
}

impl VelocityPressureEstimator {
    pub fn new() -> Self {
        Self {
            v_ref: 680.0,
            min_pressure: 0.22,
            max_pressure: 0.92,
            smoothed_pressure: 0.62,
            smoothed_speed: 0.0,
            saw_native_pressure: false,
            initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.smoothed_pressure = 0.62;
        self.smoothed_speed = 0.0;
        self.saw_native_pressure = false;
        self.initialized = false;
    }

    /// Computes pressure from native stylus input when available and non-flat
    /// (locking in for the rest of the stroke even when crossing 0.5), otherwise
    /// synthesizes calligraphic pressure from screen-space speed using a
    /// report-rate-invariant exponential filter.
    #[allow(dead_code)]
    pub fn resolve_pressure_with_zoom(
        &mut self,
        native_pressure: Option<f32>,
        prev: Option<StrokePoint>,
        x: f64,
        y: f64,
        t_s: f64,
        zoom: f32,
    ) -> (f32, bool) {
        let safe_zoom = if zoom.is_finite() {
            (zoom as f64).max(0.05)
        } else {
            1.0
        };

        if let Some(p) = native_pressure {
            if p.is_finite() && p > 0.001 {
                let is_flat_half = (p - 0.5).abs() <= 0.0005;
                if !is_flat_half || self.saw_native_pressure {
                    self.saw_native_pressure = true;
                    let clamped = p.clamp(0.08, 1.0);
                    self.smoothed_pressure = clamped;
                    self.initialized = true;
                    return (clamped, false);
                }
            }
        }

        let (speed_px, dt) = match prev {
            Some(p0)
                if x.is_finite()
                    && y.is_finite()
                    && p0.x.is_finite()
                    && p0.y.is_finite()
                    && t_s.is_finite()
                    && p0.t_s.is_finite() =>
            {
                let raw_dt = t_s - p0.t_s;
                if raw_dt > PAUSE_RESET_DT_S {
                    (0.0, 0.02)
                } else if raw_dt < BURST_MIN_DT_S {
                    // Hold previous smoothed speed on sub-ms coalesced nudges.
                    (self.smoothed_speed, MIN_DT_S)
                } else {
                    let clamped_dt = raw_dt.clamp(MIN_DT_S, MAX_DT_S);
                    let dist_px = (x - p0.x).hypot(y - p0.y) * safe_zoom;
                    ((dist_px / clamped_dt).min(4000.0), clamped_dt)
                }
            }
            _ => (0.0, 1.0 / 144.0),
        };

        if !self.initialized {
            self.smoothed_speed = speed_px;
            self.initialized = true;
        } else {
            // Faster response when accelerating, gentler recovery on brief stops.
            let tau = if speed_px > self.smoothed_speed {
                0.018
            } else {
                0.032
            };
            let alpha = (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0);
            self.smoothed_speed += (speed_px - self.smoothed_speed) * alpha;
        }

        let v_ref = self.v_ref.max(40.0);
        let ratio = (self.smoothed_speed / v_ref).clamp(0.0, 3.0);
        let curve = (-1.45 * ratio.powf(1.15)).exp() as f32;
        let raw_p = self.min_pressure + (self.max_pressure - self.min_pressure) * curve;

        let p_alpha = (1.0 - (-dt / 0.016).exp()).clamp(0.0, 1.0) as f32;
        self.smoothed_pressure += (raw_p - self.smoothed_pressure) * p_alpha;
        (
            self.smoothed_pressure
                .clamp(self.min_pressure, self.max_pressure),
            true,
        )
    }

    pub fn resolve_pressure(
        &mut self,
        native_pressure: Option<f32>,
        prev: Option<StrokePoint>,
        x: f64,
        y: f64,
        t_s: f64,
    ) -> (f32, bool) {
        self.resolve_pressure_with_zoom(native_pressure, prev, x, y, t_s, 1.0)
    }
}

/// Predicts a short 1-frame lookahead point in world space using screen-space
/// zoom scaling and smooth turn damping so tight letters do not whip or pop.
#[allow(dead_code)]
pub fn predict_next_frame_with_zoom(
    points: &[StrokePoint],
    frame_dt_s: f64,
    zoom: f32,
) -> Option<StrokePoint> {
    let n = points.len();
    if n < 2 || !frame_dt_s.is_finite() {
        return None;
    }
    let safe_zoom = if zoom.is_finite() {
        (zoom as f64).max(0.05)
    } else {
        1.0
    };

    let p2 = points[n - 1];
    let p1 = points[n - 2];
    if !p2.x.is_finite()
        || !p2.y.is_finite()
        || !p2.t_s.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !p1.t_s.is_finite()
    {
        return None;
    }

    let dt12 = p2.t_s - p1.t_s;
    if !(BURST_MIN_DT_S..=0.06).contains(&dt12) {
        return None;
    }

    let seg_dx = p2.x - p1.x;
    let seg_dy = p2.y - p1.y;
    let seg_len = seg_dx.hypot(seg_dy);
    if seg_len * safe_zoom < 1.2 {
        return None;
    }

    let mut vx = seg_dx / dt12;
    let mut vy = seg_dy / dt12;
    let mut turn_gain = 1.0_f64;

    if n >= 3 {
        let p0 = points[n - 3];
        if p0.x.is_finite() && p0.y.is_finite() && p0.t_s.is_finite() {
            let prev_dx = p1.x - p0.x;
            let prev_dy = p1.y - p0.y;
            let prev_len = prev_dx.hypot(prev_dy);
            if prev_len * safe_zoom > 0.4 {
                let cos_turn = ((prev_dx * seg_dx + prev_dy * seg_dy) / (prev_len * seg_len))
                    .clamp(-1.0, 1.0);
                // Smoothly retract prediction into tight corners instead of snapping off.
                if cos_turn <= 0.55 {
                    return None;
                }
                let u = ((cos_turn - 0.55) / (0.96 - 0.55)).clamp(0.0, 1.0);
                turn_gain = u * u * (3.0 - 2.0 * u);

                let dt01 = p1.t_s - p0.t_s;
                if (BURST_MIN_DT_S..=0.06).contains(&dt01) && cos_turn > 0.75 {
                    let vx0 = prev_dx / dt01;
                    let vy0 = prev_dy / dt01;
                    let avg_vx = 0.72 * vx + 0.28 * vx0;
                    let avg_vy = 0.72 * vy + 0.28 * vy0;
                    let v_mag = avg_vx.hypot(avg_vy);
                    let tx = seg_dx / seg_len;
                    let ty = seg_dy / seg_len;
                    vx = 0.8 * tx * v_mag + 0.2 * avg_vx;
                    vy = 0.8 * ty * v_mag + 0.2 * avg_vy;
                }
            }
        }
    }

    let horizon = frame_dt_s.clamp(0.002, 0.009);
    let mut raw_dx = vx * horizon * turn_gain;
    let mut raw_dy = vy * horizon * turn_gain;
    let pred_len_px = raw_dx.hypot(raw_dy) * safe_zoom;
    if pred_len_px < 0.05 {
        return None;
    }

    let max_step_px = 6.5;
    if pred_len_px > max_step_px {
        let scale = max_step_px / pred_len_px;
        raw_dx *= scale;
        raw_dy *= scale;
    }

    let base_p = if p2.pressure.is_finite() {
        p2.pressure
    } else {
        0.5
    };
    Some(StrokePoint {
        x: p2.x + raw_dx,
        y: p2.y + raw_dy,
        pressure: (base_p * 0.92).clamp(0.14, 1.0),
        t_s: p2.t_s + horizon,
    })
}

pub fn predict_next_frame(points: &[StrokePoint], frame_dt_s: f64) -> Option<StrokePoint> {
    predict_next_frame_with_zoom(points, frame_dt_s, 1.0)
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
    fn synthetic_pressure_is_zoom_and_rate_invariant() {
        let mut e1 = VelocityPressureEstimator::new();
        let mut e025 = VelocityPressureEstimator::new();
        let o = StrokePoint { x: 0.0, y: 0.0, pressure: 0.5, t_s: 0.0 };
        let (p1, _) = e1.resolve_pressure_with_zoom(None, Some(o), 10.0, 0.0, 0.016, 1.0);
        let (p025, _) = e025.resolve_pressure_with_zoom(None, Some(o), 40.0, 0.0, 0.016, 0.25);
        assert!((p1 - p025).abs() < 1e-5, "p1={p1} p025={p025}");

        let run_rate = |hz: usize| {
            let mut est = VelocityPressureEstimator::new();
            let mut prev = StrokePoint { x: 0.0, y: 0.0, pressure: 0.62, t_s: 0.0 };
            let dt = 1.0 / hz as f64;
            let mut p = 0.0;
            for i in 1..=(hz / 10) {
                let t = i as f64 * dt;
                let x = 500.0 * t;
                p = est.resolve_pressure_with_zoom(None, Some(prev), x, 0.0, t, 1.0).0;
                prev = StrokePoint { x, y: 0.0, pressure: p, t_s: t };
            }
            p
        };
        let p60 = run_rate(60);
        let p240 = run_rate(240);
        assert!((p60 - p240).abs() < 0.02, "p60={p60} p240={p240}");
    }

    #[test]
    fn native_pressure_locks_across_midpoint_without_popping() {
        let mut est = VelocityPressureEstimator::new();
        let (p0, s0) = est.resolve_pressure(Some(0.32), None, 0.0, 0.0, 0.0);
        let (p1, s1) = est.resolve_pressure(Some(0.5), None, 10.0, 0.0, 0.01);
        assert!(!s0 && !s1);
        assert!((p0 - 0.32).abs() < 1e-6);
        assert!((p1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn kinematic_prediction_advances_and_damps_on_corners() {
        let straight = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.6, t_s: 0.000 },
            StrokePoint { x: 10.0, y: 0.0, pressure: 0.6, t_s: 0.007 },
            StrokePoint { x: 22.0, y: 0.0, pressure: 0.6, t_s: 0.014 },
        ];
        let pred = predict_next_frame(&straight, 1.0 / 144.0).unwrap();
        assert!(pred.x > 22.0 && pred.x < 48.0);

        let angle = 45.0_f64.to_radians();
        let gentle_turn = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.6, t_s: 0.000 },
            StrokePoint { x: 10.0, y: 0.0, pressure: 0.6, t_s: 0.007 },
            StrokePoint {
                x: 10.0 + 10.0 * angle.cos(),
                y: 10.0 * angle.sin(),
                pressure: 0.6,
                t_s: 0.014,
            },
        ];
        let turn_pred = predict_next_frame(&gentle_turn, 1.0 / 144.0).unwrap();
        let straight_step = (pred.x - 22.0).hypot(pred.y);
        let turn_step = (turn_pred.x - gentle_turn[2].x).hypot(turn_pred.y - gentle_turn[2].y);
        assert!(turn_step < straight_step, "turn={turn_step} should damp vs {straight_step}");

        let sharp_turn = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.6, t_s: 0.000 },
            StrokePoint { x: 10.0, y: 0.0, pressure: 0.6, t_s: 0.007 },
            StrokePoint { x: 10.0, y: 10.0, pressure: 0.6, t_s: 0.014 },
        ];
        assert!(predict_next_frame(&sharp_turn, 1.0 / 144.0).is_none());
    }

    #[test]
    fn ensures_monotonic_timestamps_and_handles_nan() {
        assert!(ensure_monotonic_time(1.0, 1.0) > 1.0);
        assert!(ensure_monotonic_time(1.0, 0.5) > 1.0);
        assert!(ensure_monotonic_time(1.0, f64::NAN) > 1.0);
        assert_eq!(ensure_monotonic_time(1.0, 1.01), 1.01);

        let mut est = VelocityPressureEstimator::new();
        let origin = StrokePoint { x: 0.0, y: 0.0, pressure: 0.5, t_s: 0.0 };
        let (p, synth) = est.resolve_pressure(Some(f32::NAN), Some(origin), f64::NAN, 0.0, f64::NAN);
        assert!(synth && p.is_finite());
    }
}
