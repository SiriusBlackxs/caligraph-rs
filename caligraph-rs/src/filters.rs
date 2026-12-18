//! Zoom-invariant, isotropic 2D One Euro Filter (1€ Filter) for low-latency
//! jitter removal on stylus input with safe handling of bursty/non-monotonic
//! timestamps (e.g. coalesced XWayland/Wayland events).
//! Reference: Casiez, Roussel, Vogel (CHI 2012).

use std::f64::consts::PI;

const MIN_DT_LPF: f64 = 1e-4;
const MIN_DT_VEL: f64 = 1.0 / 480.0;
const MAX_DT_PAUSE: f64 = 0.2;
const MAX_SPEED_PX_S: f64 = 4000.0;

#[derive(Debug, Clone, Copy)]
pub struct LowPassFilter {
    y: Option<f64>,
    s: Option<f64>,
}

impl LowPassFilter {
    pub fn new() -> Self {
        Self { y: None, s: None }
    }

    pub fn reset(&mut self) {
        self.y = None;
        self.s = None;
    }

    pub fn filter(&mut self, value: f64, alpha: f64) -> f64 {
        if !value.is_finite() {
            return self.s.unwrap_or(0.0);
        }
        let a = alpha.clamp(0.0, 1.0);
        let result = match self.s {
            Some(prev) => a * value + (1.0 - a) * prev,
            None => value,
        };
        self.y = Some(value);
        self.s = Some(result);
        result
    }

    pub fn last_raw(&self) -> Option<f64> {
        self.y
    }

    pub fn last_filtered(&self) -> Option<f64> {
        self.s
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OneEuroFilter {
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
    x_filter: LowPassFilter,
    dx_filter: LowPassFilter,
    last_time_s: Option<f64>,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_filter: LowPassFilter::new(),
            dx_filter: LowPassFilter::new(),
            last_time_s: None,
        }
    }

    pub fn reset(&mut self) {
        self.x_filter.reset();
        self.dx_filter.reset();
        self.last_time_s = None;
    }

    #[inline]
    pub fn last_filtered(&self) -> Option<f64> {
        self.x_filter.last_filtered()
    }

    #[inline]
    fn alpha(cutoff: f64, dt: f64) -> f64 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        (1.0 / (1.0 + tau / dt.max(1e-6))).clamp(0.0, 1.0)
    }

    fn step_dt(&mut self, timestamp_s: f64) -> (f64, Option<f64>, bool) {
        if !timestamp_s.is_finite() {
            return (1.0 / 144.0, None, false);
        }
        match self.last_time_s {
            None => {
                self.last_time_s = Some(timestamp_s);
                (1.0 / 144.0, None, false)
            }
            Some(prev_t) if timestamp_s <= prev_t => (1.0 / 280.0, None, false),
            Some(prev_t) => {
                let raw_dt = timestamp_s - prev_t;
                self.last_time_s = Some(timestamp_s);
                if raw_dt > MAX_DT_PAUSE {
                    (MAX_DT_PAUSE, None, true)
                } else {
                    (
                        raw_dt.clamp(MIN_DT_LPF, MAX_DT_PAUSE),
                        Some(raw_dt.clamp(MIN_DT_VEL, MAX_DT_PAUSE)),
                        false,
                    )
                }
            }
        }
    }

    pub fn filter(&mut self, value: f64, timestamp_s: f64) -> f64 {
        if !value.is_finite() {
            return self.x_filter.last_filtered().unwrap_or(0.0);
        }
        let (dt_lpf, dt_vel, reset_deriv) = self.step_dt(timestamp_s);
        if reset_deriv {
            self.dx_filter.reset();
        }
        let d_value = match (self.x_filter.last_raw(), dt_vel) {
            (Some(prev), Some(dt_v)) => (value - prev) / dt_v,
            _ if reset_deriv => 0.0,
            _ => self.dx_filter.last_filtered().unwrap_or(0.0),
        };
        let ed_value = self.dx_filter.filter(d_value, Self::alpha(self.d_cutoff, dt_lpf));
        let cutoff = self.min_cutoff + self.beta * ed_value.abs();
        self.x_filter.filter(value, Self::alpha(cutoff, dt_lpf))
    }
}

/// Three-channel stylus filter using coupled isotropic 2D velocity for (x, y)
/// so curved strokes and diagonals experience no axis-dependent flattening.
#[derive(Debug, Clone)]
pub struct StylusOneEuroFilter {
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
    x_filter: LowPassFilter,
    y_filter: LowPassFilter,
    dx_filter: LowPassFilter,
    dy_filter: LowPassFilter,
    pub pressure: OneEuroFilter,
    last_time_s: Option<f64>,
}

impl StylusOneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff: 1.0,
            x_filter: LowPassFilter::new(),
            y_filter: LowPassFilter::new(),
            dx_filter: LowPassFilter::new(),
            dy_filter: LowPassFilter::new(),
            pressure: OneEuroFilter::new(2.0, 0.35, 1.0),
            last_time_s: None,
        }
    }

    #[allow(dead_code)]
    pub fn set_params(&mut self, min_cutoff: f64, beta: f64) {
        self.min_cutoff = min_cutoff.max(0.1);
        self.beta = beta.max(0.0);
    }

    pub fn reset(&mut self) {
        self.x_filter.reset();
        self.y_filter.reset();
        self.dx_filter.reset();
        self.dy_filter.reset();
        self.pressure.reset();
        self.last_time_s = None;
    }

    fn step_dt(&mut self, t_s: f64) -> (f64, Option<f64>, bool) {
        if !t_s.is_finite() {
            return (1.0 / 144.0, None, false);
        }
        match self.last_time_s {
            None => {
                self.last_time_s = Some(t_s);
                (1.0 / 144.0, None, false)
            }
            Some(prev_t) if t_s <= prev_t => (1.0 / 280.0, None, false),
            Some(prev_t) => {
                let raw_dt = t_s - prev_t;
                self.last_time_s = Some(t_s);
                if raw_dt > MAX_DT_PAUSE {
                    (MAX_DT_PAUSE, None, true)
                } else {
                    (
                        raw_dt.clamp(MIN_DT_LPF, MAX_DT_PAUSE),
                        Some(raw_dt.clamp(MIN_DT_VEL, MAX_DT_PAUSE)),
                        false,
                    )
                }
            }
        }
    }

    /// Filters a world-space sample using screen-space velocity invariance
    /// (`beta_world = beta * zoom`) so feel is identical across zoom levels.
    #[allow(dead_code)]
    pub fn filter_sample_with_zoom(
        &mut self,
        x: f64,
        y: f64,
        pressure: f64,
        t_s: f64,
        zoom: f32,
    ) -> (f64, f64, f64) {
        let safe_zoom = if zoom.is_finite() {
            (zoom as f64).max(0.05)
        } else {
            1.0
        };
        let fallback_p = self.pressure.last_filtered().unwrap_or(0.5).clamp(0.05, 1.0);
        if !x.is_finite() || !y.is_finite() {
            return (
                self.x_filter.last_filtered().unwrap_or(0.0),
                self.y_filter.last_filtered().unwrap_or(0.0),
                fallback_p,
            );
        }

        let (dt_lpf, dt_vel, reset_deriv) = self.step_dt(t_s);
        if reset_deriv {
            self.dx_filter.reset();
            self.dy_filter.reset();
        }

        let (dx, dy) = match (self.x_filter.last_raw(), self.y_filter.last_raw(), dt_vel) {
            (Some(px), Some(py), Some(dt_v)) => ((x - px) / dt_v, (y - py) / dt_v),
            _ if reset_deriv => (0.0, 0.0),
            _ => (
                self.dx_filter.last_filtered().unwrap_or(0.0),
                self.dy_filter.last_filtered().unwrap_or(0.0),
            ),
        };

        let d_alpha = OneEuroFilter::alpha(self.d_cutoff, dt_lpf);
        let edx = self.dx_filter.filter(dx, d_alpha);
        let edy = self.dy_filter.filter(dy, d_alpha);

        // Coupled 2D speed in screen px/s keeps circular arcs & diagonals isotropic.
        let speed_px = (edx.hypot(edy) * safe_zoom).min(MAX_SPEED_PX_S);
        let cutoff = (self.min_cutoff + self.beta * speed_px).max(1e-4);
        let pos_alpha = OneEuroFilter::alpha(cutoff, dt_lpf);

        let fx = self.x_filter.filter(x, pos_alpha);
        let fy = self.y_filter.filter(y, pos_alpha);
        let safe_p = if pressure.is_finite() {
            pressure.clamp(0.05, 1.0)
        } else {
            fallback_p
        };
        let fp = self.pressure.filter(safe_p, t_s).clamp(0.05, 1.0);
        (fx, fy, fp)
    }

    pub fn filter_sample(&mut self, x: f64, y: f64, pressure: f64, t_s: f64) -> (f64, f64, f64) {
        self.filter_sample_with_zoom(x, y, pressure, t_s, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_high_frequency_jitter_while_tracking_step() {
        let mut f = OneEuroFilter::new(1.2, 0.04, 1.0);
        let mut out = Vec::new();
        for i in 0..40 {
            let t = i as f64 / 144.0;
            let noisy = 100.0 + if i % 2 == 0 { 1.5 } else { -1.5 };
            out.push(f.filter(noisy, t));
        }
        let variance: f64 = out[10..].iter().map(|v| (v - 100.0).powi(2)).sum::<f64>() / 30.0;
        assert!(variance < 0.8, "jitter variance too high: {variance}");
    }

    #[test]
    fn isotropic_filter_is_zoom_invariant_and_rounder_than_1d_pair() {
        let mut f1 = StylusOneEuroFilter::new(1.3, 0.035);
        let mut f025 = StylusOneEuroFilter::new(1.3, 0.035);
        let mut f4 = StylusOneEuroFilter::new(1.3, 0.035);
        let mut ox = OneEuroFilter::new(1.3, 0.035, 1.0);
        let mut oy = OneEuroFilter::new(1.3, 0.035, 1.0);

        let mut old_r = Vec::new();
        let mut new_r = Vec::new();
        let mut max_zoom_err = 0.0_f64;

        for i in 0..120 {
            let t = i as f64 / 144.0;
            let ang = i as f64 * 0.16;
            let sx = 12.0 * ang.cos();
            let sy = 12.0 * ang.sin();

            let (x1, y1, _) = f1.filter_sample_with_zoom(sx, sy, 0.6, t, 1.0);
            let (x0, y0, _) = f025.filter_sample_with_zoom(sx / 0.25, sy / 0.25, 0.6, t, 0.25);
            let (x4, y4, _) = f4.filter_sample_with_zoom(sx / 4.0, sy / 4.0, 0.6, t, 4.0);
            max_zoom_err = max_zoom_err
                .max((x1 - x0 * 0.25).abs())
                .max((y1 - y0 * 0.25).abs())
                .max((x1 - x4 * 4.0).abs())
                .max((y1 - y4 * 4.0).abs());

            let rx = ox.filter(sx, t);
            let ry = oy.filter(sy, t);
            if i > 20 {
                old_r.push(rx.hypot(ry));
                new_r.push(x1.hypot(y1));
            }
        }

        let var_of = |vals: &[f64]| {
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64
        };
        assert!(max_zoom_err < 1e-9, "zoom error too high: {max_zoom_err}");
        assert!(
            var_of(&new_r) < var_of(&old_r),
            "isotropic filter should distort circles less"
        );
    }

    #[test]
    fn handles_duplicate_backward_and_non_finite_timestamps() {
        let mut f = StylusOneEuroFilter::new(1.3, 0.035);
        let (x0, y0, p0) = f.filter_sample_with_zoom(10.0, 20.0, 0.5, 1.0, 1.0);
        let (x1, y1, p1) = f.filter_sample_with_zoom(12.0, 21.0, 0.6, 1.0, 1.0);
        let (x2, y2, p2) = f.filter_sample_with_zoom(14.0, 22.0, f64::NAN, 0.9, 1.0);
        let (x3, y3, p3) = f.filter_sample_with_zoom(f64::NAN, 23.0, 0.7, 1.5, 1.0);
        for v in [x0, y0, p0, x1, y1, p1, x2, y2, p2, x3, y3, p3] {
            assert!(v.is_finite(), "non-finite output: {v}");
        }
        assert!(f.last_time_s.unwrap() >= 1.5);
    }
}
