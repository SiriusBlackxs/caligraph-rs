//! One Euro Filter (1€ Filter) for low-latency jitter removal on stylus input.
//! Reference: Casiez, Roussel, Vogel (CHI 2012).

use std::f64::consts::PI;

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
        let result = match self.s {
            Some(prev) => alpha * value + (1.0 - alpha) * prev,
            None => value,
        };
        self.y = Some(value);
        self.s = Some(result);
        result
    }

    pub fn last_raw(&self) -> Option<f64> {
        self.y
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
    fn alpha(cutoff: f64, dt: f64) -> f64 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-6))
    }

    pub fn filter(&mut self, value: f64, timestamp_s: f64) -> f64 {
        let dt = match self.last_time_s {
            Some(prev_t) if timestamp_s > prev_t => (timestamp_s - prev_t).clamp(1e-4, 0.2),
            _ => 1.0 / 144.0,
        };
        self.last_time_s = Some(timestamp_s);

        let d_value = match self.x_filter.last_raw() {
            Some(prev) => (value - prev) / dt,
            None => 0.0,
        };
        let ed_value = self.dx_filter.filter(d_value, Self::alpha(self.d_cutoff, dt));
        let cutoff = self.min_cutoff + self.beta * ed_value.abs();
        self.x_filter.filter(value, Self::alpha(cutoff, dt))
    }
}

/// Three-channel stylus filter (x, y, pressure).
#[derive(Debug, Clone)]
pub struct StylusOneEuroFilter {
    pub x: OneEuroFilter,
    pub y: OneEuroFilter,
    pub pressure: OneEuroFilter,
}

impl StylusOneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64) -> Self {
        Self {
            x: OneEuroFilter::new(min_cutoff, beta, 1.0),
            y: OneEuroFilter::new(min_cutoff, beta, 1.0),
            pressure: OneEuroFilter::new(1.5, 0.02, 1.0),
        }
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.y.reset();
        self.pressure.reset();
    }

    pub fn filter_sample(&mut self, x: f64, y: f64, pressure: f64, t_s: f64) -> (f64, f64, f64) {
        (
            self.x.filter(x, t_s),
            self.y.filter(y, t_s),
            self.pressure.filter(pressure, t_s).clamp(0.05, 1.0),
        )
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
}
