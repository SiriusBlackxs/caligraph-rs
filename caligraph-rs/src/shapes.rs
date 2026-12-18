//! Geometric shape generators (Line, Arrow, Rectangle, Ellipse) and polyline hit-testing
//! for Xournal++-inspired drawing & eraser tools.

use crate::prediction::StrokePoint;

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn push_segment(
    out: &mut Vec<StrokePoint>,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    pressure: f32,
    t_s: f64,
    skip_first: bool,
) {
    let dist = (x1 - x0).hypot(y1 - y0);
    let steps = ((dist / 12.0).ceil() as usize).clamp(2, 48);
    let start_idx = usize::from(skip_first);
    for i in start_idx..=steps {
        let t = i as f64 / steps as f64;
        out.push(StrokePoint {
            x: lerp(x0, x1, t),
            y: lerp(y0, y1, t),
            pressure,
            t_s,
        });
    }
}

pub fn build_line_points(x0: f64, y0: f64, x1: f64, y1: f64, t_s: f64) -> Vec<StrokePoint> {
    let mut out = Vec::new();
    push_segment(&mut out, x0, y0, x1, y1, 0.58, t_s, false);
    out
}

pub fn build_arrow_points(x0: f64, y0: f64, x1: f64, y1: f64, t_s: f64) -> Vec<StrokePoint> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = dx.hypot(dy);
    if len < 4.0 {
        return build_line_points(x0, y0, x1, y1, t_s);
    }

    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;

    let head_len = (len * 0.24).clamp(12.0, 26.0);
    let half_w = head_len * 0.42;
    let base_x = x1 - ux * head_len * 0.85;
    let base_y = y1 - uy * head_len * 0.85;

    let left_x = x1 - ux * head_len + nx * half_w;
    let left_y = y1 - uy * head_len + ny * half_w;
    let right_x = x1 - ux * head_len - nx * half_w;
    let right_y = y1 - uy * head_len - ny * half_w;

    let mut out = Vec::new();
    push_segment(&mut out, x0, y0, base_x, base_y, 0.58, t_s, false);
    push_segment(&mut out, base_x, base_y, left_x, left_y, 0.56, t_s, true);
    push_segment(&mut out, left_x, left_y, x1, y1, 0.60, t_s, true);
    push_segment(&mut out, x1, y1, right_x, right_y, 0.58, t_s, true);
    push_segment(&mut out, right_x, right_y, base_x, base_y, 0.56, t_s, true);
    out
}

pub fn build_rect_points(x0: f64, y0: f64, x1: f64, y1: f64, t_s: f64) -> Vec<StrokePoint> {
    let min_x = x0.min(x1);
    let max_x = x0.max(x1);
    let min_y = y0.min(y1);
    let max_y = y0.max(y1);
    let corners = [
        (min_x, min_y),
        (max_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
        (min_x, min_y),
    ];

    let mut out = Vec::new();
    for (idx, w) in corners.windows(2).enumerate() {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let seg_len = (bx - ax).hypot(by - ay);
        if seg_len > 6.0 {
            let ux = (bx - ax) / seg_len;
            let uy = (by - ay) / seg_len;
            let anchor = (seg_len * 0.12).min(2.5);
            if idx == 0 {
                out.push(StrokePoint {
                    x: ax,
                    y: ay,
                    pressure: 0.58,
                    t_s,
                });
            }
            out.push(StrokePoint {
                x: ax + ux * anchor,
                y: ay + uy * anchor,
                pressure: 0.58,
                t_s,
            });
            push_segment(
                &mut out,
                ax + ux * anchor,
                ay + uy * anchor,
                bx - ux * anchor,
                by - uy * anchor,
                0.58,
                t_s,
                true,
            );
            out.push(StrokePoint {
                x: bx,
                y: by,
                pressure: 0.58,
                t_s,
            });
        } else {
            push_segment(&mut out, ax, ay, bx, by, 0.58, t_s, idx > 0);
        }
    }
    out
}

pub fn build_ellipse_points(x0: f64, y0: f64, x1: f64, y1: f64, t_s: f64) -> Vec<StrokePoint> {
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let rx = ((x1 - x0) * 0.5).abs().max(2.0);
    let ry = ((y1 - y0) * 0.5).abs().max(2.0);
    let segments = 56_usize;
    let mut out = Vec::with_capacity(segments + 2);
    for i in 0..=segments {
        let theta = (i as f64 / segments as f64) * std::f64::consts::TAU;
        out.push(StrokePoint {
            x: cx + rx * theta.cos(),
            y: cy + ry * theta.sin(),
            pressure: 0.58,
            t_s,
        });
    }
    // Slight closure overlap so ribbon caps blend cleanly
    let overlap = 0.04_f64;
    out.push(StrokePoint {
        x: cx + rx * overlap.cos(),
        y: cy + ry * overlap.sin(),
        pressure: 0.58,
        t_s,
    });
    out
}

pub fn hit_test_stroke(points: &[StrokePoint], wx: f64, wy: f64, threshold: f64) -> bool {
    if points.is_empty() {
        return false;
    }
    if points.len() == 1 {
        return (points[0].x - wx).hypot(points[0].y - wy) <= threshold;
    }

    let thresh_sq = threshold * threshold;
    for w in points.windows(2) {
        let ax = w[0].x;
        let ay = w[0].y;
        let bx = w[1].x;
        let by = w[1].y;
        let dx = bx - ax;
        let dy = by - ay;
        let len_sq = dx * dx + dy * dy;
        let t = if len_sq > 1e-9 {
            (((wx - ax) * dx + (wy - ay) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + t * dx;
        let py = ay + t * dy;
        let dist_sq = (wx - px) * (wx - px) + (wy - py) * (wy - py);
        if dist_sq <= thresh_sq {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_shapes_and_hit_tests_correctly() {
        let arrow = build_arrow_points(0.0, 0.0, 120.0, 0.0, 0.0);
        assert!(arrow.len() >= 10);
        assert!(hit_test_stroke(&arrow, 60.0, 2.0, 6.0));
        assert!(!hit_test_stroke(&arrow, 60.0, 45.0, 6.0));

        let rect = build_rect_points(10.0, 10.0, 90.0, 70.0, 0.0);
        assert!(hit_test_stroke(&rect, 50.0, 10.0, 4.0));
        assert!(!hit_test_stroke(&rect, 50.0, 40.0, 4.0));

        let ellipse = build_ellipse_points(0.0, 0.0, 100.0, 100.0, 0.0);
        assert!(hit_test_stroke(&ellipse, 100.0, 50.0, 4.0));
        assert!(!hit_test_stroke(&ellipse, 50.0, 50.0, 4.0));
    }
}
