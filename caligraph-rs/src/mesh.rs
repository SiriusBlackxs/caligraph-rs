//! GPU triangulated variable-width ribbon mesh generator with native sub-pixel
//! edge anti-aliasing, screen-space deduplication, outer round joins, and
//! tangent-aligned semicircular end-caps.

use crate::prediction::StrokePoint;
use epaint::{Color32, Mesh, Pos2, Vertex, WHITE_UV};
use std::f32::consts::{PI, TAU};

const AA_FRINGE_PX: f32 = 1.05;
const MIN_SCREEN_STEP_PX: f32 = 0.35;
const MIN_COVERAGE_HW_PX: f32 = 0.55;
const MITER_DOT_THRESHOLD: f32 = 0.70;
const HAIRPIN_DOT_THRESHOLD: f32 = -0.92;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RibbonVertex {
    pub pos: [f32; 2],
    pub color: [u8; 4],
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct RibbonGeometry {
    pub vertices: Vec<RibbonVertex>,
    pub indices: Vec<u32>,
}

#[inline]
fn scale_premultiplied(color: Color32, factor: f32) -> Color32 {
    let f = factor.clamp(0.0, 1.0);
    let [r, g, b, a] = color.to_array();
    Color32::from_rgba_premultiplied(
        (r as f32 * f).round() as u8,
        (g as f32 * f).round() as u8,
        (b as f32 * f).round() as u8,
        (a as f32 * f).round() as u8,
    )
}

#[inline]
fn width_profile(raw_half_w: f32, color: Color32) -> (f32, f32, Color32) {
    let hw = raw_half_w.max(0.05);
    let coverage = (hw / MIN_COVERAGE_HW_PX).clamp(0.18, 1.0);
    let eff_hw = hw.max(MIN_COVERAGE_HW_PX);
    let inner_hw = (eff_hw - 0.5 * AA_FRINGE_PX).max(0.0);
    let outer_hw = inner_hw + AA_FRINGE_PX;
    (inner_hw, outer_hw, scale_premultiplied(color, coverage))
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

#[inline]
fn push_quad(mesh: &mut Mesh, a: u32, b: u32, c: u32, d: u32) {
    mesh.indices.extend_from_slice(&[a, b, c, b, d, c]);
}

#[inline]
fn emit_station(
    mesh: &mut Mesh,
    pos: Pos2,
    nx: f32,
    ny: f32,
    inner_hw: f32,
    outer_hw: f32,
    core_color: Color32,
) -> u32 {
    let transparent = Color32::from_rgba_premultiplied(0, 0, 0, 0);
    let base = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex {
        pos: Pos2::new(pos.x + nx * outer_hw, pos.y + ny * outer_hw),
        uv: WHITE_UV,
        color: transparent,
    });
    mesh.vertices.push(Vertex {
        pos: Pos2::new(pos.x + nx * inner_hw, pos.y + ny * inner_hw),
        uv: WHITE_UV,
        color: core_color,
    });
    mesh.vertices.push(Vertex {
        pos: Pos2::new(pos.x - nx * inner_hw, pos.y - ny * inner_hw),
        uv: WHITE_UV,
        color: core_color,
    });
    mesh.vertices.push(Vertex {
        pos: Pos2::new(pos.x - nx * outer_hw, pos.y - ny * outer_hw),
        uv: WHITE_UV,
        color: transparent,
    });
    base
}

#[inline]
fn connect_stations(mesh: &mut Mesh, a: u32, b: u32) {
    push_quad(mesh, a, a + 1, b, b + 1);
    push_quad(mesh, a + 1, a + 2, b + 1, b + 2);
    push_quad(mesh, a + 2, a + 3, b + 2, b + 3);
}

fn emit_aa_fan(
    mesh: &mut Mesh,
    center: Pos2,
    inner_r: f32,
    outer_r: f32,
    core_color: Color32,
    start_angle: f32,
    delta_angle: f32,
    steps: usize,
) {
    let steps = steps.max(1);
    let transparent = Color32::from_rgba_premultiplied(0, 0, 0, 0);
    let c_idx = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex {
        pos: center,
        uv: WHITE_UV,
        color: core_color,
    });
    let ring_start = mesh.vertices.len() as u32;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let ang = start_angle + delta_angle * t;
        let (sa, ca) = ang.sin_cos();
        mesh.vertices.push(Vertex {
            pos: Pos2::new(center.x + ca * inner_r, center.y + sa * inner_r),
            uv: WHITE_UV,
            color: core_color,
        });
        mesh.vertices.push(Vertex {
            pos: Pos2::new(center.x + ca * outer_r, center.y + sa * outer_r),
            uv: WHITE_UV,
            color: transparent,
        });
    }
    for s in 0..steps as u32 {
        let i0 = ring_start + s * 2;
        let o0 = i0 + 1;
        let i1 = i0 + 2;
        let o1 = i0 + 3;
        mesh.indices.extend_from_slice(&[c_idx, i0, i1]);
        push_quad(mesh, i0, o0, i1, o1);
    }
}

/// Builds an anti-aliased, variable-width triangulated ribbon from world-space
/// stroke points transformed into screen space (`to_screen`).
pub fn build_ribbon_mesh(
    points: &[StrokePoint],
    base_width: f32,
    color: Color32,
    zoom: f32,
    to_screen: impl Fn(f64, f64) -> Pos2,
) -> Mesh {
    let mut mesh = Mesh::default();
    if points.is_empty() || color.a() == 0 {
        return mesh;
    }

    let safe_zoom = if zoom.is_finite() { zoom.max(0.05) } else { 1.0 };
    let safe_base_w = if base_width.is_finite() {
        base_width.max(0.1)
    } else {
        1.0
    };

    // Deduplicate in screen space so zoomed-out maps stay fast and zoomed-in
    // curves preserve full precision; always retain the final endpoint.
    let mut screen: Vec<(Pos2, f32)> = Vec::with_capacity(points.len());
    for (idx, &p) in points.iter().enumerate() {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let sp = to_screen(p.x, p.y);
        if !sp.x.is_finite() || !sp.y.is_finite() {
            continue;
        }
        let pr = if p.pressure.is_finite() {
            p.pressure.clamp(0.05, 1.0)
        } else {
            0.5
        };
        if let Some(&(prev_pos, _)) = screen.last() {
            let d = (sp.x - prev_pos.x).hypot(sp.y - prev_pos.y);
            let is_last = idx + 1 == points.len();
            if d < MIN_SCREEN_STEP_PX && !is_last {
                continue;
            }
            if d < 0.05 && is_last {
                continue;
            }
        }
        screen.push((sp, pr));
    }

    if screen.is_empty() {
        return mesh;
    }

    if screen.len() == 1 {
        let (pos, pr) = screen[0];
        let (inner_r, outer_r, core_color) =
            width_profile(safe_base_w * pr * 0.5 * safe_zoom, color);
        emit_aa_fan(&mut mesh, pos, inner_r, outer_r, core_color, 0.0, TAU, 12);
        return mesh;
    }

    let n = screen.len();
    let mut seg_t: Vec<(f32, f32)> = Vec::with_capacity(n - 1);
    let mut seg_n: Vec<(f32, f32)> = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let dx = screen[i + 1].0.x - screen[i].0.x;
        let dy = screen[i + 1].0.y - screen[i].0.y;
        let len = dx.hypot(dy).max(1e-5);
        let tx = dx / len;
        let ty = dy / len;
        seg_t.push((tx, ty));
        seg_n.push((-ty, tx));
    }

    // Reserve roughly expected geometry to minimize reallocations.
    mesh.vertices.reserve(n * 4 + 32);
    mesh.indices.reserve(n * 18 + 64);

    // Start semicircular end-cap aligned behind segment 0.
    let (p0, pr0) = screen[0];
    let (in0, out0, cov0) = width_profile(safe_base_w * pr0 * 0.5 * safe_zoom, color);
    let a_start = seg_n[0].1.atan2(seg_n[0].0);
    let a_back = (-seg_t[0].1).atan2(-seg_t[0].0);
    let d_back = wrap_angle(a_back - a_start);
    emit_aa_fan(&mut mesh, p0, in0, out0, cov0, a_start, d_back * 2.0, 6);

    let mut prev_station = emit_station(&mut mesh, p0, seg_n[0].0, seg_n[0].1, in0, out0, cov0);

    for i in 1..(n - 1) {
        let (pi, pri) = screen[i];
        let (ini, outi, covi) = width_profile(safe_base_w * pri * 0.5 * safe_zoom, color);
        let (t0x, t0y) = seg_t[i - 1];
        let (t1x, t1y) = seg_t[i];
        let (n0x, n0y) = seg_n[i - 1];
        let (n1x, n1y) = seg_n[i];

        let dot = t0x * t1x + t0y * t1y;
        let cross = t0x * t1y - t0y * t1x;

        if dot >= MITER_DOT_THRESHOLD {
            let mut mx = n0x + n1x;
            let mut my = n0y + n1y;
            let ml = mx.hypot(my);
            if ml > 1e-4 {
                mx /= ml;
                my /= ml;
                let cos_half = (mx * n0x + my * n0y).max(0.55);
                let miter_scale = (1.0 / cos_half).min(1.38);
                let st = emit_station(
                    &mut mesh,
                    pi,
                    mx * miter_scale,
                    my * miter_scale,
                    ini,
                    outi,
                    covi,
                );
                connect_stations(&mut mesh, prev_station, st);
                prev_station = st;
                continue;
            }
        }

        // Sharp corner or hairpin: terminate incoming quad strip cleanly, add an
        // outer anti-aliased round join fan, and restart cleanly along seg i.
        let end_in = emit_station(&mut mesh, pi, n0x, n0y, ini, outi, covi);
        connect_stations(&mut mesh, prev_station, end_in);

        if dot < HAIRPIN_DOT_THRESHOLD {
            let a0 = n0y.atan2(n0x);
            let at = t0y.atan2(t0x);
            let dt = wrap_angle(at - a0);
            emit_aa_fan(&mut mesh, pi, ini, outi, covi, a0, dt * 2.0, 8);
        } else {
            let side = if cross > 0.0 { -1.0 } else { 1.0 };
            let a0 = (side * n0y).atan2(side * n0x);
            let a1 = (side * n1y).atan2(side * n1x);
            let da = wrap_angle(a1 - a0);
            let steps = ((da.abs() / 0.45).ceil() as usize).clamp(3, 8);
            emit_aa_fan(&mut mesh, pi, ini, outi, covi, a0, da, steps);
        }

        prev_station = emit_station(&mut mesh, pi, n1x, n1y, ini, outi, covi);
    }

    // Final segment and tangent-aligned semicircular end-cap.
    let (pn, prn) = screen[n - 1];
    let (inn, outn, covn) = width_profile(safe_base_w * prn * 0.5 * safe_zoom, color);
    let last_n = seg_n[n - 2];
    let last_t = seg_t[n - 2];
    let st_end = emit_station(&mut mesh, pn, last_n.0, last_n.1, inn, outn, covn);
    connect_stations(&mut mesh, prev_station, st_end);

    let a_end = last_n.1.atan2(last_n.0);
    let a_fwd = last_t.1.atan2(last_t.0);
    let d_fwd = wrap_angle(a_fwd - a_end);
    emit_aa_fan(&mut mesh, pn, inn, outn, covn, a_end, d_fwd * 2.0, 6);

    mesh
}

/// Builds a constant-width translucent highlighter band with uniform width,
/// flat square ends, and no overlapping join discs so overlaps do not darken.
pub fn build_highlighter_mesh(
    points: &[StrokePoint],
    width: f32,
    color: Color32,
    zoom: f32,
    to_screen: impl Fn(f64, f64) -> Pos2,
) -> Mesh {
    let mut mesh = Mesh::default();
    let mut deduped: Vec<StrokePoint> = Vec::with_capacity(points.len());
    for &p in points {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        if let Some(prev) = deduped.last() {
            if ((p.x - prev.x).powi(2) + (p.y - prev.y).powi(2)).sqrt() < 0.25 {
                continue;
            }
        }
        deduped.push(p);
    }
    if deduped.is_empty() {
        return mesh;
    }
    let half_w = (width * 0.5 * zoom).max(1.0);
    if deduped.len() == 1 {
        let center = to_screen(deduped[0].x, deduped[0].y);
        append_disc(&mut mesh, center, half_w, color, 12);
        return mesh;
    }

    let screen: Vec<Pos2> = deduped.iter().map(|p| to_screen(p.x, p.y)).collect();
    let n = screen.len();
    let base_idx = mesh.vertices.len() as u32;

    for i in 0..n {
        let mut tangent = if i == 0 {
            (screen[1].x - screen[0].x, screen[1].y - screen[0].y)
        } else if i == n - 1 {
            (screen[n - 1].x - screen[n - 2].x, screen[n - 1].y - screen[n - 2].y)
        } else {
            let bx = screen[i].x - screen[i - 1].x;
            let by = screen[i].y - screen[i - 1].y;
            let bl = (bx * bx + by * by).sqrt().max(1e-4);
            let fx = screen[i + 1].x - screen[i].x;
            let fy = screen[i + 1].y - screen[i].y;
            let fl = (fx * fx + fy * fy).sqrt().max(1e-4);
            (bx / bl + fx / fl, by / bl + fy / fl)
        };
        let len = (tangent.0 * tangent.0 + tangent.1 * tangent.1).sqrt().max(1e-4);
        tangent.0 /= len;
        tangent.1 /= len;
        let nx = -tangent.1;
        let ny = tangent.0;

        let mut p = screen[i];
        if i == 0 {
            p.x -= tangent.0 * half_w;
            p.y -= tangent.1 * half_w;
        } else if i == n - 1 {
            p.x += tangent.0 * half_w;
            p.y += tangent.1 * half_w;
        }

        mesh.vertices.push(Vertex {
            pos: Pos2::new(p.x + nx * half_w, p.y + ny * half_w),
            uv: WHITE_UV,
            color,
        });
        mesh.vertices.push(Vertex {
            pos: Pos2::new(p.x - nx * half_w, p.y - ny * half_w),
            uv: WHITE_UV,
            color,
        });
        if i > 0 {
            let v = base_idx + (i as u32 - 1) * 2;
            mesh.indices
                .extend_from_slice(&[v, v + 1, v + 2, v + 1, v + 3, v + 2]);
        }
    }
    mesh
}

fn append_disc(mesh: &mut Mesh, center: Pos2, radius: f32, color: Color32, segments: usize) {
    let center_idx = mesh.vertices.len() as u32;
    mesh.vertices.push(Vertex {
        pos: center,
        uv: WHITE_UV,
        color,
    });
    for s in 0..=segments {
        let angle = (s as f32 / segments as f32) * TAU;
        let p = Pos2::new(center.x + radius * angle.cos(), center.y + radius * angle.sin());
        mesh.vertices.push(Vertex {
            pos: p,
            uv: WHITE_UV,
            color,
        });
    }
    for s in 0..segments as u32 {
        mesh.indices
            .extend_from_slice(&[center_idx, center_idx + 1 + s, center_idx + 2 + s]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highlighter_has_constant_width_and_no_join_discs() {
        let pts = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.2, t_s: 0.0 },
            StrokePoint { x: 20.0, y: 0.0, pressure: 0.9, t_s: 0.01 },
            StrokePoint { x: 40.0, y: 0.0, pressure: 0.3, t_s: 0.02 },
        ];
        let mesh = build_highlighter_mesh(&pts, 12.0, Color32::WHITE, 1.0, |x, y| {
            Pos2::new(x as f32, y as f32)
        });
        assert_eq!(mesh.vertices.len(), 6);
        assert_eq!(mesh.indices.len(), 12);
        for v in &mesh.vertices {
            assert!((v.pos.y.abs() - 6.0).abs() < 1e-3, "y={}", v.pos.y);
        }
        assert_eq!(
            mesh.vertices.iter().map(|v| v.pos.x).fold(f32::INFINITY, f32::min),
            -6.0
        );
        assert_eq!(
            mesh.vertices.iter().map(|v| v.pos.x).fold(f32::NEG_INFINITY, f32::max),
            46.0
        );
    }

    #[test]
    fn generates_valid_triangle_indices_for_ribbon() {
        let pts = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.5, t_s: 0.0 },
            StrokePoint { x: 20.0, y: 5.0, pressure: 0.8, t_s: 0.01 },
            StrokePoint { x: 40.0, y: 0.0, pressure: 0.4, t_s: 0.02 },
        ];
        let mesh = build_ribbon_mesh(&pts, 4.0, Color32::WHITE, 1.0, |x, y| {
            Pos2::new(x as f32, y as f32)
        });
        assert!(!mesh.vertices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        assert!(mesh.indices.iter().all(|&idx| (idx as usize) < mesh.vertices.len()));
    }

    #[test]
    fn handles_sharp_corners_hairpins_and_single_point() {
        let dot = vec![StrokePoint { x: 5.0, y: 5.0, pressure: 0.6, t_s: 0.0 }];
        let dot_mesh = build_ribbon_mesh(&dot, 3.2, Color32::WHITE, 1.0, |x, y| {
            Pos2::new(x as f32, y as f32)
        });
        assert!(!dot_mesh.vertices.is_empty());
        assert_eq!(dot_mesh.indices.len() % 3, 0);

        let hairpin = vec![
            StrokePoint { x: 0.0, y: 0.0, pressure: 0.6, t_s: 0.0 },
            StrokePoint { x: 30.0, y: 0.0, pressure: 0.6, t_s: 0.01 },
            StrokePoint { x: 0.0, y: 0.2, pressure: 0.6, t_s: 0.02 },
        ];
        let hp_mesh = build_ribbon_mesh(&hairpin, 3.2, Color32::WHITE, 1.0, |x, y| {
            Pos2::new(x as f32, y as f32)
        });
        assert_eq!(hp_mesh.indices.len() % 3, 0);
        assert!(hp_mesh.indices.iter().all(|&idx| (idx as usize) < hp_mesh.vertices.len()));
        assert!(hp_mesh.vertices.iter().all(|v| v.pos.x.is_finite() && v.pos.y.is_finite()));
    }
}
