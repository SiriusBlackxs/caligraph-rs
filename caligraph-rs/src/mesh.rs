//! GPU triangulated variable-width ribbon mesh generator.
//! Produces indexed triangle strips ready for wgpu / epaint::Mesh rendering.

use crate::prediction::StrokePoint;
use epaint::{Color32, Mesh, Pos2, Vertex, WHITE_UV};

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

/// Builds a variable-width triangulated ribbon from world-space stroke points
/// and transforms it into screen space (`to_screen`).
pub fn build_ribbon_mesh(
    points: &[StrokePoint],
    base_width: f32,
    color: Color32,
    zoom: f32,
    to_screen: impl Fn(f64, f64) -> Pos2,
) -> Mesh {
    let mut mesh = Mesh::default();
    if points.is_empty() {
        return mesh;
    }

    if points.len() == 1 {
        let p = points[0];
        let center = to_screen(p.x, p.y);
        let r = (base_width * p.pressure * 0.5 * zoom).max(0.75);
        append_disc(&mut mesh, center, r, color, 10);
        return mesh;
    }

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
    if deduped.is_empty() && points[0].x.is_finite() && points[0].y.is_finite() {
        deduped.push(points[0]);
    }
    if deduped.is_empty() {
        return mesh;
    }
    if deduped.len() == 1 {
        let p = deduped[0];
        let center = to_screen(p.x, p.y);
        let r = (base_width * p.pressure * 0.5 * zoom).max(0.75);
        append_disc(&mut mesh, center, r, color, 10);
        return mesh;
    }

    let n = deduped.len();
    let base_idx = mesh.vertices.len() as u32;

    for i in 0..n {
        let p = deduped[i];
        let screen_p = to_screen(p.x, p.y);

        // Compute tangent using averaged normalized incoming/outgoing vectors
        let (mut tx, mut ty) = if i == 0 {
            let next = to_screen(deduped[1].x, deduped[1].y);
            (next.x - screen_p.x, next.y - screen_p.y)
        } else if i == n - 1 {
            let prev = to_screen(deduped[n - 2].x, deduped[n - 2].y);
            (screen_p.x - prev.x, screen_p.y - prev.y)
        } else {
            let prev = to_screen(deduped[i - 1].x, deduped[i - 1].y);
            let next = to_screen(deduped[i + 1].x, deduped[i + 1].y);
            let bx = screen_p.x - prev.x;
            let by = screen_p.y - prev.y;
            let b_len = (bx * bx + by * by).sqrt().max(1e-4);
            let fx = next.x - screen_p.x;
            let fy = next.y - screen_p.y;
            let f_len = (fx * fx + fy * fy).sqrt().max(1e-4);
            let sum_x = bx / b_len + fx / f_len;
            let sum_y = by / b_len + fy / f_len;
            if (sum_x * sum_x + sum_y * sum_y).sqrt() < 1e-3 {
                (fx / f_len, fy / f_len)
            } else {
                (sum_x, sum_y)
            }
        };

        let len = (tx * tx + ty * ty).sqrt().max(1e-4);
        tx /= len;
        ty /= len;
        let nx = -ty;
        let ny = tx;

        // Smooth start/end cap taper
        let cap_taper = if n >= 4 && (i == 0 || i == n - 1) { 0.72 } else { 1.0 };
        let half_w = (base_width * p.pressure * 0.5 * zoom * cap_taper).max(0.45);

        let left = Pos2::new(screen_p.x + nx * half_w, screen_p.y + ny * half_w);
        let right = Pos2::new(screen_p.x - nx * half_w, screen_p.y - ny * half_w);

        mesh.vertices.push(Vertex { pos: left, uv: WHITE_UV, color });
        mesh.vertices.push(Vertex { pos: right, uv: WHITE_UV, color });

        if i > 0 {
            let v = base_idx + (i as u32 - 1) * 2;
            mesh.indices.extend_from_slice(&[v, v + 1, v + 2, v + 1, v + 3, v + 2]);
        }
    }

    // Add smooth join discs on sharp turns so corners never pinch or leave gaps
    for i in 1..(n - 1) {
        let prev = to_screen(deduped[i - 1].x, deduped[i - 1].y);
        let curr = to_screen(deduped[i].x, deduped[i].y);
        let next = to_screen(deduped[i + 1].x, deduped[i + 1].y);
        let bx = curr.x - prev.x;
        let by = curr.y - prev.y;
        let fx = next.x - curr.x;
        let fy = next.y - curr.y;
        let denom = ((bx * bx + by * by).sqrt() * (fx * fx + fy * fy).sqrt()).max(1e-4);
        let cos_a = (bx * fx + by * fy) / denom;
        if cos_a < 0.55 {
            let r = (base_width * deduped[i].pressure * 0.5 * zoom).max(0.45);
            append_disc(&mut mesh, curr, r, color, 8);
        }
    }

    // Round end-caps for crisp calligraphic joins
    let first = deduped[0];
    let last = deduped[n - 1];
    append_disc(
        &mut mesh,
        to_screen(first.x, first.y),
        (base_width * first.pressure * 0.36 * zoom).max(0.45),
        color,
        8,
    );
    append_disc(
        &mut mesh,
        to_screen(last.x, last.y),
        (base_width * last.pressure * 0.36 * zoom).max(0.45),
        color,
        8,
    );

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
    mesh.vertices.push(Vertex { pos: center, uv: WHITE_UV, color });
    for s in 0..=segments {
        let angle = (s as f32 / segments as f32) * std::f32::consts::TAU;
        let p = Pos2::new(center.x + radius * angle.cos(), center.y + radius * angle.sin());
        mesh.vertices.push(Vertex { pos: p, uv: WHITE_UV, color });
    }
    for s in 0..segments as u32 {
        mesh.indices.extend_from_slice(&[center_idx, center_idx + 1 + s, center_idx + 2 + s]);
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
        let mesh = build_ribbon_mesh(&pts, 4.0, Color32::WHITE, 1.0, |x, y| Pos2::new(x as f32, y as f32));
        assert!(!mesh.vertices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        assert!(mesh.indices.iter().all(|&idx| (idx as usize) < mesh.vertices.len()));
    }
}
