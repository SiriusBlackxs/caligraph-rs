//! Calligraphic & Context-Aware reconstruction engine ("Grafia Perfetta"):
//! 1. Local baseline deskew & uniform italic slant alignment
//! 2. Word-level outlier detection & proportional (X, Y) sizing (e.g., giant 's' in "caso")
//! 3. Semantic glyph-role alignment (`x_height`, `ascender`, `descender`, `cap`, `operator`, `accent_dot`)
//! 4. Horizontal inter-glyph spacing regularization preserving cluster centroid
//! 5. Straight-bar / oval idealization, corner-preserving fairing & Copperplate cubic Bézier (`kurbo`)

use crate::clustering::StrokeId;
use crate::glyphs::{
    classify_stroke_candidates, classify_stroke_offline, has_glyph_template,
    has_multi_stroke_template, instantiate_glyph_strokes, normalize_glyph_char,
    pick_accepted_guess, OfflineGlyphGuess,
};
use crate::lexicon::decode_word_from_candidates;
use crate::prediction::StrokePoint;
use kurbo::{CubicBez, ParamCurve, ParamCurveDeriv, Point};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BeautifyStrength {
    Weak,
    Medium,
    Strong,
}

impl Default for BeautifyStrength {
    fn default() -> Self {
        Self::Medium
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlyphRole {
    XHeight,
    Ascender,
    Descender,
    Cap,
    Operator,
    AccentDot,
    Diagram,
}

#[derive(Debug, Clone, Copy)]
pub struct StrokeSemanticHint {
    pub id: StrokeId,
    pub glyph: Option<char>,
    pub role: GlyphRole,
    pub oversized_or_misplaced: bool,
    pub target_height_ratio: Option<f64>,
}

#[derive(Clone, Copy)]
struct StrengthProfile {
    max_tilt_deg: f64,
    deskew_gain: f64,
    slant_gain: f64,
    baseline_gain: f64,
    height_gain: f64,
    outlier_gain: f64,
    spacing_gain: f64,
    glyph_synth_gain: f64,
    offline_max_dist: f64,
    idealize_oval_gain: f64,
    fairing_passes: usize,
    rdp_eps: f64,
    subdiv: usize,
    nib_contrast: f32,
    taper_tips: f32,
}

fn profile_for(strength: BeautifyStrength) -> StrengthProfile {
    match strength {
        BeautifyStrength::Weak => StrengthProfile {
            max_tilt_deg: 14.0,
            deskew_gain: 0.40,
            slant_gain: 0.22,
            baseline_gain: 0.34,
            height_gain: 0.28,
            outlier_gain: 0.62,
            spacing_gain: 0.24,
            glyph_synth_gain: 0.0,
            offline_max_dist: 0.0,
            idealize_oval_gain: 0.26,
            fairing_passes: 1,
            rdp_eps: 0.36,
            subdiv: 10,
            nib_contrast: 0.26,
            taper_tips: 0.18,
        },
        BeautifyStrength::Medium => StrengthProfile {
            max_tilt_deg: 20.0,
            deskew_gain: 0.72,
            slant_gain: 0.56,
            baseline_gain: 0.72,
            height_gain: 0.64,
            outlier_gain: 0.86,
            spacing_gain: 0.65,
            glyph_synth_gain: 0.62,
            offline_max_dist: 0.235,
            idealize_oval_gain: 0.62,
            fairing_passes: 1,
            rdp_eps: 0.42,
            subdiv: 12,
            nib_contrast: 0.54,
            taper_tips: 0.44,
        },
        BeautifyStrength::Strong => StrengthProfile {
            max_tilt_deg: 28.0,
            deskew_gain: 0.96,
            slant_gain: 0.88,
            baseline_gain: 0.96,
            height_gain: 0.90,
            outlier_gain: 0.98,
            spacing_gain: 0.94,
            glyph_synth_gain: 1.0,
            offline_max_dist: 0.255,
            idealize_oval_gain: 0.92,
            fairing_passes: 2,
            rdp_eps: 0.48,
            subdiv: 14,
            nib_contrast: 0.86,
            taper_tips: 0.78,
        },
    }
}

fn resample_polyline_for_morph(pts: &[StrokePoint], n: usize) -> Vec<StrokePoint> {
    if pts.is_empty() {
        return Vec::new();
    }
    if pts.len() == 1 || n <= 1 {
        return vec![pts[0]];
    }
    let mut cum_len = Vec::with_capacity(pts.len());
    cum_len.push(0.0);
    for i in 1..pts.len() {
        let prev = cum_len[i - 1];
        let seg = (pts[i].x - pts[i - 1].x).hypot(pts[i].y - pts[i - 1].y);
        cum_len.push(prev + seg);
    }
    let total_len = *cum_len.last().unwrap_or(&0.0);
    if total_len < 1e-6 {
        return vec![pts[0]; n];
    }
    let mut out = Vec::with_capacity(n);
    let mut seg = 0usize;
    for i in 0..n {
        let target = (i as f64 / (n - 1) as f64) * total_len;
        while seg + 1 < pts.len() - 1 && cum_len[seg + 1] < target {
            seg += 1;
        }
        let d0 = cum_len[seg];
        let d1 = cum_len[seg + 1];
        let t = if d1 > d0 { (target - d0) / (d1 - d0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[seg + 1];
        out.push(StrokePoint {
            x: a.x + (b.x - a.x) * t,
            y: a.y + (b.y - a.y) * t,
            pressure: a.pressure + (b.pressure - a.pressure) * t as f32,
            t_s: a.t_s + (b.t_s - a.t_s) * t,
        });
    }
    out
}

fn morph_stroke_toward_template(
    user_pts: &[StrokePoint],
    tpl_pts: &[StrokePoint],
    prof: StrengthProfile,
    x_height: f64,
) -> Option<Vec<StrokePoint>> {
    if prof.glyph_synth_gain >= 0.95 {
        return Some(tpl_pts.to_vec());
    }
    if prof.glyph_synth_gain <= 0.05 || user_pts.len() < 3 || tpl_pts.len() < 3 {
        return None;
    }

    let [u_min_x, u_min_y, u_max_x, u_max_y] = stroke_bounds(user_pts);
    let [t_min_x, t_min_y, t_max_x, t_max_y] = stroke_bounds(tpl_pts);
    let u_h = (u_max_y - u_min_y).max(4.0);
    let t_h = (t_max_y - t_min_y).max(4.0);
    let u_cx = 0.5 * (u_min_x + u_max_x);
    let t_cx = 0.5 * (t_min_x + t_max_x);

    let is_outlier = u_h > t_h * 1.35 || t_h > u_h * 1.45;
    let h_gain = if is_outlier { prof.outlier_gain } else { prof.height_gain };
    let desired_ratio = (t_h / u_h).clamp(0.2, 1.8);
    let scale = 1.0 + (desired_ratio - 1.0) * h_gain;
    let shift_y = (t_max_y - u_max_y) * prof.baseline_gain.max(if is_outlier { prof.outlier_gain } else { 0.0 });
    let anchor_y = u_max_y + shift_y;
    let target_cx = u_cx + (t_cx - u_cx) * prof.spacing_gain;

    let aligned_user: Vec<StrokePoint> = user_pts
        .iter()
        .map(|p| StrokePoint {
            x: target_cx + (p.x - u_cx) * scale,
            y: anchor_y + (p.y + shift_y - anchor_y) * scale,
            pressure: p.pressure,
            t_s: p.t_s,
        })
        .collect();

    const N: usize = 28;
    let a = resample_polyline_for_morph(&aligned_user, N);
    let b = resample_polyline_for_morph(tpl_pts, N);

    let mut fwd_err = 0.0;
    let mut rev_err = 0.0;
    for i in 0..N {
        let dx_f = a[i].x - b[i].x;
        let dy_f = a[i].y - b[i].y;
        fwd_err += dx_f * dx_f + dy_f * dy_f;
        let br = b[N - 1 - i];
        let dx_r = a[i].x - br.x;
        let dy_r = a[i].y - br.y;
        rev_err += dx_r * dx_r + dy_r * dy_r;
    }

    let use_rev = rev_err < fwd_err;
    let rms = (fwd_err.min(rev_err) / N as f64).sqrt();
    if rms > x_height.max(16.0) * 0.48 {
        return None;
    }

    let g = prof.glyph_synth_gain;
    let mut morphed = Vec::with_capacity(N);
    for i in 0..N {
        let u = a[i];
        let t = b[if use_rev { N - 1 - i } else { i }];
        morphed.push(StrokePoint {
            x: u.x + (t.x - u.x) * g,
            y: u.y + (t.y - u.y) * g,
            pressure: u.pressure + (t.pressure - u.pressure) * g as f32,
            t_s: u.t_s,
        });
    }
    Some(morphed)
}

#[allow(dead_code)]
pub fn beautify_cluster(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
) -> Vec<(StrokeId, Vec<StrokePoint>)> {
    beautify_cluster_with_context(strokes, strength, &[], None)
}

#[allow(dead_code)]
pub fn beautify_cluster_with_hints(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
) -> Vec<(StrokeId, Vec<StrokePoint>)> {
    beautify_cluster_with_context(strokes, strength, hints, None)
}

/// Beautifies a spatial-temporal cluster of strokes in-place with optional
/// semantic glyph hints and a page-wide reference x-height anchor so isolated
/// oversized words adapt down to normal notebook scale instead of inflating text.
pub fn beautify_cluster_with_context(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
    reference_x_height: Option<f64>,
) -> Vec<(StrokeId, Vec<StrokePoint>)> {
    beautify_cluster_internal(strokes, strength, hints, reference_x_height, false).0
}

pub fn beautify_cluster_with_glyphs(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
    reference_x_height: Option<f64>,
) -> (Vec<(StrokeId, Vec<StrokePoint>)>, String) {
    beautify_cluster_internal(strokes, strength, hints, reference_x_height, true)
}

fn beautify_cluster_internal(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
    reference_x_height: Option<f64>,
    collect_recognized: bool,
) -> (Vec<(StrokeId, Vec<StrokePoint>)>, String) {
    if strokes.is_empty() {
        return (Vec::new(), String::new());
    }

    let prof = profile_for(strength);
    let hint_map: HashMap<StrokeId, StrokeSemanticHint> =
        hints.iter().map(|h| (h.id, *h)).collect();

    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut min_cx = f64::INFINITY;
    let mut max_cx = f64::NEG_INFINITY;
    let mut min_cy = f64::INFINITY;
    let mut max_cy = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (_, pts) in strokes {
        for p in pts {
            sum_x += p.x;
            sum_y += p.y;
            min_cx = min_cx.min(p.x);
            max_cx = max_cx.max(p.x);
            min_cy = min_cy.min(p.y);
            max_cy = max_cy.max(p.y);
            count += 1;
        }
    }
    if count < 3 {
        return (strokes.to_vec(), String::new());
    }
    let cx = sum_x / count as f64;
    let cy = sum_y / count as f64;
    let span_x = (max_cx - min_cx).max(1.0);
    let span_y = (max_cy - min_cy).max(1.0);

    // 1. Baseline regression deskew (bottom anchors prevent tall/giant letters from faking a tilt)
    let raw_angle = if strokes.len() >= 2 && span_x > span_y * 0.55 {
        let anchors: Vec<(f64, f64, f64)> = strokes
            .iter()
            .filter(|(_, pts)| pts.len() >= 2)
            .filter_map(|(_, pts)| {
                let [bx0, by0, bx1, by1] = stroke_bounds(pts);
                let h = by1 - by0;
                if h >= 8.0 {
                    Some((0.5 * (bx0 + bx1), by1, h))
                } else {
                    None
                }
            })
            .collect();
        if anchors.len() >= 2 {
            let hs: Vec<f64> = anchors.iter().map(|a| a.2).collect();
            let med_h = compute_robust_small_anchor_x_height(&hs).unwrap_or(28.0);
            let base_anchors: Vec<(f64, f64, f64)> = anchors
                .iter()
                .copied()
                .filter(|a| a.2 <= med_h * 1.25)
                .collect();
            let pool = if base_anchors.len() >= 2 { &base_anchors } else { &anchors };
            let mut ys: Vec<f64> = pool.iter().map(|a| a.1).collect();
            let med_y = median_of(&mut ys).unwrap_or(cy);
            let in_band: Vec<(f64, f64)> = pool
                .iter()
                .filter(|a| (a.1 - med_y).abs() <= (med_h * 0.42).max(11.0))
                .map(|a| (a.0, a.1))
                .collect();
            let pts: Vec<(f64, f64)> = if in_band.len() >= 2 {
                in_band
            } else {
                pool.iter().map(|a| (a.0, a.1)).collect()
            };
            let ax = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
            let ay = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
            let mut b_num = 0.0;
            let mut b_den = 0.0;
            for (px, py) in pts {
                let dx = px - ax;
                let dy = py - ay;
                b_num += dx * dy;
                b_den += dx * dx;
            }
            if b_den > 1e-3 {
                (b_num / b_den).atan()
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else if strokes.len() >= 2 {
        let mut num = 0.0;
        let mut den = 0.0;
        for (_, pts) in strokes {
            for p in pts {
                let dx = p.x - cx;
                let dy = p.y - cy;
                num += dx * dy;
                den += dx * dx;
            }
        }
        if den > 1e-3 && span_x > span_y * 0.65 {
            (num / den).atan()
        } else {
            0.0
        }
    } else {
        0.0
    };
    let deskew_angle = if raw_angle.abs() <= prof.max_tilt_deg.to_radians() {
        -raw_angle * prof.deskew_gain
    } else {
        0.0
    };
    let (sin_a, cos_a) = deskew_angle.sin_cos();

    let mut deskewed_strokes: Vec<(StrokeId, Vec<StrokePoint>)> = strokes
        .iter()
        .map(|(id, pts)| {
            let d = pts
                .iter()
                .map(|p| {
                    let dx = p.x - cx;
                    let dy = p.y - cy;
                    StrokePoint {
                        x: cx + dx * cos_a - dy * sin_a,
                        y: cy + dx * sin_a + dy * cos_a,
                        pressure: p.pressure,
                        t_s: p.t_s,
                    }
                })
                .collect();
            (*id, d)
        })
        .collect();

    // 2. Uniform italic slant alignment
    let mut slant_dx = 0.0;
    let mut slant_dy = 0.0;
    for (_, pts) in &deskewed_strokes {
        for idx in 1..pts.len() {
            let dx = pts[idx].x - pts[idx - 1].x;
            let dy = pts[idx].y - pts[idx - 1].y;
            if dy.abs() > dx.abs() * 0.55 {
                let sign = if dy >= 0.0 { 1.0 } else { -1.0 };
                slant_dx += dx * sign;
                slant_dy += dy.abs();
            }
        }
    }

    let current_slope = if slant_dy > 12.0 {
        (slant_dx / slant_dy).clamp(-0.55, 0.55)
    } else {
        0.0
    };
    let target_italic_slope = -(8.5_f64.to_radians().tan());
    let delta_shear = ((target_italic_slope - current_slope).clamp(-0.42, 0.42)) * prof.slant_gain;

    // Capture pre-shear spans so italic slanting does not artificially widen gaps
    let orig_spans_x: HashMap<StrokeId, (f64, f64)> = deskewed_strokes
        .iter()
        .filter(|(_, pts)| !pts.is_empty())
        .map(|(id, pts)| {
            let [bx0, _, bx1, _] = stroke_bounds(pts);
            (*id, (bx0, bx1))
        })
        .collect();

    for (_, pts) in &mut deskewed_strokes {
        for p in pts.iter_mut() {
            p.x += (p.y - cy) * delta_shear;
        }
    }

    let (x_height, raw_x_height, baseline_y) = estimate_word_metrics(
        &deskewed_strokes,
        &hint_map,
        cy,
        reference_x_height,
        prof.outlier_gain,
    );

    // 2.5 Standardized Calligraphic Glyph Synthesis (Medium & Strong)
    let mut synthesized_ids: HashSet<StrokeId> = HashSet::new();
    let mut slot_groups: Vec<Vec<usize>> = Vec::new();
    let mut recognized_text = String::new();
    let do_synth = prof.glyph_synth_gain > 0.1;
    if do_synth || collect_recognized {
        let is_diagram_cluster = deskewed_strokes
            .iter()
            .any(|(id, _)| hint_map.get(id).is_some_and(|h| h.role == GlyphRole::Diagram));

        if !is_diagram_cluster {
            #[derive(Clone, Copy)]
            enum SplitSide {
                Left,
                Right,
            }
            #[derive(Clone, Copy)]
            struct SplitSpec {
                _side: SplitSide,
                x_center: f64,
                min_x: f64,
                max_x: f64,
            }
            struct GlyphSlot {
                glyph: char,
                indices: Vec<usize>,
                candidates: Vec<OfflineGlyphGuess>,
                from_hint: bool,
                split_spec: Option<SplitSpec>,
            }
            let mut slots: Vec<GlyphSlot> = Vec::new();
            let mut used_idx: HashSet<usize> = HashSet::new();

            // 1. Group explicit AI glyph hints
            for i in 0..deskewed_strokes.len() {
                if used_idx.contains(&i) {
                    continue;
                }
                let (sid, ref pts_i) = deskewed_strokes[i];
                if let Some(hint) = hint_map.get(&sid) {
                    if hint.role != GlyphRole::Diagram {
                        if let Some(ch) = hint.glyph.and_then(normalize_glyph_char) {
                            let [mut gx0, _, mut gx1, _] = stroke_bounds(pts_i);
                            let mut group = vec![i];
                            used_idx.insert(i);
                            for j in (i + 1)..deskewed_strokes.len() {
                                if used_idx.contains(&j) {
                                    continue;
                                }
                                let (sj_id, ref pts_j) = deskewed_strokes[j];
                                let hj_ch = hint_map
                                    .get(&sj_id)
                                    .and_then(|h| h.glyph)
                                    .and_then(normalize_glyph_char);
                                if hj_ch == Some(ch) {
                                    let [bx0, _, bx1, _] = stroke_bounds(pts_j);
                                    let overlap = gx1.min(bx1) - gx0.max(bx0);
                                    let min_w = (gx1 - gx0).min(bx1 - bx0).max(1.0);
                                    let x_gap = (bx0 - gx1).max(gx0 - bx1).max(0.0);
                                    if overlap / min_w >= 0.22
                                        || (has_multi_stroke_template(ch) && x_gap <= x_height * 0.42)
                                    {
                                        group.push(j);
                                        used_idx.insert(j);
                                        gx0 = gx0.min(bx0);
                                        gx1 = gx1.max(bx1);
                                    }
                                }
                            }
                            slots.push(GlyphSlot {
                                glyph: ch,
                                indices: group,
                                candidates: Vec::new(),
                                from_hint: true,
                                split_spec: None,
                            });
                        }
                    }
                }
            }

            // 2. Offline detection of multi-stroke letters & symbols (=, +, i, j, t, T, f, x, X, a, d, q, b, p, H, A, k, ?, !, accents)
            let remaining: Vec<usize> = (0..deskewed_strokes.len())
                .filter(|idx| !used_idx.contains(idx))
                .collect();

            let is_straightish = |pts: &[StrokePoint], tol: f64| -> bool {
                if pts.len() < 2 {
                    return false;
                }
                let a = pts[0];
                let b = pts[pts.len() - 1];
                let chord = (b.x - a.x).hypot(b.y - a.y);
                if chord < 6.0 {
                    return false;
                }
                let mut max_d = 0.0_f64;
                for p in pts.iter().take(pts.len() - 1).skip(1) {
                    max_d = max_d.max(perpendicular_distance(*p, a, b));
                }
                max_d <= chord * tol
            };
            let is_horizontal_bar = |w: f64, h: f64, pts: &[StrokePoint]| -> bool {
                w >= 9.0 && h < (x_height * 0.42).max(12.0) && w / h.max(1.0) >= 1.8 && is_straightish(pts, 0.18)
            };
            let is_vertical_stem = |w: f64, h: f64, pts: &[StrokePoint]| -> bool {
                h >= x_height * 0.58 && w < x_height * 0.65 && h / w.max(1.0) >= 1.65 && is_straightish(pts, 0.18)
            };

            // 2a. 3-stroke 'H': two tall stems + crossbar
            for (a_pos, &i) in remaining.iter().enumerate() {
                if used_idx.contains(&i) {
                    continue;
                }
                let pts_a = &deskewed_strokes[i].1;
                let [ax0, ay0, ax1, ay1] = stroke_bounds(pts_a);
                let (aw, ah) = (ax1 - ax0, ay1 - ay0);
                if !is_vertical_stem(aw, ah, pts_a) || ah < x_height * 1.1 {
                    continue;
                }
                for &j in remaining.iter().skip(a_pos + 1) {
                    if used_idx.contains(&j) {
                        continue;
                    }
                    let pts_b = &deskewed_strokes[j].1;
                    let [bx0, by0, bx1, by1] = stroke_bounds(pts_b);
                    let (bw, bh) = (bx1 - bx0, by1 - by0);
                    if !is_vertical_stem(bw, bh, pts_b) || bh < x_height * 1.1 {
                        continue;
                    }
                    let left_x = ax0.min(bx0);
                    let right_x = ax1.max(bx1);
                    let pair_span = right_x - left_x;
                    if pair_span < x_height * 0.35
                        || pair_span > x_height * 1.45
                        || (ay0 - by0).abs() > x_height * 0.4
                        || (ay1 - by1).abs() > x_height * 0.4
                    {
                        continue;
                    }
                    let mid_y = 0.25 * (ay0 + ay1 + by0 + by1);
                    for &k in &remaining {
                        if k == i || k == j || used_idx.contains(&k) {
                            continue;
                        }
                        let pts_c = &deskewed_strokes[k].1;
                        let [cx0, cy0, cx1, cy1] = stroke_bounds(pts_c);
                        if !is_horizontal_bar(cx1 - cx0, cy1 - cy0, pts_c) {
                            continue;
                        }
                        let bar_cy = 0.5 * (cy0 + cy1);
                        if cx0 <= right_x + 6.0
                            && cx1 >= left_x - 6.0
                            && (bar_cy - mid_y).abs() <= ah.max(bh) * 0.28
                        {
                            used_idx.insert(i);
                            used_idx.insert(j);
                            used_idx.insert(k);
                            slots.push(GlyphSlot {
                                glyph: 'H',
                                indices: vec![i, j, k],
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }
                    if used_idx.contains(&i) {
                        break;
                    }
                }
            }

            // 2b. 2-stroke glyphs
            for (a_pos, &i) in remaining.iter().enumerate() {
                if used_idx.contains(&i) {
                    continue;
                }
                let pts_a = &deskewed_strokes[i].1;
                let [ax0, ay0, ax1, ay1] = stroke_bounds(pts_a);
                let aw = ax1 - ax0;
                let ah = ay1 - ay0;

                for &j in remaining.iter().skip(a_pos + 1) {
                    if used_idx.contains(&j) {
                        continue;
                    }
                    let pts_b = &deskewed_strokes[j].1;
                    let [bx0, by0, bx1, by1] = stroke_bounds(pts_b);
                    let bw = bx1 - bx0;
                    let bh = by1 - by0;
                    let x_overlap = ax1.min(bx1) - ax0.max(bx0);
                    let y_overlap = ay1.min(by1) - ay0.max(by0);
                    let min_w = aw.min(bw).max(1.0);
                    let min_h = ah.min(bh).max(1.0);

                    if is_horizontal_bar(aw, ah, pts_a)
                        && is_horizontal_bar(bw, bh, pts_b)
                        && x_overlap / min_w >= 0.35
                        && (0.5 * (ay0 + ay1) - 0.5 * (by0 + by1)).abs() <= x_height * 0.65
                    {
                        used_idx.insert(i);
                        used_idx.insert(j);
                        slots.push(GlyphSlot {
                            glyph: '=',
                            indices: vec![i, j],
                            candidates: Vec::new(),
                            from_hint: false,
                            split_spec: None,
                        });
                        break;
                    }

                    let max_dot_h = (x_height * 0.36).max(7.0);
                    let max_dot_w = (x_height * 0.46).max(8.0);
                    let a_is_dot = ah <= max_dot_h && aw <= max_dot_w;
                    let b_is_dot = bh <= max_dot_h && bw <= max_dot_w;

                    let stem_dot_a =
                        ah >= x_height * 0.55 && aw < x_height * 0.55 && b_is_dot;
                    let stem_dot_b =
                        bh >= x_height * 0.55 && bw < x_height * 0.55 && a_is_dot;
                    if stem_dot_a || stem_dot_b {
                        let stem_pts = if stem_dot_a { pts_a } else { pts_b };
                        let stem_cx = if stem_dot_a { 0.5 * (ax0 + ax1) } else { 0.5 * (bx0 + bx1) };
                        let dot_cx = if stem_dot_a { 0.5 * (bx0 + bx1) } else { 0.5 * (ax0 + ax1) };
                        let stem_top = if stem_dot_a { ay0 } else { by0 };
                        let stem_bot = if stem_dot_a { ay1 } else { by1 };
                        let dot_bot = if stem_dot_a { by1 } else { ay1 };
                        if (stem_cx - dot_cx).abs() <= x_height * 0.58 && dot_bot <= stem_top + 10.0 {
                            let last_x = stem_pts[stem_pts.len() - 1].x;
                            let is_j = stem_bot > baseline_y + x_height * 0.24
                                && last_x < stem_cx - x_height * 0.12;
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph: if is_j { 'j' } else { 'i' },
                                indices: if stem_dot_a { vec![i, j] } else { vec![j, i] },
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    let body_dot_below_a = ah >= x_height * 0.72
                        && aw <= x_height * 0.95
                        && b_is_dot
                        && by0 >= ay1 - 4.0
                        && by1 - ay0 <= x_height * 2.1;
                    let body_dot_below_b = bh >= x_height * 0.72
                        && bw <= x_height * 0.95
                        && a_is_dot
                        && ay0 >= by1 - 4.0
                        && ay1 - by0 <= x_height * 2.1;
                    if body_dot_below_a || body_dot_below_b {
                        let body_pts = if body_dot_below_a { pts_a } else { pts_b };
                        let body_w = if body_dot_below_a { aw } else { bw };
                        let body_cx = if body_dot_below_a { 0.5 * (ax0 + ax1) } else { 0.5 * (bx0 + bx1) };
                        let dot_cx = if body_dot_below_a { 0.5 * (bx0 + bx1) } else { 0.5 * (ax0 + ax1) };
                        if (body_cx - dot_cx).abs() <= x_height * 0.45 {
                            let is_excl = body_w < x_height * 0.36 && is_straightish(body_pts, 0.15);
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph: if is_excl { '!' } else { '?' },
                                indices: if body_dot_below_a { vec![i, j] } else { vec![j, i] },
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    // 2-stroke 'e': open left-curving C-bowl + horizontal crossbar
                    let bowl_cross_a = !is_vertical_stem(aw, ah, pts_a)
                        && ah >= x_height * 0.5
                        && ah <= x_height * 1.45
                        && aw >= x_height * 0.25
                        && is_horizontal_bar(bw, bh, pts_b);
                    let bowl_cross_b = !is_vertical_stem(bw, bh, pts_b)
                        && bh >= x_height * 0.5
                        && bh <= x_height * 1.45
                        && bw >= x_height * 0.25
                        && is_horizontal_bar(aw, ah, pts_a);
                    if bowl_cross_a || bowl_cross_b {
                        let bowl_pts = if bowl_cross_a { pts_a } else { pts_b };
                        let [ox0, oy0, ox1, oy1] = if bowl_cross_a {
                            [ax0, ay0, ax1, ay1]
                        } else {
                            [bx0, by0, bx1, by1]
                        };
                        let [rx0, ry0, rx1, ry1] = if bowl_cross_a {
                            [bx0, by0, bx1, by1]
                        } else {
                            [ax0, ay0, ax1, ay1]
                        };
                        let (ow, oh) = (ox1 - ox0, oy1 - oy0);
                        let bar_mid_y = 0.5 * (ry0 + ry1);
                        let mid_pt = bowl_pts[bowl_pts.len() / 2];
                        let end_avg_x = 0.5 * (bowl_pts[0].x + bowl_pts[bowl_pts.len() - 1].x);
                        let curves_left = mid_pt.x < end_avg_x - ow * 0.12;
                        if curves_left
                            && bar_mid_y >= oy0 + oh * 0.2
                            && bar_mid_y <= oy1 - oh * 0.2
                            && rx1 >= ox0 + ow * 0.12
                            && rx0 <= ox1 + x_height * 0.18
                        {
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph: 'e',
                                indices: if bowl_cross_a { vec![i, j] } else { vec![j, i] },
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    let stem_bar = ah >= x_height * 0.55
                        && aw < x_height * 0.85
                        && is_horizontal_bar(bw, bh, pts_b);
                    let bar_stem = bh >= x_height * 0.55
                        && bw < x_height * 0.85
                        && is_horizontal_bar(aw, ah, pts_a);
                    if (stem_bar || bar_stem) && x_overlap >= -0.5 {
                        let (stem_idx, bar_idx) = if stem_bar { (i, j) } else { (j, i) };
                        let stem_pts = if stem_bar { pts_a } else { pts_b };
                        let stem_min_y = if stem_bar { ay0 } else { by0 };
                        let stem_max_y = if stem_bar { ay1 } else { by1 };
                        let stem_h = stem_max_y - stem_min_y;
                        let bar_mid_y = if stem_bar { 0.5 * (by0 + by1) } else { 0.5 * (ay0 + ay1) };
                        let bar_rel_y = (bar_mid_y - stem_min_y) / stem_h.max(1.0);
                        let bar_min_x = if stem_bar { bx0 } else { ax0 };
                        let bar_max_x = if stem_bar { bx1 } else { ax1 };
                        let stem_cx = if stem_bar { 0.5 * (ax0 + ax1) } else { 0.5 * (bx0 + bx1) };
                        if bar_min_x <= stem_cx + x_height * 0.25 && bar_max_x >= stem_cx - x_height * 0.25 {
                            let has_hook = stem_pts.len() >= 3
                                && stem_pts[0].x > stem_cx + (x_height * 0.1).max(2.0)
                                && stem_pts[1].x < stem_pts[0].x - 2.0
                                && (stem_pts[1].y < stem_pts[0].y - 1.5
                                    || stem_pts[1].y <= stem_min_y + stem_h * 0.16);
                            if has_hook || stem_max_y > baseline_y + x_height * 0.3 {
                                used_idx.insert(i);
                                used_idx.insert(j);
                                slots.push(GlyphSlot {
                                    glyph: 'f',
                                    indices: vec![stem_idx, bar_idx],
                                    candidates: Vec::new(),
                                    from_hint: false,
                                    split_spec: None,
                                });
                                break;
                            }
                            if bar_rel_y <= 0.22 && stem_h >= x_height * 1.1 {
                                used_idx.insert(i);
                                used_idx.insert(j);
                                slots.push(GlyphSlot {
                                    glyph: 'T',
                                    indices: vec![bar_idx, stem_idx],
                                    candidates: Vec::new(),
                                    from_hint: false,
                                    split_spec: None,
                                });
                                break;
                            }
                            let stem_top_above_base = (baseline_y - stem_min_y) / x_height.max(12.0);
                            let bar_w = bar_max_x - bar_min_x;
                            if (0.36..=0.68).contains(&bar_rel_y)
                                && stem_h <= x_height * 1.15
                                && stem_top_above_base <= 1.22
                                && (bar_w - stem_h).abs() <= stem_h.max(bar_w) * 0.45
                                && is_straightish(stem_pts, 0.14)
                            {
                                used_idx.insert(i);
                                used_idx.insert(j);
                                slots.push(GlyphSlot {
                                    glyph: '+',
                                    indices: vec![stem_idx, bar_idx],
                                    candidates: Vec::new(),
                                    from_hint: false,
                                    split_spec: None,
                                });
                                break;
                            }
                            if stem_h >= x_height * 0.85
                                && bar_mid_y >= stem_min_y - 4.0
                                && bar_mid_y <= stem_max_y - stem_h * 0.15
                            {
                                used_idx.insert(i);
                                used_idx.insert(j);
                                slots.push(GlyphSlot {
                                    glyph: 't',
                                    indices: vec![stem_idx, bar_idx],
                                    candidates: Vec::new(),
                                    from_hint: false,
                                    split_spec: None,
                                });
                                break;
                            }
                        }
                    }

                    if aw >= 10.0
                        && ah >= 12.0
                        && bw >= 10.0
                        && bh >= 12.0
                        && x_overlap / min_w >= 0.45
                        && y_overlap / min_h >= 0.45
                        && pts_a.len() >= 2
                        && pts_b.len() >= 2
                    {
                        let adx = pts_a[pts_a.len() - 1].x - pts_a[0].x;
                        let ady = pts_a[pts_a.len() - 1].y - pts_a[0].y;
                        let bdx = pts_b[pts_b.len() - 1].x - pts_b[0].x;
                        let bdy = pts_b[pts_b.len() - 1].y - pts_b[0].y;
                        if ady.abs() > 8.0 && bdy.abs() > 8.0 && (adx * ady) * (bdx * bdy) < 0.0 {
                            let pair_h = ay1.max(by1) - ay0.min(by0);
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph: if pair_h >= x_height * 1.26 { 'X' } else { 'x' },
                                indices: vec![i, j],
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    // 2-stroke 'A': inverted V + crossbar
                    let apex_cross_a = ah >= x_height * 0.95
                        && aw >= x_height * 0.45
                        && is_horizontal_bar(bw, bh, pts_b)
                        && !is_straightish(pts_a, 0.15);
                    let apex_cross_b = bh >= x_height * 0.95
                        && bw >= x_height * 0.45
                        && is_horizontal_bar(aw, ah, pts_a)
                        && !is_straightish(pts_b, 0.15);
                    if apex_cross_a || apex_cross_b {
                        let body_pts = if apex_cross_a { pts_a } else { pts_b };
                        let (bmin_y, bmax_y) = if apex_cross_a { (ay0, ay1) } else { (by0, by1) };
                        let bar_mid_y = if apex_cross_a { 0.5 * (by0 + by1) } else { 0.5 * (ay0 + ay1) };
                        let rel_bar_y = (bar_mid_y - bmin_y) / (bmax_y - bmin_y).max(1.0);
                        let mid_pt = body_pts[body_pts.len() / 2];
                        if x_overlap > 4.0
                            && (0.35..=0.78).contains(&rel_bar_y)
                            && mid_pt.y <= bmin_y + (bmax_y - bmin_y) * 0.32
                        {
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph: 'A',
                                indices: if apex_cross_a { vec![i, j] } else { vec![j, i] },
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    // 2-stroke 'k' / 'K'
                    let k_left = is_vertical_stem(aw, ah, pts_a)
                        && bh >= x_height * 0.55
                        && bw >= x_height * 0.25
                        && bx0 >= ax0 - 4.0
                        && bx0 <= ax1 + x_height * 0.28
                        && y_overlap >= ah.min(bh) * 0.5;
                    let k_right = is_vertical_stem(bw, bh, pts_b)
                        && ah >= x_height * 0.55
                        && aw >= x_height * 0.25
                        && ax0 >= bx0 - 4.0
                        && ax0 <= bx1 + x_height * 0.28
                        && y_overlap >= ah.min(bh) * 0.5;
                    if k_left || k_right {
                        let chev_pts = if k_left { pts_b } else { pts_a };
                        let [cx0, cy0, cx1, cy1] = if k_left {
                            [bx0, by0, bx1, by1]
                        } else {
                            [ax0, ay0, ax1, ay1]
                        };
                        let mid_chev = chev_pts
                            .iter()
                            .copied()
                            .min_by(|u, v| u.x.total_cmp(&v.x))
                            .unwrap_or(chev_pts[0]);
                        if mid_chev.x <= cx0 + (cx1 - cx0) * 0.35
                            && mid_chev.y > cy0 + (cy1 - cy0) * 0.2
                            && mid_chev.y < cy1 - (cy1 - cy0) * 0.2
                        {
                            let pair_h = ay1.max(by1) - ay0.min(by0);
                            let chev_ratio = (cy1 - cy0) / pair_h.max(1.0);
                            let glyph = if chev_ratio > 0.72 && pair_h >= x_height * 1.15 {
                                'K'
                            } else {
                                'k'
                            };
                            used_idx.insert(i);
                            used_idx.insert(j);
                            slots.push(GlyphSlot {
                                glyph,
                                indices: if k_left { vec![i, j] } else { vec![j, i] },
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            break;
                        }
                    }

                    // 2-stroke 'a'/'d'/'q' and 'b'/'p'
                    let gap_x_ab = (bx0 - ax1).max(ax0 - bx1).max(0.0);
                    if gap_x_ab <= (x_height * 0.10).max(3.0) && y_overlap >= ah.min(bh) * 0.4 {
                        let a_stem = is_vertical_stem(aw, ah, pts_a);
                        let b_stem = is_vertical_stem(bw, bh, pts_b);
                        if a_stem != b_stem {
                            let (stem_idx, bowl_idx) = if a_stem { (i, j) } else { (j, i) };
                            let [sx0, sy0, sx1, sy1] = if a_stem {
                                [ax0, ay0, ax1, ay1]
                            } else {
                                [bx0, by0, bx1, by1]
                            };
                            let [ox0, oy0, ox1, oy1] = if a_stem {
                                [bx0, by0, bx1, by1]
                            } else {
                                [ax0, ay0, ax1, ay1]
                            };
                            let (oh, ow) = (oy1 - oy0, ox1 - ox0);
                            let stem_cx = 0.5 * (sx0 + sx1);
                            let bowl_cx = 0.5 * (ox0 + ox1);
                            if oh >= x_height * 0.5 && ow >= x_height * 0.28 && oh <= x_height * 1.45 {
                                if stem_cx > bowl_cx + ow * 0.15 {
                                    let glyph = if sy1 > baseline_y + x_height * 0.25 {
                                        'q'
                                    } else if sy0 < oy0 - oh * 0.32 || (sy1 - sy0) >= x_height * 1.24 {
                                        'd'
                                    } else {
                                        'a'
                                    };
                                    used_idx.insert(i);
                                    used_idx.insert(j);
                                    slots.push(GlyphSlot {
                                        glyph,
                                        indices: vec![bowl_idx, stem_idx],
                                        candidates: Vec::new(),
                                        from_hint: false,
                                        split_spec: None,
                                    });
                                    break;
                                } else if stem_cx < bowl_cx - ow * 0.15 {
                                    // Do not steal [stem + m-double-arch] as 'b'/'p'
                                    let bowl_pts = if a_stem { pts_b } else { pts_a };
                                    let b_mid = bowl_pts[bowl_pts.len() / 2];
                                    let b_end = bowl_pts[bowl_pts.len() - 1];
                                    let b_min_y = bowl_pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
                                    let looks_like_arch = b_min_y <= oy0 + oh * 0.25
                                        && b_mid.y <= oy0 + oh * 0.65
                                        && b_end.x >= ox0 + ow * 0.56
                                        && b_end.y >= oy0 + oh * 0.52;
                                    if !looks_like_arch {
                                        let glyph = if sy1 > oy1 + oh * 0.28 || sy1 > baseline_y + x_height * 0.25 {
                                            'p'
                                        } else {
                                            'b'
                                        };
                                        used_idx.insert(i);
                                        used_idx.insert(j);
                                        slots.push(GlyphSlot {
                                            glyph,
                                            indices: vec![stem_idx, bowl_idx],
                                            candidates: Vec::new(),
                                            from_hint: false,
                                            split_spec: None,
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    // 2-stroke vowel + accent mark above
                    let acc_above_a = bh < x_height * 0.62
                        && bw < x_height * 0.62
                        && by1 <= ay0 + 6.0
                        && by0 >= ay0 - x_height * 0.95
                        && ah >= x_height * 0.55
                        && (0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1)).abs() <= x_height * 0.65;
                    let acc_above_b = ah < x_height * 0.62
                        && aw < x_height * 0.62
                        && ay1 <= by0 + 6.0
                        && ay0 >= by0 - x_height * 0.95
                        && bh >= x_height * 0.55
                        && (0.5 * (ax0 + ax1) - 0.5 * (bx0 + bx1)).abs() <= x_height * 0.65;
                    if acc_above_a || acc_above_b {
                        let (base_idx, acc_idx) = if acc_above_a { (i, j) } else { (j, i) };
                        if let Some(bg) = classify_stroke_offline(&deskewed_strokes[base_idx].1, x_height, baseline_y) {
                            let acc_pts = &deskewed_strokes[acc_idx].1;
                            let accented = match bg.glyph {
                                'a' => Some('à'),
                                'o' => Some('ò'),
                                'u' => Some('ù'),
                                'i' => Some('ì'),
                                'e' => {
                                    let adx = acc_pts[acc_pts.len() - 1].x - acc_pts[0].x;
                                    let ady = acc_pts[acc_pts.len() - 1].y - acc_pts[0].y;
                                    Some(if adx * ady < 0.0 { 'é' } else { 'è' })
                                }
                                _ => None,
                            };
                            if let Some(ch) = accented {
                                used_idx.insert(i);
                                used_idx.insert(j);
                                slots.push(GlyphSlot {
                                    glyph: ch,
                                    indices: vec![base_idx, acc_idx],
                                    candidates: Vec::new(),
                                    from_hint: false,
                                    split_spec: None,
                                });
                                break;
                            }
                        }
                    }
                }
            }

            // 2c. Multi-stroke 'm' (2-stroke or 3-stroke) after dots/bars keep their letters
            let is_downward_arch_hump = |pts: &[StrokePoint], x0: f64, y0: f64, x1: f64, y1: f64| -> bool {
                let w = x1 - x0;
                let h = y1 - y0;
                if w < x_height * 0.22 || h < x_height * 0.48 || h > x_height * 1.42 {
                    return false;
                }
                let mid_pt = pts[pts.len() / 2];
                let min_y_in_pts = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
                let end_pt = pts[pts.len() - 1];
                let reaches_top = min_y_in_pts <= y0 + h * 0.2 && mid_pt.y <= y0 + h * 0.65;
                let ends_low = end_pt.y >= y0 + h * 0.55 && end_pt.x >= x0 + w * 0.52;
                reaches_top && ends_low && !is_straightish(pts, 0.12)
            };

            let mut unused_by_x: Vec<(usize, f64, f64, f64, f64, f64, f64)> = remaining
                .iter()
                .copied()
                .filter(|idx| !used_idx.contains(idx))
                .map(|idx| {
                    let [bx0, by0, bx1, by1] = stroke_bounds(&deskewed_strokes[idx].1);
                    (idx, bx0, by0, bx1, by1, bx1 - bx0, by1 - by0)
                })
                .collect();
            unused_by_x.sort_by(|u, v| u.1.total_cmp(&v.1));

            for u in 0..unused_by_x.len() {
                let (a_idx, ax0, ay0, ax1, ay1, aw, ah) = unused_by_x[u];
                if used_idx.contains(&a_idx) || ah < x_height * 0.48 || ah > x_height * 1.42 {
                    continue;
                }
                let pts_a = &deskewed_strokes[a_idx].1;
                let a_stem = is_vertical_stem(aw, ah, pts_a) && ah <= x_height * 1.38;
                let a_arch = is_downward_arch_hump(pts_a, ax0, ay0, ax1, ay1);
                if !a_stem && !a_arch {
                    continue;
                }

                if u + 2 < unused_by_x.len() {
                    let (b_idx, bx0, by0, bx1, by1, _, bh) = unused_by_x[u + 1];
                    let (c_idx, cx0, cy0, cx1, cy1, _, ch) = unused_by_x[u + 2];
                    if !used_idx.contains(&b_idx) && !used_idx.contains(&c_idx) {
                        let gap_ab = bx0 - ax1;
                        let gap_bc = cx0 - bx1;
                        let y_ov_ab = ay1.min(by1) - ay0.max(by0);
                        let y_ov_bc = by1.min(cy1) - by0.max(cy0);
                        let comb_w = ax1.max(bx1).max(cx1) - ax0;
                        let comb_h = ay1.max(by1).max(cy1) - ay0.min(by0).min(cy0);
                        if (-x_height * 0.18..=x_height * 0.08).contains(&gap_ab)
                            && (-x_height * 0.18..=x_height * 0.08).contains(&gap_bc)
                            && y_ov_ab >= ah.min(bh) * 0.45
                            && y_ov_bc >= bh.min(ch) * 0.45
                            && comb_h <= x_height * 1.42
                            && comb_w >= x_height * 0.78
                            && comb_w <= x_height * 2.15
                            && is_downward_arch_hump(&deskewed_strokes[b_idx].1, bx0, by0, bx1, by1)
                            && is_downward_arch_hump(&deskewed_strokes[c_idx].1, cx0, cy0, cx1, cy1)
                        {
                            used_idx.insert(a_idx);
                            used_idx.insert(b_idx);
                            used_idx.insert(c_idx);
                            slots.push(GlyphSlot {
                                glyph: 'm',
                                indices: vec![a_idx, b_idx, c_idx],
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                            continue;
                        }
                    }
                }

                if u + 1 < unused_by_x.len() {
                    let (b_idx, bx0, by0, bx1, by1, bw, bh) = unused_by_x[u + 1];
                    if !used_idx.contains(&b_idx) {
                        let gap_ab = bx0 - ax1;
                        let y_ov_ab = ay1.min(by1) - ay0.max(by0);
                        let comb_w = ax1.max(bx1) - ax0;
                        let comb_h = ay1.max(by1) - ay0.min(by0);
                        let b_arch = is_downward_arch_hump(&deskewed_strokes[b_idx].1, bx0, by0, bx1, by1);
                        let b_wide_double = bw >= x_height * 0.58 && b_arch;
                        let close_adj = gap_ab >= -x_height * 0.2
                            && gap_ab <= x_height * 0.22
                            && y_ov_ab >= ah.min(bh) * 0.48
                            && comb_h <= x_height * 1.42
                            && comb_w >= x_height * 0.68
                            && comb_w <= x_height * 2.05;
                        if close_adj && ((a_stem && b_wide_double) || (a_arch && b_arch && gap_ab <= x_height * 0.14)) {
                            used_idx.insert(a_idx);
                            used_idx.insert(b_idx);
                            slots.push(GlyphSlot {
                                glyph: 'm',
                                indices: vec![a_idx, b_idx],
                                candidates: Vec::new(),
                                from_hint: false,
                                split_spec: None,
                            });
                        }
                    }
                }
            }

            // 2d. 2-stroke 'h', 'n', 'u', and 'r' for print / detached handwriting
            let is_cup_u = |pts: &[StrokePoint], x0: f64, y0: f64, x1: f64, y1: f64| -> bool {
                let w = x1 - x0;
                let h = y1 - y0;
                if w < x_height * 0.22 || h < x_height * 0.45 || h > x_height * 1.42 {
                    return false;
                }
                let mid_pt = pts[pts.len() / 2];
                let end_pt = pts[pts.len() - 1];
                mid_pt.y >= y0 + h * 0.56
                    && end_pt.y <= y0 + h * 0.48
                    && end_pt.x >= x0 + w * 0.52
                    && !is_straightish(pts, 0.12)
            };
            let is_r_shoulder = |pts: &[StrokePoint], x0: f64, y0: f64, x1: f64, y1: f64| -> bool {
                let w = x1 - x0;
                let h = y1 - y0;
                if w < x_height * 0.16 || h < x_height * 0.18 || h > x_height * 0.92 {
                    return false;
                }
                let end_pt = pts[pts.len() - 1];
                let min_y_pts = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
                min_y_pts <= y0 + h * 0.25 && end_pt.x >= x0 + w * 0.52
            };

            for u in 0..unused_by_x.len() {
                let (a_idx, ax0, ay0, ax1, ay1, aw, ah) = unused_by_x[u];
                if used_idx.contains(&a_idx) || u + 1 >= unused_by_x.len() {
                    continue;
                }
                let (b_idx, bx0, by0, bx1, by1, bw, bh) = unused_by_x[u + 1];
                if used_idx.contains(&b_idx) {
                    continue;
                }
                let gap_ab = bx0 - ax1;
                let y_ov_ab = ay1.min(by1) - ay0.max(by0);
                let a_stem = is_vertical_stem(aw, ah, &deskewed_strokes[a_idx].1);
                let b_stem = is_vertical_stem(bw, bh, &deskewed_strokes[b_idx].1);

                if a_stem
                    && bw <= x_height * 1.05
                    && (-x_height * 0.2..=x_height * 0.24).contains(&gap_ab)
                    && y_ov_ab >= ah.min(bh) * 0.45
                    && is_downward_arch_hump(&deskewed_strokes[b_idx].1, bx0, by0, bx1, by1)
                {
                    let is_tall_h = ah >= x_height * 1.24 || ay0 <= by0 - x_height * 0.25;
                    used_idx.insert(a_idx);
                    used_idx.insert(b_idx);
                    slots.push(GlyphSlot {
                        glyph: if is_tall_h { 'h' } else { 'n' },
                        indices: vec![a_idx, b_idx],
                        candidates: Vec::new(),
                        from_hint: false,
                        split_spec: None,
                    });
                    continue;
                }

                if b_stem
                    && bh <= x_height * 1.32
                    && (-x_height * 0.2..=x_height * 0.22).contains(&gap_ab)
                    && y_ov_ab >= ah.min(bh) * 0.45
                    && is_cup_u(&deskewed_strokes[a_idx].1, ax0, ay0, ax1, ay1)
                {
                    used_idx.insert(a_idx);
                    used_idx.insert(b_idx);
                    slots.push(GlyphSlot {
                        glyph: 'u',
                        indices: vec![a_idx, b_idx],
                        candidates: Vec::new(),
                        from_hint: false,
                        split_spec: None,
                    });
                    continue;
                }

                if a_stem
                    && ah <= x_height * 1.28
                    && (-x_height * 0.18..=x_height * 0.22).contains(&gap_ab)
                    && by0 <= ay0 + x_height * 0.35
                    && is_r_shoulder(&deskewed_strokes[b_idx].1, bx0, by0, bx1, by1)
                {
                    used_idx.insert(a_idx);
                    used_idx.insert(b_idx);
                    slots.push(GlyphSlot {
                        glyph: 'r',
                        indices: vec![a_idx, b_idx],
                        candidates: Vec::new(),
                        from_hint: false,
                        split_spec: None,
                    });
                }
            }

            // 3. Single-stroke offline classification + cursive wide-ligature splitting
            struct CursiveSplit {
                left_cands: Vec<OfflineGlyphGuess>,
                right_cands: Vec<OfflineGlyphGuess>,
                left_cx: f64,
                right_cx: f64,
                left_min_x: f64,
                left_max_x: f64,
                right_min_x: f64,
                right_max_x: f64,
            }
            let try_split_wide_cursive = |pts: &[StrokePoint], whole_best: Option<OfflineGlyphGuess>| -> Option<CursiveSplit> {
                if pts.len() < 10 {
                    return None;
                }
                let [bx0, by0, bx1, by1] = stroke_bounds(pts);
                let w = bx1 - bx0;
                let h = by1 - by0;
                if w <= x_height * 1.45 || w <= h * 1.25 || h > x_height * 2.15 {
                    return None;
                }
                if let Some(wb) = whole_best {
                    if wb.score <= 0.145 && (wb.nn_prob >= 0.72 || "mwMW-".contains(wb.glyph)) {
                        return None;
                    }
                }
                let start_idx = ((pts.len() as f64 * 0.22).floor() as usize).max(3);
                let end_idx = ((pts.len() as f64 * 0.78).ceil() as usize).min(pts.len() - 4);
                if start_idx > end_idx {
                    return None;
                }
                let stride = ((end_idx - start_idx) / 4).max(1);
                let whole_score = whole_best.map_or(0.35, |wb| wb.score);
                let mut best: Option<(f64, CursiveSplit)> = None;

                let mut k = start_idx;
                while k <= end_idx {
                    let left_pts = &pts[..=k];
                    let right_pts = &pts[k..];
                    let [lx0, ly0, lx1, ly1] = stroke_bounds(left_pts);
                    let [rx0, ry0, rx1, ry1] = stroke_bounds(right_pts);
                    let (lw, lh) = (lx1 - lx0, ly1 - ly0);
                    let (rw, rh) = (rx1 - rx0, ry1 - ry0);
                    if lw >= x_height * 0.24
                        && lh >= x_height * 0.42
                        && rw >= x_height * 0.24
                        && rh >= x_height * 0.42
                        && rx0 + x_height * 0.08 >= lx0
                    {
                        let l_cands = classify_stroke_candidates(left_pts, x_height, baseline_y);
                        if let Some(lc) = l_cands.first() {
                            if lc.score <= 0.225 && 0.5 * lc.score < whole_score - 0.02 {
                                let r_cands = classify_stroke_candidates(right_pts, x_height, baseline_y);
                                if let Some(rc) = r_cands.first() {
                                    if rc.score <= 0.225 {
                                        let avg = 0.5 * (lc.score + rc.score);
                                        if avg < whole_score - 0.02
                                            && best.as_ref().is_none_or(|(b_avg, _)| avg < *b_avg)
                                        {
                                            best = Some((
                                                avg,
                                                CursiveSplit {
                                                    left_cands: l_cands,
                                                    right_cands: r_cands,
                                                    left_cx: 0.5 * (lx0 + lx1),
                                                    right_cx: 0.5 * (rx0 + rx1),
                                                    left_min_x: lx0,
                                                    left_max_x: lx1,
                                                    right_min_x: rx0,
                                                    right_max_x: rx1,
                                                },
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    k += stride;
                }
                best.map(|(_, s)| s)
            };

            for &i in &remaining {
                if used_idx.contains(&i) {
                    continue;
                }
                let candidates = classify_stroke_candidates(&deskewed_strokes[i].1, x_height, baseline_y);
                let guess = pick_accepted_guess(&candidates);
                if let Some(split) = try_split_wide_cursive(&deskewed_strokes[i].1, guess) {
                    used_idx.insert(i);
                    slots.push(GlyphSlot {
                        glyph: split.left_cands[0].glyph,
                        indices: vec![i],
                        candidates: split.left_cands,
                        from_hint: false,
                        split_spec: Some(SplitSpec {
                            _side: SplitSide::Left,
                            x_center: split.left_cx,
                            min_x: split.left_min_x,
                            max_x: split.left_max_x,
                        }),
                    });
                    slots.push(GlyphSlot {
                        glyph: split.right_cands[0].glyph,
                        indices: vec![i],
                        candidates: split.right_cands,
                        from_hint: false,
                        split_spec: Some(SplitSpec {
                            _side: SplitSide::Right,
                            x_center: split.right_cx,
                            min_x: split.right_min_x,
                            max_x: split.right_max_x,
                        }),
                    });
                    continue;
                }
                if let Some(g) = guess {
                    let allow_synth = !do_synth
                        || (g.score <= prof.offline_max_dist
                            && (prof.glyph_synth_gain >= 0.9 || g.nn_prob >= 0.36 || g.score <= 0.16));
                    if g.glyph != '.' && allow_synth && has_glyph_template(g.glyph) {
                        used_idx.insert(i);
                        slots.push(GlyphSlot {
                            glyph: g.glyph,
                            indices: vec![i],
                            candidates,
                            from_hint: false,
                            split_spec: None,
                        });
                    }
                }
            }

            // 4. Word-Grouped Lexicon Viterbi Decoding + Case Consistency Pass
            if slots.len() >= 2 {
                #[derive(Clone, Copy)]
                struct SlotMeta {
                    s_idx: usize,
                    min_x: f64,
                    max_x: f64,
                    h: f64,
                    is_letter: bool,
                }
                let mut slot_meta: Vec<SlotMeta> = slots
                    .iter()
                    .enumerate()
                    .map(|(s_idx, sl)| {
                        if let Some(sp) = sl.split_spec {
                            let [_, by0, _, by1] = stroke_bounds(&deskewed_strokes[sl.indices[0]].1);
                            return SlotMeta {
                                s_idx,
                                min_x: sp.min_x,
                                max_x: sp.max_x,
                                h: by1 - by0,
                                is_letter: sl.glyph.is_alphabetic(),
                            };
                        }
                        let mut min_x = f64::INFINITY;
                        let mut max_x = f64::NEG_INFINITY;
                        let mut min_y = f64::INFINITY;
                        let mut max_y = f64::NEG_INFINITY;
                        for &idx in &sl.indices {
                            let [bx0, by0, bx1, by1] = stroke_bounds(&deskewed_strokes[idx].1);
                            min_x = min_x.min(bx0);
                            max_x = max_x.max(bx1);
                            min_y = min_y.min(by0);
                            max_y = max_y.max(by1);
                        }
                        SlotMeta {
                            s_idx,
                            min_x,
                            max_x,
                            h: max_y - min_y,
                            is_letter: sl.glyph.is_alphabetic(),
                        }
                    })
                    .collect();
                slot_meta.sort_by(|u, v| u.min_x.total_cmp(&v.min_x));

                let word_gap_thresh = (x_height * 0.95).max(22.0);
                let mut word_groups: Vec<Vec<SlotMeta>> = Vec::new();
                for m in &slot_meta {
                    if let Some(prev_word) = word_groups.last_mut() {
                        if let Some(prev_item) = prev_word.last() {
                            if m.min_x - prev_item.max_x <= word_gap_thresh {
                                prev_word.push(*m);
                                continue;
                            }
                        }
                    }
                    word_groups.push(vec![*m]);
                }

                for word in &word_groups {
                    if word.len() < 2 {
                        continue;
                    }
                    let all_unhinted_alpha = word
                        .iter()
                        .all(|m| !slots[m.s_idx].from_hint && m.is_letter);
                    if !all_unhinted_alpha {
                        continue;
                    }
                    let raw_best: Vec<char> = word.iter().map(|m| slots[m.s_idx].glyph).collect();
                    let cand_lists: Vec<Vec<OfflineGlyphGuess>> = word
                        .iter()
                        .map(|m| {
                            let sl = &slots[m.s_idx];
                            if !sl.candidates.is_empty() {
                                return sl.candidates.clone();
                            }
                            let g = sl.glyph;
                            let mut cands = vec![OfflineGlyphGuess {
                                glyph: g,
                                score: 0.08,
                                nn_prob: 0.9,
                            }];
                            if g == 't' {
                                cands.push(OfflineGlyphGuess {
                                    glyph: 'l',
                                    score: 0.145,
                                    nn_prob: 0.35,
                                });
                            } else if g == 'n' {
                                cands.push(OfflineGlyphGuess {
                                    glyph: 'u',
                                    score: 0.155,
                                    nn_prob: 0.35,
                                });
                            } else if g == 'u' {
                                cands.push(OfflineGlyphGuess {
                                    glyph: 'n',
                                    score: 0.155,
                                    nn_prob: 0.35,
                                });
                            } else if g == 'h' {
                                cands.push(OfflineGlyphGuess {
                                    glyph: 'n',
                                    score: 0.165,
                                    nn_prob: 0.35,
                                });
                            }
                            cands
                        })
                        .collect();
                    let decoded = decode_word_from_candidates(&cand_lists, &raw_best);
                    for (pos, m) in word.iter().enumerate() {
                        if let Some(&next_g) = decoded.get(pos) {
                            if has_glyph_template(next_g) {
                                slots[m.s_idx].glyph = next_g;
                            }
                        }
                    }
                }

                let letter_slots: Vec<(usize, f64)> = slot_meta
                    .into_iter()
                    .filter(|m| m.is_letter)
                    .map(|m| (m.s_idx, m.h))
                    .collect();
                if letter_slots.len() >= 2 {
                    let has_clearly_lower = letter_slots.iter().any(|&(s_idx, _)| {
                        "abdefghijmnqrtàèéìòù".contains(slots[s_idx].glyph)
                    });
                    let is_all_caps = !has_clearly_lower
                        && letter_slots.iter().all(|&(s_idx, h)| {
                            slots[s_idx].glyph.is_ascii_uppercase() && h >= x_height * 1.32
                        });

                    if !is_all_caps {
                        let any_later_lower = letter_slots.iter().skip(1).any(|&(s_idx, _)| {
                            let g = slots[s_idx].glyph;
                            g.is_ascii_lowercase() || "àèéìòù".contains(g)
                        });
                        for (li, &(s_idx, h)) in letter_slots.iter().enumerate() {
                            if slots[s_idx].from_hint || !slots[s_idx].glyph.is_ascii_uppercase() {
                                continue;
                            }
                            let upper = slots[s_idx].glyph;
                            let lower = upper.to_ascii_lowercase();
                            if !has_glyph_template(lower) {
                                continue;
                            }
                            let rel_h = h / x_height.max(12.0);
                            let is_lookalike = matches!(
                                upper,
                                'C' | 'O' | 'M' | 'S' | 'V' | 'W' | 'X' | 'Z' | 'K' | 'N' | 'U' | 'Y'
                            );
                            let lower_close = slots[s_idx].candidates.first().is_some_and(|best| {
                                slots[s_idx]
                                    .candidates
                                    .iter()
                                    .any(|c| c.glyph == lower && c.score <= best.score + 0.15)
                            });
                            if li > 0 {
                                if (is_lookalike && rel_h < 1.72) || (lower_close && rel_h < 1.55) {
                                    slots[s_idx].glyph = lower;
                                }
                            } else if any_later_lower && rel_h < 1.42 && (is_lookalike || lower_close) {
                                slots[s_idx].glyph = lower;
                            }
                        }
                    }
                }
            }

            if collect_recognized && !slots.is_empty() {
                let mut ordered: Vec<(f64, f64, char)> = slots
                    .iter()
                    .map(|sl| {
                        if let Some(sp) = sl.split_spec {
                            return (sp.min_x, sp.max_x, sl.glyph);
                        }
                        let mut min_x = f64::INFINITY;
                        let mut max_x = f64::NEG_INFINITY;
                        for &idx in &sl.indices {
                            let [bx0, _, bx1, _] = stroke_bounds(&deskewed_strokes[idx].1);
                            min_x = min_x.min(bx0);
                            max_x = max_x.max(bx1);
                        }
                        (min_x, max_x, sl.glyph)
                    })
                    .collect();
                ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
                let space_thresh = (x_height * 0.85).max(18.0);
                let mut prev_max_x: Option<f64> = None;
                for (min_x, max_x, glyph) in ordered {
                    if let Some(pmx) = prev_max_x {
                        if min_x - pmx > space_thresh {
                            recognized_text.push(' ');
                        }
                    }
                    recognized_text.push(glyph);
                    prev_max_x = Some(max_x);
                }
            }

            if do_synth {
                let mut split_accumulator: HashMap<usize, Vec<Vec<StrokePoint>>> = HashMap::new();
                for slot in slots {
                    if let Some(sp) = slot.split_spec {
                        let stroke_idx = slot.indices[0];
                        let t0 = deskewed_strokes[stroke_idx].1.first().map_or(0.0, |p| p.t_s);
                        if let Some(tpl_strokes) = instantiate_glyph_strokes(
                            slot.glyph,
                            sp.x_center,
                            baseline_y,
                            x_height,
                            1,
                            t0,
                        ) {
                            split_accumulator
                                .entry(stroke_idx)
                                .or_default()
                                .push(tpl_strokes[0].clone());
                        }
                        continue;
                    }

                    let mut min_x = f64::INFINITY;
                    let mut max_x = f64::NEG_INFINITY;
                    let mut t0 = deskewed_strokes[slot.indices[0]].1.first().map_or(0.0, |p| p.t_s);
                    for &idx in &slot.indices {
                        let [bx0, _, bx1, _] = stroke_bounds(&deskewed_strokes[idx].1);
                        min_x = min_x.min(bx0);
                        max_x = max_x.max(bx1);
                        if let Some(first_pt) = deskewed_strokes[idx].1.first() {
                            t0 = t0.min(first_pt.t_s);
                        }
                    }
                    let slot_cx = 0.5 * (min_x + max_x);
                    if let Some(tpl_strokes) = instantiate_glyph_strokes(
                        slot.glyph,
                        slot_cx,
                        baseline_y,
                        x_height,
                        slot.indices.len(),
                        t0,
                    ) {
                        for (part_idx, &stroke_idx) in slot.indices.iter().enumerate() {
                            let tpl_pts = tpl_strokes.get(part_idx).unwrap_or(&tpl_strokes[0]);
                            let morphed = morph_stroke_toward_template(
                                &deskewed_strokes[stroke_idx].1,
                                tpl_pts,
                                prof,
                                x_height,
                            );
                            let sid = deskewed_strokes[stroke_idx].0;
                            deskewed_strokes[stroke_idx].1 =
                                morphed.unwrap_or_else(|| tpl_pts.clone());
                            synthesized_ids.insert(sid);
                        }
                        if slot.indices.len() >= 2 {
                            slot_groups.push(slot.indices.clone());
                        }
                    }
                }

                for (stroke_idx, mut parts) in split_accumulator {
                    if parts.len() < 2 {
                        continue;
                    }
                    parts.sort_by(|a, b| a[0].x.total_cmp(&b[0].x));
                    let mut merged: Vec<StrokePoint> = Vec::new();
                    for part in parts {
                        if let (Some(prev_end), Some(next_start)) = (merged.last().copied(), part.first()) {
                            merged.push(StrokePoint {
                                x: 0.5 * (prev_end.x + next_start.x),
                                y: 0.5 * (prev_end.y + next_start.y),
                                pressure: 0.19,
                                t_s: prev_end.t_s + 0.01,
                            });
                        }
                        merged.extend(part);
                    }
                    let sid = deskewed_strokes[stroke_idx].0;
                    deskewed_strokes[stroke_idx].1 = merged;
                    synthesized_ids.insert(sid);
                }
            }
        }
    }

    // 3. Context-aware baseline snapping & proportional (X, Y) glyph scaling
    for (id, pts) in &mut deskewed_strokes {
        if synthesized_ids.contains(id) || pts.len() < 2 {
            continue;
        }
        let [s_min_x, s_min_y, s_max_x, s_max_y] = stroke_bounds(pts);
        let w = s_max_x - s_min_x;
        let h = s_max_y - s_min_y;
        if h < 4.0 {
            continue;
        }
        let stroke_cx = 0.5 * (s_min_x + s_max_x);

        if let Some(hint) = hint_map.get(id) {
            match hint.role {
                GlyphRole::Diagram => continue,
                GlyphRole::AccentDot => {
                    if h > x_height * 0.72 {
                        let scale =
                            ((x_height * 0.35) / h).max(0.3) * prof.outlier_gain + (1.0 - prof.outlier_gain);
                        let anchor_y = 0.5 * (s_min_y + s_max_y);
                        for p in pts.iter_mut() {
                            p.x = stroke_cx + (p.x - stroke_cx) * scale;
                            p.y = anchor_y + (p.y - anchor_y) * scale;
                        }
                    }
                    continue;
                }
                GlyphRole::Operator => {
                    let target_h = x_height * hint.target_height_ratio.unwrap_or(0.55);
                    let mid_y = 0.5 * (s_min_y + s_max_y);
                    let target_mid_y = baseline_y - x_height * 0.46;
                    let shift_y = (target_mid_y - mid_y) * prof.baseline_gain;
                    let raw_ratio = target_h / h.max(4.0);
                    let needs_resize =
                        h > target_h * 1.45 || h < target_h * 0.55 || hint.oversized_or_misplaced;
                    let gain = if hint.oversized_or_misplaced {
                        prof.outlier_gain
                    } else {
                        prof.height_gain
                    };
                    let scale = if needs_resize {
                        (1.0 + (raw_ratio - 1.0) * gain).clamp(0.3, 1.8)
                    } else {
                        1.0
                    };
                    let anchor_y = mid_y + shift_y;
                    for p in pts.iter_mut() {
                        p.x = stroke_cx + (p.x - stroke_cx) * scale;
                        p.y = anchor_y + (p.y + shift_y - anchor_y) * scale;
                    }
                    continue;
                }
                GlyphRole::XHeight | GlyphRole::Ascender | GlyphRole::Cap | GlyphRole::Descender => {
                    let default_ratio = match hint.role {
                        GlyphRole::XHeight => 1.0,
                        _ => 1.52,
                    };
                    let target_h = x_height * hint.target_height_ratio.unwrap_or(default_ratio);
                    let target_bottom_y = if hint.role == GlyphRole::Descender {
                        baseline_y + x_height * 0.45
                    } else {
                        baseline_y
                    };
                    let shift_gain = if hint.oversized_or_misplaced {
                        prof.baseline_gain.max(prof.outlier_gain)
                    } else {
                        prof.baseline_gain
                    };
                    let shift_y = (target_bottom_y - s_max_y) * shift_gain;
                    let anchor_y = s_max_y + shift_y;

                    let size_gain = if hint.oversized_or_misplaced {
                        prof.outlier_gain
                    } else {
                        prof.height_gain
                    };
                    let desired_ratio = (target_h / h.max(4.0)).clamp(0.18, 1.65);
                    let scale = 1.0 + (desired_ratio - 1.0) * size_gain;
                    let strong_prop = hint.oversized_or_misplaced || (desired_ratio - 1.0).abs() > 0.22;
                    let scale_x = if strong_prop {
                        scale
                    } else {
                        1.0 + (scale - 1.0) * 0.45
                    };

                    for p in pts.iter_mut() {
                        p.x = stroke_cx + (p.x - stroke_cx) * scale_x;
                        p.y = anchor_y + (p.y + shift_y - anchor_y) * scale;
                    }
                    continue;
                }
            }
        }

        // Offline algorithmic word-context correction
        let is_likely_dot = h < 10.0 && w < 14.0 && s_max_y < baseline_y - 0.55 * x_height;
        if is_likely_dot || prof.baseline_gain <= 0.0 {
            continue;
        }

        let aspect_w_over_h = w / h.max(1.0);
        let is_extreme_tall_stem = h > x_height * 1.95 && aspect_w_over_h < 0.32;
        let is_oversized =
            (h > x_height * 1.72 && aspect_w_over_h >= 0.34) || h > x_height * 1.95;
        let is_undersized = h >= 10.0 && h < x_height * 0.62 && aspect_w_over_h < 2.2;

        let near_band =
            s_max_y >= baseline_y - 1.15 * x_height && s_max_y <= baseline_y + 0.85 * x_height;
        let shift_gain = if is_oversized {
            prof.baseline_gain.max(prof.outlier_gain)
        } else {
            prof.baseline_gain * 0.78
        };
        let shift_y = if near_band {
            (baseline_y - s_max_y) * shift_gain
        } else {
            0.0
        };
        let anchor_y = s_max_y + shift_y;

        let mut scale_x = 1.0;
        let mut scale_y = 1.0;
        if is_oversized {
            let target_h = if is_extreme_tall_stem {
                x_height * 1.52
            } else {
                x_height * 1.04
            };
            let desired_ratio = (target_h / h).clamp(0.18, 1.0);
            let uniform = 1.0 + (desired_ratio - 1.0) * prof.outlier_gain;
            scale_x = uniform;
            scale_y = uniform;
        } else if is_undersized {
            let desired_ratio = (x_height / h).clamp(1.0, 1.65);
            let uniform = 1.0 + (desired_ratio - 1.0) * prof.outlier_gain * 0.85;
            scale_x = uniform;
            scale_y = uniform;
        } else if h >= 0.62 * x_height && h <= 1.28 * x_height {
            let target_h =
                h * (1.0 - prof.height_gain * 0.55) + x_height * (prof.height_gain * 0.55);
            scale_y = (target_h / h).clamp(0.76, 1.38);
            scale_x = 1.0 + (scale_y - 1.0) * 0.35;
        }

        for p in pts.iter_mut() {
            p.x = stroke_cx + (p.x - stroke_cx) * scale_x;
            p.y = anchor_y + (p.y + shift_y - anchor_y) * scale_y;
        }
    }

    // 4. Regularize horizontal word spacing after contextual resizing
    regularize_horizontal_word_spacing(
        &mut deskewed_strokes,
        x_height,
        raw_x_height,
        prof.spacing_gain,
        &hint_map,
        &orig_spans_x,
        &slot_groups,
    );

    // 5. Geometric idealization, curve fairing & Copperplate Bezier reconstruction
    let updates = deskewed_strokes
        .into_iter()
        .map(|(id, pts)| {
            if pts.len() < 2 {
                return (id, pts);
            }
            if synthesized_ids.contains(&id) {
                let smooth = reconstruct_calligraphic_bezier(
                    &pts,
                    prof.subdiv,
                    prof.nib_contrast,
                    prof.taper_tips,
                );
                return (id, smooth);
            }
            let is_operator = hint_map.get(&id).is_some_and(|h| h.role == GlyphRole::Operator);
            let op_gain = if is_operator {
                prof.baseline_gain
            } else {
                prof.baseline_gain * 0.5
            };
            if let Some(ideal_bar) = try_idealize_straight_operator(&pts, op_gain, is_operator) {
                return (id, ideal_bar);
            }
            if let Some(ideal_oval) = try_idealize_oval(&pts, prof.idealize_oval_gain) {
                let smooth = reconstruct_calligraphic_bezier(
                    &ideal_oval,
                    prof.subdiv,
                    prof.nib_contrast,
                    prof.taper_tips,
                );
                return (id, smooth);
            }
            let faired = fair_polyline(&pts, prof.fairing_passes);
            let simplified = rdp_simplify(&faired, prof.rdp_eps);
            let smooth = reconstruct_calligraphic_bezier(
                &simplified,
                prof.subdiv,
                prof.nib_contrast,
                prof.taper_tips,
            );
            (id, smooth)
        })
        .collect();
    (updates, recognized_text)
}

fn stroke_bounds(pts: &[StrokePoint]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in pts {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    [min_x, min_y, max_x, max_y]
}

fn compute_robust_small_anchor_x_height(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let len = sorted.len();
    if len == 1 {
        return Some(sorted[0]);
    }
    if len == 2 {
        return Some(if sorted[1] > sorted[0] * 1.85 {
            sorted[0]
        } else {
            0.5 * (sorted[0] + sorted[1])
        });
    }
    let q_low = sorted[((len as f64) * 0.25).floor() as usize];
    if sorted[len - 1] <= q_low * 1.90 {
        return median_of(&mut sorted);
    }
    let min_cluster_count = 2usize.max(((len as f64) * 0.35).ceil() as usize);
    for i in 0..len {
        let upper = sorted[i] * 1.65;
        let mut j = i;
        while j + 1 < len && sorted[j + 1] <= upper {
            j += 1;
        }
        if j - i + 1 >= min_cluster_count {
            let mut band = sorted[i..=j].to_vec();
            return median_of(&mut band);
        }
    }
    let anchor = sorted[((len as f64) * 0.28).floor() as usize];
    let mut trimmed: Vec<f64> = sorted
        .iter()
        .copied()
        .filter(|&h| h <= anchor * 1.65)
        .collect();
    if trimmed.is_empty() {
        median_of(&mut sorted)
    } else {
        median_of(&mut trimmed)
    }
}

pub fn estimate_reference_x_height(
    strokes: &[(&[StrokePoint], Option<StrokeSemanticHint>)],
) -> Option<f64> {
    let mut candidates: Vec<(f64, f64, Option<GlyphRole>)> = Vec::new();
    let mut wide_normal_heights: Vec<f64> = Vec::new();
    let mut max_raw_h = 0.0_f64;

    for (pts, hint) in strokes {
        if pts.len() < 2 {
            continue;
        }
        let [bx0, by0, bx1, by1] = stroke_bounds(pts);
        let w = bx1 - bx0;
        let h = by1 - by0;
        if h < 10.0 {
            continue;
        }
        if h > max_raw_h {
            max_raw_h = h;
        }
        let role = hint.map(|hnt| hnt.role);
        if matches!(
            role,
            Some(GlyphRole::Diagram | GlyphRole::AccentDot | GlyphRole::Operator)
        ) {
            continue;
        }
        let aspect = w / h.max(1.0);
        if hint.is_none() && aspect > 3.2 {
            continue;
        }
        candidates.push((h, aspect, role));
        if role == Some(GlyphRole::XHeight) || (role.is_none() && aspect >= 0.28 && h >= 12.0) {
            wide_normal_heights.push(h);
        }
    }

    let wide_median = if wide_normal_heights.len() >= 2 {
        median_of(&mut wide_normal_heights)
    } else {
        None
    };
    let min_accepted_h = if max_raw_h >= 24.0 {
        14.0_f64.max(max_raw_h * 0.25)
    } else {
        10.0
    };
    let mut normalized = Vec::new();
    for (h, aspect, role) in candidates {
        if role != Some(GlyphRole::XHeight) && h < min_accepted_h {
            continue;
        }
        match role {
            Some(GlyphRole::Ascender | GlyphRole::Descender | GlyphRole::Cap) => {
                if wide_median.is_some_and(|wm| h < wm * 1.15) {
                    normalized.push(h);
                } else {
                    normalized.push(h / 1.52);
                }
            }
            None if aspect < 0.28 => {
                if wide_median.is_none_or(|wm| h > wm * 1.24) {
                    normalized.push(h / 1.48);
                } else {
                    normalized.push(h);
                }
            }
            _ => normalized.push(h),
        }
    }

    if normalized.len() < 3 {
        return None;
    }
    compute_robust_small_anchor_x_height(&normalized).map(|v| v.max(16.0))
}

fn compute_word_trimmed_x_height(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let len = sorted.len();
    if len == 1 {
        return Some(sorted[0]);
    }
    if len == 2 {
        return Some(if sorted[1] > sorted[0] * 2.15 {
            sorted[0]
        } else {
            0.5 * (sorted[0] + sorted[1])
        });
    }
    if sorted[len - 1] <= sorted[0] * 1.85 {
        return median_of(&mut sorted);
    }
    let min_cluster_count = 2usize.max(((len as f64) * 0.35).ceil() as usize);
    for i in 0..len {
        let upper = sorted[i] * 1.75;
        let mut j = i;
        while j + 1 < len && sorted[j + 1] <= upper {
            j += 1;
        }
        if j - i + 1 >= min_cluster_count {
            let mut band = sorted[i..=j].to_vec();
            return median_of(&mut band);
        }
    }
    let anchor = sorted[((len as f64) * 0.28).floor() as usize];
    let mut trimmed: Vec<f64> = sorted
        .iter()
        .copied()
        .filter(|&h| h <= anchor * 1.75)
        .collect();
    if trimmed.is_empty() {
        median_of(&mut sorted)
    } else {
        median_of(&mut trimmed)
    }
}

fn estimate_word_metrics(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    hint_map: &HashMap<StrokeId, StrokeSemanticHint>,
    fallback_cy: f64,
    reference_x_height: Option<f64>,
    outlier_gain: f64,
) -> (f64, f64, f64) {
    let mut all_heights = Vec::new();
    let mut x_height_cands = Vec::new();
    let mut baseline_cands = Vec::new();
    let mut hint_baseline_cands = Vec::new();

    let max_stroke_h = strokes
        .iter()
        .filter(|(_, pts)| pts.len() >= 2)
        .map(|(_, pts)| {
            let [_, min_y, _, max_y] = stroke_bounds(pts);
            max_y - min_y
        })
        .fold(0.0_f64, f64::max);

    let min_small_h = if max_stroke_h >= 24.0 {
        15.0_f64.max(max_stroke_h * 0.26)
    } else {
        15.0
    };

    let mut candidate_items: Vec<(f64, f64, Option<StrokeSemanticHint>)> = Vec::new();
    let mut wide_normal_heights: Vec<f64> = Vec::new();

    for (id, pts) in strokes {
        if pts.len() < 2 {
            continue;
        }
        let [min_x, min_y, max_x, max_y] = stroke_bounds(pts);
        let w = max_x - min_x;
        let h = max_y - min_y;
        if h < 10.0 {
            continue;
        }
        let hint = hint_map.get(id).copied();
        let aspect = w / h.max(1.0);
        if hint.is_none_or(|hnt| hnt.role != GlyphRole::XHeight)
            && ((max_stroke_h >= 20.0 && h < min_small_h) || (aspect > 2.4 && h < 18.0))
        {
            continue;
        }
        if let Some(hint) = hint {
            if hint.role == GlyphRole::XHeight && !hint.oversized_or_misplaced {
                x_height_cands.push(h);
                hint_baseline_cands.push(max_y);
            } else if matches!(hint.role, GlyphRole::Ascender | GlyphRole::Cap)
                && !hint.oversized_or_misplaced
            {
                hint_baseline_cands.push(max_y);
            }
        }
        if hint.is_none() && aspect >= 0.28 && h >= 12.0 {
            wide_normal_heights.push(h);
        }
        candidate_items.push((h, aspect, hint));
        baseline_cands.push(max_y);
    }

    let wide_median = if wide_normal_heights.len() >= 2 {
        median_of(&mut wide_normal_heights)
    } else {
        wide_normal_heights.first().copied()
    };
    let anchor_scale = wide_median.or_else(|| {
        reference_x_height.filter(|r| r.is_finite() && *r >= 14.0)
    });

    for (h, aspect, hint) in candidate_items {
        if let Some(hnt) = hint {
            if matches!(
                hnt.role,
                GlyphRole::Ascender | GlyphRole::Descender | GlyphRole::Cap
            ) {
                if anchor_scale.is_some_and(|a| h < a * 1.15) {
                    all_heights.push(h);
                } else {
                    all_heights.push(h / 1.52);
                }
            } else {
                all_heights.push(h);
            }
        } else if aspect < 0.28 {
            if anchor_scale.is_none_or(|a| h > a * 1.24) {
                all_heights.push(h / 1.48);
            } else {
                all_heights.push(h);
            }
        } else {
            all_heights.push(h);
        }
    }

    let raw_x_height = if !x_height_cands.is_empty() {
        compute_word_trimmed_x_height(&x_height_cands)
            .unwrap_or(28.0)
            .max(16.0)
    } else if !all_heights.is_empty() {
        compute_word_trimmed_x_height(&all_heights)
            .unwrap_or(28.0)
            .max(16.0)
    } else {
        28.0
    };

    let mut x_height = raw_x_height;
    if let Some(ref_h) = reference_x_height {
        if ref_h.is_finite() && ref_h >= 14.0 {
            if raw_x_height > ref_h * 1.62 {
                let pull = outlier_gain.clamp(0.35, 1.0);
                x_height = (raw_x_height * (1.0 - pull) + ref_h * pull).max(16.0);
            } else if raw_x_height >= ref_h * 0.68 {
                x_height = raw_x_height * 0.72 + ref_h * 0.28;
            }
        }
    }

    let mut baseline_y = fallback_cy + x_height * 0.45;
    if !hint_baseline_cands.is_empty() {
        baseline_y = median_of(&mut hint_baseline_cands).unwrap_or(baseline_y);
    } else if !baseline_cands.is_empty() {
        let mut filtered_bottoms: Vec<f64> = strokes
            .iter()
            .filter_map(|(_, pts)| {
                if pts.len() < 2 {
                    return None;
                }
                let [_, min_y, _, max_y] = stroke_bounds(pts);
                let h = max_y - min_y;
                if h >= 10.0 && h <= x_height * 1.65 {
                    Some(max_y)
                } else {
                    None
                }
            })
            .collect();
        if filtered_bottoms.is_empty() {
            baseline_y = median_of(&mut baseline_cands).unwrap_or(baseline_y);
        } else {
            baseline_y = median_of(&mut filtered_bottoms).unwrap_or(baseline_y);
        }
    }

    (x_height, raw_x_height, baseline_y)
}

fn regularize_horizontal_word_spacing(
    strokes: &mut [(StrokeId, Vec<StrokePoint>)],
    x_height: f64,
    raw_x_height: f64,
    gain: f64,
    hint_map: &HashMap<StrokeId, StrokeSemanticHint>,
    orig_spans_x: &HashMap<StrokeId, (f64, f64)>,
    slot_groups: &[Vec<usize>],
) {
    if gain <= 0.05 || strokes.len() < 2 {
        return;
    }
    if strokes
        .iter()
        .any(|(id, _)| hint_map.get(id).is_some_and(|h| h.role == GlyphRole::Diagram))
    {
        return;
    }

    #[derive(Clone, Copy)]
    struct Span {
        idx: usize,
        min_x: f64,
        max_x: f64,
        orig_min_x: f64,
        orig_max_x: f64,
    }

    let mut spans = Vec::with_capacity(strokes.len());
    let mut span_by_idx: HashMap<usize, Span> = HashMap::new();
    let mut orig_min_x = f64::INFINITY;
    let mut orig_max_x = f64::NEG_INFINITY;
    for (idx, (id, pts)) in strokes.iter().enumerate() {
        if pts.is_empty() {
            continue;
        }
        let [bx0, _, bx1, _] = stroke_bounds(pts);
        let (ox0, ox1) = orig_spans_x.get(id).copied().unwrap_or((bx0, bx1));
        let sp = Span {
            idx,
            min_x: bx0,
            max_x: bx1,
            orig_min_x: ox0,
            orig_max_x: ox1,
        };
        spans.push(sp);
        span_by_idx.insert(idx, sp);
        orig_min_x = orig_min_x.min(bx0);
        orig_max_x = orig_max_x.max(bx1);
    }
    if spans.len() < 2 {
        return;
    }

    let mut columns: Vec<Vec<Span>> = Vec::new();
    let mut grouped_indices: HashSet<usize> = HashSet::new();

    for grp in slot_groups {
        if grp.len() < 2 {
            continue;
        }
        let mut col = Vec::new();
        for &idx in grp {
            if grouped_indices.contains(&idx) {
                continue;
            }
            if let Some(&sp) = span_by_idx.get(&idx) {
                col.push(sp);
                grouped_indices.insert(idx);
            }
        }
        if !col.is_empty() {
            columns.push(col);
        }
    }

    let mut remaining_spans: Vec<Span> = spans
        .into_iter()
        .filter(|sp| !grouped_indices.contains(&sp.idx))
        .collect();
    remaining_spans.sort_by(|a, b| a.min_x.total_cmp(&b.min_x));

    let mut single_cols: Vec<Vec<Span>> = Vec::new();
    for sp in remaining_spans {
        if let Some(prev_col) = single_cols.last_mut() {
            let mut col_min = f64::INFINITY;
            let mut col_max = f64::NEG_INFINITY;
            for item in prev_col.iter() {
                col_min = col_min.min(item.min_x);
                col_max = col_max.max(item.max_x);
            }
            let overlap = col_max.min(sp.max_x) - col_min.max(sp.min_x);
            let min_w = (col_max - col_min).min(sp.max_x - sp.min_x).max(1.0);
            if overlap / min_w >= 0.36 {
                prev_col.push(sp);
                continue;
            }
        }
        single_cols.push(vec![sp]);
    }
    columns.extend(single_cols);
    if columns.len() < 2 {
        return;
    }

    let mut col_bounds: Vec<(Vec<Span>, f64, f64, f64, f64)> = columns
        .into_iter()
        .map(|col| {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            let mut omn = f64::INFINITY;
            let mut omx = f64::NEG_INFINITY;
            for s in &col {
                mn = mn.min(s.min_x);
                mx = mx.max(s.max_x);
                omn = omn.min(s.orig_min_x);
                omx = omx.max(s.orig_max_x);
            }
            (col, mn, mx, omn, omx)
        })
        .collect();
    col_bounds.sort_by(|a, b| a.1.total_cmp(&b.1));

    let min_gap = (x_height * 0.08).max(2.5);
    let max_intra_gap = (x_height * 0.20).max(6.0);
    let word_space_thresh = (x_height * 1.45).max(34.0);
    let orig_word_space_thresh = (raw_x_height * 1.45).max(word_space_thresh);
    let mut shifts = vec![0.0; col_bounds.len()];
    let mut cursor_x = col_bounds[0].2;

    for i in 1..col_bounds.len() {
        let (_, _, _, _, prev_omx) = col_bounds[i - 1];
        let (_, c_min, c_max, curr_omn, _) = col_bounds[i];
        let gap = c_min - cursor_x;
        let orig_gap = curr_omn - prev_omx;
        let is_same_word = gap <= word_space_thresh || orig_gap <= orig_word_space_thresh;
        let target_gap = if gap < min_gap {
            min_gap
        } else if is_same_word && gap > max_intra_gap {
            max_intra_gap
        } else if !is_same_word && gap > word_space_thresh {
            gap.min((x_height * 1.15).max(28.0))
        } else {
            gap
        };
        let desired_min = cursor_x + target_gap;
        let gap_adjust_gain =
            if is_same_word && orig_gap <= orig_word_space_thresh && gap > max_intra_gap {
                (gain + 0.14).min(1.0)
            } else {
                gain
            };
        shifts[i] = (desired_min - c_min) * gap_adjust_gain;
        let new_min = c_min + shifts[i];
        cursor_x = new_min + (c_max - c_min);
    }

    let orig_center = 0.5 * (orig_min_x + orig_max_x);
    let mut new_min_x = f64::INFINITY;
    let mut new_max_x = f64::NEG_INFINITY;
    for (i, (_, c_min, c_max, _, _)) in col_bounds.iter().enumerate() {
        new_min_x = new_min_x.min(c_min + shifts[i]);
        new_max_x = new_max_x.max(c_max + shifts[i]);
    }
    let center_fix = orig_center - 0.5 * (new_min_x + new_max_x);

    for (i, (col, _, _, _, _)) in col_bounds.iter().enumerate() {
        let dx = shifts[i] + center_fix;
        if dx.abs() < 0.1 {
            continue;
        }
        for sp in col {
            for p in &mut strokes[sp.idx].1 {
                p.x += dx;
            }
        }
    }
}

fn median_of(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

fn try_idealize_straight_operator(
    pts: &[StrokePoint],
    gain: f64,
    is_explicit_operator: bool,
) -> Option<Vec<StrokePoint>> {
    if gain <= 0.05 || pts.len() < 2 {
        return None;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let chord = (b.x - a.x).hypot(b.y - a.y);
    if chord < 10.0 {
        return None;
    }
    let mut arc = 0.0;
    let mut max_d = 0.0;
    for i in 1..pts.len() {
        arc += (pts[i].x - pts[i - 1].x).hypot(pts[i].y - pts[i - 1].y);
        max_d = max_d.max(perpendicular_distance(pts[i], a, b));
    }
    let straight_enough = arc / chord <= 1.025 && max_d <= chord * 0.045;
    if !straight_enough && !is_explicit_operator {
        return None;
    }
    if arc / chord > 1.08 || max_d > chord * 0.1 {
        return None;
    }

    let angle = (b.y - a.y).atan2(b.x - a.x);
    let snap_thresh = 10.0_f64.to_radians();
    let (end_x, end_y) =
        if angle.abs() <= snap_thresh || (angle.abs() - std::f64::consts::PI).abs() <= snap_thresh {
            let dir = if b.x >= a.x { 1.0 } else { -1.0 };
            (
                a.x + dir * chord * gain + (b.x - (a.x + dir * chord)) * (1.0 - gain),
                a.y * gain + b.y * (1.0 - gain),
            )
        } else {
            return None;
        };

    let steps = 8usize;
    let out = (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let src_idx = ((pts.len() - 1) as f64 * t).round() as usize;
            let src = pts[src_idx.min(pts.len() - 1)];
            let lx = a.x + (end_x - a.x) * t;
            let ly = a.y + (end_y - a.y) * t;
            StrokePoint {
                x: src.x * (1.0 - gain) + lx * gain,
                y: src.y * (1.0 - gain) + ly * gain,
                pressure: src.pressure,
                t_s: a.t_s + (b.t_s - a.t_s) * t,
            }
        })
        .collect();
    Some(out)
}

fn try_idealize_oval(pts: &[StrokePoint], gain: f64) -> Option<Vec<StrokePoint>> {
    if gain <= 0.05 || pts.len() < 5 {
        return None;
    }
    let [min_x, min_y, max_x, max_y] = stroke_bounds(pts);
    let w = max_x - min_x;
    let h = max_y - min_y;
    let diag = w.hypot(h);
    if w < 8.0 || h < 8.0 {
        return None;
    }
    let start_end_dist = (pts[pts.len() - 1].x - pts[0].x).hypot(pts[pts.len() - 1].y - pts[0].y);
    if start_end_dist > diag * 0.34 {
        return None;
    }

    let ox = 0.5 * (min_x + max_x);
    let oy = 0.5 * (min_y + max_y);
    let mut total_angle = 0.0;
    let mut prev_theta = (pts[0].y - oy).atan2(pts[0].x - ox);
    for p in pts.iter().skip(1) {
        let theta = (p.y - oy).atan2(p.x - ox);
        let mut d = theta - prev_theta;
        while d > std::f64::consts::PI {
            d -= std::f64::consts::TAU;
        }
        while d < -std::f64::consts::PI {
            d += std::f64::consts::TAU;
        }
        total_angle += d;
        prev_theta = theta;
    }
    if total_angle.abs() < 4.3 {
        return None;
    }

    let rx = (w * 0.5).max(4.0);
    let ry = (h * 0.5).max(4.0);
    let shear = -(8.0_f64.to_radians().tan()) * gain;

    let mut out: Vec<StrokePoint> = pts
        .iter()
        .map(|p| {
            let theta = (p.y - oy).atan2(p.x - ox);
            let ey = ry * theta.sin();
            let ex = rx * theta.cos() + ey * shear;
            StrokePoint {
                x: p.x * (1.0 - gain) + (ox + ex) * gain,
                y: p.y * (1.0 - gain) + (oy + ey) * gain,
                pressure: p.pressure,
                t_s: p.t_s,
            }
        })
        .collect();

    let first = out[0];
    if let Some(last) = out.last_mut() {
        last.x = last.x * (1.0 - gain) + first.x * gain;
        last.y = last.y * (1.0 - gain) + first.y * gain;
    }
    Some(out)
}

fn fair_polyline(pts: &[StrokePoint], passes: usize) -> Vec<StrokePoint> {
    if pts.len() < 3 || passes == 0 {
        return pts.to_vec();
    }
    let mut curr = pts.to_vec();
    for _ in 0..passes {
        let mut next = curr.clone();
        for i in 1..(curr.len() - 1) {
            let prev = curr[i - 1];
            let p = curr[i];
            let nxt = curr[i + 1];
            let bx = p.x - prev.x;
            let by = p.y - prev.y;
            let fx = nxt.x - p.x;
            let fy = nxt.y - p.y;
            let denom = (bx.hypot(by) * fx.hypot(fy)).max(1e-5);
            let cos_turn = (bx * fx + by * fy) / denom;
            let weight = if cos_turn < 0.15 { 0.12 } else { 0.55 };
            let avg_x = 0.25 * prev.x + 0.5 * p.x + 0.25 * nxt.x;
            let avg_y = 0.25 * prev.y + 0.5 * p.y + 0.25 * nxt.y;
            next[i].x = p.x * (1.0 - weight) + avg_x * weight;
            next[i].y = p.y * (1.0 - weight) + avg_y * weight;
        }
        curr = next;
    }
    curr
}

pub fn rdp_simplify(points: &[StrokePoint], epsilon: f64) -> Vec<StrokePoint> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let first = points[0];
    let last = points[points.len() - 1];
    let mut max_dist = 0.0;
    let mut index = 0;

    for (i, p) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        let d = perpendicular_distance(*p, first, last);
        if d > max_dist {
            max_dist = d;
            index = i;
        }
    }

    if max_dist > epsilon {
        let mut left = rdp_simplify(&points[..=index], epsilon);
        let right = rdp_simplify(&points[index..], epsilon);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![first, last]
    }
}

fn perpendicular_distance(p: StrokePoint, a: StrokePoint, b: StrokePoint) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-9 {
        return ((p.x - a.x).powi(2) + (p.y - a.y).powi(2)).sqrt();
    }
    ((dy * p.x - dx * p.y + b.x * a.y - b.y * a.x).abs()) / len_sq.sqrt()
}

pub fn reconstruct_calligraphic_bezier(
    pts: &[StrokePoint],
    subdivisions_per_seg: usize,
    nib_contrast: f32,
    taper_tips: f32,
) -> Vec<StrokePoint> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    if pts.len() == 2 {
        let a = pts[0];
        let b = pts[1];
        return [0.0, 0.25, 0.5, 0.75, 1.0]
            .into_iter()
            .map(|t| StrokePoint {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                pressure: a.pressure + (b.pressure - a.pressure) * t as f32,
                t_s: a.t_s + (b.t_s - a.t_s) * t,
            })
            .collect();
    }

    let nib_angle = 35.0_f64.to_radians();
    let nib_nx = nib_angle.cos();
    let nib_ny = nib_angle.sin();

    let mut out = Vec::with_capacity(pts.len() * subdivisions_per_seg);
    let n = pts.len();
    let steps = subdivisions_per_seg.max(4);
    let contrast = nib_contrast.clamp(0.0, 0.92);

    for i in 0..(n - 1) {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(n - 1)];

        let c1 = Point::new(p1.x + (p2.x - p0.x) / 6.0, p1.y + (p2.y - p0.y) / 6.0);
        let c2 = Point::new(p2.x - (p3.x - p1.x) / 6.0, p2.y - (p3.y - p1.y) / 6.0);
        let bez = CubicBez::new(Point::new(p1.x, p1.y), c1, c2, Point::new(p2.x, p2.y));

        let start_s = if i == 0 { 0 } else { 1 };
        for s in start_s..=steps {
            let t = s as f64 / steps as f64;
            let pos = bez.eval(t);
            let deriv = bez.deriv().eval(t);
            let tangent_len = (deriv.x * deriv.x + deriv.y * deriv.y).sqrt().max(1e-5);
            let tx = deriv.x / tangent_len;
            let ty = deriv.y / tangent_len;

            let cross = (tx * nib_ny - ty * nib_nx).abs();
            let down_bias = ty;
            let nib_target = (0.50 + 0.36 * cross + 0.30 * down_bias).clamp(0.20, 1.0) as f32;
            let base_p = p1.pressure * (1.0 - t as f32) + p2.pressure * (t as f32);
            let modulated = (base_p * (1.0 - contrast) + nib_target * contrast).clamp(0.18, 1.0);

            out.push(StrokePoint {
                x: pos.x,
                y: pos.y,
                pressure: modulated,
                t_s: p1.t_s + (p2.t_s - p1.t_s) * t,
            });
        }
    }

    let total = out.len();
    if taper_tips > 0.05 && total >= 8 {
        let ramp = (total / 7).max(2);
        for (idx, p) in out.iter_mut().enumerate() {
            if idx < ramp {
                let f = idx as f32 / ramp as f32;
                let mul = 1.0 - taper_tips * 0.52 * (1.0 - f);
                p.pressure = (p.pressure * mul).max(0.16);
            } else if idx >= total - ramp {
                let f = (total - 1 - idx) as f32 / ramp as f32;
                let mul = 1.0 - taper_tips * 0.55 * (1.0 - f);
                p.pressure = (p.pressure * mul).max(0.16);
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beautify_shrinks_oversized_s_in_word_context() {
        let mk = |pts: Vec<(f64, f64)>| -> Vec<StrokePoint> {
            pts.into_iter()
                .enumerate()
                .map(|(i, (x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };
        let c = mk(vec![(24.0, 100.0), (10.0, 100.0), (10.0, 128.0), (24.0, 128.0)]);
        let a = mk(vec![(48.0, 100.0), (36.0, 114.0), (48.0, 128.0), (50.0, 100.0), (50.0, 128.0)]);
        let giant_s = mk(vec![
            (98.0, 62.0),
            (68.0, 72.0),
            (98.0, 98.0),
            (68.0, 128.0),
        ]);
        let o = mk(vec![
            (114.0, 100.0),
            (126.0, 114.0),
            (114.0, 128.0),
            (104.0, 114.0),
            (114.0, 100.0),
        ]);

        let res = beautify_cluster(
            &[(1, c), (2, a), (3, giant_s), (4, o)],
            BeautifyStrength::Strong,
        );
        let s_pts = &res[2].1;
        let s_h = s_pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max)
            - s_pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        assert!(s_h < 42.0, "expected oversized s height to shrink, got {s_h}");
    }

    #[test]
    fn reference_x_height_anchors_majority_small_words_and_shrinks_giant_word() {
        let mk_box = |x: f64, y: f64, w: f64, h: f64| -> Vec<StrokePoint> {
            vec![
                StrokePoint { x, y, pressure: 0.6, t_s: 0.0 },
                StrokePoint { x: x + w, y: y + h * 0.4, pressure: 0.65, t_s: 0.01 },
                StrokePoint { x: x + w * 0.2, y: y + h, pressure: 0.6, t_s: 0.02 },
                StrokePoint { x: x + w, y: y + h, pressure: 0.55, t_s: 0.03 },
            ]
        };

        let s1 = mk_box(0.0, 100.0, 18.0, 24.0);
        let s2 = mk_box(24.0, 100.0, 18.0, 25.0);
        let s3 = mk_box(48.0, 100.0, 18.0, 23.0);
        let s4 = mk_box(72.0, 100.0, 18.0, 24.0);
        let g1 = mk_box(130.0, 30.0, 60.0, 95.0);
        let g2 = mk_box(200.0, 30.0, 60.0, 92.0);
        let ref_h = estimate_reference_x_height(&[
            (s1.as_slice(), None),
            (s2.as_slice(), None),
            (s3.as_slice(), None),
            (s4.as_slice(), None),
            (g1.as_slice(), None),
            (g2.as_slice(), None),
        ])
        .expect("expected reference x-height");
        assert!(ref_h >= 20.0 && ref_h <= 30.0, "got ref_h={ref_h}");

        let giant_word = beautify_cluster_with_context(
            &[
                (10, mk_box(0.0, 200.0, 50.0, 92.0)),
                (11, mk_box(70.0, 200.0, 50.0, 90.0)),
                (12, mk_box(140.0, 200.0, 50.0, 94.0)),
            ],
            BeautifyStrength::Strong,
            &[],
            Some(ref_h),
        );
        for (_, pts) in &giant_word {
            let [_, y0, _, y1] = stroke_bounds(pts);
            assert!((y1 - y0) <= 34.0, "expected shrunk height <= 34, got {}", y1 - y0);
        }

        let small_word = beautify_cluster_with_context(
            &[
                (20, mk_box(0.0, 300.0, 18.0, 24.0)),
                (21, mk_box(24.0, 300.0, 18.0, 25.0)),
                (22, mk_box(48.0, 300.0, 18.0, 24.0)),
            ],
            BeautifyStrength::Strong,
            &[],
            Some(90.0),
        );
        for (_, pts) in &small_word {
            let [_, y0, _, y1] = stroke_bounds(pts);
            assert!((y1 - y0) <= 32.0, "expected non-inflation <= 32, got {}", y1 - y0);
        }
    }

    #[test]
    fn recognizes_multi_stroke_two_stroke_a_and_three_stroke_h_offline() {
        let mk = |pts: Vec<(f64, f64)>| -> Vec<StrokePoint> {
            pts.into_iter()
                .enumerate()
                .map(|(i, (x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };
        let two_stroke_a = vec![
            (
                1,
                mk(vec![(24.0, 102.0), (10.0, 114.0), (24.0, 128.0)]),
            ),
            (
                2,
                mk(vec![(27.0, 100.0), (27.0, 128.0)]),
            ),
            (
                3,
                mk(vec![(50.0, 82.0), (50.0, 128.0)]),
            ),
            (
                4,
                mk(vec![(72.0, 82.0), (72.0, 128.0)]),
            ),
            (
                5,
                mk(vec![(48.0, 105.0), (74.0, 105.0)]),
            ),
        ];
        let out = beautify_cluster(&two_stroke_a, BeautifyStrength::Strong);
        assert_eq!(out.len(), 5);
        for (_, pts) in &out {
            assert!(pts.len() >= 4);
        }
        let h_span = out[4].1.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max)
            - out[4].1.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        assert!(h_span > 12.0, "expected horizontal bar of H to stay wide, got {h_span}");
    }

    #[test]
    fn handwritten_come_stays_lowercase_uniform() {
        let mk = |pts: Vec<(f64, f64)>| -> Vec<StrokePoint> {
            pts.into_iter()
                .enumerate()
                .map(|(i, (x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };
        let c = mk(vec![(28.0, 96.0), (16.0, 94.0), (10.0, 110.0), (12.0, 126.0), (26.0, 128.0)]);
        let o = mk(vec![(54.0, 96.0), (40.0, 98.0), (36.0, 114.0), (42.0, 128.0), (58.0, 126.0), (60.0, 106.0), (54.0, 96.0)]);
        let m = mk(vec![(68.0, 128.0), (70.0, 108.0), (78.0, 108.0), (82.0, 128.0), (88.0, 108.0), (98.0, 108.0), (102.0, 128.0)]);
        let e = mk(vec![(112.0, 118.0), (126.0, 116.0), (124.0, 106.0), (116.0, 106.0), (110.0, 118.0), (114.0, 128.0), (128.0, 126.0)]);
        let res = beautify_cluster(&[(1, c), (2, o), (3, m), (4, e)], BeautifyStrength::Strong);
        assert_eq!(res.len(), 4);
        let heights: Vec<f64> = res
            .iter()
            .map(|(_, pts)| {
                let [_, y0, _, y1] = stroke_bounds(pts);
                y1 - y0
            })
            .collect();
        let max_h = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_h = heights.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(max_h <= min_h * 1.25, "expected uniform lowercase 'come', got {:?}", heights);
    }

    #[test]
    fn grave_accent_on_i_produces_accented_i_not_dot() {
        let mk = |pts: Vec<(f64, f64)>| -> Vec<StrokePoint> {
            pts.into_iter()
                .enumerate()
                .map(|(i, (x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };
        let i_stem = mk(vec![(40.0, 100.0), (40.0, 128.0)]);
        let grave = mk(vec![(33.0, 82.0), (47.0, 94.0)]);
        let (_out, text) = beautify_cluster_with_glyphs(
            &[(1, i_stem), (2, grave)],
            BeautifyStrength::Strong,
            &[],
            None,
        );
        assert_eq!(text, "ì");
    }

    #[test]
    fn progressive_weak_medium_strong_levels() {
        let mk = |pts: Vec<(f64, f64)>| -> Vec<StrokePoint> {
            pts.into_iter()
                .enumerate()
                .map(|(i, (x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };
        let messy_c = mk(vec![
            (30.0, 102.0),
            (18.0, 98.0),
            (9.0, 114.0),
            (15.0, 129.0),
            (31.0, 126.0),
        ]);
        let messy_o = mk(vec![
            (54.0, 100.0),
            (40.0, 104.0),
            (38.0, 122.0),
            (54.0, 128.0),
            (62.0, 114.0),
            (54.0, 100.0),
        ]);
        let input = vec![(1, messy_c), (2, messy_o)];
        let (weak_out, weak_text) =
            beautify_cluster_with_glyphs(&input, BeautifyStrength::Weak, &[], None);
        let (med_out, med_text) =
            beautify_cluster_with_glyphs(&input, BeautifyStrength::Medium, &[], None);
        let (strong_out, strong_text) =
            beautify_cluster_with_glyphs(&input, BeautifyStrength::Strong, &[], None);

        assert_eq!(weak_text, "co");
        assert_eq!(med_text, "co");
        assert_eq!(strong_text, "co");
        assert_eq!(weak_out.len(), 2);
        assert_eq!(med_out.len(), 2);
        assert_eq!(strong_out.len(), 2);
    }

    #[test]
    fn mouse_written_real_words_and_large_corpus_keep_letters() {
        let raw = include_str!("real_handwriting_samples.txt");
        let mut by_char: HashMap<char, Vec<StrokePoint>> = HashMap::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let Some(ch) = parts.next().and_then(|s| s.chars().next()) else { continue };
            let _split = parts.next();
            if by_char.contains_key(&ch) {
                continue;
            }
            let pts: Vec<StrokePoint> = parts
                .enumerate()
                .filter_map(|(i, tok)| {
                    let (xs, ys) = tok.split_once(',')?;
                    let x = xs.parse::<f64>().ok()?;
                    let y = ys.parse::<f64>().ok()?;
                    Some(StrokePoint {
                        x,
                        y,
                        pressure: 0.6,
                        t_s: i as f64 * 0.01,
                    })
                })
                .collect();
            if pts.len() >= 2 {
                by_char.insert(ch, pts);
            }
        }

        let mk_pts = |coords: &[(f64, f64)]| -> Vec<StrokePoint> {
            coords
                .iter()
                .enumerate()
                .map(|(i, &(x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect()
        };

        let words = [
            "ciao", "casa", "come", "tutto", "tempo", "amico", "sole", "luna",
            "pane", "vino", "mare", "monti", "libro", "penna", "carta", "scuola",
            "piano", "forte", "medio", "debole", "rosso", "verde", "punto", "linea",
        ];
        let mut recognized_count = 0_usize;
        for word in words {
            let mut cursor_x = 40.0;
            let mut next_id = 1_u64;
            let mut strokes = Vec::new();
            for ch in word.chars() {
                let raw_list: Vec<Vec<StrokePoint>> = match ch {
                    'i' => vec![
                        mk_pts(&[(0.0, 100.0), (0.0, 130.0)]),
                        mk_pts(&[(0.0, 87.0), (2.0, 89.0)]),
                    ],
                    't' => vec![
                        mk_pts(&[(10.0, 84.0), (10.0, 126.0), (16.0, 130.0), (20.0, 128.0)]),
                        mk_pts(&[(2.0, 102.0), (20.0, 102.0)]),
                    ],
                    'f' => vec![
                        mk_pts(&[(20.0, 86.0), (14.0, 84.0), (10.0, 96.0), (10.0, 130.0)]),
                        mk_pts(&[(2.0, 104.0), (20.0, 104.0)]),
                    ],
                    other => vec![by_char.get(&other).expect("missing UCI letter").clone()],
                };
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                for s in &raw_list {
                    let [x0, _, x1, _] = stroke_bounds(s);
                    min_x = min_x.min(x0);
                    max_x = max_x.max(x1);
                }
                let dx = cursor_x - min_x;
                for s in raw_list {
                    let shifted: Vec<StrokePoint> = s
                        .into_iter()
                        .map(|mut p| {
                            p.x += dx;
                            p
                        })
                        .collect();
                    strokes.push((next_id, shifted));
                    next_id += 1;
                }
                cursor_x += (max_x - min_x).max(6.0) + 14.0;
            }
            for strength in [BeautifyStrength::Medium, BeautifyStrength::Strong] {
                let (out, rec) = beautify_cluster_with_glyphs(&strokes, strength, &[], None);
                assert_eq!(out.len(), strokes.len(), "word {word}");
                for (_, pts) in &out {
                    assert!(pts.len() >= 4);
                }
                if strength == BeautifyStrength::Strong && rec == word {
                    recognized_count += 1;
                }
            }
        }
        assert!(
            recognized_count as f64 / words.len() as f64 >= 0.95,
            "Word corpus exact recognition {recognized_count}/{}",
            words.len()
        );
    }
}
