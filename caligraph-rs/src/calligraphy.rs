//! Smart Ink calligraphic reconstruction engine:
//! 1. Robust local x-height estimation & outlier sizing (sparing real ascenders/descenders)
//! 2. Huber IRLS baseline deskew (rigidly preserving diacritics above stems)
//! 3. Weighted histogram slant normalization anchored to the baseline
//! 4. Non-destructive horizontal layout preservation (no aggressive word crushing)
//! 5. Corner-preserving zero-phase Taubin fairing + centripetal Catmull-Rom (`kurbo`)
//! 6. Selectable `NibProfile` (`Gel` vs `Fountain`) and optional high-confidence
//!    template synthesis restricted strictly to explicit `BeautifyStrength::Strong`.

use crate::clustering::StrokeId;
use crate::glyphs::{
    classify_stroke_candidates, has_glyph_template, instantiate_glyph_strokes,
    normalize_glyph_char, pick_accepted_guess, OfflineGlyphGuess,
};
use crate::lexicon::decode_word_from_candidates;
use crate::prediction::StrokePoint;
use kurbo::{CubicBez, ParamCurve, ParamCurveDeriv, Point};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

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
#[serde(rename_all = "lowercase")]
#[allow(dead_code)]
pub enum NibProfile {
    Gel,
    Fountain,
}

impl Default for NibProfile {
    fn default() -> Self {
        Self::Fountain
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
    outlier_gain: f64,
    allow_synth: bool,
    idealize_oval_gain: f64,
    taubin_passes: usize,
    rdp_eps_factor: f64,
    subdiv: usize,
    nib_contrast: f32,
    taper_tips: f32,
    force_mild_italic: bool,
}

fn profile_for(strength: BeautifyStrength) -> StrengthProfile {
    match strength {
        BeautifyStrength::Weak => StrengthProfile {
            max_tilt_deg: 12.0,
            deskew_gain: 0.38,
            slant_gain: 0.28,
            baseline_gain: 0.22,
            outlier_gain: 0.58,
            allow_synth: false,
            idealize_oval_gain: 0.18,
            taubin_passes: 2,
            rdp_eps_factor: 0.011,
            subdiv: 8,
            nib_contrast: 0.28,
            taper_tips: 0.20,
            force_mild_italic: false,
        },
        BeautifyStrength::Medium => StrengthProfile {
            max_tilt_deg: 16.0,
            deskew_gain: 0.72,
            slant_gain: 0.58,
            baseline_gain: 0.45,
            outlier_gain: 0.85,
            allow_synth: false,
            idealize_oval_gain: 0.42,
            taubin_passes: 3,
            rdp_eps_factor: 0.014,
            subdiv: 10,
            nib_contrast: 0.52,
            taper_tips: 0.42,
            force_mild_italic: false,
        },
        BeautifyStrength::Strong => StrengthProfile {
            max_tilt_deg: 22.0,
            deskew_gain: 0.95,
            slant_gain: 0.85,
            baseline_gain: 0.70,
            outlier_gain: 0.98,
            allow_synth: true,
            idealize_oval_gain: 0.75,
            taubin_passes: 4,
            rdp_eps_factor: 0.017,
            subdiv: 12,
            nib_contrast: 0.72,
            taper_tips: 0.62,
            force_mild_italic: true,
        },
    }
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

/// Beautifies a cluster in-place using Smart Ink defaults (`NibProfile::Fountain`)
/// and an optional page-wide reference x-height anchor.
pub fn beautify_cluster_with_context(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
    reference_x_height: Option<f64>,
) -> Vec<(StrokeId, Vec<StrokePoint>)> {
    beautify_cluster_with_options(
        strokes,
        strength,
        NibProfile::Fountain,
        hints,
        reference_x_height,
        false,
    )
    .0
}

pub fn beautify_cluster_with_glyphs(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    hints: &[StrokeSemanticHint],
    reference_x_height: Option<f64>,
) -> (Vec<(StrokeId, Vec<StrokePoint>)>, String) {
    beautify_cluster_with_options(
        strokes,
        strength,
        NibProfile::Fountain,
        hints,
        reference_x_height,
        true,
    )
}

/// Full entry point allowing callers (e.g. `app.rs`) to select `NibProfile`
/// (`Gel` or `Fountain`) explicitly.
pub fn beautify_cluster_with_options(
    strokes: &[(StrokeId, Vec<StrokePoint>)],
    strength: BeautifyStrength,
    nib_profile: NibProfile,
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

    // Clone and sanitize incoming points (drop NaN/Inf and micro-duplicates).
    let mut work: Vec<(StrokeId, Vec<StrokePoint>)> = strokes
        .iter()
        .map(|(id, pts)| (*id, dedup_points(pts, 0.12)))
        .collect();

    let non_empty_count = work.iter().filter(|(_, pts)| pts.len() >= 2).count();
    if non_empty_count == 0 {
        return (work, String::new());
    }

    // 1. Robust cluster x-height estimation.
    let x_h = estimate_cluster_x_height(&work, &hint_map, reference_x_height);

    // 2. Classify lightweight structural tags (diagram, diacritic, operator, body).
    let tags: Vec<StrokeTag> = work
        .iter()
        .map(|(id, pts)| classify_stroke_tag(pts, x_h, hint_map.get(id)))
        .collect();

    // Compute cluster centroid over non-diagram strokes for rigid rotation pivot.
    let (pivot_x, pivot_y) = compute_cluster_pivot(&work, &tags);

    // 3. Robust Huber IRLS baseline deskew (rotates diacritics rigidly with stems).
    let tilt_rad = estimate_huber_baseline_angle(&work, &tags, &hint_map, x_h, prof.max_tilt_deg);
    if tilt_rad.abs() > 0.004 && prof.deskew_gain > 0.02 {
        let rot = -tilt_rad * prof.deskew_gain;
        let (sin_r, cos_r) = rot.sin_cos();
        for (i, (_, pts)) in work.iter_mut().enumerate() {
            if tags[i] == StrokeTag::Diagram {
                continue;
            }
            for p in pts.iter_mut() {
                let dx = p.x - pivot_x;
                let dy = p.y - pivot_y;
                p.x = pivot_x + dx * cos_r - dy * sin_r;
                p.y = pivot_y + dx * sin_r + dy * cos_r;
            }
        }
    }

    // Estimate deskewed baseline_y over body strokes (excluding descenders).
    let baseline_y = estimate_baseline_y(&work, &tags, &hint_map, x_h);

    // 4. Histogram-based slant normalization anchored to baseline_y.
    if let Some(dom_lean_deg) = estimate_dominant_slant_deg(&work, &tags, x_h) {
        let target_deg = if prof.force_mild_italic {
            6.0
        } else {
            dom_lean_deg.clamp(-2.0, 9.0)
        };
        let delta_deg = (target_deg - dom_lean_deg).clamp(-18.0, 18.0);
        let apply_rad = (delta_deg * prof.slant_gain).to_radians();
        let shear = apply_rad.tan();
        if shear.abs() > 0.005 {
            for (i, (_, pts)) in work.iter_mut().enumerate() {
                if tags[i] == StrokeTag::Diagram {
                    continue;
                }
                for p in pts.iter_mut() {
                    p.x -= (p.y - baseline_y) * shear;
                }
            }
        }
    }

    // 5. Outlier vertical scaling & subtle baseline settle (preserves real ascenders/descenders).
    for (i, (id, pts)) in work.iter_mut().enumerate() {
        if pts.len() < 2 || matches!(tags[i], StrokeTag::Diagram | StrokeTag::Diacritic | StrokeTag::Operator) {
            continue;
        }
        let hint = hint_map.get(id).copied();
        let [bx0, by0, bx1, by1] = stroke_bounds(pts);
        let h = (by1 - by0).max(1.0);
        let cx = 0.5 * (bx0 + bx1);

        let role = hint.map(|hnt| hnt.role);
        let target_h_opt = if let Some(ratio) = hint.and_then(|hnt| hnt.target_height_ratio) {
            if ratio.is_finite() && ratio > 0.1 {
                Some((ratio * x_h).clamp(8.0, x_h * 3.0))
            } else {
                None
            }
        } else if hint.is_some_and(|hnt| hnt.oversized_or_misplaced) {
            Some(match role {
                Some(GlyphRole::Ascender | GlyphRole::Descender | GlyphRole::Cap) => x_h * 1.52,
                _ => x_h,
            })
        } else if role.is_none() && h > x_h * 1.85 {
            // Unhinted giant outlier letter (e.g. giant 's' in "caso"); normal ascenders <= 1.75 * x_h.
            Some(x_h)
        } else {
            None
        };

        let mut scale = 1.0_f64;
        if let Some(target_h) = target_h_opt {
            let ratio = (target_h / h).clamp(0.22, 1.8);
            scale = 1.0 + (ratio - 1.0) * prof.outlier_gain;
        }

        // Only gently nudge clear x-height bodies toward the baseline; leave descenders alone.
        let looks_descender = matches!(role, Some(GlyphRole::Descender))
            || (role.is_none() && by1 - baseline_y > x_h * 0.22);
        let y_shift = if !looks_descender && (by1 - baseline_y).abs() <= x_h * 0.55 {
            (baseline_y - by1) * prof.baseline_gain
        } else {
            0.0
        };

        if (scale - 1.0).abs() > 0.015 || y_shift.abs() > 0.4 {
            let anchor_y = by1 + y_shift;
            for p in pts.iter_mut() {
                p.x = cx + (p.x - cx) * scale;
                p.y = anchor_y + (p.y + y_shift - anchor_y) * scale;
            }
        }
    }

    // 6. Optional read-only offline transcript decoding (never alters visual ink).
    let recognized = if collect_recognized {
        decode_transcript_readonly(&work, &tags, x_h, baseline_y)
    } else {
        String::new()
    };

    // 7. Gentle operator straightening, oval fairing, optional `Strong` synthesis,
    //    corner-preserving Taubin smoothing, RDP, and centripetal Catmull-Rom + NibProfile.
    let rdp_eps = (x_h * prof.rdp_eps_factor).clamp(0.22, 0.75);
    let mut output: Vec<(StrokeId, Vec<StrokePoint>)> = Vec::with_capacity(work.len());

    for (i, (id, pts)) in work.into_iter().enumerate() {
        let tag = tags[i];
        if pts.len() < 2 || tag == StrokeTag::Diagram {
            output.push((id, pts));
            continue;
        }

        if tag == StrokeTag::Diacritic {
            let smoothed = if pts.len() >= 4 {
                taubin_smooth_preserve_corners(&pts, 1)
            } else {
                pts
            };
            output.push((id, smoothed));
            continue;
        }

        if tag == StrokeTag::Operator {
            let processed = try_straighten_horizontal(&pts, prof.deskew_gain).unwrap_or(pts);
            let final_pts = apply_nib_profile(
                &processed,
                nib_profile,
                prof.nib_contrast * 0.45,
                prof.taper_tips * 0.35,
            );
            output.push((id, final_pts));
            continue;
        }

        // Strict opt-in synthesis: ONLY in `BeautifyStrength::Strong` ("Sintesi").
        if prof.allow_synth {
            let hint = hint_map.get(&id).copied();
            if let Some(synth) = try_high_confidence_synthesis(&pts, hint, x_h, baseline_y) {
                let styled = apply_nib_profile(&synth, nib_profile, prof.nib_contrast, prof.taper_tips);
                output.push((id, styled));
                continue;
            }
        }

        // Smart Ink fairing path: preserves user's real handwriting faithfully.
        let shaped = try_idealize_oval(&pts, prof.idealize_oval_gain).unwrap_or(pts);
        let faired = taubin_smooth_preserve_corners(&shaped, prof.taubin_passes);
        let simplified = rdp_simplify_preserving_corners(&faired, rdp_eps);
        let rebuilt = reconstruct_with_nib(
            &simplified,
            prof.subdiv,
            nib_profile,
            prof.nib_contrast,
            prof.taper_tips,
        );
        output.push((id, rebuilt));
    }

    (output, recognized)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StrokeTag {
    Body,
    Diacritic,
    Operator,
    Diagram,
}

fn classify_stroke_tag(
    pts: &[StrokePoint],
    x_h: f64,
    hint: Option<&StrokeSemanticHint>,
) -> StrokeTag {
    if let Some(h) = hint {
        match h.role {
            GlyphRole::Diagram => return StrokeTag::Diagram,
            GlyphRole::AccentDot => return StrokeTag::Diacritic,
            GlyphRole::Operator => return StrokeTag::Operator,
            _ => {}
        }
    }
    if pts.len() < 2 {
        return StrokeTag::Diacritic;
    }
    let [x0, y0, x1, y1] = stroke_bounds(pts);
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    let diag = w.hypot(h);
    let plen = polyline_len(pts);
    let chord = (pts[pts.len() - 1].x - pts[0].x).hypot(pts[pts.len() - 1].y - pts[0].y);

    if h <= x_h * 0.45 && w <= x_h * 0.80 && diag <= x_h * 0.90 {
        return StrokeTag::Diacritic;
    }
    if w >= (x_h * 0.65).max(12.0) && h <= (x_h * 0.30).max(10.0) && plen <= chord * 1.12 {
        return StrokeTag::Operator;
    }
    if (w >= (x_h * 3.2).max(85.0) && h <= (x_h * 0.42).max(14.0))
        || (h >= (x_h * 3.2).max(85.0) && w <= (x_h * 0.42).max(14.0))
    {
        return StrokeTag::Diagram;
    }
    if w >= (x_h * 2.6).max(70.0) && h >= (x_h * 1.9).max(50.0) {
        let perim_ratio = plen / (2.0 * (w + h)).max(1e-4);
        if chord / diag.max(1e-4) <= 0.38 && perim_ratio <= 1.65 {
            return StrokeTag::Diagram;
        }
    }
    StrokeTag::Body
}

fn compute_cluster_pivot(work: &[(StrokeId, Vec<StrokePoint>)], tags: &[StrokeTag]) -> (f64, f64) {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut count = 0usize;
    for (i, (_, pts)) in work.iter().enumerate() {
        if tags[i] == StrokeTag::Diagram {
            continue;
        }
        for p in pts {
            sx += p.x;
            sy += p.y;
            count += 1;
        }
    }
    if count == 0 {
        (0.0, 0.0)
    } else {
        (sx / count as f64, sy / count as f64)
    }
}

fn estimate_cluster_x_height(
    work: &[(StrokeId, Vec<StrokePoint>)],
    hint_map: &HashMap<StrokeId, StrokeSemanticHint>,
    reference_x_height: Option<f64>,
) -> f64 {
    let mut heights = Vec::new();
    for (id, pts) in work {
        if pts.len() < 2 {
            continue;
        }
        if let Some(h) = hint_map.get(id) {
            if matches!(h.role, GlyphRole::Diagram | GlyphRole::AccentDot | GlyphRole::Operator) {
                continue;
            }
        }
        let [x0, y0, x1, y1] = stroke_bounds(pts);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);
        if h < 6.0 && w < 8.0 {
            continue;
        }
        if h < 5.0 || (w > (h * 4.5).max(85.0) && h < 14.0) {
            continue;
        }
        if w > 180.0 && h > 90.0 {
            continue;
        }
        let adjusted_h = match hint_map.get(id).map(|hnt| hnt.role) {
            Some(GlyphRole::Ascender | GlyphRole::Descender | GlyphRole::Cap) => h / 1.52,
            _ => h,
        };
        heights.push(adjusted_h);
    }
    heights.sort_by(|a, b| a.total_cmp(b));

    let valid_ref = reference_x_height.filter(|r| r.is_finite() && (10.0..=120.0).contains(r));
    if heights.is_empty() {
        return valid_ref.unwrap_or(24.0);
    }
    let q40_idx = ((heights.len() - 1) as f64 * 0.40).round() as usize;
    let q40 = heights[q40_idx];
    let q50 = heights[heights.len() / 2];
    let mut est = (0.65 * q40 + 0.35 * q50).clamp(10.0, 120.0);

    if let Some(ref_h) = valid_ref {
        if ref_h >= 0.45 * est && ref_h <= 2.2 * est {
            est = 0.65 * est + 0.35 * ref_h;
        }
    }
    est
}

/// Fits baseline slope `y = m*x + b` with Huber Iteratively Reweighted Least Squares
/// so descenders (`g`, `p`, `q`, `y`) do not skew the deskew angle.
fn estimate_huber_baseline_angle(
    work: &[(StrokeId, Vec<StrokePoint>)],
    tags: &[StrokeTag],
    hint_map: &HashMap<StrokeId, StrokeSemanticHint>,
    x_h: f64,
    max_tilt_deg: f64,
) -> f64 {
    let mut anchors: Vec<(f64, f64)> = Vec::new();
    for (i, (id, pts)) in work.iter().enumerate() {
        if tags[i] != StrokeTag::Body || pts.len() < 2 {
            continue;
        }
        if matches!(hint_map.get(id).map(|h| h.role), Some(GlyphRole::Descender)) {
            continue;
        }
        let [x0, _, x1, y1] = stroke_bounds(pts);
        anchors.push((0.5 * (x0 + x1), y1));
    }
    if anchors.len() < 3 {
        return 0.0;
    }

    let min_x = anchors.iter().map(|a| a.0).fold(f64::INFINITY, f64::min);
    let max_x = anchors.iter().map(|a| a.0).fold(f64::NEG_INFINITY, f64::max);
    if max_x - min_x < x_h * 1.8 {
        return 0.0;
    }

    let delta = (0.18 * x_h).max(3.0);
    let mut weights = vec![1.0_f64; anchors.len()];
    let mut slope = 0.0_f64;

    for _ in 0..6 {
        let w_sum: f64 = weights.iter().sum();
        if w_sum < 1e-6 {
            return 0.0;
        }
        let mx = anchors.iter().zip(&weights).map(|(a, w)| a.0 * w).sum::<f64>() / w_sum;
        let my = anchors.iter().zip(&weights).map(|(a, w)| a.1 * w).sum::<f64>() / w_sum;
        let num: f64 = anchors
            .iter()
            .zip(&weights)
            .map(|(a, w)| w * (a.0 - mx) * (a.1 - my))
            .sum();
        let den: f64 = anchors
            .iter()
            .zip(&weights)
            .map(|(a, w)| w * (a.0 - mx).powi(2))
            .sum();
        if den < 1e-4 {
            return 0.0;
        }
        slope = num / den;
        let intercept = my - slope * mx;
        for (idx, a) in anchors.iter().enumerate() {
            let r = (a.1 - (slope * a.0 + intercept)).abs();
            weights[idx] = if r <= delta { 1.0 } else { delta / r };
        }
    }

    let max_rad = max_tilt_deg.to_radians();
    slope.atan().clamp(-max_rad, max_rad)
}

fn estimate_baseline_y(
    work: &[(StrokeId, Vec<StrokePoint>)],
    tags: &[StrokeTag],
    hint_map: &HashMap<StrokeId, StrokeSemanticHint>,
    x_h: f64,
) -> f64 {
    let mut bottoms: Vec<f64> = Vec::new();
    for (i, (id, pts)) in work.iter().enumerate() {
        if tags[i] != StrokeTag::Body || pts.len() < 2 {
            continue;
        }
        if matches!(hint_map.get(id).map(|h| h.role), Some(GlyphRole::Descender)) {
            continue;
        }
        let [_, _, _, y1] = stroke_bounds(pts);
        bottoms.push(y1);
    }
    if bottoms.is_empty() {
        return 0.0;
    }
    bottoms.sort_by(|a, b| a.total_cmp(b));
    let rough_med = bottoms[bottoms.len() / 2];
    let mut trimmed: Vec<f64> = bottoms
        .into_iter()
        .filter(|&y| (y - rough_med).abs() <= x_h * 0.45)
        .collect();
    if trimmed.is_empty() {
        rough_med
    } else {
        median_of(&mut trimmed).unwrap_or(rough_med)
    }
}

/// Computes dominant lean angle in degrees (`> 0` = leaning right in screen coords)
/// via a Gaussian-smoothed weighted histogram of near-vertical segments.
fn estimate_dominant_slant_deg(
    work: &[(StrokeId, Vec<StrokePoint>)],
    tags: &[StrokeTag],
    x_h: f64,
) -> Option<f64> {
    const BINS: usize = 65; // -32° .. +32°
    let mut hist = [0.0_f64; BINS];
    let mut total_w = 0.0_f64;

    for (i, (_, pts)) in work.iter().enumerate() {
        if tags[i] != StrokeTag::Body || pts.len() < 2 {
            continue;
        }
        for w in pts.windows(2) {
            let mut dx = w[1].x - w[0].x;
            let mut dy = w[1].y - w[0].y;
            let len = dx.hypot(dy);
            if len < (x_h * 0.14).max(2.0) {
                continue;
            }
            // Orient segment downward so positive lean = slanted toward top-right.
            if dy < 0.0 {
                dx = -dx;
                dy = -dy;
            }
            if dy <= 0.45 * dx.abs() {
                continue;
            }
            let deg = (-dx).atan2(dy).to_degrees();
            if (-32.0..=32.0).contains(&deg) {
                total_w += len;
                for (b, slot) in hist.iter_mut().enumerate() {
                    let bd = b as f64 - 32.0;
                    let d = bd - deg;
                    if d.abs() <= 8.0 {
                        *slot += len * (-0.5 * (d / 2.5).powi(2)).exp();
                    }
                }
            }
        }
    }

    if total_w < x_h * 1.4 {
        return None;
    }

    let (peak_idx, &peak_val) = hist
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    let hist_sum: f64 = hist.iter().sum();
    if hist_sum <= 1e-6 || peak_val / hist_sum < 0.045 {
        return None;
    }
    Some(peak_idx as f64 - 32.0)
}

fn try_high_confidence_synthesis(
    pts: &[StrokePoint],
    hint: Option<StrokeSemanticHint>,
    x_h: f64,
    baseline_y: f64,
) -> Option<Vec<StrokePoint>> {
    let [x0, y0, x1, y1] = stroke_bounds(pts);
    let w = (x1 - x0).max(0.0);
    let h = (y1 - y0).max(0.0);
    if w > x_h * 2.2 || h < x_h * 0.35 || polyline_len(pts) > x_h * 6.5 {
        return None;
    }

    let target_ch = if let Some(ch) = hint.and_then(|hnt| hnt.glyph) {
        normalize_glyph_char(ch)?
    } else {
        let cands = classify_stroke_candidates(pts, x_h, baseline_y);
        let best = pick_accepted_guess(&cands)?;
        if best.score > 0.155 || best.nn_prob < 0.72 {
            return None;
        }
        best.glyph
    };

    if !has_glyph_template(target_ch) {
        return None;
    }
    let slot_cx = 0.5 * (x0 + x1);
    let t0 = pts.first().map_or(0.0, |p| p.t_s);
    let mut strokes = instantiate_glyph_strokes(target_ch, slot_cx, baseline_y, x_h, 1, t0)?;
    strokes.pop()
}

fn decode_transcript_readonly(
    work: &[(StrokeId, Vec<StrokePoint>)],
    tags: &[StrokeTag],
    x_h: f64,
    baseline_y: f64,
) -> String {
    let mut bodies: Vec<(f64, &[StrokePoint])> = work
        .iter()
        .enumerate()
        .filter(|&(i, (_, pts))| tags[i] == StrokeTag::Body && pts.len() >= 2)
        .map(|(_, (_, pts))| {
            let [x0, _, x1, _] = stroke_bounds(pts);
            (0.5 * (x0 + x1), pts.as_slice())
        })
        .collect();
    if bodies.is_empty() {
        return String::new();
    }
    bodies.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut slot_cands: Vec<Vec<OfflineGlyphGuess>> = Vec::with_capacity(bodies.len());
    let mut raw_best: Vec<char> = Vec::with_capacity(bodies.len());
    for (_, pts) in bodies {
        let cands = classify_stroke_candidates(pts, x_h, baseline_y);
        if let Some(best) = pick_accepted_guess(&cands) {
            raw_best.push(best.glyph);
            slot_cands.push(cands);
        }
    }
    if raw_best.is_empty() {
        return String::new();
    }
    let decoded = decode_word_from_candidates(&slot_cands, &raw_best);
    decoded.into_iter().collect()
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
        let w = (bx1 - bx0).max(0.0);
        let h = (by1 - by0).max(0.0);
        if h < 10.0 {
            continue;
        }
        max_raw_h = max_raw_h.max(h);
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
    normalized.sort_by(|a, b| a.total_cmp(b));
    let q40_idx = ((normalized.len() - 1) as f64 * 0.40).round() as usize;
    let est = 0.6 * normalized[q40_idx] + 0.4 * normalized[normalized.len() / 2];
    Some(est.max(16.0))
}

fn try_straighten_horizontal(pts: &[StrokePoint], gain: f64) -> Option<Vec<StrokePoint>> {
    if gain <= 0.05 || pts.len() < 2 {
        return None;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let chord = (b.x - a.x).hypot(b.y - a.y);
    if chord < 10.0 {
        return None;
    }
    let arc = polyline_len(pts);
    let max_d = pts
        .iter()
        .skip(1)
        .take(pts.len().saturating_sub(2))
        .map(|&p| perpendicular_distance(p, a, b))
        .fold(0.0_f64, f64::max);
    if arc / chord > 1.08 || max_d > chord * 0.08 {
        return None;
    }

    let angle = (b.y - a.y).atan2(b.x - a.x);
    let snap_thresh = 10.0_f64.to_radians();
    if angle.abs() > snap_thresh && (angle.abs() - PI).abs() > snap_thresh {
        return None;
    }

    let mid_y = 0.5 * (a.y + b.y);
    let out = (0..=8)
        .map(|i| {
            let t = i as f64 / 8.0;
            let src_idx = ((pts.len() - 1) as f64 * t).round() as usize;
            let src = pts[src_idx.min(pts.len() - 1)];
            let lx = a.x + (b.x - a.x) * t;
            let ly = mid_y;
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
    if gain <= 0.05 || pts.len() < 6 {
        return None;
    }
    let [min_x, min_y, max_x, max_y] = stroke_bounds(pts);
    let w = max_x - min_x;
    let h = max_y - min_y;
    let diag = w.hypot(h);
    if w < 8.0 || h < 8.0 {
        return None;
    }
    let start_end = (pts[pts.len() - 1].x - pts[0].x).hypot(pts[pts.len() - 1].y - pts[0].y);
    if start_end > diag * 0.34 {
        return None;
    }
    let plen = polyline_len(pts);
    if plen / (2.0 * (w + h)).max(1e-4) > 1.55 {
        return None;
    }

    let ox = 0.5 * (min_x + max_x);
    let oy = 0.5 * (min_y + max_y);
    let mut total_angle = 0.0_f64;
    let mut prev_theta = (pts[0].y - oy).atan2(pts[0].x - ox);
    for p in pts.iter().skip(1) {
        let theta = (p.y - oy).atan2(p.x - ox);
        let mut d = theta - prev_theta;
        while d > PI {
            d -= TAU;
        }
        while d < -PI {
            d += TAU;
        }
        total_angle += d;
        prev_theta = theta;
    }
    if total_angle.abs() < 4.3 {
        return None;
    }

    let rx = (w * 0.5).max(4.0);
    let ry = (h * 0.5).max(4.0);
    let shear = -(6.0_f64.to_radians().tan()) * gain;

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

fn detect_corners(pts: &[StrokePoint], cos_thresh: f64) -> Vec<bool> {
    let n = pts.len();
    let mut corners = vec![false; n];
    if n == 0 {
        return corners;
    }
    corners[0] = true;
    corners[n - 1] = true;
    for i in 1..n.saturating_sub(1) {
        let ax = pts[i].x - pts[i - 1].x;
        let ay = pts[i].y - pts[i - 1].y;
        let bx = pts[i + 1].x - pts[i].x;
        let by = pts[i + 1].y - pts[i].y;
        let al = ax.hypot(ay);
        let bl = bx.hypot(by);
        if al > 1e-4 && bl > 1e-4 {
            let cos_t = ((ax * bx + ay * by) / (al * bl)).clamp(-1.0, 1.0);
            if cos_t < cos_thresh {
                corners[i] = true;
            }
        }
    }
    corners
}

/// Zero-phase Taubin fairing (`lambda = +0.45`, `mu = -0.47`) removes tremor
/// without shrinking loops (`o`, `a`, `e`), while pinning sharp corners and tips.
fn taubin_smooth_preserve_corners(pts: &[StrokePoint], passes: usize) -> Vec<StrokePoint> {
    if pts.len() <= 3 || passes == 0 {
        return pts.to_vec();
    }
    let corners = detect_corners(pts, 0.74);
    let mut curr = pts.to_vec();

    let apply_step = |src: &[StrokePoint], factor: f64| -> Vec<StrokePoint> {
        let mut next = src.to_vec();
        for i in 1..(src.len() - 1) {
            if corners[i] {
                continue;
            }
            let avg_x = 0.5 * (src[i - 1].x + src[i + 1].x);
            let avg_y = 0.5 * (src[i - 1].y + src[i + 1].y);
            let avg_p = 0.5 * (src[i - 1].pressure + src[i + 1].pressure);
            next[i].x = src[i].x + factor * (avg_x - src[i].x);
            next[i].y = src[i].y + factor * (avg_y - src[i].y);
            next[i].pressure = (src[i].pressure + factor as f32 * (avg_p - src[i].pressure))
                .clamp(0.05, 1.0);
        }
        next
    };

    for _ in 0..passes {
        let shrunk = apply_step(&curr, 0.45);
        curr = apply_step(&shrunk, -0.47);
    }
    curr
}

fn rdp_simplify_preserving_corners(points: &[StrokePoint], epsilon: f64) -> Vec<StrokePoint> {
    if points.len() <= 3 {
        return points.to_vec();
    }
    let corners = detect_corners(points, 0.68);
    let mut out = Vec::with_capacity(points.len());
    let mut start = 0usize;
    for i in 1..points.len() {
        if corners[i] {
            let mut seg = rdp_simplify(&points[start..=i], epsilon);
            if !out.is_empty() {
                seg.remove(0);
            }
            out.extend(seg);
            start = i;
        }
    }
    out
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

/// Exact Yuksel (2020) centripetal Catmull-Rom (`alpha = 0.5`) conversion to
/// cubic Bézier control points for segment `(p1, p2)`.
#[inline]
fn centripetal_cubic_handles(p0: Point, p1: Point, p2: Point, p3: Point) -> (Point, Point) {
    let d_pow = |a: Point, b: Point| -> f64 { (b.x - a.x).hypot(b.y - a.y).max(1e-4).sqrt() };
    let d1 = d_pow(p0, p1);
    let d2 = d_pow(p1, p2);
    let d3 = d_pow(p2, p3);
    let d1_sq = d1 * d1;
    let d2_sq = d2 * d2;
    let d3_sq = d3 * d3;
    let den1 = (3.0 * d1 * (d1 + d2)).max(1e-6);
    let den2 = (3.0 * d3 * (d3 + d2)).max(1e-6);

    let c1 = Point::new(
        (d1_sq * p2.x - d2_sq * p0.x + (2.0 * d1_sq + 3.0 * d1 * d2 + d2_sq) * p1.x) / den1,
        (d1_sq * p2.y - d2_sq * p0.y + (2.0 * d1_sq + 3.0 * d1 * d2 + d2_sq) * p1.y) / den1,
    );
    let c2 = Point::new(
        (d3_sq * p1.x - d2_sq * p3.x + (2.0 * d3_sq + 3.0 * d3 * d2 + d2_sq) * p2.x) / den2,
        (d3_sq * p1.y - d2_sq * p3.y + (2.0 * d3_sq + 3.0 * d3 * d2 + d2_sq) * p2.y) / den2,
    );
    (c1, c2)
}

pub fn reconstruct_calligraphic_bezier(
    pts: &[StrokePoint],
    subdivisions_per_seg: usize,
    nib_contrast: f32,
    taper_tips: f32,
) -> Vec<StrokePoint> {
    reconstruct_with_nib(
        pts,
        subdivisions_per_seg,
        NibProfile::Fountain,
        nib_contrast,
        taper_tips,
    )
}

/// Evaluates a centripetal Catmull-Rom spline via `kurbo::CubicBez`, pinning
/// tangent reflections across sharp corners and applying the selected `NibProfile`.
pub fn reconstruct_with_nib(
    pts: &[StrokePoint],
    subdivisions_per_seg: usize,
    nib_profile: NibProfile,
    nib_contrast: f32,
    taper_tips: f32,
) -> Vec<StrokePoint> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    if pts.len() == 2 {
        let a = pts[0];
        let b = pts[1];
        let lin: Vec<StrokePoint> = [0.0, 0.25, 0.5, 0.75, 1.0]
            .into_iter()
            .map(|t| StrokePoint {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                pressure: a.pressure + (b.pressure - a.pressure) * t as f32,
                t_s: a.t_s + (b.t_s - a.t_s) * t,
            })
            .collect();
        return apply_nib_profile(&lin, nib_profile, nib_contrast, taper_tips);
    }

    let n = pts.len();
    let corners = detect_corners(pts, 0.72);
    let steps = subdivisions_per_seg.max(4);
    let nib_angle = 35.0_f64.to_radians();
    let nib_nx = nib_angle.cos();
    let nib_ny = nib_angle.sin();
    let (eff_contrast, eff_taper) = match nib_profile {
        NibProfile::Gel => ((nib_contrast * 0.18).clamp(0.0, 0.22), (taper_tips * 0.25).clamp(0.0, 0.2)),
        NibProfile::Fountain => (nib_contrast.clamp(0.0, 0.90), taper_tips.clamp(0.0, 0.85)),
    };

    let mut out = Vec::with_capacity(n * steps);
    for i in 0..(n - 1) {
        let p1_s = pts[i];
        let p2_s = pts[i + 1];
        let p1 = Point::new(p1_s.x, p1_s.y);
        let p2 = Point::new(p2_s.x, p2_s.y);

        // Reflect virtual neighbor endpoints across stroke ends or sharp corners.
        let p0 = if i == 0 || corners[i] {
            Point::new(2.0 * p1.x - p2.x, 2.0 * p1.y - p2.y)
        } else {
            Point::new(pts[i - 1].x, pts[i - 1].y)
        };
        let p3 = if i + 1 == n - 1 || corners[i + 1] {
            Point::new(2.0 * p2.x - p1.x, 2.0 * p2.y - p1.y)
        } else {
            Point::new(pts[i + 2].x, pts[i + 2].y)
        };

        let (c1, c2) = centripetal_cubic_handles(p0, p1, p2, p3);
        let bez = CubicBez::new(p1, c1, c2, p2);
        let start_s = if i == 0 { 0 } else { 1 };

        for s in start_s..=steps {
            let t = s as f64 / steps as f64;
            let pos = bez.eval(t);
            let deriv = bez.deriv().eval(t);
            let t_len = deriv.x.hypot(deriv.y).max(1e-5);
            let tx = deriv.x / t_len;
            let ty = deriv.y / t_len;

            let base_p = p1_s.pressure * (1.0 - t as f32) + p2_s.pressure * t as f32;
            let modulated = match nib_profile {
                NibProfile::Gel => {
                    let subtle = 0.56 + 0.14 * ty as f32;
                    (base_p * (1.0 - eff_contrast) + subtle * eff_contrast).clamp(0.22, 0.95)
                }
                NibProfile::Fountain => {
                    let cross = (tx * nib_ny - ty * nib_nx).abs();
                    let nib_target = (0.48 + 0.36 * cross + 0.28 * ty).clamp(0.20, 1.0) as f32;
                    (base_p * (1.0 - eff_contrast) + nib_target * eff_contrast).clamp(0.18, 1.0)
                }
            };

            out.push(StrokePoint {
                x: pos.x,
                y: pos.y,
                pressure: modulated,
                t_s: p1_s.t_s + (p2_s.t_s - p1_s.t_s) * t,
            });
        }
    }

    apply_tip_taper(&mut out, eff_taper);
    out
}

fn apply_nib_profile(
    pts: &[StrokePoint],
    nib_profile: NibProfile,
    nib_contrast: f32,
    taper_tips: f32,
) -> Vec<StrokePoint> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let nib_angle = 35.0_f64.to_radians();
    let nib_nx = nib_angle.cos();
    let nib_ny = nib_angle.sin();
    let (eff_contrast, eff_taper) = match nib_profile {
        NibProfile::Gel => ((nib_contrast * 0.18).clamp(0.0, 0.22), (taper_tips * 0.25).clamp(0.0, 0.2)),
        NibProfile::Fountain => (nib_contrast.clamp(0.0, 0.90), taper_tips.clamp(0.0, 0.85)),
    };

    let mut out = pts.to_vec();
    let n = out.len();
    for i in 0..n {
        let a = out[i.saturating_sub(1)];
        let b = out[(i + 1).min(n - 1)];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = dx.hypot(dy).max(1e-5);
        let tx = dx / len;
        let ty = dy / len;

        out[i].pressure = match nib_profile {
            NibProfile::Gel => {
                let target = 0.56 + 0.10 * ty as f32;
                (out[i].pressure * (1.0 - eff_contrast) + target * eff_contrast).clamp(0.22, 0.95)
            }
            NibProfile::Fountain => {
                let cross = (tx * nib_ny - ty * nib_nx).abs();
                let target = (0.48 + 0.36 * cross + 0.28 * ty).clamp(0.20, 1.0) as f32;
                (out[i].pressure * (1.0 - eff_contrast) + target * eff_contrast).clamp(0.18, 1.0)
            }
        };
    }

    apply_tip_taper(&mut out, eff_taper);
    out
}

fn apply_tip_taper(out: &mut [StrokePoint], taper_tips: f32) {
    let total = out.len();
    if taper_tips <= 0.05 || total < 8 {
        return;
    }
    let ramp = (total / 7).max(2);
    for (idx, p) in out.iter_mut().enumerate() {
        if idx < ramp {
            let f = idx as f32 / ramp as f32;
            let mul = 1.0 - taper_tips * 0.50 * (1.0 - f);
            p.pressure = (p.pressure * mul).max(0.16);
        } else if idx >= total - ramp {
            let f = (total - 1 - idx) as f32 / ramp as f32;
            let mul = 1.0 - taper_tips * 0.55 * (1.0 - f);
            p.pressure = (p.pressure * mul).max(0.16);
        }
    }
}

fn dedup_points(pts: &[StrokePoint], min_step: f64) -> Vec<StrokePoint> {
    let mut out = Vec::with_capacity(pts.len());
    for (i, &p) in pts.iter().enumerate() {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let safe_p = StrokePoint {
            x: p.x,
            y: p.y,
            pressure: if p.pressure.is_finite() {
                p.pressure.clamp(0.05, 1.0)
            } else {
                0.5
            },
            t_s: if p.t_s.is_finite() { p.t_s } else { 0.0 },
        };
        if let Some(prev) = out.last() {
            let is_last = i + 1 == pts.len();
            if (safe_p.x - prev.x).hypot(safe_p.y - prev.y) < min_step && !is_last {
                continue;
            }
        }
        out.push(safe_p);
    }
    out
}

fn stroke_bounds(pts: &[StrokePoint]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in pts {
        if p.x.is_finite() && p.y.is_finite() {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if min_x.is_finite() && min_y.is_finite() {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0; 4]
    }
}

fn polyline_len(pts: &[StrokePoint]) -> f64 {
    pts.windows(2)
        .map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y))
        .sum()
}

fn perpendicular_distance(p: StrokePoint, a: StrokePoint, b: StrokePoint) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-9 {
        return (p.x - a.x).hypot(p.y - a.y);
    }
    ((dy * p.x - dx * p.y + b.x * a.y - b.y * a.x).abs()) / len_sq.sqrt()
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(pts: Vec<(f64, f64)>) -> Vec<StrokePoint> {
        pts.into_iter()
            .enumerate()
            .map(|(i, (x, y))| StrokePoint {
                x,
                y,
                pressure: 0.6,
                t_s: i as f64 * 0.01,
            })
            .collect()
    }

    #[test]
    fn smart_ink_shrinks_oversized_s_while_sparing_real_ascender() {
        let cluster = vec![
            (1, mk(vec![(24.0, 100.0), (10.0, 100.0), (10.0, 128.0), (24.0, 128.0)])),
            (2, mk(vec![(48.0, 100.0), (36.0, 114.0), (48.0, 128.0), (50.0, 100.0), (50.0, 128.0)])),
            (3, mk(vec![(98.0, 62.0), (68.0, 72.0), (98.0, 98.0), (68.0, 128.0)])), // giant s (66px)
            (4, mk(vec![(114.0, 100.0), (126.0, 100.0), (126.0, 128.0), (114.0, 128.0), (114.0, 100.0)])),
            (5, mk(vec![(142.0, 84.0), (142.0, 128.0)])), // real ascender 'l' (44px <= 1.75*28)
        ];
        let out = beautify_cluster(&cluster, BeautifyStrength::Medium);
        let h_of = |id: StrokeId| {
            let pts = &out.iter().find(|(sid, _)| *sid == id).unwrap().1;
            let [_, y0, _, y1] = stroke_bounds(pts);
            y1 - y0
        };
        assert!(h_of(3) < 46.0, "giant s should shrink significantly, got {}", h_of(3));
        assert!(h_of(5) > 38.0, "normal ascender l should remain tall, got {}", h_of(5));
    }

    #[test]
    fn huber_deskew_ignores_descender_outlier() {
        // 5 bodies along +9 deg slope, plus 1 descender dropping +20px below baseline.
        let mut strokes = Vec::new();
        for k in 0..6u64 {
            let x = 20.0 + k as f64 * 25.0;
            let base_y = 100.0 + k as f64 * 4.0;
            let extra = if k == 2 { 20.0 } else { 0.0 };
            strokes.push((k + 1, mk(vec![(x, base_y - 24.0), (x + 12.0, base_y + extra)])));
        }
        let tags = vec![StrokeTag::Body; 6];
        let hints = HashMap::new();
        let ang_deg = estimate_huber_baseline_angle(&strokes, &tags, &hints, 24.0, 20.0).to_degrees();
        assert!((ang_deg - 9.09).abs() < 2.0, "unexpected Huber angle: {ang_deg}");
    }

    #[test]
    fn taubin_preserves_circle_radius_and_centripetal_matches_endpoints() {
        let n = 24;
        let circle: Vec<StrokePoint> = (0..n)
            .map(|i| {
                let a = (i as f64 / n as f64) * TAU;
                let jitter = if i % 2 == 0 { 0.8 } else { -0.8 };
                StrokePoint {
                    x: 15.0 * a.cos() + jitter,
                    y: 15.0 * a.sin() - jitter,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                }
            })
            .collect();
        let smoothed = taubin_smooth_preserve_corners(&circle, 3);
        let mean_r: f64 = smoothed.iter().map(|p| p.x.hypot(p.y)).sum::<f64>() / n as f64;
        assert!((mean_r - 15.0).abs() < 0.7, "Taubin shrunk circle: {mean_r}");

        let spline = reconstruct_with_nib(&circle[..6], 6, NibProfile::Gel, 0.5, 0.3);
        assert!(spline.len() > 20);
        assert!((spline[0].x - circle[0].x).abs() < 1e-6);
        assert!((spline.last().unwrap().x - circle[5].x).abs() < 1e-6);
        let p_min = spline.iter().map(|p| p.pressure).fold(f32::INFINITY, f32::min);
        let p_max = spline.iter().map(|p| p.pressure).fold(f32::NEG_INFINITY, f32::max);
        assert!(p_max - p_min < 0.25, "gel nib should stay uniform, delta={}", p_max - p_min);
    }

    #[test]
    fn medium_preserves_user_stroke_and_weak_is_gentler_than_strong() {
        let zigzag = vec![(
            1,
            mk(vec![
                (0.0, 100.0),
                (10.0, 96.0),
                (20.0, 104.0),
                (30.0, 96.0),
                (40.0, 104.0),
                (50.0, 100.0),
            ]),
        )];
        let w = &beautify_cluster(&zigzag, BeautifyStrength::Weak)[0].1;
        let m = &beautify_cluster(&zigzag, BeautifyStrength::Medium)[0].1;
        let s = &beautify_cluster(&zigzag, BeautifyStrength::Strong)[0].1;
        let spread = |pts: &[StrokePoint]| {
            let y0 = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let y1 = pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
            y1 - y0
        };
        assert!(spread(w) >= spread(m) - 0.1);
        assert!(spread(m) >= spread(s) - 0.1);
        // Medium never collapses user stroke into an empty or wildly shifted glyph.
        assert!(m.len() > 8 && m.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
    }
}
