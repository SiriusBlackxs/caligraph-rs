//! Asynchronous, scale-adaptive line & word clustering pipeline.
//! Runs on a dedicated worker thread via crossbeam-channel so the render loop
//! never stalls. Isolates diagram primitives (boxes, arrows, dividers) before
//! segmenting text into horizontal lines and individual words.

use crate::ai_bridge::{AiClusterPayload, AiRecognizerHandle};
use crate::calligraphy::{beautify_cluster_with_glyphs, BeautifyStrength};
use crate::prediction::StrokePoint;
use crossbeam_channel::{Receiver, Sender};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::thread;
use std::time::{Duration, Instant};

pub type StrokeId = u64;
pub type ClusterId = u64;

const DEFAULT_X_HEIGHT: f64 = 24.0;
const DRAG_GUARD_MS: u64 = 200;
const HARD_RELEASE_GRACE_MS: u64 = 600;

#[derive(Debug, Clone)]
pub struct PendingStroke {
    pub id: StrokeId,
    pub points: Vec<StrokePoint>,
    pub completed_at: Instant,
}

#[derive(Debug, Clone)]
pub enum WorkerCommand {
    SubmitStroke(PendingStroke),
    CancelStroke(StrokeId),
    NotifyActivity,
    UpdateSettleDelayMs(u64),
    UpdateStrength(BeautifyStrength),
    UpdateReferenceXHeight(Option<f64>),
    Shutdown,
}

#[derive(Debug, Clone)]
pub struct ClusterBeautifiedEvent {
    #[allow(dead_code)]
    pub cluster_id: ClusterId,
    pub stroke_updates: Vec<(StrokeId, Vec<StrokePoint>)>,
    pub recognized: String,
}

#[derive(Debug, Clone)]
struct SettledCluster {
    strokes: Vec<PendingStroke>,
    is_non_text: bool,
}

pub struct AsyncClusterWorker {
    tx: Sender<WorkerCommand>,
    pub rx: Receiver<ClusterBeautifiedEvent>,
}

impl AsyncClusterWorker {
    pub fn spawn(initial_delay_ms: u64, ai_handle: Option<AiRecognizerHandle>) -> Self {
        let (cmd_tx, cmd_rx) = crossbeam_channel::unbounded::<WorkerCommand>();
        let (evt_tx, evt_rx) = crossbeam_channel::unbounded::<ClusterBeautifiedEvent>();

        thread::Builder::new()
            .name("caligraph-cluster-worker".into())
            .spawn(move || {
                let mut settle_delay = Duration::from_millis(initial_delay_ms.clamp(400, 3500));
                let mut strength = BeautifyStrength::Medium;
                let mut reference_x_height: Option<f64> = None;
                let mut pending: HashMap<StrokeId, PendingStroke> = HashMap::new();
                let mut next_cluster_id: ClusterId = 1;
                let mut last_pen_down_at: Option<Instant> = None;

                loop {
                    match cmd_rx.recv_timeout(Duration::from_millis(35)) {
                        Ok(WorkerCommand::SubmitStroke(s)) => {
                            last_pen_down_at = None;
                            pending.insert(s.id, s);
                        }
                        Ok(WorkerCommand::CancelStroke(id)) => {
                            pending.remove(&id);
                        }
                        Ok(WorkerCommand::NotifyActivity) => {
                            last_pen_down_at = Some(Instant::now());
                        }
                        Ok(WorkerCommand::UpdateSettleDelayMs(ms)) => {
                            settle_delay = Duration::from_millis(ms.clamp(400, 3500));
                        }
                        Ok(WorkerCommand::UpdateStrength(next_strength)) => {
                            strength = next_strength;
                        }
                        Ok(WorkerCommand::UpdateReferenceXHeight(next_ref)) => {
                            reference_x_height = next_ref;
                        }
                        Ok(WorkerCommand::Shutdown) => break,
                        Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    }

                    if pending.is_empty() {
                        continue;
                    }

                    let now = Instant::now();
                    let ready_clusters = extract_settled_clusters(
                        &mut pending,
                        now,
                        settle_delay,
                        last_pen_down_at,
                        reference_x_height,
                    );

                    for cluster in ready_clusters {
                        let cluster_id = next_cluster_id;
                        next_cluster_id += 1;

                        let input_vecs: Vec<(StrokeId, Vec<StrokePoint>)> = cluster
                            .strokes
                            .into_iter()
                            .map(|s| (s.id, s.points))
                            .collect();

                        if cluster.is_non_text {
                            // Leave boxes, arrows, and divider rules untouched so they are
                            // never morphed into glyphs or sent as text to the AI bridge.
                            let _ = evt_tx.send(ClusterBeautifiedEvent {
                                cluster_id,
                                stroke_updates: input_vecs,
                                recognized: String::new(),
                            });
                            continue;
                        }

                        if let Some(ref ai) = ai_handle {
                            let payload =
                                AiClusterPayload::from_strokes(cluster_id, &input_vecs, strength);
                            ai.try_send(payload);
                        }

                        let (beautified, recognized) = beautify_cluster_with_glyphs(
                            &input_vecs,
                            strength,
                            &[],
                            reference_x_height,
                        );
                        let _ = evt_tx.send(ClusterBeautifiedEvent {
                            cluster_id,
                            stroke_updates: beautified,
                            recognized,
                        });
                    }
                }
            })
            .expect("failed to spawn cluster worker thread");

        Self { tx: cmd_tx, rx: evt_rx }
    }

    pub fn submit_stroke(&self, id: StrokeId, points: Vec<StrokePoint>) {
        let _ = self.tx.send(WorkerCommand::SubmitStroke(PendingStroke {
            id,
            points,
            completed_at: Instant::now(),
        }));
    }

    pub fn cancel_stroke(&self, id: StrokeId) {
        let _ = self.tx.send(WorkerCommand::CancelStroke(id));
    }

    pub fn notify_activity(&self) {
        let _ = self.tx.send(WorkerCommand::NotifyActivity);
    }

    pub fn set_settle_delay_ms(&self, ms: u64) {
        let _ = self.tx.send(WorkerCommand::UpdateSettleDelayMs(ms));
    }

    pub fn set_strength(&self, strength: BeautifyStrength) {
        let _ = self.tx.send(WorkerCommand::UpdateStrength(strength));
    }

    pub fn set_reference_x_height(&self, x_height: Option<f64>) {
        let _ = self.tx.send(WorkerCommand::UpdateReferenceXHeight(x_height));
    }
}

impl Drop for AsyncClusterWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(WorkerCommand::Shutdown);
    }
}

/// Segments pending strokes into isolated diagram primitives, writing lines,
/// and word clusters scaled to the local `x_height`, releasing each cluster
/// independently once its own newest stroke has settled.
fn extract_settled_clusters(
    pending: &mut HashMap<StrokeId, PendingStroke>,
    now: Instant,
    settle_delay: Duration,
    last_pen_down_at: Option<Instant>,
    reference_x_height: Option<f64>,
) -> Vec<SettledCluster> {
    let mut items: Vec<PendingStroke> = pending.values().cloned().collect();
    if items.is_empty() {
        return Vec::new();
    }
    items.sort_by_key(|s| s.id);

    let grouped = segment_strokes(&items, reference_x_height);
    let drag_active = last_pen_down_at
        .is_some_and(|t| now.duration_since(t) < Duration::from_millis(DRAG_GUARD_MS));
    let hard_cap = settle_delay + Duration::from_millis(HARD_RELEASE_GRACE_MS);

    let mut ready = Vec::new();
    for (indices, is_non_text) in grouped {
        let newest = indices
            .iter()
            .map(|&idx| items[idx].completed_at)
            .max()
            .unwrap_or(now);
        let age = now.duration_since(newest);
        if age >= settle_delay && (!drag_active || age >= hard_cap) {
            let mut group = Vec::with_capacity(indices.len());
            for idx in indices {
                let id = items[idx].id;
                if let Some(removed) = pending.remove(&id) {
                    group.push(removed);
                }
            }
            group.sort_by_key(|s| s.id);
            if !group.is_empty() {
                ready.push(SettledCluster {
                    strokes: group,
                    is_non_text,
                });
            }
        }
    }

    ready
}

fn segment_strokes(
    items: &[PendingStroke],
    reference_x_height: Option<f64>,
) -> Vec<(Vec<usize>, bool)> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }

    let boxes: Vec<[f64; 4]> = items.iter().map(|s| bounding_box(&s.points)).collect();

    // Two-pass scale estimation: reject obvious boxes/rules before computing final x_height.
    let mut x_h = estimate_local_x_height(&boxes, reference_x_height);
    let mut non_text: Vec<bool> = (0..n)
        .map(|i| is_non_text_stroke(&items[i].points, boxes[i], x_h, &boxes, i))
        .collect();
    let text_boxes: Vec<[f64; 4]> = (0..n)
        .filter(|&i| !non_text[i])
        .map(|i| boxes[i])
        .collect();
    if !text_boxes.is_empty() {
        x_h = estimate_local_x_height(&text_boxes, reference_x_height);
        for i in 0..n {
            non_text[i] = is_non_text_stroke(&items[i].points, boxes[i], x_h, &boxes, i);
        }
    }

    // Isolate small chevron arrowheads touching the endpoints of a connector shaft.
    let mut shaft_tips: Vec<((f64, f64), f64)> = Vec::new();
    for i in 0..n {
        if !non_text[i] {
            continue;
        }
        let pts = &items[i].points;
        if pts.len() < 2 {
            continue;
        }
        let b = boxes[i];
        let diag = (b[2] - b[0]).hypot(b[3] - b[1]);
        let (first, last) = (pts[0], pts[pts.len() - 1]);
        let chord = (last.x - first.x).hypot(last.y - first.y);
        if diag >= (x_h * 3.0).max(75.0) && polyline_len(pts) / chord.max(1e-4) <= 1.24 {
            shaft_tips.push(((first.x, first.y), diag));
            shaft_tips.push(((last.x, last.y), diag));
        }
    }

    for i in 0..n {
        if non_text[i] {
            continue;
        }
        let b = boxes[i];
        let diag = (b[2] - b[0]).hypot(b[3] - b[1]);
        if diag <= (x_h * 1.15).max(30.0) {
            let touches_tip = shaft_tips.iter().any(|&(tip, sdiag)| {
                diag <= sdiag * 0.4 && point_to_box_dist(tip.0, tip.1, b) <= (x_h * 0.35).max(10.0)
            });
            if touches_tip {
                let has_close_text = (0..n).any(|j| {
                    j != i
                        && !non_text[j]
                        && (boxes[j][2] - boxes[j][0]).hypot(boxes[j][3] - boxes[j][1])
                            > (x_h * 0.8).max(20.0)
                        && box_to_box_dist(b, boxes[j]) <= x_h * 0.55
                });
                if !has_close_text {
                    non_text[i] = true;
                }
            }
        }
    }

    let mut clusters: Vec<(Vec<usize>, bool)> = Vec::new();
    let mut body_indices: Vec<usize> = Vec::new();
    let mut mark_indices: Vec<usize> = Vec::new();

    for i in 0..n {
        if non_text[i] {
            clusters.push((vec![i], true));
            continue;
        }
        let b = boxes[i];
        let w = (b[2] - b[0]).max(0.0);
        let h = (b[3] - b[1]).max(0.0);
        let is_dot_or_accent = h <= x_h * 0.45 && w <= x_h * 0.78;
        let is_crossbar = h <= x_h * 0.28 && w <= x_h * 1.35 && w > h * 1.6;
        if is_dot_or_accent || is_crossbar {
            mark_indices.push(i);
        } else {
            body_indices.push(i);
        }
    }

    // Attach diacritics (i-dots, accents), t/f crossbars, and baseline punctuation.
    let mut attached: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut orphan_marks: Vec<usize> = Vec::new();

    for mi in mark_indices {
        let mb = boxes[mi];
        let mw = (mb[2] - mb[0]).max(0.0);
        let mh = (mb[3] - mb[1]).max(0.0);
        let mcx = 0.5 * (mb[0] + mb[2]);
        let mcy = 0.5 * (mb[1] + mb[3]);
        let is_cross = mh <= x_h * 0.28 && mw <= x_h * 1.35 && mw > mh * 1.6;

        let mut best: Option<usize> = None;
        let mut best_score = f64::INFINITY;

        for &bi in &body_indices {
            let bb = boxes[bi];
            let bw = (bb[2] - bb[0]).max(0.0);
            let bh = (bb[3] - bb[1]).max(4.0);
            let bcx = 0.5 * (bb[0] + bb[2]);
            let x_gap = (bb[0] - mb[2]).max(mb[0] - bb[2]).max(0.0);

            // Case 1: i-dot or accent above body stroke.
            if mb[3] <= bb[1] + 0.45 * bh && bb[1] - mb[3] <= 1.25 * x_h {
                let dx = (mcx - bcx).abs();
                if dx <= (bw * 0.85).max(0.85 * x_h) || x_gap <= 0.4 * x_h {
                    let sc = dx + (bb[1] - mb[3]).max(0.0) * 0.9;
                    if sc < best_score {
                        best_score = sc;
                        best = Some(bi);
                    }
                }
            }

            // Case 2: crossbar across upper/mid stem (t, f, H, A, ...).
            if is_cross
                && mcy >= bb[1] - 0.18 * x_h
                && mcy <= bb[3] - 0.15 * bh
                && x_gap <= 0.35 * x_h
                && (mcx - bcx).abs() <= (bw * 0.95).max(0.9 * x_h)
            {
                let sc = x_gap + (mcx - bcx).abs() * 0.5;
                if sc < best_score {
                    best_score = sc;
                    best = Some(bi);
                }
            }

            // Case 3: baseline punctuation (period, comma) right after a stroke.
            let near_baseline = (mb[3] - bb[3]).abs() <= 0.55 * x_h
                || (bh > x_h * 1.25 && (mb[3] - (bb[1] + x_h)).abs() <= 0.45 * x_h);
            if !is_cross && x_gap <= 0.72 * x_h && mb[0] >= bb[0] - 0.1 * x_h && near_baseline {
                let base_err = (mb[3] - bb[3]).abs().min((mb[3] - (bb[1] + x_h)).abs());
                let sc = x_gap + base_err * 1.2 + 0.25 * x_h;
                if sc < best_score {
                    best_score = sc;
                    best = Some(bi);
                }
            }
        }

        if let Some(target) = best {
            attached.entry(target).or_default().push(mi);
        } else {
            orphan_marks.push(mi);
        }
    }

    body_indices.extend(orphan_marks);
    body_indices.sort_by(|&a, &b| boxes[a][0].total_cmp(&boxes[b][0]));

    // Stage 1: Group body strokes into horizontal writing lines using local neighbor
    // medians (tolerates gentle slope while preventing descender/ascender chaining).
    let mut lines: Vec<Vec<usize>> = Vec::new();
    for bi in body_indices {
        let b = boxes[bi];
        let bcx = 0.5 * (b[0] + b[2]);
        let bcy = 0.5 * (b[1] + b[3]);
        let bh = (b[3] - b[1]).max(4.0);

        let mut best_line: Option<usize> = None;
        let mut best_cost = f64::INFINITY;

        for (li, line) in lines.iter().enumerate() {
            let line_max_x = line
                .iter()
                .map(|&idx| boxes[idx][2])
                .fold(f64::NEG_INFINITY, f64::max);
            let min_x_gap = (b[0] - line_max_x).max(0.0);
            if min_x_gap > (x_h * 5.5).max(160.0) {
                continue;
            }

            let mut local: Vec<usize> = line
                .iter()
                .copied()
                .filter(|&idx| (0.5 * (boxes[idx][0] + boxes[idx][2]) - bcx).abs() <= x_h * 6.5)
                .collect();
            if local.is_empty() {
                let start = line.len().saturating_sub(6);
                local.extend_from_slice(&line[start..]);
            }

            let mut cys: Vec<f64> = local
                .iter()
                .map(|&idx| 0.5 * (boxes[idx][1] + boxes[idx][3]))
                .collect();
            let mut tops: Vec<f64> = local.iter().map(|&idx| boxes[idx][1]).collect();
            let mut bots: Vec<f64> = local.iter().map(|&idx| boxes[idx][3]).collect();
            let mut hs: Vec<f64> = local
                .iter()
                .map(|&idx| (boxes[idx][3] - boxes[idx][1]).max(4.0))
                .collect();

            let med_cy = median_in_place(&mut cys);
            let med_top = median_in_place(&mut tops);
            let med_bot = median_in_place(&mut bots);
            let med_h = median_in_place(&mut hs);

            let y_ov = b[3].min(med_bot) - b[1].max(med_top);
            let min_h = bh.min(med_h).max(4.0);
            let ov_ratio = y_ov / min_h;
            let cy_diff = (bcy - med_cy).abs();

            let same_line = (ov_ratio >= 0.42 && cy_diff <= x_h * 0.78)
                || (cy_diff <= x_h * 0.52 && ov_ratio >= 0.25);
            if same_line {
                let cost = cy_diff + min_x_gap * 0.05 - ov_ratio * 6.0;
                if cost < best_cost {
                    best_cost = cost;
                    best_line = Some(li);
                }
            }
        }

        if let Some(li) = best_line {
            lines[li].push(bi);
        } else {
            lines.push(vec![bi]);
        }
    }

    // Stage 2: Split each line into word clusters using glyph-column horizontal gaps.
    for line in lines {
        let mut units: Vec<(f64, f64, Vec<usize>)> = line
            .into_iter()
            .map(|bi| {
                let mut members = vec![bi];
                if let Some(extra) = attached.remove(&bi) {
                    members.extend(extra);
                }
                let mut umin = f64::INFINITY;
                let mut umax = f64::NEG_INFINITY;
                for &m in &members {
                    umin = umin.min(boxes[m][0]);
                    umax = umax.max(boxes[m][2]);
                }
                (umin, umax, members)
            })
            .collect();
        units.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Merge horizontally overlapping/touching strokes into glyph columns.
        let mut cols: Vec<(f64, f64, Vec<usize>)> = Vec::new();
        let col_merge_gap = (x_h * 0.08).max(2.0);
        for (umin, umax, members) in units {
            if let Some(prev) = cols.last_mut() {
                if umin - prev.1 <= col_merge_gap {
                    prev.1 = prev.1.max(umax);
                    prev.2.extend(members);
                    continue;
                }
            }
            cols.push((umin, umax, members));
        }

        if cols.is_empty() {
            continue;
        }

        let gaps: Vec<f64> = cols
            .windows(2)
            .map(|w| (w[1].0 - w[0].1).max(0.0))
            .collect();
        let mut small_gaps: Vec<f64> = gaps
            .iter()
            .copied()
            .filter(|&g| g <= x_h * 0.62)
            .collect();
        let base_thresh = if !small_gaps.is_empty() {
            let intra_med = median_in_place(&mut small_gaps);
            (x_h * 0.68).max(intra_med * 2.4).min(x_h * 1.05)
        } else {
            x_h * 0.68
        };
        let word_gap_thresh = base_thresh.clamp(12.0, 96.0);

        let mut cur_word = cols[0].2.clone();
        for (k, col) in cols.into_iter().skip(1).enumerate() {
            if gaps[k] > word_gap_thresh {
                cur_word.sort_unstable();
                clusters.push((cur_word, false));
                cur_word = col.2;
            } else {
                cur_word.extend(col.2);
            }
        }
        cur_word.sort_unstable();
        clusters.push((cur_word, false));
    }

    clusters
}

fn estimate_local_x_height(boxes: &[[f64; 4]], reference_x_height: Option<f64>) -> f64 {
    let mut heights: Vec<f64> = boxes
        .iter()
        .filter_map(|b| {
            let w = (b[2] - b[0]).max(0.0);
            let h = (b[3] - b[1]).max(0.0);
            if !w.is_finite() || !h.is_finite() {
                return None;
            }
            if h < 6.0 && w < 8.0 {
                return None;
            }
            if h < 5.0 || (w > (h * 4.5).max(85.0) && h < 14.0) {
                return None;
            }
            if w > 180.0 && h > 90.0 {
                return None;
            }
            Some(h)
        })
        .collect();
    heights.sort_by(|a, b| a.total_cmp(b));

    let valid_ref = reference_x_height.filter(|r| r.is_finite() && (10.0..=120.0).contains(r));
    if heights.is_empty() {
        return valid_ref.unwrap_or(DEFAULT_X_HEIGHT);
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

fn is_non_text_stroke(
    pts: &[StrokePoint],
    b: [f64; 4],
    x_h: f64,
    all_boxes: &[[f64; 4]],
    idx: usize,
) -> bool {
    if pts.len() < 2 {
        return false;
    }
    let w = (b[2] - b[0]).max(0.0);
    let h = (b[3] - b[1]).max(0.0);
    let diag = w.hypot(h);
    if !diag.is_finite() || diag < 4.0 {
        return false;
    }

    // 1) Long horizontal divider, underline, or long fraction bar.
    if w >= (x_h * 3.2).max(85.0) && h <= (x_h * 0.42).max(14.0) {
        return true;
    }
    // 2) Long vertical divider or tall column separator.
    if h >= (x_h * 3.2).max(85.0) && w <= (x_h * 0.42).max(14.0) {
        return true;
    }

    let plen = polyline_len(pts);
    let first = pts[0];
    let last = pts[pts.len() - 1];
    let chord = (last.x - first.x).hypot(last.y - first.y);

    // 3) Long straight diagonal arrow shaft or mind-map connector.
    if diag >= (x_h * 3.0).max(75.0) && plen / chord.max(1e-4) <= 1.24 {
        return true;
    }

    // 4) Boxes, bubbles, and container frames (perimeter guard spares cursive words).
    if w >= (x_h * 2.6).max(70.0) && h >= (x_h * 1.9).max(50.0) {
        let cx = 0.5 * (b[0] + b[2]);
        let cy = 0.5 * (b[1] + b[3]);
        let closure = chord / diag.max(1e-4);
        let winding = signed_winding(pts, cx, cy).abs();
        let perim_ratio = plen / (2.0 * (w + h)).max(1e-4);

        if (closure <= 0.38 || winding >= 4.0) && perim_ratio <= 1.65 {
            return true;
        }
        let contained = all_boxes
            .iter()
            .enumerate()
            .filter(|&(j, ob)| {
                if j == idx {
                    return false;
                }
                let ocx = 0.5 * (ob[0] + ob[2]);
                let ocy = 0.5 * (ob[1] + ob[3]);
                ocx > b[0] + 4.0 && ocx < b[2] - 4.0 && ocy > b[1] + 4.0 && ocy < b[3] - 4.0
            })
            .count();
        if contained >= 2 {
            return true;
        }
        if h >= x_h * 2.5 && w >= x_h * 3.2 && perim_ratio <= 1.85 {
            return true;
        }
    }

    // 5) Very tall single-stroke braces or multi-line curves.
    if h >= x_h * 2.85 && diag >= x_h * 3.0 && plen / h.max(1e-4) <= 3.2 {
        return true;
    }

    false
}

fn bounding_box(pts: &[StrokePoint]) -> [f64; 4] {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in pts {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    if min_x.is_finite() && min_y.is_finite() {
        [min_x, min_y, max_x, max_y]
    } else {
        [0.0; 4]
    }
}

fn polyline_len(pts: &[StrokePoint]) -> f64 {
    let mut total = 0.0;
    for w in pts.windows(2) {
        if w[0].x.is_finite() && w[0].y.is_finite() && w[1].x.is_finite() && w[1].y.is_finite() {
            total += (w[1].x - w[0].x).hypot(w[1].y - w[0].y);
        }
    }
    total
}

fn signed_winding(pts: &[StrokePoint], cx: f64, cy: f64) -> f64 {
    let mut prev: Option<f64> = None;
    let mut total = 0.0;
    for p in pts {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        let ang = (p.y - cy).atan2(p.x - cx);
        if let Some(prev_a) = prev {
            let mut d = ang - prev_a;
            while d > PI {
                d -= TAU;
            }
            while d < -PI {
                d += TAU;
            }
            total += d;
        }
        prev = Some(ang);
    }
    total
}

#[inline]
fn point_to_box_dist(px: f64, py: f64, b: [f64; 4]) -> f64 {
    let dx = (b[0] - px).max(0.0).max(px - b[2]);
    let dy = (b[1] - py).max(0.0).max(py - b[3]);
    dx.hypot(dy)
}

#[inline]
fn box_to_box_dist(a: [f64; 4], b: [f64; 4]) -> f64 {
    let dx = (a[0] - b[2]).max(0.0).max(b[0] - a[2]);
    let dy = (a[1] - b[3]).max(0.0).max(b[1] - a[3]);
    dx.hypot(dy)
}

#[inline]
fn median_in_place(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_stroke(id: StrokeId, pts: &[(f64, f64)], at: Instant) -> PendingStroke {
        PendingStroke {
            id,
            points: pts
                .iter()
                .enumerate()
                .map(|(i, &(x, y))| StrokePoint {
                    x,
                    y,
                    pressure: 0.6,
                    t_s: i as f64 * 0.01,
                })
                .collect(),
            completed_at: at,
        }
    }

    fn letter_box(x: f64, y_top: f64, y_bot: f64, w: f64) -> Vec<(f64, f64)> {
        vec![(x, y_top), (x + w, y_top), (x + w, y_bot)]
    }

    #[test]
    fn separates_stacked_lines_words_diacritics_and_diagrams() {
        let t0 = Instant::now();
        let items = vec![
            // Line 1 word 1 ("cago" with descender g spanning 74..116)
            mk_stroke(1, &letter_box(10.0, 74.0, 100.0, 16.0), t0),
            mk_stroke(2, &letter_box(32.0, 74.0, 100.0, 16.0), t0),
            mk_stroke(3, &letter_box(54.0, 74.0, 116.0, 16.0), t0),
            mk_stroke(4, &letter_box(76.0, 74.0, 100.0, 16.0), t0),
            // Line 1 word 2 ("me")
            mk_stroke(5, &letter_box(118.0, 74.0, 100.0, 16.0), t0),
            mk_stroke(6, &letter_box(140.0, 74.0, 100.0, 16.0), t0),
            // Line 2 ("altio" with ascender l overlapping g vertically)
            mk_stroke(7, &letter_box(10.0, 122.0, 148.0, 16.0), t0),
            mk_stroke(8, &letter_box(32.0, 106.0, 148.0, 16.0), t0),
            mk_stroke(9, &letter_box(54.0, 108.0, 148.0, 16.0), t0),
            mk_stroke(10, &[(50.0, 120.0), (74.0, 120.0)], t0), // t-crossbar
            mk_stroke(11, &letter_box(76.0, 126.0, 148.0, 4.0), t0), // i-stem
            mk_stroke(12, &[(77.0, 114.0), (79.0, 116.0)], t0), // i-dot
            mk_stroke(13, &letter_box(94.0, 122.0, 148.0, 16.0), t0),
            // Surrounding box, connector arrow + chevron, second node, underline divider
            mk_stroke(
                14,
                &[(0.0, 55.0), (180.0, 55.0), (180.0, 170.0), (0.0, 170.0), (0.0, 55.0)],
                t0,
            ),
            mk_stroke(15, &[(185.0, 110.0), (300.0, 130.0)], t0),
            mk_stroke(16, &[(290.0, 122.0), (300.0, 130.0), (288.0, 136.0)], t0),
            mk_stroke(17, &letter_box(320.0, 115.0, 141.0, 16.0), t0),
            mk_stroke(18, &letter_box(342.0, 115.0, 141.0, 16.0), t0),
            mk_stroke(19, &[(5.0, 188.0), (220.0, 189.0)], t0),
        ];

        let grouped = segment_strokes(&items, None);
        let mut by_ids: Vec<(bool, Vec<StrokeId>)> = grouped
            .into_iter()
            .map(|(idxs, is_nt)| {
                let mut ids: Vec<StrokeId> = idxs.into_iter().map(|i| items[i].id).collect();
                ids.sort_unstable();
                (is_nt, ids)
            })
            .collect();
        by_ids.sort_by_key(|(_, ids)| ids[0]);

        assert!(by_ids.contains(&(false, vec![1, 2, 3, 4])));
        assert!(by_ids.contains(&(false, vec![5, 6])));
        assert!(by_ids.contains(&(false, vec![7, 8, 9, 10, 11, 12, 13])));
        assert!(by_ids.contains(&(false, vec![17, 18])));
        for diag_id in [14, 15, 16, 19] {
            assert!(by_ids.contains(&(true, vec![diag_id])), "missing diagram {diag_id}");
        }
    }

    #[test]
    fn keeps_tilted_line_together_and_spares_cursive_word_from_box_filter() {
        let t0 = Instant::now();
        let tilted: Vec<PendingStroke> = (0..8)
            .map(|k| {
                let x = 20.0 + k as f64 * 24.0;
                let y_base = 200.0 - k as f64 * 3.5;
                mk_stroke(k + 1, &letter_box(x, y_base - 24.0, y_base, 16.0), t0)
            })
            .collect();
        let res = segment_strokes(&tilted, None);
        assert_eq!(res.len(), 1);
        assert!(!res[0].1);

        let cursive_pts: Vec<(f64, f64)> = (0..80)
            .map(|i| {
                let y_off = if i % 4 < 2 { 26.0 } else { -26.0 };
                (i as f64 * 1.6, 50.0 + y_off)
            })
            .collect();
        let cw = vec![mk_stroke(100, &cursive_pts, t0)];
        let cw_res = segment_strokes(&cw, Some(25.0));
        assert_eq!(cw_res.len(), 1);
        assert!(!cw_res[0].1, "cursive word must not be classified as a box");
    }

    #[test]
    fn releases_settled_word_independently_of_newer_word() {
        let now = Instant::now();
        let old_t = now - Duration::from_millis(1200);
        let new_t = now - Duration::from_millis(200);
        let mut pending = HashMap::new();
        for (id, x, t) in [
            (1, 10.0, old_t),
            (2, 30.0, old_t),
            (3, 10.0, new_t),
            (4, 30.0, new_t),
        ] {
            let y = if id <= 2 { 50.0 } else { 120.0 };
            pending.insert(id, mk_stroke(id, &letter_box(x, y, y + 24.0, 14.0), t));
        }

        let ready = extract_settled_clusters(
            &mut pending,
            now,
            Duration::from_millis(900),
            None,
            None,
        );
        assert_eq!(ready.len(), 1);
        let ids: Vec<StrokeId> = ready[0].strokes.iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![1, 2]);
        assert!(pending.contains_key(&3) && pending.contains_key(&4));
    }
}
