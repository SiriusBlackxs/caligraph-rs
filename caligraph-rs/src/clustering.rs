//! Asynchronous background clustering and beautification pipeline.
//! Runs on a dedicated worker thread via crossbeam-channel so the 144Hz render loop never stalls.

use crate::ai_bridge::{AiClusterPayload, AiRecognizerHandle};
use crate::calligraphy::{beautify_cluster_with_glyphs, BeautifyStrength};
use crate::prediction::StrokePoint;
use crossbeam_channel::{Receiver, Sender};
use std::collections::HashMap;
use std::thread;
use std::time::{Duration, Instant};

pub type StrokeId = u64;
pub type ClusterId = u64;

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
                let mut last_activity_at = Instant::now();

                loop {
                    match cmd_rx.recv_timeout(Duration::from_millis(35)) {
                        Ok(WorkerCommand::SubmitStroke(s)) => {
                            last_activity_at = s.completed_at;
                            pending.insert(s.id, s);
                        }
                        Ok(WorkerCommand::CancelStroke(id)) => {
                            pending.remove(&id);
                        }
                        Ok(WorkerCommand::NotifyActivity) => {
                            last_activity_at = Instant::now();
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
                    let activity_guard = settle_delay.min(Duration::from_millis(1200));
                    if now.duration_since(last_activity_at) < activity_guard {
                        continue;
                    }
                    let ready_clusters = extract_settled_clusters(&mut pending, now, settle_delay);

                    for strokes in ready_clusters {
                        let cluster_id = next_cluster_id;
                        next_cluster_id += 1;

                        let input_vecs: Vec<(StrokeId, Vec<StrokePoint>)> =
                            strokes.into_iter().map(|s| (s.id, s.points)).collect();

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

/// Groups pending strokes by spatial proximity (expanded bounding box <= 52 world px)
/// and emits connected components whose newest stroke has waited at least `settle_delay`.
fn extract_settled_clusters(
    pending: &mut HashMap<StrokeId, PendingStroke>,
    now: Instant,
    settle_delay: Duration,
) -> Vec<Vec<PendingStroke>> {
    let items: Vec<PendingStroke> = pending.values().cloned().collect();
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }

    let boxes: Vec<[f64; 4]> = items.iter().map(|s| bounding_box(&s.points)).collect();
    let mut visited = vec![false; n];
    let mut ready = Vec::new();

    for i in 0..n {
        if visited[i] {
            continue;
        }
        let mut stack = vec![i];
        let mut component = Vec::new();
        visited[i] = true;

        while let Some(u) = stack.pop() {
            component.push(u);
            for v in 0..n {
                if !visited[v] && boxes_near_word(boxes[u], boxes[v]) {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }

        let newest = component
            .iter()
            .map(|&idx| items[idx].completed_at)
            .max()
            .unwrap_or(now);

        if now.duration_since(newest) >= settle_delay {
            let mut group = Vec::with_capacity(component.len());
            for idx in component {
                let id = items[idx].id;
                if let Some(removed) = pending.remove(&id) {
                    group.push(removed);
                }
            }
            group.sort_by_key(|s| s.id);
            ready.push(group);
        }
    }

    ready
}

fn bounding_box(pts: &[StrokePoint]) -> [f64; 4] {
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

fn boxes_near_word(a: [f64; 4], b: [f64; 4]) -> bool {
    let margin = 60.0;
    let near_std = !(a[2] + margin < b[0]
        || b[2] + margin < a[0]
        || a[3] + margin < b[1]
        || b[3] + margin < a[1]);
    if near_std {
        return true;
    }
    let max_h = (a[3] - a[1]).max(b[3] - b[1]).max(16.0);
    let max_x_gap = (max_h * 1.35).clamp(86.0, 140.0);
    let x_gap = (b[0] - a[2]).max(a[0] - b[2]).max(0.0);
    if x_gap > max_x_gap {
        return false;
    }
    let y_overlap = a[3].min(b[3]) - a[1].max(b[1]);
    let a_cy = 0.5 * (a[1] + a[3]);
    let b_cy = 0.5 * (b[1] + b[3]);
    y_overlap >= -24.0 || (a_cy - b_cy).abs() <= (max_h * 0.85).max(40.0)
}
