//! Non-blocking modular AI recognition bridge.
//! Dispatches settled handwriting clusters over a local Unix Domain Socket
//! (e.g., `/tmp/caligraph-ai.sock`) using newline-delimited JSON without ever
//! blocking the 144Hz render loop, and receives contextual glyph corrections.

use crate::calligraphy::{BeautifyStrength, GlyphRole, StrokeSemanticHint};
use crate::clustering::{ClusterId, StrokeId};
use crate::prediction::StrokePoint;
use crossbeam_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiClusterPayload {
    pub protocol: String,
    pub cluster_id: ClusterId,
    pub strength: BeautifyStrength,
    pub strokes: Vec<AiStrokeDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiStrokeDto {
    pub id: StrokeId,
    pub points: Vec<[f64; 3]>, // [x, y, pressure]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct AiStrokeCorrection {
    pub id: StrokeId,
    pub glyph: String,
    pub role: GlyphRole,
    pub oversized_or_misplaced: bool,
    pub target_height_ratio: f64,
}

impl From<&AiStrokeCorrection> for StrokeSemanticHint {
    fn from(c: &AiStrokeCorrection) -> Self {
        Self {
            id: c.id,
            glyph: c.glyph.trim().chars().next(),
            role: c.role,
            oversized_or_misplaced: c.oversized_or_misplaced,
            target_height_ratio: Some(c.target_height_ratio),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct AiRecognitionResult {
    pub cluster_id: ClusterId,
    pub recognized_text: Option<String>,
    pub latex: Option<String>,
    pub confidence: f32,
    #[serde(default)]
    pub stroke_corrections: Vec<AiStrokeCorrection>,
}

impl AiClusterPayload {
    pub fn from_strokes(
        cluster_id: ClusterId,
        strokes: &[(StrokeId, Vec<StrokePoint>)],
        strength: BeautifyStrength,
    ) -> Self {
        Self {
            protocol: "caligraph-ai-v1".to_string(),
            cluster_id,
            strength,
            strokes: strokes
                .iter()
                .map(|(id, pts)| AiStrokeDto {
                    id: *id,
                    points: pts.iter().map(|p| [p.x, p.y, p.pressure as f64]).collect(),
                })
                .collect(),
        }
    }
}

#[allow(dead_code)]
pub trait AiRecognizerBridge: Send + Sync {
    fn try_send(&self, payload: AiClusterPayload);
}

#[derive(Clone)]
pub struct AiRecognizerHandle {
    tx: Sender<AiClusterPayload>,
    pub rx: Receiver<AiRecognitionResult>,
}

impl AiRecognizerHandle {
    pub fn try_send(&self, payload: AiClusterPayload) {
        let _ = self.tx.try_send(payload);
    }
}

impl AiRecognizerBridge for AiRecognizerHandle {
    fn try_send(&self, payload: AiClusterPayload) {
        let _ = self.tx.try_send(payload);
    }
}

/// Spawns a non-blocking Unix-socket client thread. If no external AI daemon
/// is listening at `socket_path`, payloads are gracefully dropped without impact.
pub fn spawn_unix_socket_bridge(socket_path: impl Into<PathBuf>) -> AiRecognizerHandle {
    let path = socket_path.into();
    let (req_tx, req_rx) = crossbeam_channel::bounded::<AiClusterPayload>(64);
    let (res_tx, res_rx) = crossbeam_channel::unbounded::<AiRecognitionResult>();

    thread::Builder::new()
        .name("caligraph-ai-bridge".into())
        .spawn(move || {
            while let Ok(payload) = req_rx.recv() {
                let Ok(mut stream) = UnixStream::connect(&path) else {
                    continue;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_millis(5000)));
                let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));

                if let Ok(mut line) = serde_json::to_string(&payload) {
                    line.push('\n');
                    if stream.write_all(line.as_bytes()).is_ok() {
                        let mut reader = BufReader::new(stream);
                        let mut resp_line = String::new();
                        if matches!(reader.read_line(&mut resp_line), Ok(n) if n > 0) {
                            if let Ok(parsed) = serde_json::from_str::<AiRecognitionResult>(&resp_line) {
                                let _ = res_tx.send(parsed);
                            }
                        }
                    }
                }
            }
        })
        .expect("failed to spawn AI bridge thread");

    AiRecognizerHandle {
        tx: req_tx,
        rx: res_rx,
    }
}
