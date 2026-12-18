//! Two-stage Undo/Redo command history:
//! Undoing a beautified stroke first restores the original raw stroke;
//! undoing again removes the stroke itself.

use crate::clustering::StrokeId;
use crate::prediction::StrokePoint;

#[derive(Debug, Clone)]
pub enum HistoryAction {
    AddStroke {
        id: StrokeId,
    },
    DeleteStrokes {
        ids: Vec<StrokeId>,
    },
    MoveStrokes {
        ids: Vec<StrokeId>,
        dx: f64,
        dy: f64,
    },
    BeautifyCluster {
        /// (stroke_id, raw_points, beautified_points)
        changes: Vec<(StrokeId, Vec<StrokePoint>, Vec<StrokePoint>)>,
    },
}

#[derive(Debug, Default)]
pub struct HistoryStack {
    undo_stack: Vec<HistoryAction>,
    redo_stack: Vec<HistoryAction>,
}

impl HistoryStack {
    pub fn push(&mut self, action: HistoryAction) {
        self.undo_stack.push(action);
        self.redo_stack.clear();
    }

    pub fn pop_undo(&mut self) -> Option<HistoryAction> {
        let action = self.undo_stack.pop()?;
        self.redo_stack.push(action.clone());
        Some(action)
    }

    pub fn pop_redo(&mut self) -> Option<HistoryAction> {
        let action = self.redo_stack.pop()?;
        self.undo_stack.push(action.clone());
        Some(action)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }
}
