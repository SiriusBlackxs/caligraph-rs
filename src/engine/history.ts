// Two-stage Undo/Redo command history:
// Undoing a beautified stroke first restores the original raw stroke;
// undoing again removes the stroke itself.

import type { StrokePoint } from './prediction';

export type StrokeId = number;
export type ClusterId = number;

export type HistoryAction =
  | { type: 'add_stroke'; id: StrokeId }
  | { type: 'delete_strokes'; ids: StrokeId[] }
  | { type: 'move_strokes'; ids: StrokeId[]; dx: number; dy: number }
  | {
      type: 'beautify_cluster';
      changes: Array<{ id: StrokeId; rawPts: StrokePoint[]; beautifiedPts: StrokePoint[] }>;
    };

export class HistoryStack {
  private undoStack: HistoryAction[] = [];
  private redoStack: HistoryAction[] = [];

  push(action: HistoryAction): void {
    this.undoStack.push(action);
    this.redoStack = [];
  }

  popUndo(): HistoryAction | null {
    const action = this.undoStack.pop() ?? null;
    if (action) this.redoStack.push(action);
    return action;
  }

  popRedo(): HistoryAction | null {
    const action = this.redoStack.pop() ?? null;
    if (action) this.undoStack.push(action);
    return action;
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  clear(): void {
    this.undoStack = [];
    this.redoStack = [];
  }
}
