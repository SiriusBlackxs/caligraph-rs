// Asynchronous, scale-adaptive line & word clustering pipeline.
// Runs on a lightweight timer loop without blocking pointer rendering.

import { beautifyClusterWithGlyphs, type BeautifyStrength } from './calligraphy';
import type { ClusterId, StrokeId } from './history';
import type { StrokePoint } from './prediction';

const DEFAULT_X_HEIGHT = 24.0;
const DRAG_GUARD_MS = 200;
const HARD_RELEASE_GRACE_MS = 600;

export interface PendingStroke {
  id: StrokeId;
  points: StrokePoint[];
  completedAt: number;
}

export interface ClusterBeautifiedEvent {
  clusterId: ClusterId;
  strokeUpdates: Array<[StrokeId, StrokePoint[]]>;
  recognized: string;
}

export interface AiClusterPayload {
  protocol: 'caligraph-ai-v1';
  cluster_id: ClusterId;
  strength: BeautifyStrength;
  strokes: Array<{ id: StrokeId; points: Array<[number, number, number]> }>;
}

function boundingBox(pts: StrokePoint[]): [number, number, number, number] {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  return Number.isFinite(minX) && Number.isFinite(minY) ? [minX, minY, maxX, maxY] : [0, 0, 0, 0];
}

function polylineLen(pts: StrokePoint[]): number {
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  }
  return total;
}

function signedWinding(pts: StrokePoint[], cx: number, cy: number): number {
  let prev: number | null = null;
  let total = 0;
  for (const p of pts) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    const ang = Math.atan2(p.y - cy, p.x - cx);
    if (prev !== null) {
      let d = ang - prev;
      while (d > Math.PI) d -= Math.PI * 2;
      while (d < -Math.PI) d += Math.PI * 2;
      total += d;
    }
    prev = ang;
  }
  return total;
}

function pointToBoxDist(px: number, py: number, b: [number, number, number, number]): number {
  const dx = Math.max(0, b[0] - px, px - b[2]);
  const dy = Math.max(0, b[1] - py, py - b[3]);
  return Math.hypot(dx, dy);
}

function boxToBoxDist(a: [number, number, number, number], b: [number, number, number, number]): number {
  const dx = Math.max(0, a[0] - b[2], b[0] - a[2]);
  const dy = Math.max(0, a[1] - b[3], b[1] - a[3]);
  return Math.hypot(dx, dy);
}

function medianInPlace(vals: number[]): number {
  vals.sort((a, b) => a - b);
  return vals[Math.floor(vals.length / 2)];
}

function estimateLocalXHeight(boxes: Array<[number, number, number, number]>, referenceXHeight: number | null): number {
  const heights: number[] = [];
  for (const b of boxes) {
    const w = Math.max(0, b[2] - b[0]);
    const h = Math.max(0, b[3] - b[1]);
    if (!Number.isFinite(w) || !Number.isFinite(h)) continue;
    if (h < 6 && w < 8) continue;
    if (h < 5 || (w > Math.max(85, h * 4.5) && h < 14)) continue;
    if (w > 180 && h > 90) continue;
    heights.push(h);
  }
  heights.sort((a, b) => a - b);
  const validRef =
    referenceXHeight !== null && Number.isFinite(referenceXHeight) && referenceXHeight >= 10 && referenceXHeight <= 120
      ? referenceXHeight
      : null;
  if (heights.length === 0) return validRef ?? DEFAULT_X_HEIGHT;
  const q40Idx = Math.round((heights.length - 1) * 0.4);
  let est = Math.min(120, Math.max(10, 0.65 * heights[q40Idx] + 0.35 * heights[Math.floor(heights.length / 2)]));
  if (validRef !== null && validRef >= 0.45 * est && validRef <= 2.2 * est) {
    est = 0.65 * est + 0.35 * validRef;
  }
  return est;
}

function isNonTextStroke(
  pts: StrokePoint[],
  b: [number, number, number, number],
  xH: number,
  allBoxes: Array<[number, number, number, number]>,
  idx: number,
): boolean {
  if (pts.length < 2) return false;
  const w = Math.max(0, b[2] - b[0]);
  const h = Math.max(0, b[3] - b[1]);
  const diag = Math.hypot(w, h);
  if (!Number.isFinite(diag) || diag < 4) return false;
  if (w >= Math.max(85, xH * 3.2) && h <= Math.max(14, xH * 0.42)) return true;
  if (h >= Math.max(85, xH * 3.2) && w <= Math.max(14, xH * 0.42)) return true;

  const plen = polylineLen(pts);
  const chord = Math.hypot(pts[pts.length - 1].x - pts[0].x, pts[pts.length - 1].y - pts[0].y);
  if (diag >= Math.max(75, xH * 3.0) && plen / Math.max(1e-4, chord) <= 1.24) return true;

  if (w >= Math.max(70, xH * 2.6) && h >= Math.max(50, xH * 1.9)) {
    const cx = 0.5 * (b[0] + b[2]);
    const cy = 0.5 * (b[1] + b[3]);
    const closure = chord / Math.max(1e-4, diag);
    const winding = Math.abs(signedWinding(pts, cx, cy));
    const perimRatio = plen / Math.max(1e-4, 2 * (w + h));
    if ((closure <= 0.38 || winding >= 4.0) && perimRatio <= 1.65) return true;

    let contained = 0;
    for (let j = 0; j < allBoxes.length; j++) {
      if (j === idx) continue;
      const ob = allBoxes[j];
      const ocx = 0.5 * (ob[0] + ob[2]);
      const ocy = 0.5 * (ob[1] + ob[3]);
      if (ocx > b[0] + 4 && ocx < b[2] - 4 && ocy > b[1] + 4 && ocy < b[3] - 4) contained++;
    }
    if (contained >= 2) return true;
    if (h >= xH * 2.5 && w >= xH * 3.2 && perimRatio <= 1.85) return true;
  }

  if (h >= xH * 2.85 && diag >= xH * 3.0 && plen / Math.max(1e-4, h) <= 3.2) return true;
  return false;
}

function segmentStrokes(
  items: PendingStroke[],
  referenceXHeight: number | null,
): Array<{ indices: number[]; isNonText: boolean }> {
  const n = items.length;
  if (n === 0) return [];
  const boxes = items.map((s) => boundingBox(s.points));

  let xH = estimateLocalXHeight(boxes, referenceXHeight);
  let nonText = items.map((it, i) => isNonTextStroke(it.points, boxes[i], xH, boxes, i));
  const textBoxes = boxes.filter((_, i) => !nonText[i]);
  if (textBoxes.length > 0) {
    xH = estimateLocalXHeight(textBoxes, referenceXHeight);
    nonText = items.map((it, i) => isNonTextStroke(it.points, boxes[i], xH, boxes, i));
  }

  const shaftTips: Array<[[number, number], number]> = [];
  for (let i = 0; i < n; i++) {
    if (!nonText[i]) continue;
    const pts = items[i].points;
    if (pts.length < 2) continue;
    const b = boxes[i];
    const diag = Math.hypot(b[2] - b[0], b[3] - b[1]);
    const chord = Math.hypot(pts[pts.length - 1].x - pts[0].x, pts[pts.length - 1].y - pts[0].y);
    if (diag >= Math.max(75, xH * 3.0) && polylineLen(pts) / Math.max(1e-4, chord) <= 1.24) {
      shaftTips.push([[pts[0].x, pts[0].y], diag]);
      shaftTips.push([[pts[pts.length - 1].x, pts[pts.length - 1].y], diag]);
    }
  }

  for (let i = 0; i < n; i++) {
    if (nonText[i]) continue;
    const b = boxes[i];
    const diag = Math.hypot(b[2] - b[0], b[3] - b[1]);
    if (diag <= Math.max(30, xH * 1.15)) {
      const touchesTip = shaftTips.some(
        ([tip, sdiag]) => diag <= sdiag * 0.4 && pointToBoxDist(tip[0], tip[1], b) <= Math.max(10, xH * 0.35),
      );
      if (touchesTip) {
        const hasCloseText = boxes.some(
          (ob, j) =>
            j !== i &&
            !nonText[j] &&
            Math.hypot(ob[2] - ob[0], ob[3] - ob[1]) > Math.max(20, xH * 0.8) &&
            boxToBoxDist(b, ob) <= xH * 0.55,
        );
        if (!hasCloseText) nonText[i] = true;
      }
    }
  }

  const clusters: Array<{ indices: number[]; isNonText: boolean }> = [];
  const bodyIndices: number[] = [];
  const markIndices: number[] = [];

  for (let i = 0; i < n; i++) {
    if (nonText[i]) {
      clusters.push({ indices: [i], isNonText: true });
      continue;
    }
    const b = boxes[i];
    const w = Math.max(0, b[2] - b[0]);
    const h = Math.max(0, b[3] - b[1]);
    const isDot = h <= xH * 0.45 && w <= xH * 0.78;
    const isCross = h <= xH * 0.28 && w <= xH * 1.35 && w > h * 1.6;
    if (isDot || isCross) markIndices.push(i);
    else bodyIndices.push(i);
  }

  const attached = new Map<number, number[]>();
  const orphanMarks: number[] = [];
  for (const mi of markIndices) {
    const mb = boxes[mi];
    const mw = Math.max(0, mb[2] - mb[0]);
    const mh = Math.max(0, mb[3] - mb[1]);
    const mcx = 0.5 * (mb[0] + mb[2]);
    const mcy = 0.5 * (mb[1] + mb[3]);
    const isCross = mh <= xH * 0.28 && mw <= xH * 1.35 && mw > mh * 1.6;

    let best: number | null = null;
    let bestScore = Infinity;
    for (const bi of bodyIndices) {
      const bb = boxes[bi];
      const bw = Math.max(0, bb[2] - bb[0]);
      const bh = Math.max(4, bb[3] - bb[1]);
      const bcx = 0.5 * (bb[0] + bb[2]);
      const xGap = Math.max(0, bb[0] - mb[2], mb[0] - bb[2]);

      if (mb[3] <= bb[1] + 0.45 * bh && bb[1] - mb[3] <= 1.25 * xH) {
        const dx = Math.abs(mcx - bcx);
        if (dx <= Math.max(0.85 * xH, bw * 0.85) || xGap <= 0.4 * xH) {
          const sc = dx + Math.max(0, bb[1] - mb[3]) * 0.9;
          if (sc < bestScore) {
            bestScore = sc;
            best = bi;
          }
        }
      }
      if (
        isCross &&
        mcy >= bb[1] - 0.18 * xH &&
        mcy <= bb[3] - 0.15 * bh &&
        xGap <= 0.35 * xH &&
        Math.abs(mcx - bcx) <= Math.max(0.9 * xH, bw * 0.95)
      ) {
        const sc = xGap + Math.abs(mcx - bcx) * 0.5;
        if (sc < bestScore) {
          bestScore = sc;
          best = bi;
        }
      }
      const nearBase =
        Math.abs(mb[3] - bb[3]) <= 0.55 * xH || (bh > xH * 1.25 && Math.abs(mb[3] - (bb[1] + xH)) <= 0.45 * xH);
      if (!isCross && xGap <= 0.72 * xH && mb[0] >= bb[0] - 0.1 * xH && nearBase) {
        const baseErr = Math.min(Math.abs(mb[3] - bb[3]), Math.abs(mb[3] - (bb[1] + xH)));
        const sc = xGap + baseErr * 1.2 + 0.25 * xH;
        if (sc < bestScore) {
          bestScore = sc;
          best = bi;
        }
      }
    }
    if (best !== null) {
      const list = attached.get(best) ?? [];
      list.push(mi);
      attached.set(best, list);
    } else {
      orphanMarks.push(mi);
    }
  }

  bodyIndices.push(...orphanMarks);
  bodyIndices.sort((a, b) => boxes[a][0] - boxes[b][0]);

  const lines: number[][] = [];
  for (const bi of bodyIndices) {
    const b = boxes[bi];
    const bcx = 0.5 * (b[0] + b[2]);
    const bcy = 0.5 * (b[1] + b[3]);
    const bh = Math.max(4, b[3] - b[1]);
    let bestLine: number | null = null;
    let bestCost = Infinity;

    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      let lineMaxX = -Infinity;
      for (const idx of line) if (boxes[idx][2] > lineMaxX) lineMaxX = boxes[idx][2];
      const minXGap = Math.max(0, b[0] - lineMaxX);
      if (minXGap > Math.max(160, xH * 5.5)) continue;

      let local = line.filter((idx) => Math.abs(0.5 * (boxes[idx][0] + boxes[idx][2]) - bcx) <= xH * 6.5);
      if (local.length === 0) local = line.slice(Math.max(0, line.length - 6));

      const medCy = medianInPlace(local.map((idx) => 0.5 * (boxes[idx][1] + boxes[idx][3])));
      const medTop = medianInPlace(local.map((idx) => boxes[idx][1]));
      const medBot = medianInPlace(local.map((idx) => boxes[idx][3]));
      const medH = medianInPlace(local.map((idx) => Math.max(4, boxes[idx][3] - boxes[idx][1])));

      const yOv = Math.min(b[3], medBot) - Math.max(b[1], medTop);
      const ovRatio = yOv / Math.max(4, Math.min(bh, medH));
      const cyDiff = Math.abs(bcy - medCy);
      if ((ovRatio >= 0.42 && cyDiff <= xH * 0.78) || (cyDiff <= xH * 0.52 && ovRatio >= 0.25)) {
        const cost = cyDiff + minXGap * 0.05 - ovRatio * 6.0;
        if (cost < bestCost) {
          bestCost = cost;
          bestLine = li;
        }
      }
    }
    if (bestLine !== null) lines[bestLine].push(bi);
    else lines.push([bi]);
  }

  for (const line of lines) {
    const units = line.map((bi) => {
      const members = [bi, ...(attached.get(bi) ?? [])];
      attached.delete(bi);
      let umin = Infinity;
      let umax = -Infinity;
      for (const m of members) {
        if (boxes[m][0] < umin) umin = boxes[m][0];
        if (boxes[m][2] > umax) umax = boxes[m][2];
      }
      return { umin, umax, members };
    });
    units.sort((a, b) => a.umin - b.umin);

    const cols: Array<{ umin: number; umax: number; members: number[] }> = [];
    const colMergeGap = Math.max(2, xH * 0.08);
    for (const u of units) {
      const prev = cols[cols.length - 1];
      if (prev && u.umin - prev.umax <= colMergeGap) {
        prev.umax = Math.max(prev.umax, u.umax);
        prev.members.push(...u.members);
      } else {
        cols.push({ ...u, members: [...u.members] });
      }
    }
    if (cols.length === 0) continue;

    const gaps: number[] = [];
    for (let k = 0; k + 1 < cols.length; k++) {
      gaps.push(Math.max(0, cols[k + 1].umin - cols[k].umax));
    }
    const smallGaps = gaps.filter((g) => g <= xH * 0.62);
    const baseThresh =
      smallGaps.length > 0
        ? Math.min(xH * 1.05, Math.max(xH * 0.68, medianInPlace([...smallGaps]) * 2.4))
        : xH * 0.68;
    const wordGapThresh = Math.min(96, Math.max(12, baseThresh));

    let curWord = [...cols[0].members];
    for (let k = 1; k < cols.length; k++) {
      if (gaps[k - 1] > wordGapThresh) {
        curWord.sort((a, b) => a - b);
        clusters.push({ indices: curWord, isNonText: false });
        curWord = [...cols[k].members];
      } else {
        curWord.push(...cols[k].members);
      }
    }
    curWord.sort((a, b) => a - b);
    clusters.push({ indices: curWord, isNonText: false });
  }

  return clusters;
}

export class AsyncClusterWorker {
  private settleDelayMs: number;
  private strength: BeautifyStrength = 'medium';
  private referenceXHeight: number | null = null;
  private pending = new Map<StrokeId, PendingStroke>();
  private nextClusterId: ClusterId = 1;
  private lastPenDownAt: number | null = null;
  private timer: number | null = null;
  private onBeautified: (evt: ClusterBeautifiedEvent) => void;
  private onAiCluster?: (payload: AiClusterPayload) => void;

  constructor(
    initialDelayMs: number,
    onBeautified: (evt: ClusterBeautifiedEvent) => void,
    onAiCluster?: (payload: AiClusterPayload) => void,
  ) {
    this.settleDelayMs = Math.min(3500, Math.max(400, initialDelayMs));
    this.onBeautified = onBeautified;
    this.onAiCluster = onAiCluster;
    this.timer = window.setInterval(() => this.tick(), 35);
  }

  dispose(): void {
    if (this.timer !== null) {
      window.clearInterval(this.timer);
      this.timer = null;
    }
  }

  submitStroke(id: StrokeId, points: StrokePoint[]): void {
    this.lastPenDownAt = null;
    this.pending.set(id, { id, points, completedAt: performance.now() });
  }

  cancelStroke(id: StrokeId): void {
    this.pending.delete(id);
  }

  notifyActivity(): void {
    this.lastPenDownAt = performance.now();
  }

  setSettleDelayMs(ms: number): void {
    this.settleDelayMs = Math.min(3500, Math.max(400, ms));
  }

  setStrength(strength: BeautifyStrength): void {
    this.strength = strength;
  }

  setReferenceXHeight(xHeight: number | null): void {
    this.referenceXHeight = xHeight;
  }

  private tick(): void {
    if (this.pending.size === 0) return;
    const now = performance.now();
    const items = Array.from(this.pending.values()).sort((a, b) => a.id - b.id);
    const grouped = segmentStrokes(items, this.referenceXHeight);
    const dragActive = this.lastPenDownAt !== null && now - this.lastPenDownAt < DRAG_GUARD_MS;
    const hardCap = this.settleDelayMs + HARD_RELEASE_GRACE_MS;

    for (const { indices, isNonText } of grouped) {
      let newest = 0;
      for (const idx of indices) {
        if (items[idx].completedAt > newest) newest = items[idx].completedAt;
      }
      const age = now - newest;
      if (age >= this.settleDelayMs && (!dragActive || age >= hardCap)) {
        const group: PendingStroke[] = [];
        for (const idx of indices) {
          const id = items[idx].id;
          const removed = this.pending.get(id);
          if (removed) {
            this.pending.delete(id);
            group.push(removed);
          }
        }
        group.sort((a, b) => a.id - b.id);
        if (group.length === 0) continue;

        const clusterId = this.nextClusterId++;
        const inputVecs: Array<[StrokeId, StrokePoint[]]> = group.map((s) => [s.id, s.points]);

        if (isNonText) {
          this.onBeautified({ clusterId, strokeUpdates: inputVecs, recognized: '' });
          continue;
        }

        if (this.onAiCluster) {
          this.onAiCluster({
            protocol: 'caligraph-ai-v1',
            cluster_id: clusterId,
            strength: this.strength,
            strokes: inputVecs.map(([id, pts]) => ({
              id,
              points: pts.map((p) => [p.x, p.y, p.pressure]),
            })),
          });
        }

        const { updates, recognized } = beautifyClusterWithGlyphs(
          inputVecs,
          this.strength,
          [],
          this.referenceXHeight,
        );
        this.onBeautified({ clusterId, strokeUpdates: updates, recognized });
      }
    }
  }
}
