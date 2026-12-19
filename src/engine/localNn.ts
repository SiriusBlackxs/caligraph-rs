// Local Trajectory + Spatial Ink + Oriented-Edge Neural Recognizer (Int8 Quantized MLP).
// Exact embedded weights extracted from caligraph-rs/src/local_nn.rs (~44 KB Int8).
// Architecture: 190 -> 160 (ReLU) -> 73 classes.

import { LOCAL_NN_WEIGHTS_B64 } from '../data/localNnWeights';
import type { StrokePoint } from './prediction';

const FEAT_DIM = 190;
const HID_DIM = 160;
export const OUT_DIM = 73;

export const NN_CLASSES: readonly string[] = [
  'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',
  'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
  '0','1','2','3','4','5','6','7','8','9',
  'à','è','é','ì','ò','ù','(',')','/','∫','__noise__',
];

export const NN_CHAR_TABLE: readonly string[] = [
  'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',
  'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
  '0','1','2','3','4','5','6','7','8','9',
  'à','è','é','ì','ò','ù','(',')','/','∫',
];

const CHAR_TO_INDEX = new Map<string, number>();
NN_CHAR_TABLE.forEach((ch, idx) => CHAR_TO_INDEX.set(ch, idx));

export function nnCharIndex(ch: string): number | null {
  return CHAR_TO_INDEX.get(ch) ?? null;
}

interface LoadedModel {
  b1: Float32Array;
  b2: Float32Array;
  s1: Float32Array;
  s2: Float32Array;
  q1: Int8Array;
  q2: Int8Array;
}

let cachedModel: LoadedModel | null = null;

function decodeBase64(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

function getModel(): LoadedModel {
  if (cachedModel) return cachedModel;
  const bytes = decodeBase64(LOCAL_NN_WEIGHTS_B64);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 0;
  const readF32s = (count: number): Float32Array => {
    const arr = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      arr[i] = view.getFloat32(off, true);
      off += 4;
    }
    return arr;
  };
  const b1 = readF32s(HID_DIM);
  const b2 = readF32s(OUT_DIM);
  const s1 = readF32s(HID_DIM);
  const s2 = readF32s(OUT_DIM);
  const q1Len = HID_DIM * FEAT_DIM;
  const q1 = new Int8Array(bytes.buffer, bytes.byteOffset + off, q1Len).slice();
  off += q1Len;
  const q2Len = OUT_DIM * HID_DIM;
  const q2 = new Int8Array(bytes.buffer, bytes.byteOffset + off, q2Len).slice();
  cachedModel = { b1, b2, s1, s2, q1, q2 };
  return cachedModel;
}

export interface LocalNnPrediction {
  probs: Float64Array;
  topProbs: Array<[string, number]>;
  noiseProb: number;
  probOf: (ch: string) => number;
}

export function classifyWithLocalNn(
  pts: StrokePoint[],
  xHeight: number,
  baselineY: number,
): LocalNnPrediction | null {
  if (pts.length < 2) return null;
  const m = getModel();

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const w = maxX - minX;
  const h = maxY - minY;
  const diag = Math.hypot(w, h);
  if (diag < 4.0) return null;
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const scale = Math.max(4.0, w, h);

  const cumLen = new Float64Array(pts.length);
  for (let i = 1; i < pts.length; i++) {
    cumLen[i] = cumLen[i - 1] + Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  }
  const totalLen = Math.max(1e-6, cumLen[pts.length - 1]);

  const K = 16;
  const rx = new Float64Array(K);
  const ry = new Float64Array(K);
  let ptr = 0;
  for (let k = 0; k < K; k++) {
    const target = (k / (K - 1)) * totalLen;
    while (ptr + 2 < pts.length && cumLen[ptr + 1] < target) ptr++;
    const seg = Math.max(1e-9, cumLen[ptr + 1] - cumLen[ptr]);
    const t = Math.min(1.0, Math.max(0.0, (target - cumLen[ptr]) / seg));
    rx[k] = (pts[ptr].x + (pts[ptr + 1].x - pts[ptr].x) * t - cx) / scale;
    ry[k] = (pts[ptr].y + (pts[ptr + 1].y - pts[ptr].y) * t - cy) / scale;
  }

  const G = 8;
  const OG = 4;
  const grid = new Float64Array(64);
  const ogGrid = new Float64Array(64);
  const R = 48;
  ptr = 0;
  let prevNx = 0.0;
  let prevNy = 0.0;
  for (let r = 0; r < R; r++) {
    const target = (r / (R - 1)) * totalLen;
    while (ptr + 2 < pts.length && cumLen[ptr + 1] < target) ptr++;
    const seg = Math.max(1e-9, cumLen[ptr + 1] - cumLen[ptr]);
    const t = Math.min(1.0, Math.max(0.0, (target - cumLen[ptr]) / seg));
    const nx = (pts[ptr].x + (pts[ptr + 1].x - pts[ptr].x) * t - cx) / (scale * 1.14) + 0.5;
    const ny = (pts[ptr].y + (pts[ptr + 1].y - pts[ptr].y) * t - cy) / (scale * 1.14) + 0.5;

    const gx = Math.min(G - 1.0001, Math.max(0.0, nx * (G - 1)));
    const gy = Math.min(G - 1.0001, Math.max(0.0, ny * (G - 1)));
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const fx = gx - x0;
    const fy = gy - y0;
    grid[y0 * G + x0] += (1.0 - fx) * (1.0 - fy);
    grid[y0 * G + x0 + 1] += fx * (1.0 - fy);
    grid[(y0 + 1) * G + x0] += (1.0 - fx) * fy;
    grid[(y0 + 1) * G + x0 + 1] += fx * fy;

    if (r > 0) {
      const dx = nx - prevNx;
      const dy = ny - prevNy;
      const d = Math.hypot(dx, dy);
      if (d > 1e-5) {
        const ux = dx / d;
        const uy = dy / d;
        const ox = Math.min(OG - 1, Math.max(0, Math.floor(nx * OG)));
        const oy = Math.min(OG - 1, Math.max(0, Math.floor(ny * OG)));
        const base = (oy * OG + ox) * 4;
        ogGrid[base] += Math.abs(ux);
        ogGrid[base + 1] += Math.abs(uy);
        ogGrid[base + 2] += Math.abs((ux + uy) * 0.7071);
        ogGrid[base + 3] += Math.abs((ux - uy) * 0.7071);
      }
    }
    prevNx = nx;
    prevNy = ny;
  }

  let gMax = 1e-6;
  for (let i = 0; i < 64; i++) if (grid[i] > gMax) gMax = grid[i];
  for (let i = 0; i < 64; i++) grid[i] /= gMax;

  let oMax = 1e-6;
  for (let i = 0; i < 64; i++) if (ogGrid[i] > oMax) oMax = ogGrid[i];
  for (let i = 0; i < 64; i++) ogGrid[i] /= oMax;

  const x = new Float64Array(FEAT_DIM);
  let idx = 0;
  for (let i = 0; i < K; i++) {
    x[idx++] = rx[i];
    x[idx++] = ry[i];
  }
  for (let j = 0; j < 8; j++) {
    const a = j * 2;
    const b = Math.min(K - 1, a + 2);
    const dx = rx[b] - rx[a];
    const dy = ry[b] - ry[a];
    const d = Math.hypot(dx, dy) + 1e-6;
    x[idx++] = dx / d;
    x[idx++] = dy / d;
  }
  x.set(grid, idx);
  idx += 64;
  x.set(ogGrid, idx);
  idx += 64;

  let totalAngle = 0.0;
  let absAngle = 0.0;
  let xFlips = 0;
  let yFlips = 0;
  let prevDx = 0.0;
  let prevDy = 0.0;
  let hasPrev = false;
  for (let i = 1; i < K; i++) {
    const dx = rx[i] - rx[i - 1];
    const dy = ry[i] - ry[i - 1];
    if (Math.hypot(dx, dy) < 0.015) continue;
    if (hasPrev) {
      const ang = Math.atan2(prevDx * dy - prevDy * dx, prevDx * dx + prevDy * dy);
      totalAngle += ang;
      absAngle += Math.abs(ang);
      if (dx * prevDx < -1e-4) xFlips++;
      if (dy * prevDy < -1e-4) yFlips++;
    }
    prevDx = dx;
    prevDy = dy;
    hasPrev = true;
  }

  const xh = Math.max(4.0, xHeight);
  const topAboveBase = (baselineY - minY) / xh;
  const botBelowBase = (maxY - baselineY) / xh;
  const relH = h / xh;

  const first = pts[0];
  const last = pts[pts.length - 1];
  x[idx++] = Math.tanh(Math.log((w + 2.0) / (h + 2.0)));
  x[idx++] = Math.hypot(last.x - first.x, last.y - first.y) / (diag + 1e-6);
  x[idx++] = Math.tanh(totalLen / ((diag + 1e-6) * 3.0));
  x[idx++] = rx[0];
  x[idx++] = ry[0];
  x[idx++] = rx[K - 1];
  x[idx++] = ry[K - 1];
  x[idx++] = Math.tanh(totalAngle / (2.0 * Math.PI));
  x[idx++] = Math.tanh(absAngle / (3.0 * Math.PI));
  x[idx++] = Math.tanh(xFlips / 5.0);
  x[idx++] = Math.tanh(yFlips / 5.0);
  x[idx++] = Math.tanh(botBelowBase * 2.2);
  x[idx++] = Math.tanh((topAboveBase - 1.15) * 3.0);
  x[idx++] = Math.tanh((relH - 1.15) * 2.5);

  const hid = new Float64Array(HID_DIM);
  for (let j = 0; j < HID_DIM; j++) {
    let s = 0.0;
    const off = j * FEAT_DIM;
    for (let i = 0; i < FEAT_DIM; i++) {
      s += m.q1[off + i] * x[i];
    }
    const v = m.b1[j] + s * m.s1[j];
    hid[j] = v > 0.0 ? v : 0.0;
  }

  const logits = new Float64Array(OUT_DIM);
  let maxL = -Infinity;
  for (let k = 0; k < OUT_DIM; k++) {
    let s = 0.0;
    const off = k * HID_DIM;
    for (let j = 0; j < HID_DIM; j++) {
      s += m.q2[off + j] * hid[j];
    }
    let v = m.b2[k] + s * m.s2[k];
    if (xHeight >= 14.0) {
      const lbl = NN_CLASSES[k];
      if (lbl.length === 1) {
        if (lbl >= 'A' && lbl <= 'Z') {
          if (topAboveBase < 1.18 || topAboveBase > 1.85) v -= 3.5;
        } else if ('acemnorsuvwxz'.includes(lbl)) {
          if (topAboveBase >= 1.24) v -= 2.5;
        } else if ('gjpqy'.includes(lbl)) {
          if (botBelowBase < 0.14 && topAboveBase >= 1.24) v -= 2.0;
        }
      }
    }
    logits[k] = v;
    if (v > maxL) maxL = v;
  }

  let sumExp = 0.0;
  for (let k = 0; k < OUT_DIM; k++) {
    const e = Math.exp(logits[k] - maxL);
    logits[k] = e;
    sumExp += e;
  }

  const invSum = 1.0 / sumExp;
  const probs = new Float64Array(OUT_DIM);
  let noiseProb = 0.0;
  const topProbs: Array<[string, number]> = [];
  for (let k = 0; k < OUT_DIM; k++) {
    const p = logits[k] * invSum;
    probs[k] = p;
    if (k === OUT_DIM - 1) {
      noiseProb = p;
    } else if (p >= 0.005) {
      topProbs.push([NN_CHAR_TABLE[k], p]);
    }
  }
  topProbs.sort((a, b) => b[1] - a[1]);
  if (topProbs.length > 8) topProbs.length = 8;

  return {
    probs,
    topProbs,
    noiseProb,
    probOf: (ch: string) => {
      const i = nnCharIndex(ch);
      return i === null ? 0.0 : probs[i];
    },
  };
}
