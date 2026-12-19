// Smart Ink calligraphic reconstruction engine:
// 1. Robust local x-height estimation & outlier sizing (sparing real ascenders/descenders)
// 2. Huber IRLS baseline deskew (rigidly preserving diacritics above stems)
// 3. Weighted histogram slant normalization anchored to the baseline
// 4. Non-destructive horizontal layout preservation
// 5. Corner-preserving zero-phase Taubin fairing + centripetal Catmull-Rom cubic Bezier
// 6. Selectable NibProfile ('gel' | 'fountain') and optional high-confidence template synthesis
//    restricted strictly to explicit 'strong' strength.

import type { GlyphRole } from '../data/glyphTemplates';
import {
  classifyStrokeCandidates,
  hasGlyphTemplate,
  instantiateGlyphStrokes,
  normalizeGlyphChar,
  pickAcceptedGuess,
  type OfflineGlyphGuess,
} from './glyphs';
import type { StrokeId } from './history';
import { decodeWordFromCandidates } from './lexicon';
import type { StrokePoint } from './prediction';

export type BeautifyStrength = 'weak' | 'medium' | 'strong';
export type NibProfile = 'gel' | 'fountain';

export interface StrokeSemanticHint {
  id: StrokeId;
  glyph: string | null;
  role: GlyphRole;
  oversizedOrMisplaced: boolean;
  targetHeightRatio: number | null;
}

interface StrengthProfile {
  maxTiltDeg: number;
  deskewGain: number;
  slantGain: number;
  baselineGain: number;
  outlierGain: number;
  allowSynth: boolean;
  idealizeOvalGain: number;
  taubinPasses: number;
  rdpEpsFactor: number;
  subdiv: number;
  nibContrast: number;
  taperTips: number;
  forceMildItalic: boolean;
}

function profileFor(strength: BeautifyStrength): StrengthProfile {
  switch (strength) {
    case 'weak':
      return {
        maxTiltDeg: 12.0,
        deskewGain: 0.38,
        slantGain: 0.28,
        baselineGain: 0.22,
        outlierGain: 0.58,
        allowSynth: false,
        idealizeOvalGain: 0.18,
        taubinPasses: 2,
        rdpEpsFactor: 0.011,
        subdiv: 8,
        nibContrast: 0.28,
        taperTips: 0.2,
        forceMildItalic: false,
      };
    case 'medium':
      return {
        maxTiltDeg: 16.0,
        deskewGain: 0.72,
        slantGain: 0.58,
        baselineGain: 0.45,
        outlierGain: 0.85,
        allowSynth: false,
        idealizeOvalGain: 0.42,
        taubinPasses: 3,
        rdpEpsFactor: 0.014,
        subdiv: 10,
        nibContrast: 0.52,
        taperTips: 0.42,
        forceMildItalic: false,
      };
    case 'strong':
      return {
        maxTiltDeg: 22.0,
        deskewGain: 0.95,
        slantGain: 0.85,
        baselineGain: 0.7,
        outlierGain: 0.98,
        allowSynth: true,
        idealizeOvalGain: 0.75,
        taubinPasses: 4,
        rdpEpsFactor: 0.017,
        subdiv: 12,
        nibContrast: 0.72,
        taperTips: 0.62,
        forceMildItalic: true,
      };
  }
}

type StrokeTag = 'body' | 'diacritic' | 'operator' | 'diagram';

function strokeBounds(pts: StrokePoint[]): [number, number, number, number] {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
  }
  return Number.isFinite(minX) && Number.isFinite(minY) ? [minX, minY, maxX, maxY] : [0, 0, 0, 0];
}

function polylineLen(pts: StrokePoint[]): number {
  let sum = 0;
  for (let i = 1; i < pts.length; i++) {
    sum += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  }
  return sum;
}

function perpendicularDistance(p: StrokePoint, a: StrokePoint, b: StrokePoint): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-9) return Math.hypot(p.x - a.x, p.y - a.y);
  return Math.abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

function medianOf(vals: number[]): number | null {
  if (vals.length === 0) return null;
  const s = [...vals].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function dedupPoints(pts: StrokePoint[], minStep: number): StrokePoint[] {
  const out: StrokePoint[] = [];
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    const safeP: StrokePoint = {
      x: p.x,
      y: p.y,
      pressure: Number.isFinite(p.pressure) ? Math.min(1.0, Math.max(0.05, p.pressure)) : 0.5,
      t_s: Number.isFinite(p.t_s) ? p.t_s : 0.0,
    };
    if (out.length > 0) {
      const prev = out[out.length - 1];
      const isLast = i + 1 === pts.length;
      if (Math.hypot(safeP.x - prev.x, safeP.y - prev.y) < minStep && !isLast) continue;
    }
    out.push(safeP);
  }
  return out;
}

function classifyStrokeTag(pts: StrokePoint[], xH: number, hint?: StrokeSemanticHint): StrokeTag {
  if (hint) {
    if (hint.role === 'diagram') return 'diagram';
    if (hint.role === 'accent_dot') return 'diacritic';
    if (hint.role === 'operator') return 'operator';
  }
  if (pts.length < 2) return 'diacritic';
  const [x0, y0, x1, y1] = strokeBounds(pts);
  const w = Math.max(0, x1 - x0);
  const h = Math.max(0, y1 - y0);
  const diag = Math.hypot(w, h);
  const plen = polylineLen(pts);
  const chord = Math.hypot(pts[pts.length - 1].x - pts[0].x, pts[pts.length - 1].y - pts[0].y);

  if (h <= xH * 0.45 && w <= xH * 0.8 && diag <= xH * 0.9) return 'diacritic';
  if (w >= Math.max(12, xH * 0.65) && h <= Math.max(10, xH * 0.3) && plen <= chord * 1.12) return 'operator';
  if (
    (w >= Math.max(85, xH * 3.2) && h <= Math.max(14, xH * 0.42)) ||
    (h >= Math.max(85, xH * 3.2) && w <= Math.max(14, xH * 0.42))
  ) {
    return 'diagram';
  }
  if (w >= Math.max(70, xH * 2.6) && h >= Math.max(50, xH * 1.9)) {
    const perimRatio = plen / Math.max(1e-4, 2 * (w + h));
    if (chord / Math.max(1e-4, diag) <= 0.38 && perimRatio <= 1.65) return 'diagram';
  }
  return 'body';
}

function computeClusterPivot(
  work: Array<[StrokeId, StrokePoint[]]>,
  tags: StrokeTag[],
): [number, number] {
  let sx = 0;
  let sy = 0;
  let count = 0;
  for (let i = 0; i < work.length; i++) {
    if (tags[i] === 'diagram') continue;
    for (const p of work[i][1]) {
      sx += p.x;
      sy += p.y;
      count++;
    }
  }
  return count === 0 ? [0, 0] : [sx / count, sy / count];
}

function estimateClusterXHeight(
  work: Array<[StrokeId, StrokePoint[]]>,
  hintMap: Map<StrokeId, StrokeSemanticHint>,
  referenceXHeight: number | null,
): number {
  const heights: number[] = [];
  for (const [id, pts] of work) {
    if (pts.length < 2) continue;
    const hnt = hintMap.get(id);
    if (hnt && (hnt.role === 'diagram' || hnt.role === 'accent_dot' || hnt.role === 'operator')) continue;
    const [x0, y0, x1, y1] = strokeBounds(pts);
    const w = Math.max(0, x1 - x0);
    const h = Math.max(0, y1 - y0);
    if (h < 6 && w < 8) continue;
    if (h < 5 || (w > Math.max(85, h * 4.5) && h < 14)) continue;
    if (w > 180 && h > 90) continue;
    const adjusted =
      hnt && (hnt.role === 'ascender' || hnt.role === 'descender' || hnt.role === 'cap')
        ? h / 1.52
        : h;
    heights.push(adjusted);
  }
  heights.sort((a, b) => a - b);

  const validRef =
    referenceXHeight !== null && Number.isFinite(referenceXHeight) && referenceXHeight >= 10 && referenceXHeight <= 120
      ? referenceXHeight
      : null;
  if (heights.length === 0) return validRef ?? 24.0;
  const q40Idx = Math.round((heights.length - 1) * 0.4);
  const q40 = heights[q40Idx];
  const q50 = heights[Math.floor(heights.length / 2)];
  let est = Math.min(120, Math.max(10, 0.65 * q40 + 0.35 * q50));
  if (validRef !== null && validRef >= 0.45 * est && validRef <= 2.2 * est) {
    est = 0.65 * est + 0.35 * validRef;
  }
  return est;
}

function estimateHuberBaselineAngle(
  work: Array<[StrokeId, StrokePoint[]]>,
  tags: StrokeTag[],
  hintMap: Map<StrokeId, StrokeSemanticHint>,
  xH: number,
  maxTiltDeg: number,
): number {
  const anchors: Array<[number, number]> = [];
  for (let i = 0; i < work.length; i++) {
    const [id, pts] = work[i];
    if (tags[i] !== 'body' || pts.length < 2) continue;
    if (hintMap.get(id)?.role === 'descender') continue;
    const [x0, , x1, y1] = strokeBounds(pts);
    anchors.push([0.5 * (x0 + x1), y1]);
  }
  if (anchors.length < 3) return 0.0;
  const minX = Math.min(...anchors.map((a) => a[0]));
  const maxX = Math.max(...anchors.map((a) => a[0]));
  if (maxX - minX < xH * 1.8) return 0.0;

  const delta = Math.max(3.0, 0.18 * xH);
  const weights = new Array<number>(anchors.length).fill(1.0);
  let slope = 0.0;

  for (let iter = 0; iter < 6; iter++) {
    let wSum = 0;
    let mx = 0;
    let my = 0;
    for (let i = 0; i < anchors.length; i++) {
      wSum += weights[i];
      mx += anchors[i][0] * weights[i];
      my += anchors[i][1] * weights[i];
    }
    if (wSum < 1e-6) return 0.0;
    mx /= wSum;
    my /= wSum;
    let num = 0;
    let den = 0;
    for (let i = 0; i < anchors.length; i++) {
      const dx = anchors[i][0] - mx;
      num += weights[i] * dx * (anchors[i][1] - my);
      den += weights[i] * dx * dx;
    }
    if (den < 1e-4) return 0.0;
    slope = num / den;
    const intercept = my - slope * mx;
    for (let i = 0; i < anchors.length; i++) {
      const r = Math.abs(anchors[i][1] - (slope * anchors[i][0] + intercept));
      weights[i] = r <= delta ? 1.0 : delta / r;
    }
  }

  const maxRad = (maxTiltDeg * Math.PI) / 180;
  return Math.min(maxRad, Math.max(-maxRad, Math.atan(slope)));
}

function estimateBaselineY(
  work: Array<[StrokeId, StrokePoint[]]>,
  tags: StrokeTag[],
  hintMap: Map<StrokeId, StrokeSemanticHint>,
  xH: number,
): number {
  const bottoms: number[] = [];
  for (let i = 0; i < work.length; i++) {
    const [id, pts] = work[i];
    if (tags[i] !== 'body' || pts.length < 2) continue;
    if (hintMap.get(id)?.role === 'descender') continue;
    const [, , , y1] = strokeBounds(pts);
    bottoms.push(y1);
  }
  if (bottoms.length === 0) return 0.0;
  bottoms.sort((a, b) => a - b);
  const roughMed = bottoms[Math.floor(bottoms.length / 2)];
  const trimmed = bottoms.filter((y) => Math.abs(y - roughMed) <= xH * 0.45);
  return medianOf(trimmed) ?? roughMed;
}

function estimateDominantSlantDeg(
  work: Array<[StrokeId, StrokePoint[]]>,
  tags: StrokeTag[],
  xH: number,
): number | null {
  const BINS = 65;
  const hist = new Float64Array(BINS);
  let totalW = 0.0;

  for (let i = 0; i < work.length; i++) {
    if (tags[i] !== 'body' || work[i][1].length < 2) continue;
    const pts = work[i][1];
    for (let j = 0; j < pts.length - 1; j++) {
      let dx = pts[j + 1].x - pts[j].x;
      let dy = pts[j + 1].y - pts[j].y;
      const len = Math.hypot(dx, dy);
      if (len < Math.max(2.0, xH * 0.14)) continue;
      if (dy < 0) {
        dx = -dx;
        dy = -dy;
      }
      if (dy <= 0.45 * Math.abs(dx)) continue;
      const deg = (Math.atan2(-dx, dy) * 180) / Math.PI;
      if (deg >= -32 && deg <= 32) {
        totalW += len;
        for (let b = 0; b < BINS; b++) {
          const d = b - 32 - deg;
          if (Math.abs(d) <= 8) {
            hist[b] += len * Math.exp(-0.5 * Math.pow(d / 2.5, 2));
          }
        }
      }
    }
  }

  if (totalW < xH * 1.4) return null;
  let peakIdx = 0;
  let peakVal = -1;
  let histSum = 0;
  for (let b = 0; b < BINS; b++) {
    histSum += hist[b];
    if (hist[b] > peakVal) {
      peakVal = hist[b];
      peakIdx = b;
    }
  }
  if (histSum <= 1e-6 || peakVal / histSum < 0.045) return null;
  return peakIdx - 32;
}

function tryHighConfidenceSynthesis(
  pts: StrokePoint[],
  hint: StrokeSemanticHint | undefined,
  xH: number,
  baselineY: number,
): StrokePoint[] | null {
  const [x0, y0, x1, y1] = strokeBounds(pts);
  const w = Math.max(0, x1 - x0);
  const h = Math.max(0, y1 - y0);
  if (w > xH * 2.2 || h < xH * 0.35 || polylineLen(pts) > xH * 6.5) return null;

  let targetCh: string | null = null;
  if (hint?.glyph) {
    targetCh = normalizeGlyphChar(hint.glyph);
  } else {
    const cands = classifyStrokeCandidates(pts, xH, baselineY);
    const best = pickAcceptedGuess(cands);
    if (!best || best.score > 0.155 || best.nnProb < 0.72) return null;
    targetCh = best.glyph;
  }
  if (!targetCh || !hasGlyphTemplate(targetCh)) return null;
  const slotCx = 0.5 * (x0 + x1);
  const t0 = pts[0]?.t_s ?? 0;
  const strokes = instantiateGlyphStrokes(targetCh, slotCx, baselineY, xH, 1, t0);
  return strokes && strokes.length > 0 ? strokes[strokes.length - 1] : null;
}

function decodeTranscriptReadonly(
  work: Array<[StrokeId, StrokePoint[]]>,
  tags: StrokeTag[],
  xH: number,
  baselineY: number,
): string {
  const bodies: Array<[number, StrokePoint[]]> = [];
  for (let i = 0; i < work.length; i++) {
    const pts = work[i][1];
    if (tags[i] !== 'body' || pts.length < 2) continue;
    const [x0, , x1] = strokeBounds(pts);
    bodies.push([0.5 * (x0 + x1), pts]);
  }
  if (bodies.length === 0) return '';
  bodies.sort((a, b) => a[0] - b[0]);

  const slotCands: OfflineGlyphGuess[][] = [];
  const rawBest: string[] = [];
  for (const [, pts] of bodies) {
    const cands = classifyStrokeCandidates(pts, xH, baselineY);
    const best = pickAcceptedGuess(cands);
    if (best) {
      rawBest.push(best.glyph);
      slotCands.push(cands);
    }
  }
  if (rawBest.length === 0) return '';
  return decodeWordFromCandidates(slotCands, rawBest).join('');
}

export function estimateReferenceXHeight(
  strokes: Array<[StrokePoint[], StrokeSemanticHint | null]>,
): number | null {
  const candidates: Array<[number, number, GlyphRole | null]> = [];
  const wideNormalHeights: number[] = [];
  let maxRawH = 0;

  for (const [pts, hint] of strokes) {
    if (pts.length < 2) continue;
    const [bx0, by0, bx1, by1] = strokeBounds(pts);
    const w = Math.max(0, bx1 - bx0);
    const h = Math.max(0, by1 - by0);
    if (h < 10) continue;
    maxRawH = Math.max(maxRawH, h);
    const role = hint?.role ?? null;
    if (role === 'diagram' || role === 'accent_dot' || role === 'operator') continue;
    const aspect = w / Math.max(1, h);
    if (role === null && aspect > 3.2) continue;
    candidates.push([h, aspect, role]);
    if (role === 'x_height' || (role === null && aspect >= 0.28 && h >= 12)) {
      wideNormalHeights.push(h);
    }
  }

  const wideMedian = wideNormalHeights.length >= 2 ? medianOf(wideNormalHeights) : null;
  const minAcceptedH = maxRawH >= 24 ? Math.max(14, maxRawH * 0.25) : 10;

  const normalized: number[] = [];
  for (const [h, aspect, role] of candidates) {
    if (role !== 'x_height' && h < minAcceptedH) continue;
    if (role === 'ascender' || role === 'descender' || role === 'cap') {
      normalized.push(wideMedian !== null && h < wideMedian * 1.15 ? h : h / 1.52);
    } else if (role === null && aspect < 0.28) {
      normalized.push(wideMedian === null || h > wideMedian * 1.24 ? h / 1.48 : h);
    } else {
      normalized.push(h);
    }
  }
  if (normalized.length < 3) return null;
  normalized.sort((a, b) => a - b);
  const q40Idx = Math.round((normalized.length - 1) * 0.4);
  const est = 0.6 * normalized[q40Idx] + 0.4 * normalized[Math.floor(normalized.length / 2)];
  return Math.max(16, est);
}

function tryStraightenHorizontal(pts: StrokePoint[], gain: number): StrokePoint[] | null {
  if (gain <= 0.05 || pts.length < 2) return null;
  const a = pts[0];
  const b = pts[pts.length - 1];
  const chord = Math.hypot(b.x - a.x, b.y - a.y);
  if (chord < 10) return null;
  const arc = polylineLen(pts);
  let maxD = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    maxD = Math.max(maxD, perpendicularDistance(pts[i], a, b));
  }
  if (arc / chord > 1.08 || maxD > chord * 0.08) return null;
  const angle = Math.atan2(b.y - a.y, b.x - a.x);
  const snapThresh = (10 * Math.PI) / 180;
  if (Math.abs(angle) > snapThresh && Math.abs(Math.abs(angle) - Math.PI) > snapThresh) return null;

  const midY = 0.5 * (a.y + b.y);
  const out: StrokePoint[] = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    const srcIdx = Math.min(pts.length - 1, Math.round((pts.length - 1) * t));
    const src = pts[srcIdx];
    out.push({
      x: src.x * (1 - gain) + (a.x + (b.x - a.x) * t) * gain,
      y: src.y * (1 - gain) + midY * gain,
      pressure: src.pressure,
      t_s: a.t_s + (b.t_s - a.t_s) * t,
    });
  }
  return out;
}

function tryIdealizeOval(pts: StrokePoint[], gain: number): StrokePoint[] | null {
  if (gain <= 0.05 || pts.length < 6) return null;
  const [minX, minY, maxX, maxY] = strokeBounds(pts);
  const w = maxX - minX;
  const h = maxY - minY;
  const diag = Math.hypot(w, h);
  if (w < 8 || h < 8) return null;
  const startEnd = Math.hypot(pts[pts.length - 1].x - pts[0].x, pts[pts.length - 1].y - pts[0].y);
  if (startEnd > diag * 0.34) return null;
  const plen = polylineLen(pts);
  if (plen / Math.max(1e-4, 2 * (w + h)) > 1.55) return null;

  const ox = 0.5 * (minX + maxX);
  const oy = 0.5 * (minY + maxY);
  let totalAngle = 0;
  let prevTheta = Math.atan2(pts[0].y - oy, pts[0].x - ox);
  for (let i = 1; i < pts.length; i++) {
    const theta = Math.atan2(pts[i].y - oy, pts[i].x - ox);
    let d = theta - prevTheta;
    while (d > Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    totalAngle += d;
    prevTheta = theta;
  }
  if (Math.abs(totalAngle) < 4.3) return null;

  const rx = Math.max(4, w * 0.5);
  const ry = Math.max(4, h * 0.5);
  const shear = -Math.tan((6 * Math.PI) / 180) * gain;

  const out: StrokePoint[] = pts.map((p) => {
    const theta = Math.atan2(p.y - oy, p.x - ox);
    const ey = ry * Math.sin(theta);
    const ex = rx * Math.cos(theta) + ey * shear;
    return {
      x: p.x * (1 - gain) + (ox + ex) * gain,
      y: p.y * (1 - gain) + (oy + ey) * gain,
      pressure: p.pressure,
      t_s: p.t_s,
    };
  });

  const first = out[0];
  const last = out[out.length - 1];
  last.x = last.x * (1 - gain) + first.x * gain;
  last.y = last.y * (1 - gain) + first.y * gain;
  return out;
}

function detectCorners(pts: StrokePoint[], cosThresh: number): boolean[] {
  const n = pts.length;
  const corners = new Array<boolean>(n).fill(false);
  if (n === 0) return corners;
  corners[0] = true;
  corners[n - 1] = true;
  for (let i = 1; i < n - 1; i++) {
    const ax = pts[i].x - pts[i - 1].x;
    const ay = pts[i].y - pts[i - 1].y;
    const bx = pts[i + 1].x - pts[i].x;
    const by = pts[i + 1].y - pts[i].y;
    const al = Math.hypot(ax, ay);
    const bl = Math.hypot(bx, by);
    if (al > 1e-4 && bl > 1e-4) {
      const cosT = Math.min(1, Math.max(-1, (ax * bx + ay * by) / (al * bl)));
      if (cosT < cosThresh) corners[i] = true;
    }
  }
  return corners;
}

function taubinSmoothPreserveCorners(pts: StrokePoint[], passes: number): StrokePoint[] {
  if (pts.length <= 3 || passes === 0) return pts.map((p) => ({ ...p }));
  const corners = detectCorners(pts, 0.74);
  let curr = pts.map((p) => ({ ...p }));

  const applyStep = (src: StrokePoint[], factor: number): StrokePoint[] => {
    const next = src.map((p) => ({ ...p }));
    for (let i = 1; i < src.length - 1; i++) {
      if (corners[i]) continue;
      const avgX = 0.5 * (src[i - 1].x + src[i + 1].x);
      const avgY = 0.5 * (src[i - 1].y + src[i + 1].y);
      const avgP = 0.5 * (src[i - 1].pressure + src[i + 1].pressure);
      next[i].x = src[i].x + factor * (avgX - src[i].x);
      next[i].y = src[i].y + factor * (avgY - src[i].y);
      next[i].pressure = Math.min(1.0, Math.max(0.05, src[i].pressure + factor * (avgP - src[i].pressure)));
    }
    return next;
  };

  for (let p = 0; p < passes; p++) {
    const shrunk = applyStep(curr, 0.45);
    curr = applyStep(shrunk, -0.47);
  }
  return curr;
}

function rdpSimplify(points: StrokePoint[], epsilon: number): StrokePoint[] {
  if (points.length <= 2) return points.slice();
  const first = points[0];
  const last = points[points.length - 1];
  let maxDist = 0;
  let index = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const d = perpendicularDistance(points[i], first, last);
    if (d > maxDist) {
      maxDist = d;
      index = i;
    }
  }
  if (maxDist > epsilon) {
    const left = rdpSimplify(points.slice(0, index + 1), epsilon);
    const right = rdpSimplify(points.slice(index), epsilon);
    left.pop();
    return left.concat(right);
  }
  return [first, last];
}

function rdpSimplifyPreservingCorners(points: StrokePoint[], epsilon: number): StrokePoint[] {
  if (points.length <= 3) return points.slice();
  const corners = detectCorners(points, 0.68);
  const out: StrokePoint[] = [];
  let start = 0;
  for (let i = 1; i < points.length; i++) {
    if (corners[i]) {
      const seg = rdpSimplify(points.slice(start, i + 1), epsilon);
      if (out.length > 0) seg.shift();
      out.push(...seg);
      start = i;
    }
  }
  return out;
}

function centripetalCubicHandles(
  p0: [number, number],
  p1: [number, number],
  p2: [number, number],
  p3: [number, number],
): [[number, number], [number, number]] {
  const dPow = (a: [number, number], b: [number, number]) =>
    Math.sqrt(Math.max(1e-4, Math.hypot(b[0] - a[0], b[1] - a[1])));
  const d1 = dPow(p0, p1);
  const d2 = dPow(p1, p2);
  const d3 = dPow(p2, p3);
  const d1Sq = d1 * d1;
  const d2Sq = d2 * d2;
  const d3Sq = d3 * d3;
  const den1 = Math.max(1e-6, 3.0 * d1 * (d1 + d2));
  const den2 = Math.max(1e-6, 3.0 * d3 * (d3 + d2));
  return [
    [
      (d1Sq * p2[0] - d2Sq * p0[0] + (2 * d1Sq + 3 * d1 * d2 + d2Sq) * p1[0]) / den1,
      (d1Sq * p2[1] - d2Sq * p0[1] + (2 * d1Sq + 3 * d1 * d2 + d2Sq) * p1[1]) / den1,
    ],
    [
      (d3Sq * p1[0] - d2Sq * p3[0] + (2 * d3Sq + 3 * d3 * d2 + d2Sq) * p2[0]) / den2,
      (d3Sq * p1[1] - d2Sq * p3[1] + (2 * d3Sq + 3 * d3 * d2 + d2Sq) * p2[1]) / den2,
    ],
  ];
}

function applyTipTaper(out: StrokePoint[], taperTips: number): void {
  const total = out.length;
  if (taperTips <= 0.05 || total < 8) return;
  const ramp = Math.max(2, Math.floor(total / 7));
  for (let idx = 0; idx < total; idx++) {
    if (idx < ramp) {
      const f = idx / ramp;
      const mul = 1.0 - taperTips * 0.5 * (1.0 - f);
      out[idx].pressure = Math.max(0.16, out[idx].pressure * mul);
    } else if (idx >= total - ramp) {
      const f = (total - 1 - idx) / ramp;
      const mul = 1.0 - taperTips * 0.55 * (1.0 - f);
      out[idx].pressure = Math.max(0.16, out[idx].pressure * mul);
    }
  }
}

function applyNibProfile(
  pts: StrokePoint[],
  nibProfile: NibProfile,
  nibContrast: number,
  taperTips: number,
): StrokePoint[] {
  if (pts.length < 2) return pts.map((p) => ({ ...p }));
  const nibAngle = (35 * Math.PI) / 180;
  const nibNx = Math.cos(nibAngle);
  const nibNy = Math.sin(nibAngle);
  const effContrast =
    nibProfile === 'gel' ? Math.min(0.22, Math.max(0, nibContrast * 0.18)) : Math.min(0.9, Math.max(0, nibContrast));
  const effTaper =
    nibProfile === 'gel' ? Math.min(0.2, Math.max(0, taperTips * 0.25)) : Math.min(0.85, Math.max(0, taperTips));

  const out = pts.map((p) => ({ ...p }));
  const n = out.length;
  for (let i = 0; i < n; i++) {
    const a = out[Math.max(0, i - 1)];
    const b = out[Math.min(n - 1, i + 1)];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.max(1e-5, Math.hypot(dx, dy));
    const tx = dx / len;
    const ty = dy / len;
    if (nibProfile === 'gel') {
      const target = 0.56 + 0.1 * ty;
      out[i].pressure = Math.min(0.95, Math.max(0.22, out[i].pressure * (1 - effContrast) + target * effContrast));
    } else {
      const cross = Math.abs(tx * nibNy - ty * nibNx);
      const target = Math.min(1.0, Math.max(0.2, 0.48 + 0.36 * cross + 0.28 * ty));
      out[i].pressure = Math.min(1.0, Math.max(0.18, out[i].pressure * (1 - effContrast) + target * effContrast));
    }
  }
  applyTipTaper(out, effTaper);
  return out;
}

function reconstructWithNib(
  pts: StrokePoint[],
  subdiv: number,
  nibProfile: NibProfile,
  nibContrast: number,
  taperTips: number,
): StrokePoint[] {
  if (pts.length < 2) return pts.map((p) => ({ ...p }));
  if (pts.length === 2) {
    const [a, b] = pts;
    const lin = [0, 0.25, 0.5, 0.75, 1].map((t) => ({
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
      pressure: a.pressure + (b.pressure - a.pressure) * t,
      t_s: a.t_s + (b.t_s - a.t_s) * t,
    }));
    return applyNibProfile(lin, nibProfile, nibContrast, taperTips);
  }

  const n = pts.length;
  const corners = detectCorners(pts, 0.72);
  const steps = Math.max(4, subdiv);
  const nibAngle = (35 * Math.PI) / 180;
  const nibNx = Math.cos(nibAngle);
  const nibNy = Math.sin(nibAngle);
  const effContrast =
    nibProfile === 'gel' ? Math.min(0.22, Math.max(0, nibContrast * 0.18)) : Math.min(0.9, Math.max(0, nibContrast));
  const effTaper =
    nibProfile === 'gel' ? Math.min(0.2, Math.max(0, taperTips * 0.25)) : Math.min(0.85, Math.max(0, taperTips));

  const out: StrokePoint[] = [];
  for (let i = 0; i < n - 1; i++) {
    const p1S = pts[i];
    const p2S = pts[i + 1];
    const p1: [number, number] = [p1S.x, p1S.y];
    const p2: [number, number] = [p2S.x, p2S.y];
    const p0: [number, number] =
      i === 0 || corners[i] ? [2 * p1[0] - p2[0], 2 * p1[1] - p2[1]] : [pts[i - 1].x, pts[i - 1].y];
    const p3: [number, number] =
      i + 1 === n - 1 || corners[i + 1]
        ? [2 * p2[0] - p1[0], 2 * p2[1] - p1[1]]
        : [pts[i + 2].x, pts[i + 2].y];

    const [c1, c2] = centripetalCubicHandles(p0, p1, p2, p3);
    const startS = i === 0 ? 0 : 1;
    for (let s = startS; s <= steps; s++) {
      const t = s / steps;
      const mt = 1 - t;
      const x = mt * mt * mt * p1[0] + 3 * mt * mt * t * c1[0] + 3 * mt * t * t * c2[0] + t * t * t * p2[0];
      const y = mt * mt * mt * p1[1] + 3 * mt * mt * t * c1[1] + 3 * mt * t * t * c2[1] + t * t * t * p2[1];
      const dx = 3 * mt * mt * (c1[0] - p1[0]) + 6 * mt * t * (c2[0] - c1[0]) + 3 * t * t * (p2[0] - c2[0]);
      const dy = 3 * mt * mt * (c1[1] - p1[1]) + 6 * mt * t * (c2[1] - c1[1]) + 3 * t * t * (p2[1] - c2[1]);
      const tLen = Math.max(1e-5, Math.hypot(dx, dy));
      const tx = dx / tLen;
      const ty = dy / tLen;
      const baseP = p1S.pressure * mt + p2S.pressure * t;
      let modulated: number;
      if (nibProfile === 'gel') {
        const subtle = 0.56 + 0.14 * ty;
        modulated = Math.min(0.95, Math.max(0.22, baseP * (1 - effContrast) + subtle * effContrast));
      } else {
        const cross = Math.abs(tx * nibNy - ty * nibNx);
        const nibTarget = Math.min(1.0, Math.max(0.2, 0.48 + 0.36 * cross + 0.28 * ty));
        modulated = Math.min(1.0, Math.max(0.18, baseP * (1 - effContrast) + nibTarget * effContrast));
      }
      out.push({ x, y, pressure: modulated, t_s: p1S.t_s + (p2S.t_s - p1S.t_s) * t });
    }
  }
  applyTipTaper(out, effTaper);
  return out;
}

export function beautifyClusterWithOptions(
  strokes: Array<[StrokeId, StrokePoint[]]>,
  strength: BeautifyStrength,
  nibProfile: NibProfile,
  hints: StrokeSemanticHint[],
  referenceXHeight: number | null,
  collectRecognized: boolean,
): { updates: Array<[StrokeId, StrokePoint[]]>; recognized: string } {
  if (strokes.length === 0) return { updates: [], recognized: '' };

  const prof = profileFor(strength);
  const hintMap = new Map<StrokeId, StrokeSemanticHint>();
  for (const h of hints) hintMap.set(h.id, h);

  const work: Array<[StrokeId, StrokePoint[]]> = strokes.map(([id, pts]) => [
    id,
    dedupPoints(pts, 0.12),
  ]);
  if (work.filter(([, pts]) => pts.length >= 2).length === 0) {
    return { updates: work, recognized: '' };
  }

  const xH = estimateClusterXHeight(work, hintMap, referenceXHeight);
  const tags = work.map(([id, pts]) => classifyStrokeTag(pts, xH, hintMap.get(id)));
  const [pivotX, pivotY] = computeClusterPivot(work, tags);

  const tiltRad = estimateHuberBaselineAngle(work, tags, hintMap, xH, prof.maxTiltDeg);
  if (Math.abs(tiltRad) > 0.004 && prof.deskewGain > 0.02) {
    const rot = -tiltRad * prof.deskewGain;
    const sinR = Math.sin(rot);
    const cosR = Math.cos(rot);
    for (let i = 0; i < work.length; i++) {
      if (tags[i] === 'diagram') continue;
      for (const p of work[i][1]) {
        const dx = p.x - pivotX;
        const dy = p.y - pivotY;
        p.x = pivotX + dx * cosR - dy * sinR;
        p.y = pivotY + dx * sinR + dy * cosR;
      }
    }
  }

  const baselineY = estimateBaselineY(work, tags, hintMap, xH);
  const domLean = estimateDominantSlantDeg(work, tags, xH);
  if (domLean !== null) {
    const targetDeg = prof.forceMildItalic ? 6.0 : Math.min(9.0, Math.max(-2.0, domLean));
    const deltaDeg = Math.min(18.0, Math.max(-18.0, targetDeg - domLean));
    const shear = Math.tan(((deltaDeg * prof.slantGain) * Math.PI) / 180);
    if (Math.abs(shear) > 0.005) {
      for (let i = 0; i < work.length; i++) {
        if (tags[i] === 'diagram') continue;
        for (const p of work[i][1]) {
          p.x -= (p.y - baselineY) * shear;
        }
      }
    }
  }

  for (let i = 0; i < work.length; i++) {
    const [id, pts] = work[i];
    if (pts.length < 2 || tags[i] === 'diagram' || tags[i] === 'diacritic' || tags[i] === 'operator') continue;
    const hint = hintMap.get(id);
    const [bx0, by0, bx1, by1] = strokeBounds(pts);
    const h = Math.max(1.0, by1 - by0);
    const cx = 0.5 * (bx0 + bx1);
    const role = hint?.role;

    let targetHOpt: number | null = null;
    if (hint && hint.targetHeightRatio !== null && Number.isFinite(hint.targetHeightRatio) && hint.targetHeightRatio > 0.1) {
      targetHOpt = Math.min(xH * 3.0, Math.max(8.0, hint.targetHeightRatio * xH));
    } else if (hint?.oversizedOrMisplaced) {
      targetHOpt = role === 'ascender' || role === 'descender' || role === 'cap' ? xH * 1.52 : xH;
    } else if (!role && h > xH * 1.85) {
      targetHOpt = xH;
    }

    let scale = 1.0;
    if (targetHOpt !== null) {
      const ratio = Math.min(1.8, Math.max(0.22, targetHOpt / h));
      scale = 1.0 + (ratio - 1.0) * prof.outlierGain;
    }

    const looksDescender = role === 'descender' || (!role && by1 - baselineY > xH * 0.22);
    const yShift = !looksDescender && Math.abs(by1 - baselineY) <= xH * 0.55 ? (baselineY - by1) * prof.baselineGain : 0;

    if (Math.abs(scale - 1.0) > 0.015 || Math.abs(yShift) > 0.4) {
      const anchorY = by1 + yShift;
      for (const p of pts) {
        p.x = cx + (p.x - cx) * scale;
        p.y = anchorY + (p.y + yShift - anchorY) * scale;
      }
    }
  }

  const recognized = collectRecognized ? decodeTranscriptReadonly(work, tags, xH, baselineY) : '';
  const rdpEps = Math.min(0.75, Math.max(0.22, xH * prof.rdpEpsFactor));
  const updates: Array<[StrokeId, StrokePoint[]]> = [];

  for (let i = 0; i < work.length; i++) {
    const [id, pts] = work[i];
    const tag = tags[i];
    if (pts.length < 2 || tag === 'diagram') {
      updates.push([id, pts]);
      continue;
    }
    if (tag === 'diacritic') {
      updates.push([id, pts.length >= 4 ? taubinSmoothPreserveCorners(pts, 1) : pts]);
      continue;
    }
    if (tag === 'operator') {
      const processed = tryStraightenHorizontal(pts, prof.deskewGain) ?? pts;
      updates.push([id, applyNibProfile(processed, nibProfile, prof.nibContrast * 0.45, prof.taperTips * 0.35)]);
      continue;
    }
    if (prof.allowSynth) {
      const synth = tryHighConfidenceSynthesis(pts, hintMap.get(id), xH, baselineY);
      if (synth) {
        updates.push([id, applyNibProfile(synth, nibProfile, prof.nibContrast, prof.taperTips)]);
        continue;
      }
    }
    const shaped = tryIdealizeOval(pts, prof.idealizeOvalGain) ?? pts;
    const faired = taubinSmoothPreserveCorners(shaped, prof.taubinPasses);
    const simplified = rdpSimplifyPreservingCorners(faired, rdpEps);
    const rebuilt = reconstructWithNib(simplified, prof.subdiv, nibProfile, prof.nibContrast, prof.taperTips);
    updates.push([id, rebuilt]);
  }

  return { updates, recognized };
}

export function beautifyClusterWithContext(
  strokes: Array<[StrokeId, StrokePoint[]]>,
  strength: BeautifyStrength,
  hints: StrokeSemanticHint[],
  referenceXHeight: number | null,
): Array<[StrokeId, StrokePoint[]]> {
  return beautifyClusterWithOptions(strokes, strength, 'fountain', hints, referenceXHeight, false).updates;
}

export function beautifyClusterWithGlyphs(
  strokes: Array<[StrokeId, StrokePoint[]]>,
  strength: BeautifyStrength,
  hints: StrokeSemanticHint[],
  referenceXHeight: number | null,
): { updates: Array<[StrokeId, StrokePoint[]]>; recognized: string } {
  return beautifyClusterWithOptions(strokes, strength, 'fountain', hints, referenceXHeight, true);
}
