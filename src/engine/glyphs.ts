// Standardized Chancery Italic calligraphic glyph library & offline
// arc-length normalized RMS template stroke recognizer fused with the local Int8 NN.

import { GLYPHS, type GlyphDef, type GlyphPtTuple } from '../data/glyphTemplates';
import { classifyWithLocalNn, NN_CHAR_TABLE } from './localNn';
import type { StrokePoint } from './prediction';

const RESAMPLE_N = 24;
const LOOP_SHIFTS = [0, 4, 8, 12, 16, 20];

const GLYPH_MAP = new Map<string, GlyphDef>();
for (const def of GLYPHS) {
  GLYPH_MAP.set(def.ch, def);
}

export function normalizeGlyphChar(ch: string): string | null {
  if (!ch) return null;
  const c = ch[0];
  if (GLYPH_MAP.has(c)) return c;
  return null;
}

export function hasGlyphTemplate(ch: string): boolean {
  return GLYPH_MAP.has(ch);
}

function getGlyphDef(ch: string): GlyphDef | undefined {
  return GLYPH_MAP.get(ch);
}

function resamplePolylineToCount(src: GlyphPtTuple[], count: number): GlyphPtTuple[] {
  if (src.length === 0) return [];
  if (src.length === 1 || count <= 1) return [src[0]];
  const cum = [0];
  for (let i = 1; i < src.length; i++) {
    cum.push(cum[i - 1] + Math.hypot(src[i][0] - src[i - 1][0], src[i][1] - src[i - 1][1]));
  }
  const total = cum[cum.length - 1];
  if (total < 1e-6) return Array.from({ length: count }, () => src[0]);
  const out: GlyphPtTuple[] = [];
  let ptr = 0;
  for (let k = 0; k < count; k++) {
    const target = (k / (count - 1)) * total;
    while (ptr + 2 < src.length && cum[ptr + 1] < target) ptr++;
    const seg = Math.max(1e-9, cum[ptr + 1] - cum[ptr]);
    const t = Math.min(1, Math.max(0, (target - cum[ptr]) / seg));
    out.push([
      src[ptr][0] + (src[ptr + 1][0] - src[ptr][0]) * t,
      src[ptr][1] + (src[ptr + 1][1] - src[ptr][1]) * t,
      src[ptr][2] + (src[ptr + 1][2] - src[ptr][2]) * t,
    ]);
  }
  return out;
}

export function instantiateGlyphStrokes(
  ch: string,
  slotCenterX: number,
  baselineY: number,
  xHeight: number,
  slotStrokeCount: number,
  tStart: number,
): StrokePoint[][] | null {
  const def = getGlyphDef(ch);
  if (!def || def.strokes.length === 0) return null;
  const scale = Math.max(8, xHeight);

  let assigned: GlyphPtTuple[][];
  if (slotStrokeCount >= 2 && def.multiStrokes && def.multiStrokes.length > 0) {
    assigned = def.multiStrokes;
  } else if (slotStrokeCount === 1) {
    assigned = [def.strokes[0]];
  } else {
    const dense = resamplePolylineToCount(def.strokes[0], Math.max(slotStrokeCount * 4, 8));
    assigned = [];
    for (let i = 0; i < slotStrokeCount; i++) {
      const s = Math.floor((i * (dense.length - 1)) / slotStrokeCount);
      const e = Math.max(s + 1, Math.floor(((i + 1) * (dense.length - 1)) / slotStrokeCount));
      assigned.push(dense.slice(s, e + 1));
    }
  }

  let minX = Infinity;
  let maxX = -Infinity;
  for (const st of assigned) {
    for (const pt of st) {
      if (pt[0] < minX) minX = pt[0];
      if (pt[0] > maxX) maxX = pt[0];
    }
  }
  const midNormX = Number.isFinite(minX) ? 0.5 * (minX + maxX) : def.advance * 0.5;

  return assigned.map((st, sIdx) =>
    st.map((pt, pIdx) => ({
      x: slotCenterX + (pt[0] - midNormX) * scale,
      y: baselineY + pt[1] * scale,
      pressure: pt[2],
      t_s: tStart + sIdx * 0.08 + pIdx * 0.01,
    })),
  );
}

interface ResampledPoint {
  x: number;
  y: number;
  tx: number;
  ty: number;
}

function attachTangents(coords: Array<[number, number]>): ResampledPoint[] {
  const out: ResampledPoint[] = new Array(RESAMPLE_N);
  for (let i = 0; i < RESAMPLE_N; i++) {
    const prev = coords[Math.max(0, i - 1)];
    const next = coords[Math.min(RESAMPLE_N - 1, i + 1)];
    const dx = next[0] - prev[0];
    const dy = next[1] - prev[1];
    const len = Math.hypot(dx, dy);
    out[i] = {
      x: coords[i][0],
      y: coords[i][1],
      tx: len > 1e-5 ? dx / len : 0.0,
      ty: len > 1e-5 ? dy / len : 0.0,
    };
  }
  return out;
}

function reverseResampled(pts: ResampledPoint[]): ResampledPoint[] {
  const rev = new Array<ResampledPoint>(pts.length);
  for (let i = 0; i < pts.length; i++) {
    const p = pts[pts.length - 1 - i];
    rev[i] = { x: p.x, y: p.y, tx: -p.tx, ty: -p.ty };
  }
  return rev;
}

function resampleAspectNormalized(pts: Array<[number, number]>): ResampledPoint[] {
  if (pts.length <= 1) {
    return Array.from({ length: RESAMPLE_N }, () => ({ x: 0.5, y: 0.5, tx: 0.0, ty: 0.0 }));
  }

  let totalLen = 0.0;
  for (let i = 1; i < pts.length; i++) {
    totalLen += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  }
  if (totalLen < 1e-4) {
    return Array.from({ length: RESAMPLE_N }, () => ({ x: 0.5, y: 0.5, tx: 0.0, ty: 0.0 }));
  }

  const sampled: Array<[number, number]> = [pts[0]];
  const step = totalLen / (RESAMPLE_N - 1);
  let accum = 0.0;
  let prev = pts[0];

  for (let i = 1; i < pts.length; i++) {
    const curr = pts[i];
    let segLen = Math.hypot(curr[0] - prev[0], curr[1] - prev[1]);
    while (accum + segLen >= step && sampled.length < RESAMPLE_N) {
      const ratio = (step - accum) / Math.max(1e-6, segLen);
      const nx = prev[0] + ratio * (curr[0] - prev[0]);
      const ny = prev[1] + ratio * (curr[1] - prev[1]);
      sampled.push([nx, ny]);
      prev = [nx, ny];
      segLen = Math.hypot(curr[0] - prev[0], curr[1] - prev[1]);
      accum = 0.0;
    }
    accum += segLen;
    prev = curr;
  }
  const last = pts[pts.length - 1];
  while (sampled.length < RESAMPLE_N) sampled.push(last);

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const [x, y] of sampled) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  const w = Math.max(1.0, maxX - minX);
  const h = Math.max(1.0, maxY - minY);
  const maxDim = Math.max(1.0, w, h);
  const sx = 0.74 * maxDim + 0.26 * w;
  const sy = 0.74 * maxDim + 0.26 * h;
  const midX = 0.5 * (minX + maxX);
  const midY = 0.5 * (minY + maxY);

  const coords: Array<[number, number]> = sampled.slice(0, RESAMPLE_N).map(([x, y]) => [
    0.5 + (x - midX) / sx,
    0.5 + (y - midY) / sy,
  ]);
  return attachTangents(coords);
}

function resampleGlyphTemplate(pts: GlyphPtTuple[]): ResampledPoint[] {
  return resampleAspectNormalized(pts.map((p) => [p[0] * 100.0, p[1] * 100.0]));
}

function dtwDistanceRmsShifted(
  a: ResampledPoint[],
  b: ResampledPoint[],
  band: number,
  shift: number,
  dp: Float64Array,
): number {
  const INF = 1e9;
  dp.fill(INF);

  for (let i = 0; i < RESAMPLE_N; i++) {
    const jStart = Math.max(0, i - band);
    const jEnd = Math.min(RESAMPLE_N - 1, i + band);
    const ai = a[shift === 0 ? i : (i + shift) % RESAMPLE_N];
    const rowOff = i * RESAMPLE_N;
    const prevRowOff = Math.max(0, i - 1) * RESAMPLE_N;
    for (let j = jStart; j <= jEnd; j++) {
      const bj = b[j];
      const dx = ai.x - bj.x;
      const dy = ai.y - bj.y;
      const posD2 = dx * dx + dy * dy;
      const dtx = ai.tx - bj.tx;
      const dty = ai.ty - bj.ty;
      const tanD2 = (dtx * dtx + dty * dty) * 0.095;
      const d2 = posD2 * 0.72 + tanD2 * 0.28;
      if (i === 0 && j === 0) {
        dp[rowOff + j] = d2;
      } else {
        const up = i > 0 ? dp[prevRowOff + j] : INF;
        const left = j > 0 ? dp[rowOff + j - 1] : INF;
        const diag = i > 0 && j > 0 ? dp[prevRowOff + j - 1] : INF;
        dp[rowOff + j] = d2 + Math.min(up, left, diag);
      }
    }
  }
  return Math.sqrt(dp[RESAMPLE_N * RESAMPLE_N - 1] / RESAMPLE_N);
}

function loopInvariantDtw(
  input: ResampledPoint[],
  revInput: ResampledPoint[],
  tpl: ResampledPoint[],
  dp: Float64Array,
): number {
  let best = 1e9;
  for (const s of LOOP_SHIFTS) {
    best = Math.min(best, dtwDistanceRmsShifted(input, tpl, 3, s, dp));
    best = Math.min(best, dtwDistanceRmsShifted(revInput, tpl, 3, s, dp));
    if (best <= 0.055) break;
  }
  return best;
}

function signedTotalAngle(pts: StrokePoint[], ox: number, oy: number): number {
  let total = 0.0;
  let prev = Math.atan2(pts[0].y - oy, pts[0].x - ox);
  for (let i = 1; i < pts.length; i++) {
    const cur = Math.atan2(pts[i].y - oy, pts[i].x - ox);
    let d = cur - prev;
    while (d > Math.PI) d -= Math.PI * 2;
    while (d < -Math.PI) d += Math.PI * 2;
    total += d;
    prev = cur;
  }
  return total;
}

interface TopoCues {
  vTurns: number;
  leftSpineRatio: number;
  topWidthRatio: number;
  botWidthRatio: number;
}

function extractTopologicalCues(
  pts: StrokePoint[],
  normPts: ResampledPoint[],
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): TopoCues {
  const w = Math.max(1.0, maxX - minX);
  const h = Math.max(1.0, maxY - minY);

  let vTurns = 0;
  let lastDySign = 0;
  for (let i = 1; i < RESAMPLE_N; i++) {
    const dy = normPts[i].y - normPts[i - 1].y;
    if (Math.abs(dy) < 0.025) continue;
    const sign = dy > 0.0 ? 1 : -1;
    if (lastDySign !== 0 && sign !== lastDySign) vTurns++;
    lastDySign = sign;
  }

  let leftDownCount = 0;
  let topBandMaxX = -Infinity;
  let botBandMaxX = -Infinity;
  for (const p of pts) {
    if (p.y <= minY + 0.25 * h && p.x > topBandMaxX) topBandMaxX = p.x;
    if (p.y >= maxY - 0.25 * h && p.x > botBandMaxX) botBandMaxX = p.x;
  }
  for (const np of normPts) {
    if (np.x < 0.36 && Math.abs(np.ty) > 0.65) leftDownCount++;
  }
  return {
    vTurns,
    leftSpineRatio: leftDownCount / RESAMPLE_N,
    topWidthRatio: Number.isFinite(topBandMaxX) ? (topBandMaxX - minX) / w : 0.0,
    botWidthRatio: Number.isFinite(botBandMaxX) ? (botBandMaxX - minX) / w : 0.0,
  };
}

type HeightClass = 'x_height' | 'tall' | 'descender' | 'any';

interface EvalOpts {
  reqClosed?: boolean | null;
  loopInvariant?: boolean;
  bidirectional?: boolean;
  heightClass?: HeightClass;
}

export interface OfflineGlyphGuess {
  glyph: string;
  score: number;
  nnProb: number;
}

const CONFUSION_GROUPS = [
  'oO0', 'ce', 'uv', 'nhr', 'il1I', 'lt', 'qg9',
  'pf', 'mwMW', 'ax', 'bd', 'jy', 'szZ', 'CKGOQ',
];
const SYMBOL_DTW_CHARS = ['?', '!', '+', '=', '(', ')', '-', '/', '∫'];

// Precompute lowercase variants once
const LC_VARIANTS: Array<[string, Array<[number, number]>, number, number, EvalOpts]> = [
  ['a', [[62, -92], [28, -96], [12, -52], [26, -2], [60, -16], [64, -96], [66, 0]], 0.4, 1.55, { heightClass: 'x_height' }],
  ['a', [[18, -84], [46, -98], [62, -68], [62, 0], [32, 0], [14, -22], [30, -52], [62, -52]], 0.38, 1.45, { heightClass: 'x_height' }],
  ['a', [[16, -48], [38, -96], [60, -82], [22, -78], [12, -22], [38, 0], [62, -34], [64, -92], [68, 0]], 0.38, 1.48, { heightClass: 'x_height' }],
  ['e', [[10, -24], [44, -64], [56, -92], [26, -98], [12, -50], [28, -2], [64, -14]], 0.35, 1.45, { heightClass: 'x_height' }],
  ['e', [[18, -54], [62, -54], [56, -94], [22, -94], [12, -44], [32, 0], [66, -12]], 0.35, 1.45, { heightClass: 'x_height' }],
  ['s', [[62, -92], [16, -86], [14, -54], [60, -42], [60, -8], [12, 0]], 0.28, 1.35, { reqClosed: false, bidirectional: true, heightClass: 'x_height' }],
  ['r', [[12, -2], [30, -94], [54, -88], [50, -22], [66, -2]], 0.3, 1.35, { reqClosed: false, heightClass: 'x_height' }],
  ['r', [[14, -94], [14, 0], [20, -62], [42, -94], [62, -82]], 0.28, 1.35, { reqClosed: false, heightClass: 'x_height' }],
  ['u', [[14, -94], [16, -16], [42, 0], [64, -24], [66, -94]], 0.35, 1.45, { reqClosed: false, heightClass: 'x_height' }],
  ['u', [[14, -94], [16, -12], [38, 0], [60, -32], [62, -94], [64, 0]], 0.35, 1.45, { reqClosed: false, heightClass: 'x_height' }],
  ['n', [[12, -2], [16, -94], [46, -94], [60, -52], [62, 0]], 0.35, 1.45, { reqClosed: false, heightClass: 'x_height' }],
  ['n', [[14, -94], [14, 0], [24, -68], [46, -96], [62, -64], [64, 0]], 0.35, 1.45, { reqClosed: false, heightClass: 'x_height' }],
  ['m', [[8, 0], [12, -94], [34, -94], [46, 0], [64, -94], [84, -94], [92, 0]], 0.6, 2.3, { reqClosed: false, heightClass: 'x_height' }],
  ['m', [[8, -12], [22, -96], [42, -2], [62, -96], [82, -2], [98, -16]], 0.65, 2.35, { reqClosed: false, heightClass: 'x_height' }],
  ['g', [[62, -86], [28, -96], [12, -54], [32, 0], [62, -26], [64, -92], [58, 44], [24, 46]], 0.32, 1.25, { heightClass: 'descender' }],
  ['y', [[14, -94], [40, -4], [66, -94], [18, 48]], 0.32, 1.25, { reqClosed: false, heightClass: 'descender' }],
  ['l', [[32, -155], [24, -78], [18, -8], [36, 0]], 0.02, 0.55, { reqClosed: false, heightClass: 'tall' }],
  ['b', [[16, -154], [14, 0], [24, -66], [50, -96], [66, -54], [44, 0], [16, -10]], 0.26, 1.15, { heightClass: 'tall' }],
  ['d', [[60, -82], [30, -96], [12, -52], [28, 0], [60, -28], [64, -154], [64, 0]], 0.28, 1.15, { heightClass: 'tall' }],
  ['h', [[14, -154], [14, 0], [24, -68], [48, -96], [64, -60], [66, 0]], 0.26, 1.15, { reqClosed: false, heightClass: 'tall' }],
  ['k', [[16, -154], [16, 0], [22, -52], [58, -92], [24, -50], [62, 0]], 0.26, 1.15, { reqClosed: false, heightClass: 'tall' }],
  ['t', [[28, -148], [24, -22], [38, 0], [58, -10]], 0.16, 0.58, { reqClosed: false, heightClass: 'tall' }],
  ['t', [[36, -152], [34, 0], [50, -40], [10, -86], [66, -88]], 0.26, 0.95, { reqClosed: false, heightClass: 'tall' }],
];

interface CompiledTpl {
  ch: string;
  pts: ResampledPoint[];
  amin: number;
  amax: number;
  opts: EvalOpts;
}

let cachedTemplates: CompiledTpl[] | null = null;

function getTemplates(): CompiledTpl[] {
  if (cachedTemplates) return cachedTemplates;
  const list: CompiledTpl[] = [];

  for (const ch of ['a', 'c', 'e', 'g', 'h', 'm', 'n', 'r', 's', 'u', 'v', 'w', 'z']) {
    const def = getGlyphDef(ch);
    if (!def) continue;
    const isWide = ch === 'm' || ch === 'w';
    list.push({
      ch,
      pts: resampleGlyphTemplate(def.strokes[0]),
      amin: isWide ? 0.55 : 0.28,
      amax: isWide ? 2.25 : 1.55,
      opts: {
        reqClosed: 'acsvwunrz'.includes(ch) ? false : null,
        bidirectional: ch === 'c' || ch === 's',
        heightClass: ch === 'h' ? 'tall' : ch === 'g' ? 'descender' : 'x_height',
      },
    });
  }

  for (const [ch, raw, amin, amax, opts] of LC_VARIANTS) {
    list.push({ ch, pts: resampleAspectNormalized(raw), amin, amax, opts });
  }

  for (const [ch, amin, amax, hc] of [
    ['o', 0.42, 1.55, 'x_height'],
    ['O', 0.44, 1.5, 'tall'],
    ['0', 0.34, 1.15, 'tall'],
  ] as Array<[string, number, number, HeightClass]>) {
    const def = getGlyphDef(ch);
    if (def) {
      list.push({
        ch,
        pts: resampleGlyphTemplate(def.strokes[0]),
        amin,
        amax,
        opts: { reqClosed: true, loopInvariant: true, heightClass: hc },
      });
    }
  }

  for (const [ch, amin, amax, reqClosed, hc] of [
    ['b', 0.28, 1.25, null, 'tall'],
    ['d', 0.3, 1.25, null, 'tall'],
    ['f', 0.14, 0.46, false, 'tall'],
    ['k', 0.28, 1.15, false, 'tall'],
    ['t', 0.22, 0.95, false, 'tall'],
    ['p', 0.28, 1.15, null, 'descender'],
    ['q', 0.28, 1.15, null, 'descender'],
    ['y', 0.3, 1.2, null, 'descender'],
    ['j', 0.1, 0.72, false, 'descender'],
    ['x', 0.45, 1.45, false, 'x_height'],
  ] as Array<[string, number, number, boolean | null, HeightClass]>) {
    const def = getGlyphDef(ch);
    if (def) {
      list.push({
        ch,
        pts: resampleGlyphTemplate(def.strokes[0]),
        amin,
        amax,
        opts: { reqClosed, heightClass: hc },
      });
    }
  }

  for (const cap of 'ABCDEFGHIJKLMNPQRSTUVWXYZ') {
    const def = getGlyphDef(cap);
    if (!def) continue;
    const isNarrow = cap === 'I' || cap === 'J';
    const isWide = cap === 'M' || cap === 'W';
    const reqOpen = 'CLMNSUVWZ'.includes(cap) ? false : null;
    list.push({
      ch: cap,
      pts: resampleGlyphTemplate(def.strokes[0]),
      amin: isNarrow ? 0.05 : isWide ? 0.55 : 0.28,
      amax: isNarrow ? 0.75 : isWide ? 1.85 : 1.35,
      opts: { reqClosed: reqOpen, bidirectional: cap === 'C' || cap === 'S', heightClass: 'tall' },
    });
  }
  list.push({
    ch: 'E',
    pts: resampleAspectNormalized([[74, -152], [28, -148], [18, -82], [62, -80], [18, -76], [26, -4], [76, 0]]),
    amin: 0.3,
    amax: 1.2,
    opts: { reqClosed: false, heightClass: 'tall' },
  });

  const def1 = getGlyphDef('1');
  if (def1) {
    list.push({
      ch: '1',
      pts: resampleGlyphTemplate(def1.strokes[0]),
      amin: 0.1,
      amax: 0.72,
      opts: { reqClosed: false, heightClass: 'tall' },
    });
  }
  for (const digit of '23456789') {
    const def = getGlyphDef(digit);
    if (def) {
      list.push({
        ch: digit,
        pts: resampleGlyphTemplate(def.strokes[0]),
        amin: digit === '4' ? 0.3 : 0.25,
        amax: 1.25,
        opts: { bidirectional: digit === '8', heightClass: 'tall' },
      });
    }
  }
  list.push({
    ch: '9',
    pts: resampleAspectNormalized([[64, -124], [42, -154], [16, -124], [30, -86], [64, -116], [60, 0]]),
    amin: 0.26,
    amax: 1.15,
    opts: { heightClass: 'tall' },
  });

  for (const [ch, amin, amax, bidir, hc] of [
    ['-', 2.0, 24.0, false, 'any'],
    ['/', 0.14, 0.8, true, 'any'],
    ['?', 0.22, 1.0, false, 'tall'],
    ['!', 0.03, 0.4, false, 'tall'],
    ['(', 0.08, 0.55, false, 'tall'],
    [')', 0.08, 0.55, false, 'tall'],
    ['∫', 0.12, 0.44, false, 'tall'],
  ] as Array<[string, number, number, boolean, HeightClass]>) {
    const def = getGlyphDef(ch);
    if (def) {
      list.push({
        ch,
        pts: resampleGlyphTemplate(def.strokes[0]),
        amin,
        amax,
        opts: { reqClosed: false, bidirectional: bidir, heightClass: hc },
      });
    }
  }

  cachedTemplates = list;
  return list;
}

export function classifyStrokeCandidates(
  pts: StrokePoint[],
  xHeight: number,
  baselineY: number,
): OfflineGlyphGuess[] {
  if (pts.length < 2) return [];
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
  if (diag < 5.5) return [];

  if (h < 12.0 && w < 15.0) {
    if (maxY >= baselineY - 0.35 * xHeight) {
      if (h >= 5.0 && h >= w * 1.15 && maxY >= baselineY - 0.12 * xHeight) {
        return [{ glyph: ',', score: 0.12, nnProb: 0.92 }];
      }
      if (h < 9.0 && w < 12.0) {
        return [{ glyph: '.', score: 0.12, nnProb: 0.92 }];
      }
    }
    return [];
  }

  if (xHeight >= 14.0 && w > xHeight * 2.6 && h > xHeight * 1.95) return [];

  const aspect = w / Math.max(2.0, h);
  const first = pts[0];
  const last = pts[pts.length - 1];
  const startEnd = Math.hypot(last.x - first.x, last.y - first.y);
  const closureRatio = startEnd / diag;
  const isClosedStrict = closureRatio <= 0.36;
  const winding = Math.abs(signedTotalAngle(pts, 0.5 * (minX + maxX), 0.5 * (minY + maxY)));
  const isLoopLike = winding >= 4.15 && closureRatio <= 0.48;

  if (aspect >= 2.4 && h < Math.max(14.0, xHeight * 0.45)) {
    return [{ glyph: '-', score: 0.12, nnProb: 0.92 }];
  }

  let pathLen = 0.0;
  for (let i = 1; i < pts.length; i++) {
    pathLen += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
  }
  const chord = Math.max(1.0, startEnd);
  let maxDev = 0.0;
  for (let i = 1; i < pts.length - 1; i++) {
    const p = pts[i];
    const d = Math.abs((last.y - first.y) * p.x - (last.x - first.x) * p.y + last.x * first.y - last.y * first.x) / chord;
    if (d > maxDev) maxDev = d;
  }

  const midX = pts[Math.floor(pts.length / 2)].x;
  const isLeftParenShape =
    first.y < minY + 0.25 * h &&
    last.y > maxY - 0.25 * h &&
    first.x > minX + 0.35 * w &&
    last.x > minX + 0.35 * w &&
    midX < Math.min(first.x, last.x) - w * 0.2;
  const isRightParenShape =
    first.y < minY + 0.25 * h &&
    last.y > maxY - 0.25 * h &&
    first.x < maxX - 0.35 * w &&
    last.x < maxX - 0.35 * w &&
    midX > Math.max(first.x, last.x) + w * 0.2;

  if (
    aspect < 0.42 &&
    h >= xHeight * 1.65 &&
    maxY - baselineY >= xHeight * 0.18 &&
    pathLen <= chord * 1.32 &&
    maxDev > chord * 0.085 &&
    (isLeftParenShape || isRightParenShape)
  ) {
    return [{ glyph: isLeftParenShape ? '(' : ')', score: 0.11, nnProb: 0.9 }];
  }

  const nn = classifyWithLocalNn(pts, xHeight, baselineY);
  if (nn && nn.noiseProb >= 0.48) return [];

  if (aspect < 0.28 && h >= xHeight * 0.68 && pathLen <= chord * 1.18 && maxDev <= chord * 0.08) {
    const topAbove = (baselineY - minY) / Math.max(4.0, xHeight);
    const isCrispSlantedEll = pts.length <= 6 && maxDev <= 1.2 && last.x < first.x;
    const nnCapI = nn ? nn.probOf('I') : 0.0;
    const glyph =
      topAbove >= 1.24 && topAbove <= 1.85 && !isCrispSlantedEll && nnCapI > 0.55
        ? 'I'
        : h >= xHeight * 1.26
          ? 'l'
          : 'i';
    return [{ glyph, score: 0.11, nnProb: 0.9 }];
  }

  const norm = resampleAspectNormalized(pts.map((p) => [p.x, p.y]));
  const revNorm = reverseResampled(norm);
  const topo = extractTopologicalCues(pts, norm, minX, minY, maxX, maxY);

  const relH = xHeight >= 14.0 ? h / xHeight : 1.0;
  const topAboveBase = xHeight >= 14.0 ? (baselineY - minY) / xHeight : 1.0;
  const botBelowBase = xHeight >= 14.0 ? (maxY - baselineY) / xHeight : 0.0;
  const isClearlyXHeight = xHeight >= 14.0 && relH <= 1.22 && topAboveBase <= 1.22 && botBelowBase < 0.22;
  const isNormalTall = xHeight >= 14.0 && topAboveBase >= 1.25 && topAboveBase <= 1.85;
  const isGiantOutlier = xHeight >= 14.0 && (relH > 2.05 || topAboveBase > 1.85);
  const isClearlyDescender = xHeight >= 14.0 && botBelowBase >= 0.22;

  const startsRightwardForE =
    pts.length >= 3 && first.y > minY + 0.2 * h && first.x < minX + 0.62 * w && pts[1].x > first.x + w * 0.06;
  const hasGInwardTurn = last.y < maxY - 0.16 * h && last.x < maxX - 0.12 * w;
  const isClosedLoop = closureRatio <= 0.24 && winding >= 5.2;

  let filterDtw = false;
  const allowedDtw = new Set<string>();
  if (nn && nn.topProbs.length > 0) {
    const [topCh, top0Prob] = nn.topProbs[0];
    if (top0Prob >= 0.58) {
      filterDtw = true;
      const top1Prob = nn.topProbs.length > 1 ? nn.topProbs[1][1] : 0.0;
      const ultraConfident = top0Prob >= 0.92 && top0Prob - top1Prob >= 0.68;
      const maxTop = ultraConfident ? Math.min(2, nn.topProbs.length) : nn.topProbs.length;
      for (let i = 0; i < maxTop; i++) {
        const [g, p] = nn.topProbs[i];
        if (!ultraConfident && p < 0.012) continue;
        allowedDtw.add(g);
        allowedDtw.add(g.toLowerCase());
        allowedDtw.add(g.toUpperCase());
      }
      if (!ultraConfident) {
        for (let i = 0; i < Math.min(3, nn.topProbs.length); i++) {
          const g = nn.topProbs[i][0];
          for (const grp of CONFUSION_GROUPS) {
            if (grp.includes(g)) {
              for (const c of grp) allowedDtw.add(c);
            }
          }
        }
        for (const sym of SYMBOL_DTW_CHARS) allowedDtw.add(sym);
      } else {
        allowedDtw.add(topCh);
      }
    }
  }

  const dtwBest = new Map<string, number>();
  const dpBuf = new Float64Array(RESAMPLE_N * RESAMPLE_N);
  const templates = getTemplates();

  for (const tpl of templates) {
    const { ch, amin, amax, opts } = tpl;
    if (filterDtw && !allowedDtw.has(ch)) continue;
    if (aspect < amin * 0.72 || aspect > amax * 1.38) continue;
    if (opts.reqClosed === true && !isLoopLike && !isClosedStrict) continue;
    if (opts.reqClosed === false && (isClosedStrict || isLoopLike)) continue;

    let dist = opts.loopInvariant
      ? loopInvariantDtw(norm, revNorm, tpl.pts, dpBuf)
      : (() => {
          let d = dtwDistanceRmsShifted(norm, tpl.pts, 3, 0, dpBuf);
          if (opts.bidirectional) {
            d = Math.min(d, dtwDistanceRmsShifted(revNorm, tpl.pts, 3, 0, dpBuf));
          }
          return d;
        })();

    if (ch === 'e' && !startsRightwardForE && !isLoopLike) dist += 0.09;
    if ((ch === 'c' || ch === 'C') && (startsRightwardForE || isLoopLike)) dist += 0.13;
    if (ch === 'L' && (topo.topWidthRatio > 0.48 || aspect < 0.42 || topo.botWidthRatio < 0.52)) dist += 0.16;
    if ('PBREDb'.includes(ch) && topo.leftSpineRatio < 0.22) dist += 0.16;
    if ('mMwW'.includes(ch) && topo.vTurns < 2) dist += 0.15;
    if ((ch === 'm' || ch === 'M') && w < h * 0.72) dist += 0.12;
    if (ch === 'G' && !hasGInwardTurn) dist += 0.11;
    if ((ch === 'f' || ch === 'j') && (isLeftParenShape || isRightParenShape)) dist += 0.14;
    if (ch === '(' && isLeftParenShape) dist -= 0.04;
    if (ch === ')' && isRightParenShape) dist -= 0.04;
    if ((ch === 'z' || ch === 'Z') && first.y > minY + 0.18 * h) dist += 0.08;
    if (ch === '2' && first.y <= minY + 0.06 * h && pts[1].y <= minY + 0.08 * h) dist += 0.05;

    if (xHeight >= 14.0) {
      const hc = opts.heightClass ?? 'x_height';
      if (hc === 'x_height') {
        if (isClearlyXHeight) dist -= 0.025;
        if (isNormalTall && 'cosvwxznidam'.includes(ch)) dist += 0.12;
        if (isGiantOutlier) dist -= 0.03;
        if (isClearlyDescender) dist += 0.09;
      } else if (hc === 'tall') {
        if (isNormalTall) dist -= 0.025;
        else if (isClearlyXHeight || relH < 1.24) dist += 'COSVWXZNMPKhl0GQ'.includes(ch) ? 0.14 : 0.08;
        if (isGiantOutlier && ch !== '∫') dist += 0.12;
        if (ch === '∫' && topAboveBase >= 1.35 && botBelowBase >= 0.45) dist -= 0.04;
        if (isClearlyDescender && !'f∫J'.includes(ch)) dist += 0.09;
      } else if (hc === 'descender') {
        if (isClearlyDescender) dist -= 0.035;
        else if (botBelowBase < 0.12) dist += 0.1;
        if (ch === 'j' && topAboveBase >= 1.35) dist += 0.14;
      }
    }

    const finalScore = Math.max(0.0, dist);
    const prev = dtwBest.get(ch);
    if (prev === undefined || finalScore < prev) {
      dtwBest.set(ch, finalScore);
    }
  }

  const out: OfflineGlyphGuess[] = [];
  const seen = new Set<string>();
  const isUpper = (c: string) => c >= 'A' && c <= 'Z';
  const isDigit = (c: string) => c >= '0' && c <= '9';

  if (nn) {
    for (let k = 0; k < NN_CHAR_TABLE.length; k++) {
      const ch = NN_CHAR_TABLE[k];
      const prob = nn.probs[k];
      if (prob < 0.015 && !dtwBest.has(ch)) continue;
      if (isGiantOutlier && (isUpper(ch) || isDigit(ch))) continue;
      if (isClosedLoop && 'sczrvwniuSCZRVWN'.includes(ch)) continue;
      const nnDist = 0.032 + 0.24 * Math.pow(1.0 - prob, 0.72);
      const dtw = dtwBest.get(ch);
      const fused = dtw !== undefined ? nnDist * 0.74 + Math.min(dtw, 0.3) * 0.26 : nnDist * 0.88 + 0.04;
      out.push({ glyph: ch, score: Math.max(0.03, fused), nnProb: prob });
      seen.add(ch);
    }
  }

  for (const [ch, dtw] of dtwBest.entries()) {
    if (seen.has(ch)) continue;
    if (isGiantOutlier && (isUpper(ch) || isDigit(ch))) continue;
    if (isClosedLoop && 'sczrvwniuSCZRVWN'.includes(ch)) continue;
    const p = nn ? nn.probOf(ch) : 0.0;
    const score = nn && p < 0.01 && !'?!+=()-/∫'.includes(ch) ? dtw + 0.06 : dtw;
    out.push({ glyph: ch, score, nnProb: p });
  }

  out.sort((a, b) => a.score - b.score);
  return out;
}

export function pickAcceptedGuess(candidates: OfflineGlyphGuess[]): OfflineGlyphGuess | null {
  if (candidates.length === 0) return null;
  const best = candidates[0];
  if (best.score > 0.265) return null;
  const isExempt = '()∫/+-=?!.,'.includes(best.glyph) || ('oO0'.includes(best.glyph) && best.score <= 0.245);
  if (!isExempt && best.nnProb < 0.32 && best.score > 0.165) return null;
  if (best.nnProb < 0.55 && best.score > 0.16 && candidates.length >= 2) {
    const runner = candidates[1];
    const sameBase =
      best.glyph.toLowerCase() === runner.glyph.toLowerCase() ||
      ('oO0'.includes(best.glyph) && 'oO0'.includes(runner.glyph));
    if (!sameBase && runner.score - best.score < 0.02) return null;
  }
  return best;
}
