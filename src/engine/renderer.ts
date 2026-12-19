// High-DPI HTML5 Canvas variable-width calligraphic ribbon renderer.
// Mirrors mesh.rs: anti-aliased variable-width ink ribbons with round caps/joins,
// and flat constant-width translucent highlighter bands rendered under ink.

import type { StrokePoint } from './prediction';
import type { CanvasBackground, StrokeTool } from './xopp';

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) || 0;
  const g = parseInt(clean.slice(2, 4), 16) || 0;
  const b = parseInt(clean.slice(4, 6), 16) || 0;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export function renderStrokeWidth(tool: StrokeTool, baseWidth: number): number {
  return tool === 'highlighter' ? baseWidth * 3.8 : baseWidth;
}

export function drawBackground(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  bg: CanvasBackground,
  panX: number,
  panY: number,
  zoom: number,
): void {
  const cx = width * 0.5;
  const cy = height * 0.5;

  let fill = '#0d0f14';
  if (bg === 'white_paper' || bg === 'lined_paper') fill = '#faf9f5';
  else if (bg === 'dotted_grid' || bg === 'graph_grid') fill = '#fcfbf7';
  ctx.fillStyle = fill;
  ctx.fillRect(0, 0, width, height);

  const remEuclid = (a: number, b: number) => ((a % b) + b) % b;

  if (bg === 'dotted_grid') {
    const step = Math.max(10, 28 * zoom);
    const ox = remEuclid(cx + panX, step);
    const oy = remEuclid(cy + panY, step);
    ctx.fillStyle = 'rgba(120, 120, 130, 0.35)';
    for (let x = ox; x < width; x += step) {
      for (let y = oy; y < height; y += step) {
        ctx.beginPath();
        ctx.arc(x, y, 1.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  } else if (bg === 'lined_paper') {
    const step = Math.max(12, 34 * zoom);
    const oy = remEuclid(cy + panY, step);
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.165)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let y = oy; y < height; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();
  } else if (bg === 'graph_grid') {
    const step = Math.max(10, 28 * zoom);
    const ox = remEuclid(cx + panX, step);
    const oy = remEuclid(cy + panY, step);
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.175)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = ox; x < width; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = oy; y < height; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();
  }
}

export function drawHighlighterStroke(
  ctx: CanvasRenderingContext2D,
  points: StrokePoint[],
  width: number,
  colorHex: string,
  zoom: number,
  toScreen: (wx: number, wy: number) => [number, number],
): void {
  if (points.length === 0) return;
  const hw = Math.max(1.0, width * 0.5 * zoom);
  ctx.save();
  ctx.fillStyle = hexToRgba(colorHex, 102 / 255);
  ctx.strokeStyle = hexToRgba(colorHex, 102 / 255);
  if (points.length === 1) {
    const [x, y] = toScreen(points[0].x, points[0].y);
    ctx.beginPath();
    ctx.arc(x, y, hw, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return;
  }
  ctx.lineWidth = hw * 2;
  ctx.lineCap = 'square';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  const [x0, y0] = toScreen(points[0].x, points[0].y);
  ctx.moveTo(x0, y0);
  for (let i = 1; i < points.length; i++) {
    const [x, y] = toScreen(points[i].x, points[i].y);
    ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

export function drawRibbonStroke(
  ctx: CanvasRenderingContext2D,
  points: StrokePoint[],
  baseWidth: number,
  colorHex: string,
  zoom: number,
  toScreen: (wx: number, wy: number) => [number, number],
): void {
  if (points.length === 0) return;
  const safeZoom = Number.isFinite(zoom) ? Math.max(0.05, zoom) : 1.0;
  const safeW = Number.isFinite(baseWidth) ? Math.max(0.1, baseWidth) : 1.0;

  const screen: Array<[number, number, number]> = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
    const [sx, sy] = toScreen(p.x, p.y);
    if (!Number.isFinite(sx) || !Number.isFinite(sy)) continue;
    const pr = Number.isFinite(p.pressure) ? Math.min(1.0, Math.max(0.05, p.pressure)) : 0.5;
    if (screen.length > 0) {
      const prev = screen[screen.length - 1];
      const d = Math.hypot(sx - prev[0], sy - prev[1]);
      const isLast = i + 1 === points.length;
      if (d < 0.35 && !isLast) continue;
      if (d < 0.05 && isLast) continue;
    }
    screen.push([sx, sy, pr]);
  }
  if (screen.length === 0) return;

  ctx.save();
  ctx.fillStyle = colorHex;
  ctx.strokeStyle = colorHex;

  if (screen.length === 1) {
    const [x, y, pr] = screen[0];
    ctx.beginPath();
    ctx.arc(x, y, Math.max(0.45, safeW * pr * 0.5 * safeZoom), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return;
  }

  // Variable-width filled ribbon polygon with rounded caps/joins
  const n = screen.length;
  const leftPts: Array<[number, number]> = new Array(n);
  const rightPts: Array<[number, number]> = new Array(n);

  for (let i = 0; i < n; i++) {
    const [px, py, pr] = screen[i];
    const hw = Math.max(0.35, safeW * pr * 0.5 * safeZoom);
    let tx = 0;
    let ty = 0;
    if (i === 0) {
      tx = screen[1][0] - px;
      ty = screen[1][1] - py;
    } else if (i === n - 1) {
      tx = px - screen[n - 2][0];
      ty = py - screen[n - 2][1];
    } else {
      const ax = px - screen[i - 1][0];
      const ay = py - screen[i - 1][1];
      const al = Math.max(1e-4, Math.hypot(ax, ay));
      const bx = screen[i + 1][0] - px;
      const by = screen[i + 1][1] - py;
      const bl = Math.max(1e-4, Math.hypot(bx, by));
      tx = ax / al + bx / bl;
      ty = ay / al + by / bl;
    }
    const len = Math.hypot(tx, ty);
    const nx = len > 1e-4 ? -ty / len : 0;
    const ny = len > 1e-4 ? tx / len : 1;
    leftPts[i] = [px + nx * hw, py + ny * hw];
    rightPts[i] = [px - nx * hw, py - ny * hw];
  }

  ctx.beginPath();
  ctx.moveTo(leftPts[0][0], leftPts[0][1]);
  for (let i = 1; i < n; i++) {
    ctx.lineTo(leftPts[i][0], leftPts[i][1]);
  }
  for (let i = n - 1; i >= 0; i--) {
    ctx.lineTo(rightPts[i][0], rightPts[i][1]);
  }
  ctx.closePath();
  ctx.fill();

  // Smooth round end-caps & sharp-corner join discs
  const [x0, y0, p0] = screen[0];
  ctx.beginPath();
  ctx.arc(x0, y0, Math.max(0.35, safeW * p0 * 0.5 * safeZoom), 0, Math.PI * 2);
  ctx.fill();
  const [xn, yn, pn] = screen[n - 1];
  ctx.beginPath();
  ctx.arc(xn, yn, Math.max(0.35, safeW * pn * 0.5 * safeZoom), 0, Math.PI * 2);
  ctx.fill();

  for (let i = 1; i < n - 1; i++) {
    const [px, py, pr] = screen[i];
    const ax = px - screen[i - 1][0];
    const ay = py - screen[i - 1][1];
    const bx = screen[i + 1][0] - px;
    const by = screen[i + 1][1] - py;
    const al = Math.hypot(ax, ay);
    const bl = Math.hypot(bx, by);
    if (al > 1e-4 && bl > 1e-4) {
      const dot = (ax * bx + ay * by) / (al * bl);
      if (dot < 0.72) {
        ctx.beginPath();
        ctx.arc(px, py, Math.max(0.35, safeW * pr * 0.5 * safeZoom), 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  ctx.restore();
}

export function drawCrosshair(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  const arm = 9;
  ctx.save();
  ctx.lineWidth = 3;
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.86)';
  ctx.beginPath();
  ctx.moveTo(x - arm, y);
  ctx.lineTo(x + arm, y);
  ctx.moveTo(x, y - arm);
  ctx.lineTo(x, y + arm);
  ctx.stroke();

  ctx.lineWidth = 1.1;
  ctx.strokeStyle = 'rgba(20, 20, 24, 0.92)';
  ctx.beginPath();
  ctx.moveTo(x - arm, y);
  ctx.lineTo(x + arm, y);
  ctx.moveTo(x, y - arm);
  ctx.lineTo(x, y + arm);
  ctx.stroke();
  ctx.restore();
}
