// Geometric shape generators (Line, Arrow, Rectangle, Ellipse) and polyline hit-testing.

import type { StrokePoint } from './prediction';

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function pushSegment(
  out: StrokePoint[],
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  pressure: number,
  tS: number,
  skipFirst: boolean,
): void {
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.min(48, Math.max(2, Math.ceil(dist / 12.0)));
  const startIdx = skipFirst ? 1 : 0;
  for (let i = startIdx; i <= steps; i++) {
    const t = i / steps;
    out.push({
      x: lerp(x0, x1, t),
      y: lerp(y0, y1, t),
      pressure,
      t_s: tS,
    });
  }
}

export function buildLinePoints(x0: number, y0: number, x1: number, y1: number, tS: number): StrokePoint[] {
  const out: StrokePoint[] = [];
  pushSegment(out, x0, y0, x1, y1, 0.58, tS, false);
  return out;
}

export function buildArrowPoints(x0: number, y0: number, x1: number, y1: number, tS: number): StrokePoint[] {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 4.0) return buildLinePoints(x0, y0, x1, y1, tS);

  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;

  const headLen = Math.min(26.0, Math.max(12.0, len * 0.24));
  const halfW = headLen * 0.42;
  const baseX = x1 - ux * headLen * 0.85;
  const baseY = y1 - uy * headLen * 0.85;

  const leftX = x1 - ux * headLen + nx * halfW;
  const leftY = y1 - uy * headLen + ny * halfW;
  const rightX = x1 - ux * headLen - nx * halfW;
  const rightY = y1 - uy * headLen - ny * halfW;

  const out: StrokePoint[] = [];
  pushSegment(out, x0, y0, baseX, baseY, 0.58, tS, false);
  pushSegment(out, baseX, baseY, leftX, leftY, 0.56, tS, true);
  pushSegment(out, leftX, leftY, x1, y1, 0.6, tS, true);
  pushSegment(out, x1, y1, rightX, rightY, 0.58, tS, true);
  pushSegment(out, rightX, rightY, baseX, baseY, 0.56, tS, true);
  return out;
}

export function buildRectPoints(x0: number, y0: number, x1: number, y1: number, tS: number): StrokePoint[] {
  const minX = Math.min(x0, x1);
  const maxX = Math.max(x0, x1);
  const minY = Math.min(y0, y1);
  const maxY = Math.max(y0, y1);
  const corners: [number, number][] = [
    [minX, minY],
    [maxX, minY],
    [maxX, maxY],
    [minX, maxY],
    [minX, minY],
  ];

  const out: StrokePoint[] = [];
  for (let idx = 0; idx < corners.length - 1; idx++) {
    const [ax, ay] = corners[idx];
    const [bx, by] = corners[idx + 1];
    const segLen = Math.hypot(bx - ax, by - ay);
    if (segLen > 6.0) {
      const ux = (bx - ax) / segLen;
      const uy = (by - ay) / segLen;
      const anchor = Math.min(2.5, segLen * 0.12);
      if (idx === 0) {
        out.push({ x: ax, y: ay, pressure: 0.58, t_s: tS });
      }
      out.push({ x: ax + ux * anchor, y: ay + uy * anchor, pressure: 0.58, t_s: tS });
      pushSegment(out, ax + ux * anchor, ay + uy * anchor, bx - ux * anchor, by - uy * anchor, 0.58, tS, true);
      out.push({ x: bx, y: by, pressure: 0.58, t_s: tS });
    } else {
      pushSegment(out, ax, ay, bx, by, 0.58, tS, idx > 0);
    }
  }
  return out;
}

export function buildEllipsePoints(x0: number, y0: number, x1: number, y1: number, tS: number): StrokePoint[] {
  const cx = (x0 + x1) * 0.5;
  const cy = (y0 + y1) * 0.5;
  const rx = Math.max(2.0, Math.abs((x1 - x0) * 0.5));
  const ry = Math.max(2.0, Math.abs((y1 - y0) * 0.5));
  const segments = 56;
  const out: StrokePoint[] = [];
  for (let i = 0; i <= segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    out.push({
      x: cx + rx * Math.cos(theta),
      y: cy + ry * Math.sin(theta),
      pressure: 0.58,
      t_s: tS,
    });
  }
  const overlap = 0.04;
  out.push({
    x: cx + rx * Math.cos(overlap),
    y: cy + ry * Math.sin(overlap),
    pressure: 0.58,
    t_s: tS,
  });
  return out;
}

export function hitTestStroke(points: StrokePoint[], wx: number, wy: number, threshold: number): boolean {
  if (points.length === 0) return false;
  if (points.length === 1) {
    return Math.hypot(points[0].x - wx, points[0].y - wy) <= threshold;
  }

  const threshSq = threshold * threshold;
  for (let i = 0; i < points.length - 1; i++) {
    const ax = points[i].x;
    const ay = points[i].y;
    const bx = points[i + 1].x;
    const by = points[i + 1].y;
    const dx = bx - ax;
    const dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    const t = lenSq > 1e-9 ? Math.min(1.0, Math.max(0.0, ((wx - ax) * dx + (wy - ay) * dy) / lenSq)) : 0.0;
    const px = ax + t * dx;
    const py = ay + t * dy;
    const distSq = (wx - px) * (wx - px) + (wy - py) * (wy - py);
    if (distSq <= threshSq) return true;
  }
  return false;
}
