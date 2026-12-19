// Kinematic 1-frame stroke prediction with smooth corner damping, monotonic
// timestamp helpers, and zoom-/rate-invariant velocity-based pressure fallback.

const MIN_DT_S = 1.0 / 480.0;
const MAX_DT_S = 0.15;
const PAUSE_RESET_DT_S = 0.25;
const BURST_MIN_DT_S = 0.001;
const MIN_MONOTONIC_STEP_S = 0.0005;

export interface StrokePoint {
  x: number;
  y: number;
  /** Normalized pen pressure in [0.05, 1.0]. */
  pressure: number;
  /** Timestamp in seconds relative to stroke/app start. */
  t_s: number;
}

export function ensureMonotonicTime(prevT: number, candidateT: number): number {
  if (!Number.isFinite(prevT)) {
    return Number.isFinite(candidateT) ? candidateT : 0.0;
  }
  if (!Number.isFinite(candidateT) || candidateT <= prevT) {
    return prevT + MIN_MONOTONIC_STEP_S;
  }
  return candidateT;
}

export class VelocityPressureEstimator {
  vRef = 680.0;
  minPressure = 0.22;
  maxPressure = 0.92;
  private smoothedPressure = 0.62;
  private smoothedSpeed = 0.0;
  private sawNativePressure = false;
  private initialized = false;

  reset(): void {
    this.smoothedPressure = 0.62;
    this.smoothedSpeed = 0.0;
    this.sawNativePressure = false;
    this.initialized = false;
  }

  resolvePressureWithZoom(
    nativePressure: number | null,
    prev: StrokePoint | null,
    x: number,
    y: number,
    tS: number,
    zoom: number,
  ): [number, boolean] {
    const safeZoom = Number.isFinite(zoom) ? Math.max(zoom, 0.05) : 1.0;

    if (nativePressure !== null && Number.isFinite(nativePressure) && nativePressure > 0.001) {
      const isFlatHalf = Math.abs(nativePressure - 0.5) <= 0.0005;
      if (!isFlatHalf || this.sawNativePressure) {
        this.sawNativePressure = true;
        const clamped = Math.min(1.0, Math.max(0.08, nativePressure));
        this.smoothedPressure = clamped;
        this.initialized = true;
        return [clamped, false];
      }
    }

    let speedPx = 0.0;
    let dt = 1.0 / 144.0;
    if (
      prev &&
      Number.isFinite(x) &&
      Number.isFinite(y) &&
      Number.isFinite(prev.x) &&
      Number.isFinite(prev.y) &&
      Number.isFinite(tS) &&
      Number.isFinite(prev.t_s)
    ) {
      const rawDt = tS - prev.t_s;
      if (rawDt > PAUSE_RESET_DT_S) {
        speedPx = 0.0;
        dt = 0.02;
      } else if (rawDt < BURST_MIN_DT_S) {
        speedPx = this.smoothedSpeed;
        dt = MIN_DT_S;
      } else {
        const clampedDt = Math.min(MAX_DT_S, Math.max(MIN_DT_S, rawDt));
        const distPx = Math.hypot(x - prev.x, y - prev.y) * safeZoom;
        speedPx = Math.min(4000.0, distPx / clampedDt);
        dt = clampedDt;
      }
    }

    if (!this.initialized) {
      this.smoothedSpeed = speedPx;
      this.initialized = true;
    } else {
      const tau = speedPx > this.smoothedSpeed ? 0.018 : 0.032;
      const alpha = Math.min(1.0, Math.max(0.0, 1.0 - Math.exp(-dt / tau)));
      this.smoothedSpeed += (speedPx - this.smoothedSpeed) * alpha;
    }

    const vRef = Math.max(40.0, this.vRef);
    const ratio = Math.min(3.0, Math.max(0.0, this.smoothedSpeed / vRef));
    const curve = Math.exp(-1.45 * Math.pow(ratio, 1.15));
    const rawP = this.minPressure + (this.maxPressure - this.minPressure) * curve;

    const pAlpha = Math.min(1.0, Math.max(0.0, 1.0 - Math.exp(-dt / 0.016)));
    this.smoothedPressure += (rawP - this.smoothedPressure) * pAlpha;
    return [
      Math.min(this.maxPressure, Math.max(this.minPressure, this.smoothedPressure)),
      true,
    ];
  }

  resolvePressure(
    nativePressure: number | null,
    prev: StrokePoint | null,
    x: number,
    y: number,
    tS: number,
  ): [number, boolean] {
    return this.resolvePressureWithZoom(nativePressure, prev, x, y, tS, 1.0);
  }
}

export function predictNextFrameWithZoom(
  points: StrokePoint[],
  frameDtS: number,
  zoom: number,
): StrokePoint | null {
  const n = points.length;
  if (n < 2 || !Number.isFinite(frameDtS)) return null;
  const safeZoom = Number.isFinite(zoom) ? Math.max(zoom, 0.05) : 1.0;

  const p2 = points[n - 1];
  const p1 = points[n - 2];
  if (
    !Number.isFinite(p2.x) ||
    !Number.isFinite(p2.y) ||
    !Number.isFinite(p2.t_s) ||
    !Number.isFinite(p1.x) ||
    !Number.isFinite(p1.y) ||
    !Number.isFinite(p1.t_s)
  ) {
    return null;
  }

  const dt12 = p2.t_s - p1.t_s;
  if (dt12 < BURST_MIN_DT_S || dt12 > 0.06) return null;

  const segDx = p2.x - p1.x;
  const segDy = p2.y - p1.y;
  const segLen = Math.hypot(segDx, segDy);
  if (segLen * safeZoom < 1.2) return null;

  let vx = segDx / dt12;
  let vy = segDy / dt12;
  let turnGain = 1.0;

  if (n >= 3) {
    const p0 = points[n - 3];
    if (Number.isFinite(p0.x) && Number.isFinite(p0.y) && Number.isFinite(p0.t_s)) {
      const prevDx = p1.x - p0.x;
      const prevDy = p1.y - p0.y;
      const prevLen = Math.hypot(prevDx, prevDy);
      if (prevLen * safeZoom > 0.4) {
        const cosTurn = Math.min(
          1.0,
          Math.max(-1.0, (prevDx * segDx + prevDy * segDy) / (prevLen * segLen)),
        );
        if (cosTurn <= 0.55) return null;
        const u = Math.min(1.0, Math.max(0.0, (cosTurn - 0.55) / (0.96 - 0.55)));
        turnGain = u * u * (3.0 - 2.0 * u);

        const dt01 = p1.t_s - p0.t_s;
        if (dt01 >= BURST_MIN_DT_S && dt01 <= 0.06 && cosTurn > 0.75) {
          const vx0 = prevDx / dt01;
          const vy0 = prevDy / dt01;
          const avgVx = 0.72 * vx + 0.28 * vx0;
          const avgVy = 0.72 * vy + 0.28 * vy0;
          const vMag = Math.hypot(avgVx, avgVy);
          const tx = segDx / segLen;
          const ty = segDy / segLen;
          vx = 0.8 * tx * vMag + 0.2 * avgVx;
          vy = 0.8 * ty * vMag + 0.2 * avgVy;
        }
      }
    }
  }

  const horizon = Math.min(0.009, Math.max(0.002, frameDtS));
  let rawDx = vx * horizon * turnGain;
  let rawDy = vy * horizon * turnGain;
  const predLenPx = Math.hypot(rawDx, rawDy) * safeZoom;
  if (predLenPx < 0.05) return null;

  const maxStepPx = 6.5;
  if (predLenPx > maxStepPx) {
    const scale = maxStepPx / predLenPx;
    rawDx *= scale;
    rawDy *= scale;
  }

  const baseP = Number.isFinite(p2.pressure) ? p2.pressure : 0.5;
  return {
    x: p2.x + rawDx,
    y: p2.y + rawDy,
    pressure: Math.min(1.0, Math.max(0.14, baseP * 0.92)),
    t_s: p2.t_s + horizon,
  };
}

export function predictNextFrame(points: StrokePoint[], frameDtS: number): StrokePoint | null {
  return predictNextFrameWithZoom(points, frameDtS, 1.0);
}
