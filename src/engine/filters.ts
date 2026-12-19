// Zoom-invariant, isotropic 2D One Euro Filter (1€ Filter) for low-latency
// jitter removal on stylus/mouse input. Reference: Casiez, Roussel, Vogel (CHI 2012).

const MIN_DT_LPF = 1e-4;
const MIN_DT_VEL = 1.0 / 480.0;
const MAX_DT_PAUSE = 0.2;
const MAX_SPEED_PX_S = 4000.0;

export class LowPassFilter {
  private y: number | null = null;
  private s: number | null = null;

  reset(): void {
    this.y = null;
    this.s = null;
  }

  filter(value: number, alpha: number): number {
    if (!Number.isFinite(value)) return this.s ?? 0.0;
    const a = Math.min(1.0, Math.max(0.0, alpha));
    const result = this.s !== null ? a * value + (1.0 - a) * this.s : value;
    this.y = value;
    this.s = result;
    return result;
  }

  lastRaw(): number | null {
    return this.y;
  }

  lastFiltered(): number | null {
    return this.s;
  }
}

export class OneEuroFilter {
  minCutoff: number;
  beta: number;
  dCutoff: number;
  private xFilter = new LowPassFilter();
  private dxFilter = new LowPassFilter();
  private lastTimeS: number | null = null;

  constructor(minCutoff: number, beta: number, dCutoff: number) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
  }

  reset(): void {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTimeS = null;
  }

  lastFiltered(): number | null {
    return this.xFilter.lastFiltered();
  }

  static alpha(cutoff: number, dt: number): number {
    const tau = 1.0 / (2.0 * Math.PI * Math.max(1e-4, cutoff));
    return Math.min(1.0, Math.max(0.0, 1.0 / (1.0 + tau / Math.max(1e-6, dt))));
  }

  private stepDt(timestampS: number): [number, number | null, boolean] {
    if (!Number.isFinite(timestampS)) return [1.0 / 144.0, null, false];
    if (this.lastTimeS === null) {
      this.lastTimeS = timestampS;
      return [1.0 / 144.0, null, false];
    }
    if (timestampS <= this.lastTimeS) {
      return [1.0 / 280.0, null, false];
    }
    const rawDt = timestampS - this.lastTimeS;
    this.lastTimeS = timestampS;
    if (rawDt > MAX_DT_PAUSE) {
      return [MAX_DT_PAUSE, null, true];
    }
    return [
      Math.min(MAX_DT_PAUSE, Math.max(MIN_DT_LPF, rawDt)),
      Math.min(MAX_DT_PAUSE, Math.max(MIN_DT_VEL, rawDt)),
      false,
    ];
  }

  filter(value: number, timestampS: number): number {
    if (!Number.isFinite(value)) return this.xFilter.lastFiltered() ?? 0.0;
    const [dtLpf, dtVel, resetDeriv] = this.stepDt(timestampS);
    if (resetDeriv) this.dxFilter.reset();
    const prevRaw = this.xFilter.lastRaw();
    let dValue: number;
    if (prevRaw !== null && dtVel !== null) {
      dValue = (value - prevRaw) / dtVel;
    } else if (resetDeriv) {
      dValue = 0.0;
    } else {
      dValue = this.dxFilter.lastFiltered() ?? 0.0;
    }
    const edValue = this.dxFilter.filter(dValue, OneEuroFilter.alpha(this.dCutoff, dtLpf));
    const cutoff = this.minCutoff + this.beta * Math.abs(edValue);
    return this.xFilter.filter(value, OneEuroFilter.alpha(cutoff, dtLpf));
  }
}

export class StylusOneEuroFilter {
  minCutoff: number;
  beta: number;
  dCutoff = 1.0;
  private xFilter = new LowPassFilter();
  private yFilter = new LowPassFilter();
  private dxFilter = new LowPassFilter();
  private dyFilter = new LowPassFilter();
  pressure = new OneEuroFilter(2.0, 0.35, 1.0);
  private lastTimeS: number | null = null;

  constructor(minCutoff: number, beta: number) {
    this.minCutoff = minCutoff;
    this.beta = beta;
  }

  reset(): void {
    this.xFilter.reset();
    this.yFilter.reset();
    this.dxFilter.reset();
    this.dyFilter.reset();
    this.pressure.reset();
    this.lastTimeS = null;
  }

  private stepDt(tS: number): [number, number | null, boolean] {
    if (!Number.isFinite(tS)) return [1.0 / 144.0, null, false];
    if (this.lastTimeS === null) {
      this.lastTimeS = tS;
      return [1.0 / 144.0, null, false];
    }
    if (tS <= this.lastTimeS) {
      return [1.0 / 280.0, null, false];
    }
    const rawDt = tS - this.lastTimeS;
    this.lastTimeS = tS;
    if (rawDt > MAX_DT_PAUSE) {
      return [MAX_DT_PAUSE, null, true];
    }
    return [
      Math.min(MAX_DT_PAUSE, Math.max(MIN_DT_LPF, rawDt)),
      Math.min(MAX_DT_PAUSE, Math.max(MIN_DT_VEL, rawDt)),
      false,
    ];
  }

  filterSampleWithZoom(
    x: number,
    y: number,
    pressure: number,
    tS: number,
    zoom: number,
  ): [number, number, number] {
    const safeZoom = Number.isFinite(zoom) ? Math.max(zoom, 0.05) : 1.0;
    const fallbackP = Math.min(1.0, Math.max(0.05, this.pressure.lastFiltered() ?? 0.5));
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return [
        this.xFilter.lastFiltered() ?? 0.0,
        this.yFilter.lastFiltered() ?? 0.0,
        fallbackP,
      ];
    }

    const [dtLpf, dtVel, resetDeriv] = this.stepDt(tS);
    if (resetDeriv) {
      this.dxFilter.reset();
      this.dyFilter.reset();
    }

    const px = this.xFilter.lastRaw();
    const py = this.yFilter.lastRaw();
    let dx: number;
    let dy: number;
    if (px !== null && py !== null && dtVel !== null) {
      dx = (x - px) / dtVel;
      dy = (y - py) / dtVel;
    } else if (resetDeriv) {
      dx = 0.0;
      dy = 0.0;
    } else {
      dx = this.dxFilter.lastFiltered() ?? 0.0;
      dy = this.dyFilter.lastFiltered() ?? 0.0;
    }

    const dAlpha = OneEuroFilter.alpha(this.dCutoff, dtLpf);
    const edx = this.dxFilter.filter(dx, dAlpha);
    const edy = this.dyFilter.filter(dy, dAlpha);

    const speedPx = Math.min(MAX_SPEED_PX_S, Math.hypot(edx, edy) * safeZoom);
    const cutoff = Math.max(1e-4, this.minCutoff + this.beta * speedPx);
    const posAlpha = OneEuroFilter.alpha(cutoff, dtLpf);

    const fx = this.xFilter.filter(x, posAlpha);
    const fy = this.yFilter.filter(y, posAlpha);
    const safeP = Number.isFinite(pressure)
      ? Math.min(1.0, Math.max(0.05, pressure))
      : fallbackP;
    const fp = Math.min(1.0, Math.max(0.05, this.pressure.filter(safeP, tS)));
    return [fx, fy, fp];
  }

  filterSample(x: number, y: number, pressure: number, tS: number): [number, number, number] {
    return this.filterSampleWithZoom(x, y, pressure, tS, 1.0);
  }
}
