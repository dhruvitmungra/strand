/**
 * One Euro filter: smooths hard when a value is nearly still and barely at all
 * when it moves fast, so the hair neither jitters nor lags.
 * Casiez, Roussel and Vogel, CHI 2012.
 */
export class OneEuro {
  private value: number | null = null;
  private slope = 0;
  private time = 0;

  constructor(
    private readonly minCutoff = 1.5,
    private readonly beta = 0.4,
    private readonly slopeCutoff = 1,
  ) {}

  reset(): void {
    this.value = null;
    this.slope = 0;
  }

  next(raw: number, seconds: number): number {
    if (this.value === null) {
      this.value = raw;
      this.time = seconds;
      return raw;
    }
    const dt = Math.max(seconds - this.time, 1e-3);
    this.time = seconds;
    const slope = (raw - this.value) / dt;
    this.slope += alpha(this.slopeCutoff, dt) * (slope - this.slope);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.slope);
    this.value += alpha(cutoff, dt) * (raw - this.value);
    return this.value;
  }
}

function alpha(cutoff: number, dt: number): number {
  const r = 2 * Math.PI * cutoff * dt;
  return r / (r + 1);
}

/** Smooths a fixed-length list of numbers, one filter each. */
export class Smoother {
  private readonly filters: OneEuro[];

  constructor(length: number, minCutoff?: number, beta?: number) {
    this.filters = Array.from({ length }, () => new OneEuro(minCutoff, beta));
  }

  reset(): void {
    for (const f of this.filters) f.reset();
  }

  next(values: readonly number[], seconds: number): number[] {
    return this.filters.map((f, i) => f.next(values[i] ?? 0, seconds));
  }
}
