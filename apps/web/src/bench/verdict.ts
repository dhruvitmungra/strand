import type { StageTimes } from '../strand/engine';
import type { ModelKind, ModelSize } from '../strand/model';
import { mean, percentile } from '../util/stats';

/** Live frame rate Phase 0 needs before any training time is spent. */
export const TARGET_FPS = 20;

export interface ConfigResult {
  kind: ModelKind;
  size: ModelSize;
  /** Frames actually shown per second, limited by the camera. */
  fps: number;
  /** Average and slow-case (95th percentile) time to process one frame, in milliseconds. */
  frameMs: number;
  slowFrameMs: number;
  stages: StageTimes;
  frames: number;
}

export interface SustainedResult {
  kind: ModelKind;
  size: ModelSize;
  seconds: number;
  firstFps: number;
  lastFps: number;
}

export function summarise(
  config: { kind: ModelKind; size: ModelSize },
  fps: number,
  times: readonly StageTimes[],
): ConfigResult {
  // Averages, because the hair mask runs only on some frames.
  const pick = (key: keyof StageTimes): number => mean(times.map((t) => t[key]));
  return {
    ...config,
    fps,
    frameMs: pick('total'),
    slowFrameMs: percentile(times.map((t) => t.total), 0.95),
    stages: {
      face: pick('face'),
      hair: pick('hair'),
      guide: pick('guide'),
      prepare: pick('prepare'),
      model: pick('model'),
      draw: pick('draw'),
      total: pick('total'),
    },
    frames: times.length,
  };
}

/** Sharpest setting that is fast enough; the quicker network breaks ties. */
export function chooseBest(results: readonly ConfigResult[]): ConfigResult | null {
  const ok = results.filter((r) => r.fps >= TARGET_FPS);
  ok.sort((a, b) => b.size - a.size || a.frameMs - b.frameMs);
  return ok[0] ?? null;
}

export type Verdict = 'pass' | 'shrink' | 'fail';

export function verdict(best: ConfigResult | null, sustained: SustainedResult | null): Verdict {
  if (!best) return 'fail';
  if (sustained && sustained.lastFps < TARGET_FPS) return best.size > 256 ? 'shrink' : 'fail';
  return best.size === 512 ? 'pass' : 'shrink';
}
