import type { FrameSource } from '../camera/source';
import type { Engine, StageTimes } from '../strand/engine';
import type { ModelKind, ModelSize } from '../strand/model';
import { fpsFrom } from '../util/stats';
import {
  chooseBest,
  type ConfigResult,
  type SustainedResult,
  summarise,
  type Verdict,
  verdict,
} from './verdict';

export interface SpeedReport {
  commit: string;
  source: 'camera' | 'demo';
  frame: string;
  gpu: string;
  f16: boolean;
  graphCapture: boolean;
  userAgent: string;
  results: ConfigResult[];
  failures: string[];
  best: ConfigResult | null;
  sustained: SustainedResult | null;
  verdict: Verdict;
}

export interface Progress {
  label: string;
  done: number;
  total: number;
}

export interface SpeedCheckOptions {
  configs?: readonly { kind: ModelKind; size: ModelSize }[];
  warmupMs?: number;
  measureMs?: number;
  sustainedMs?: number;
  signal: AbortSignal;
  onProgress(progress: Progress): void;
}

const ALL_CONFIGS = (['mobile', 'conv'] as const).flatMap((kind) =>
  ([256, 384, 512] as const).map((size) => ({ kind, size })),
);

/** How long to wait for a face before giving up on a measurement. */
const FACE_TIMEOUT_MS = 15_000;

export class NoFaceError extends Error {
  constructor() {
    super('No face was found. Keep your face in view for the whole check, then try again.');
    this.name = 'NoFaceError';
  }
}

async function collect(
  engine: Engine,
  source: FrameSource,
  ms: number,
  signal: AbortSignal,
): Promise<{ times: StageTimes[]; stamps: number[] }> {
  const times: StageTimes[] = [];
  const stamps: number[] = [];
  let started = performance.now();
  let lastFace = started;
  let interrupted = false;
  const onVisibility = (): void => {
    interrupted = true;
  };
  document.addEventListener('visibilitychange', onVisibility);
  try {
    // Always gather a few frames, even on hardware slower than the window.
    while (interrupted || performance.now() - started < ms || times.length < 3) {
      signal.throwIfAborted();
      await source.next();
      if (interrupted) {
        // Browsers pause hidden pages, which would look like a very slow device.
        interrupted = false;
        times.length = 0;
        stamps.length = 0;
        started = performance.now();
        lastFace = started;
      }
      const frame = await engine.step(source);
      if (frame?.faceFound) {
        times.push(frame.times);
        stamps.push(frame.doneAt);
        lastFace = frame.doneAt;
      } else if (performance.now() - lastFace > FACE_TIMEOUT_MS) {
        throw new NoFaceError();
      }
    }
    return { times, stamps };
  } finally {
    document.removeEventListener('visibilitychange', onVisibility);
  }
}

export async function runSpeedCheck(
  engine: Engine,
  source: FrameSource,
  options: SpeedCheckOptions,
): Promise<SpeedReport> {
  const {
    configs = ALL_CONFIGS,
    warmupMs = 1500,
    measureMs = 5000,
    sustainedMs = 45_000,
    signal,
    onProgress,
  } = options;
  const total = configs.length + 1;
  const results: ConfigResult[] = [];
  const failures: string[] = [];
  let graphCapture = true;

  for (const [i, config] of configs.entries()) {
    const name = `${config.kind} network at ${config.size}×${config.size}`;
    onProgress({ label: `Testing the ${name}`, done: i, total });
    try {
      const model = await engine.useModel(config.kind, config.size);
      graphCapture &&= model.captured;
      await collect(engine, source, warmupMs, signal);
      const { times, stamps } = await collect(engine, source, measureMs, signal);
      results.push(summarise(config, fpsFrom(stamps), times));
    } catch (error) {
      if (signal.aborted || error instanceof NoFaceError) throw error;
      failures.push(`${name}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }

  const best = chooseBest(results);
  let sustained: SustainedResult | null = null;
  if (best) {
    onProgress({
      label: `Running ${best.size}×${best.size} for ${Math.round(sustainedMs / 1000)} seconds to see if the device slows down`,
      done: configs.length,
      total,
    });
    await engine.useModel(best.kind, best.size);
    await collect(engine, source, warmupMs, signal);
    const { stamps } = await collect(engine, source, sustainedMs, signal);
    const window = sustainedMs / 4;
    const first = stamps[0] ?? 0;
    const last = stamps[stamps.length - 1] ?? 0;
    sustained = {
      kind: best.kind,
      size: best.size,
      seconds: Math.round((last - first) / 1000),
      firstFps: fpsFrom(stamps.filter((t) => t - first <= window)),
      lastFps: fpsFrom(stamps.filter((t) => last - t <= window)),
    };
  }

  const { width, height } = source.size();
  onProgress({ label: 'Finished', done: total, total });
  return {
    commit: __COMMIT__,
    source: source.kind,
    frame: `${width}×${height}`,
    gpu: engine.gpu.name,
    f16: engine.gpu.f16,
    graphCapture,
    userAgent: navigator.userAgent,
    results,
    failures,
    best,
    sustained,
    verdict: verdict(best, sustained),
  };
}
