import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { runSpeedCheck } from '../../src/bench/runSpeedCheck';
import type { FrameSource } from '../../src/camera/source';
import type { Engine } from '../../src/strand/engine';

const FRAME_MS = 40;
let now = 0;

beforeEach(() => {
  now = 0;
  vi.spyOn(performance, 'now').mockImplementation(() => now);
  vi.stubGlobal('document', new EventTarget());
  vi.stubGlobal('__COMMIT__', 'test');
  vi.stubGlobal('navigator', { userAgent: 'test' });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const zero = { face: 0, hair: 0, guide: 0, prepare: 0, model: 0, draw: 0 };
const engine = {
  gpu: { name: 'test', f16: true },
  useModel: () => Promise.resolve({ captured: true }),
  step: () =>
    Promise.resolve({ faceFound: true, doneAt: now, times: { ...zero, total: FRAME_MS } }),
} as unknown as Engine;

function source(hiddenAtFrame: number): FrameSource {
  let frame = 0;
  return {
    kind: 'demo',
    size: () => ({ width: 2, height: 2 }),
    next: () => {
      now += FRAME_MS;
      frame += 1;
      if (frame === hiddenAtFrame) {
        document.dispatchEvent(new Event('visibilitychange'));
        now += 60_000;
      }
      return Promise.resolve();
    },
  } as unknown as FrameSource;
}

const check = (from: FrameSource) =>
  runSpeedCheck(engine, from, {
    configs: [{ kind: 'mobile', size: 256 }],
    warmupMs: 0,
    measureMs: 1000,
    sustainedMs: 1000,
    signal: new AbortController().signal,
    onProgress: () => {},
  });

it('measures the frame rate', async () => {
  const report = await check(source(0));
  expect(report.results[0]?.fps).toBeCloseTo(1000 / FRAME_MS);
});

it('starts a measurement again if the page was hidden', async () => {
  const report = await check(source(10));
  expect(report.results[0]?.fps).toBeCloseTo(1000 / FRAME_MS);
});
