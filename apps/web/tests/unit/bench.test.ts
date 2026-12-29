import { describe, expect, it } from 'vitest';
import { reportText } from '../../src/bench/report';
import { chooseBest, type ConfigResult, summarise, verdict } from '../../src/bench/verdict';
import type { StageTimes } from '../../src/strand/engine';
import { fpsFrom, mean, percentile } from '../../src/util/stats';

const times = (total: number): StageTimes => ({
  face: 1, hair: 1, guide: 1, prepare: 1, model: total - 5, draw: 1, total,
});
const result = (size: 256 | 384 | 512, fps: number, kind: 'mobile' | 'conv' = 'mobile'): ConfigResult =>
  summarise({ kind, size }, fps, [times(1000 / fps)]);

describe('stats', () => {
  it('computes averages, percentiles and frame rate', () => {
    expect(mean([3, 1, 2])).toBe(2);
    expect(percentile([3, 1, 2], 0.5)).toBe(2);
    expect(percentile([0, 10], 0.95)).toBeCloseTo(9.5);
    expect(fpsFrom([0, 50, 100])).toBe(20);
    expect(fpsFrom([5])).toBe(0);
  });
});

describe('verdict', () => {
  it('prefers the sharpest setting that is fast enough', () => {
    expect(chooseBest([result(256, 30), result(384, 24), result(512, 12)])?.size).toBe(384);
  });

  it('breaks ties with the faster network', () => {
    expect(chooseBest([result(512, 21), result(512, 28, 'conv')])?.kind).toBe('conv');
  });

  it('fails when nothing is fast enough', () => {
    expect(verdict(chooseBest([result(256, 10)]), null)).toBe('fail');
  });

  it('asks for a smaller size when the device slows down', () => {
    const best = result(512, 25);
    const sustained = { kind: 'mobile', size: 512, seconds: 45, firstFps: 25, lastFps: 14 } as const;
    expect(verdict(best, sustained)).toBe('shrink');
    expect(verdict(best, { ...sustained, lastFps: 24 })).toBe('pass');
  });
});

it('the report names every setting and failure', () => {
  const r = result(256, 30);
  const text = reportText({
    commit: 'abc1234', source: 'demo', frame: '720×960', gpu: 'test', f16: true,
    graphCapture: false, userAgent: 'agent', results: [r], failures: ['conv 512: lost'],
    best: r, sustained: null, verdict: 'shrink',
  });
  expect(text).toContain('mobile 256 | 30.0');
  expect(text).toContain('FAILED conv 512: lost');
});
