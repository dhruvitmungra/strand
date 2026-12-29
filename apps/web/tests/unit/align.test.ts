import { describe, expect, it } from 'vitest';
import type { Point } from '../../src/perception/tracker';
import { apply, cropToFrame, headCrop, invert } from '../../src/strand/align';

const W = 720;
const H = 1280;

/** A face with only the points the crop uses, rotated about its centre. */
function face(cx: number, cy: number, height: number, angle = 0): Point[] {
  const points: Point[] = Array.from({ length: 478 }, () => ({ x: 0, y: 0 }));
  const put = (i: number, dx: number, dy: number): void => {
    const x = cx + (dx * Math.cos(angle) - dy * Math.sin(angle)) * height;
    const y = cy + (dx * Math.sin(angle) + dy * Math.cos(angle)) * height;
    points[i] = { x: x / W, y: y / H };
  };
  put(33, -0.25, -0.1);
  put(263, 0.25, -0.1);
  put(10, 0, -0.5);
  put(152, 0, 0.5);
  put(234, -0.38, 0);
  put(454, 0.38, 0);
  return points;
}

describe('headCrop', () => {
  it('leaves room above for hair and below for a beard', () => {
    const crop = headCrop(face(360, 640, 400), W, H);
    expect(crop.size).toBeCloseTo(800);
    expect(crop.cx).toBeCloseTo(360);
    const top = crop.cy - crop.size / 2;
    const bottom = crop.cy + crop.size / 2;
    expect(640 - 200 - top).toBeGreaterThan(200);
    expect(bottom - (640 + 200)).toBeGreaterThan(100);
  });

  it('follows a tilted head', () => {
    const crop = headCrop(face(360, 640, 400, 0.3), W, H);
    expect(crop.angle).toBeCloseTo(0.3);
    expect(crop.size).toBeCloseTo(800);
    // The crop shifts towards the top of the head, not the top of the frame.
    expect(crop.cx).toBeGreaterThan(360);
  });

  it('does not shrink when the head turns and looks narrower', () => {
    const points = face(360, 640, 400);
    points[234] = { x: 320 / W, y: 640 / H };
    points[454] = { x: 400 / W, y: 640 / H };
    expect(headCrop(points, W, H).size).toBeCloseTo(800);
  });
});

describe('crop transforms', () => {
  const crop = { cx: 300, cy: 500, size: 400, angle: 0.4 };
  const m = cropToFrame(crop, W, H);

  it('puts the crop centre at the head centre', () => {
    const p = apply(m, { x: 0.5, y: 0.5 });
    expect(p.x * W).toBeCloseTo(300);
    expect(p.y * H).toBeCloseTo(500);
  });

  it('keeps the crop square in frame pixels', () => {
    const o = apply(m, { x: 0, y: 0 });
    const x = apply(m, { x: 1, y: 0 });
    const y = apply(m, { x: 0, y: 1 });
    const len = (a: Point, b: Point): number => Math.hypot((a.x - b.x) * W, (a.y - b.y) * H);
    expect(len(o, x)).toBeCloseTo(400);
    expect(len(o, y)).toBeCloseTo(400);
  });

  it('round-trips through its inverse', () => {
    const p = apply(invert(m), apply(m, { x: 0.2, y: 0.9 }));
    expect(p.x).toBeCloseTo(0.2);
    expect(p.y).toBeCloseTo(0.9);
  });

  it('rejects an empty crop', () => {
    expect(() => invert([0, 0, 0, 0, 0, 0])).toThrow();
  });
});
