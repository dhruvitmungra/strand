import type { Point } from '../perception/tracker';

/** A square, possibly rotated window around the head, in frame pixels. */
export interface HeadCrop {
  cx: number;
  cy: number;
  size: number;
  /** Radians, clockwise on screen. */
  angle: number;
}

/** Row-major 2x3 matrix. Maps (x, y) to (a*x + b*y + c, d*x + e*y + f). */
export type Affine = readonly [number, number, number, number, number, number];

// Indices into MediaPipe's face mesh.
const EYE_A = 33;
const EYE_B = 263;
const FOREHEAD = 10;
const CHIN = 152;
const SIDE_A = 234;
const SIDE_B = 454;

const CROP_PER_FACE = 2;
const SHIFT_UP = 0.15;

function px(points: readonly Point[], i: number, w: number, h: number): Point {
  const p = points[i];
  if (!p) throw new Error(`missing face point ${i}`);
  return { x: p.x * w, y: p.y * h };
}

const dist = (a: Point, b: Point): number => Math.hypot(a.x - b.x, a.y - b.y);

/** Window that holds the whole head with room for hair above and beard below. */
export function headCrop(points: readonly Point[], width: number, height: number): HeadCrop {
  const at = (i: number): Point => px(points, i, width, height);
  const eyeA = at(EYE_A);
  const eyeB = at(EYE_B);
  const top = at(FOREHEAD);
  const chin = at(CHIN);

  const angle = Math.atan2(eyeB.y - eyeA.y, eyeB.x - eyeA.x);
  // Looking down shortens the face and turning narrows it, so use whichever
  // measure is currently less foreshortened.
  const face = Math.max(dist(top, chin), dist(at(SIDE_A), at(SIDE_B)) * 1.25);

  const up = { x: Math.sin(angle), y: -Math.cos(angle) };
  return {
    cx: (top.x + chin.x) / 2 + up.x * face * SHIFT_UP,
    cy: (top.y + chin.y) / 2 + up.y * face * SHIFT_UP,
    size: face * CROP_PER_FACE,
    angle,
  };
}

/** Maps crop coordinates (0..1) to frame texture coordinates (0..1). */
export function cropToFrame(crop: HeadCrop, width: number, height: number): Affine {
  const cos = Math.cos(crop.angle) * crop.size;
  const sin = Math.sin(crop.angle) * crop.size;
  return [
    cos / width,
    -sin / width,
    (crop.cx - cos / 2 + sin / 2) / width,
    sin / height,
    cos / height,
    (crop.cy - sin / 2 - cos / 2) / height,
  ];
}

export function invert(m: Affine): Affine {
  const [a, b, c, d, e, f] = m;
  const det = a * e - b * d;
  if (Math.abs(det) < 1e-12) throw new Error('crop has no area');
  return [
    e / det,
    -b / det,
    (b * f - e * c) / det,
    -d / det,
    a / det,
    (d * c - a * f) / det,
  ];
}

export const apply = (m: Affine, p: Point): Point => ({
  x: m[0] * p.x + m[1] * p.y + m[2],
  y: m[3] * p.x + m[4] * p.y + m[5],
});
