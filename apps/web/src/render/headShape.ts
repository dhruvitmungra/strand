/**
 * A simple skull that matches MediaPipe's canonical face, in centimetres:
 * x to the subject's left, y up, z out of the face. Constants were read off
 * the canonical mesh (forehead, temples and ears) and average head sizes.
 */
export const SKULL = {
  centre: { x: 0, y: 3, z: -4 },
  radius: { x: 7.7, y: 10.3, z: 9.5 },
} as const;

/** Azimuth in degrees from straight ahead, and hairline height at that angle. */
const HAIRLINE: readonly (readonly [number, number])[] = [
  [0, 8.7],
  [30, 8.5],
  [52, 6.6],
  [68, 5.4],
  [80, 1.2],
  [96, 0.8],
  [112, 2.4],
  [130, -1.5],
  [150, -4.4],
  [180, -5.2],
];

/** Height of the natural hairline for a direction around the head. */
export function hairlineHeight(x: number, z: number): number {
  const degrees = Math.abs((Math.atan2(x, z) * 180) / Math.PI);
  for (let i = 1; i < HAIRLINE.length; i++) {
    const [a1, h1] = HAIRLINE[i] as readonly [number, number];
    if (degrees > a1) continue;
    const [a0, h0] = HAIRLINE[i - 1] as readonly [number, number];
    const t = (degrees - a0) / (a1 - a0);
    const s = t * t * (3 - 2 * t);
    return h0 + (h1 - h0) * s;
  }
  return (HAIRLINE[HAIRLINE.length - 1] as readonly [number, number])[1];
}
