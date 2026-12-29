import { expect, it } from 'vitest';
import { hairlineHeight } from '../../src/render/headShape';

it('is symmetric, high at the forehead and low at the neck', () => {
  expect(hairlineHeight(5, 3)).toBeCloseTo(hairlineHeight(-5, 3));
  expect(hairlineHeight(0, 10)).toBeCloseTo(8.7);
  expect(hairlineHeight(0, -10)).toBeCloseTo(-5.2);
});

it('has no sudden steps', () => {
  let last = hairlineHeight(0, 1);
  for (let deg = 1; deg <= 180; deg++) {
    const a = (deg * Math.PI) / 180;
    const h = hairlineHeight(Math.sin(a), Math.cos(a));
    expect(Math.abs(h - last)).toBeLessThan(0.8);
    last = h;
  }
});
