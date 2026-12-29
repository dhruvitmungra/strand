import { describe, expect, it } from 'vitest';
import { OneEuro, Smoother } from '../../src/strand/stabilise';

const DT = 1 / 30;

describe('OneEuro', () => {
  it('starts exactly at the first value', () => {
    expect(new OneEuro().next(5, 0)).toBe(5);
  });

  it('damps jitter on a still head', () => {
    const f = new OneEuro();
    let worst = 0;
    for (let i = 0; i < 120; i++) {
      const out = f.next(10 + (i % 2 ? 0.1 : -0.1), i * DT);
      if (i > 30) worst = Math.max(worst, Math.abs(out - 10));
    }
    expect(worst).toBeLessThan(0.05);
  });

  it('keeps up with fast movement', () => {
    const f = new OneEuro(1.2, 0.25);
    let out = 0;
    for (let i = 0; i < 60; i++) out = f.next(i * 2, i * DT);
    expect(118 - out).toBeLessThan(3);
  });

  it('jumps to the new value after a reset', () => {
    const f = new OneEuro();
    f.next(0, 0);
    f.reset();
    expect(f.next(100, DT)).toBe(100);
  });
});

it('Smoother filters each number independently', () => {
  const s = new Smoother(2);
  s.next([0, 100], 0);
  const [a, b] = s.next([0, 100], DT);
  expect(a).toBe(0);
  expect(b).toBe(100);
});
