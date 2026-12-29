import type { SpeedReport } from './runSpeedCheck';

const ms = (v: number): string => (Number.isFinite(v) ? v.toFixed(1) : '-');

/** Plain-text report for pasting into a chat or an issue. */
export function reportText(r: SpeedReport): string {
  const lines = [
    `Strand speed check (${r.commit}): ${r.verdict.toUpperCase()}`,
    `Source ${r.source} ${r.frame} | GPU ${r.gpu} | 16-bit ${r.f16 ? 'yes' : 'no'} | capture ${r.graphCapture ? 'yes' : 'no'}`,
    r.userAgent,
    '',
    'network size | fps | frame ms (p95) | face hair guide prepare model draw',
    ...r.results.map((x) => {
      const s = x.stages;
      return `${x.kind} ${x.size} | ${x.fps.toFixed(1)} | ${ms(x.frameMs)} (${ms(x.slowFrameMs)}) | ${[
        s.face,
        s.hair,
        s.guide,
        s.prepare,
        s.model,
        s.draw,
      ]
        .map(ms)
        .join(' ')}`;
    }),
  ];
  if (r.sustained) {
    const s = r.sustained;
    lines.push(
      '',
      `Sustained ${s.kind} ${s.size} for ${s.seconds}s: ${s.firstFps.toFixed(1)} fps at start, ${s.lastFps.toFixed(1)} fps at end`,
    );
  }
  for (const f of r.failures) lines.push(`FAILED ${f}`);
  return lines.join('\n');
}
