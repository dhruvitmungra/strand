import { useState } from 'react';
import { reportText } from '../../bench/report';
import type { SpeedReport } from '../../bench/runSpeedCheck';
import { TARGET_FPS, type Verdict } from '../../bench/verdict';
import { button, quietButton } from './styles';

const HEADLINE: Record<Verdict, string> = {
  pass: 'Fast enough at full size',
  shrink: 'Fast enough at a smaller size',
  fail: 'Too slow on this device',
};

export function ReportSheet({ report, onClose }: { report: SpeedReport; onClose(): void }) {
  const [copied, setCopied] = useState(false);
  const text = reportText(report);
  const { best, sustained } = report;

  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section
      aria-labelledby="report-title"
      className="max-h-[78dvh] overflow-y-auto rounded-t-3xl bg-ink-900/95 px-5 pt-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] sm:rounded-3xl"
    >
      <h2 id="report-title" className="text-xl font-semibold text-balance">
        {HEADLINE[report.verdict]}
      </h2>
      <p className="mt-1 text-sm text-ink-300">
        {best
          ? `Best setting: ${best.size}×${best.size} at ${best.fps.toFixed(0)} fps.`
          : `No setting reached ${TARGET_FPS} fps.`}
        {sustained
          ? ` After ${sustained.seconds} seconds it ran at ${sustained.lastFps.toFixed(0)} fps.`
          : ''}
      </p>

      <table className="mt-4 w-full text-left text-sm tabular-nums">
        <thead className="text-ink-300">
          <tr>
            <th className="py-1 font-medium">Network</th>
            <th className="py-1 text-right font-medium">Fps</th>
            <th className="py-1 text-right font-medium">Whole frame</th>
            <th className="py-1 text-right font-medium">Model only</th>
          </tr>
        </thead>
        <tbody>
          {report.results.map((r) => (
            <tr key={`${r.kind}-${r.size}`} className="border-t border-ink-700">
              <td className="py-1.5">
                {r.kind} {r.size}
              </td>
              <td className={`py-1.5 text-right ${r.fps >= TARGET_FPS ? 'text-good' : 'text-bad'}`}>
                {r.fps.toFixed(1)}
              </td>
              <td className="py-1.5 text-right">{r.frameMs.toFixed(0)} ms</td>
              <td className="py-1.5 text-right">{r.stages.model.toFixed(0)} ms</td>
            </tr>
          ))}
        </tbody>
      </table>
      {report.failures.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-sm text-bad">
          {report.failures.map((f) => (
            <li key={f}>{f}</li>
          ))}
        </ul>
      )}

      <div className="mt-5 flex gap-3">
        <button type="button" className={`${button} flex-1`} onClick={copy}>
          {copied ? 'Copied' : 'Copy results'}
        </button>
        <button type="button" className={`${quietButton} flex-1`} onClick={onClose}>
          Back to live view
        </button>
      </div>
      <details className="mt-4 text-sm text-ink-300">
        <summary className="cursor-pointer py-2">Full results</summary>
        <pre data-testid="report-text" className="mt-1 overflow-x-auto text-xs whitespace-pre-wrap select-text">
          {text}
        </pre>
      </details>
    </section>
  );
}
