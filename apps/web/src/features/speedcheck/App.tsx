import { useRef } from 'react';
import type { ViewOptions } from '../../render/compositor';
import { ReportSheet } from './ReportSheet';
import { session } from './session';
import { useStore } from './store';
import { button, quietButton } from './styles';

const LAYERS: readonly { key: keyof ViewOptions; label: string }[] = [
  { key: 'guide', label: '3D shape' },
  { key: 'hairMask', label: 'Detected hair' },
  { key: 'modelOutput', label: 'Raw model output' },
];

function loadingLabel(loaded: number): string {
  return loaded < 1 ? `Downloading… ${Math.floor(loaded * 100)}%` : 'Starting the models…';
}

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const s = useStore();
  const showing = s.phase === 'live' || s.phase === 'checking' || s.phase === 'report';

  const start = (mode: 'camera' | 'demo') => (): void => {
    if (canvas.current) void session.start(canvas.current, mode);
  };

  return (
    <main className="fixed inset-0 overflow-hidden bg-ink-950 text-ink-100">
      <canvas
        ref={canvas}
        width={2}
        height={2}
        role="img"
        aria-label={s.mode === 'demo' ? 'Live preview of the demo face' : 'Live camera preview'}
        className={`h-full w-full object-contain ${s.mirrored ? '-scale-x-100' : ''} ${showing ? '' : 'invisible'}`}
      />

      {(s.phase === 'start' || s.phase === 'loading' || s.phase === 'error') && (
        <div className="absolute inset-0 flex items-center justify-center overflow-y-auto px-6 py-10">
          <div className="w-full max-w-md">
            <p className="text-sm font-medium text-brass-400">Strand, phase 0</p>
            <h1 className="mt-2 text-4xl font-semibold tracking-tight text-balance">
              Can this device paint hair live?
            </h1>
            <p className="mt-4 text-ink-300 text-pretty">
              This page tracks your head and runs an untrained copy of the Strand network on every
              frame to time it. The dark cap shows where hair will go. It is a placeholder, not the
              finished look.
            </p>

            {s.phase === 'error' && (
              <p role="alert" className="mt-5 rounded-2xl bg-ink-800 p-4 text-bad">
                {s.error}
              </p>
            )}

            <div className="mt-7 flex flex-col gap-3">
              <button
                type="button"
                className={button}
                disabled={s.phase === 'loading'}
                onClick={start('camera')}
              >
                {s.phase === 'loading' ? loadingLabel(s.loaded) : 'Use my camera'}
              </button>
              <button
                type="button"
                className={quietButton}
                disabled={s.phase === 'loading'}
                onClick={start('demo')}
              >
                Watch the demo face
              </button>
            </div>
            <p className="mt-5 text-sm text-ink-300">
              Video is processed on this device. It is never uploaded or saved. The first visit
              downloads about 19 MB.
            </p>
          </div>
        </div>
      )}

      {showing && (
        <div className="absolute inset-x-0 top-0 flex items-start justify-between gap-3 bg-gradient-to-b from-ink-950/80 to-transparent px-4 pt-[max(0.75rem,env(safe-area-inset-top))] pb-8">
          <div aria-live="off" className="text-sm tabular-nums">
            <p className="text-lg font-semibold" data-testid="fps">
              {s.fps.toFixed(0)} fps
            </p>
            <p className="text-ink-300">
              {s.times
                ? `${s.modelLabel}: ${s.times.total.toFixed(0)} ms, model ${s.times.model.toFixed(0)} ms`
                : 'Waiting for a face'}
            </p>
          </div>
          <p role="status" className="sr-only">
            {s.faceFound ? 'Face found' : 'No face in view'}
          </p>
          {s.phase === 'live' && (
            <div className="flex gap-2">
              {s.mode === 'camera' && (
                <button type="button" className={quietButton} onClick={() => void session.flip()}>
                  Flip camera
                </button>
              )}
              <button type="button" className={quietButton} onClick={() => void session.stop()}>
                Stop
              </button>
            </div>
          )}
        </div>
      )}

      {s.phase === 'live' && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 bottom-0 h-48 bg-gradient-to-t from-ink-950/90 to-transparent"
        />
      )}
      <div className="absolute inset-x-0 bottom-0 mx-auto max-w-lg sm:bottom-4">
        {s.phase === 'live' && (
          <div className="px-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
            <fieldset className="flex flex-wrap justify-center gap-2">
              <legend className="sr-only">Layers to show</legend>
              {LAYERS.map(({ key, label }) => (
                <label
                  key={key}
                  className="flex min-h-11 cursor-pointer items-center rounded-full bg-ink-800/90 px-4 text-sm has-checked:bg-ink-100 has-checked:text-ink-950 has-focus-visible:outline-2 has-focus-visible:outline-brass-400"
                >
                  <input
                    type="checkbox"
                    className="sr-only"
                    checked={s.view[key]}
                    onChange={(e) => s.set({ view: { ...s.view, [key]: e.target.checked } })}
                  />
                  {label}
                </label>
              ))}
            </fieldset>
            <button
              type="button"
              className={`${button} mt-3 w-full`}
              onClick={() => void session.check()}
            >
              Run the speed check (about 90 seconds)
            </button>
          </div>
        )}

        {s.phase === 'checking' && (
          <div className="rounded-t-3xl bg-ink-900/95 px-5 pt-5 pb-[max(1.25rem,env(safe-area-inset-bottom))] sm:rounded-3xl">
            <p role="status" className="font-medium text-pretty">
              {s.progress?.label ?? 'Getting ready'}
            </p>
            <progress
              className="mt-3 h-2 w-full"
              aria-label="Speed check progress"
              value={s.progress?.done ?? 0}
              max={s.progress?.total ?? 1}
            />
            <div className="mt-3 flex items-center justify-between gap-4">
              <p className="text-sm text-ink-300">Keep your face in view.</p>
              <button type="button" className={quietButton} onClick={() => session.cancelCheck()}>
                Cancel
              </button>
            </div>
          </div>
        )}

        {s.phase === 'report' && s.report && (
          <ReportSheet report={s.report} onClose={() => s.set({ phase: 'live' })} />
        )}
      </div>
    </main>
  );
}
