import { runSpeedCheck, type SpeedCheckOptions } from '../../bench/runSpeedCheck';
import { type FrameSource, openCamera, openDemo } from '../../camera/source';
import { Engine } from '../../strand/engine';
import type { ModelKind, ModelSize } from '../../strand/model';
import { fpsFrom } from '../../util/stats';
import { useStore } from './store';

const { getState } = useStore;

/** `?size=256&kind=mobile&quick=1` overrides defaults, mainly for tests. */
function settings(): { kind: ModelKind; size: ModelSize; quick: boolean } {
  const q = new URLSearchParams(window.location.search);
  const size = Number(q.get('size'));
  return {
    kind: q.get('kind') === 'conv' ? 'conv' : 'mobile',
    size: size === 256 || size === 512 ? size : 384,
    quick: q.has('quick'),
  };
}

const QUICK: Partial<SpeedCheckOptions> = {
  configs: [{ kind: 'mobile', size: 256 }],
  warmupMs: 0,
  measureMs: 500,
  sustainedMs: 500,
};

/** Stops the screen from locking. Browsers drop the lock whenever the page is hidden. */
function keepAwake(): () => void {
  let lock: WakeLockSentinel | null = null;
  let done = false;
  const request = async (): Promise<void> => {
    if (document.visibilityState !== 'visible') return;
    lock = (await navigator.wakeLock?.request('screen').catch(() => null)) ?? null;
    if (done) void lock?.release();
  };
  document.addEventListener('visibilitychange', request);
  void request();
  return () => {
    done = true;
    document.removeEventListener('visibilitychange', request);
    void lock?.release();
  };
}

/** Owns the engine, the camera and the frame loop for the whole page. */
class Session {
  private engine: Engine | null = null;
  private loading: Promise<Engine> | null = null;
  private source: FrameSource | null = null;
  private loop: Promise<void> | null = null;
  private running = false;
  private abort: AbortController | null = null;

  async start(canvas: HTMLCanvasElement, mode: 'camera' | 'demo'): Promise<void> {
    const { facing, set } = getState();
    set({ phase: 'loading', mode, error: '' });
    // Download while the browser is still asking about the camera.
    this.loading ??= this.createEngine(canvas);
    const { loading } = this;
    loading.catch(() => {
      // Let the next tap try again. The error itself is reported below.
      this.loading = null;
    });
    try {
      this.source = mode === 'demo' ? await openDemo() : await openCamera(facing);
      set({ mirrored: this.source.mirrored });
      this.engine = await loading;
      const { kind, size } = settings();
      const model = await this.engine.useModel(kind, size);
      set({ phase: 'live', modelLabel: `${model.entry.kind} ${model.entry.size}` });
      this.play();
    } catch (error) {
      this.fail(error);
    }
  }

  private async createEngine(canvas: HTMLCanvasElement): Promise<Engine> {
    const { set } = getState();
    set({ loaded: 0 });
    const engine = await Engine.create(canvas, settings(), (loaded) => set({ loaded }));
    // Phones reset the GPU when memory runs low, and nothing on it survives.
    void engine.gpu.device.lost.then(() => {
      this.fail(
        new Error('The graphics chip was reset, often because memory ran low. Reload the page.'),
      );
    });
    return engine;
  }

  async flip(): Promise<void> {
    const { facing, set } = getState();
    const next = facing === 'user' ? 'environment' : 'user';
    await this.pause();
    // Phones allow one open camera at a time, so close before reopening.
    this.source?.stop();
    try {
      this.source = await openCamera(next);
      set({ facing: next, mirrored: this.source.mirrored });
      this.play();
    } catch (error) {
      this.fail(error);
    }
  }

  async check(): Promise<void> {
    const { set } = getState();
    if (!this.engine || !this.source) return;
    await this.pause();
    const abort = new AbortController();
    this.abort = abort;
    set({ phase: 'checking', progress: null, report: null });
    const release = keepAwake();
    try {
      const report = await runSpeedCheck(this.engine, this.source, {
        ...(settings().quick ? QUICK : {}),
        signal: abort.signal,
        onProgress: (progress) => set({ progress }),
      });
      const active = this.engine.activeModel?.entry;
      set({
        phase: 'report',
        report,
        modelLabel: active ? `${active.kind} ${active.size}` : '',
      });
      this.play();
    } catch (error) {
      if (!abort.signal.aborted) this.fail(error);
      else if (this.source) {
        set({ phase: 'live' });
        this.play();
      }
    } finally {
      release();
      this.abort = null;
    }
  }

  cancelCheck(): void {
    this.abort?.abort();
  }

  /** Returns to the start screen and turns the camera off. */
  async stop(): Promise<void> {
    await this.pause();
    this.source?.stop();
    this.source = null;
    getState().set({ phase: 'start', report: null, error: '' });
  }

  private play(): void {
    this.running = true;
    this.loop = this.frames();
  }

  private async pause(): Promise<void> {
    this.running = false;
    await this.loop;
  }

  private async frames(): Promise<void> {
    const { engine, source } = this;
    if (!engine || !source) return;
    const stamps: number[] = [];
    let lastUpdate = 0;
    try {
      while (this.running) {
        await source.next();
        if (!this.running) break;
        engine.view = getState().view;
        const frame = await engine.step(source);
        if (!frame) continue;
        stamps.push(frame.doneAt);
        if (stamps.length > 30) stamps.shift();
        if (frame.doneAt - lastUpdate > 400) {
          lastUpdate = frame.doneAt;
          getState().set({
            faceFound: frame.faceFound,
            fps: fpsFrom(stamps),
            times: frame.faceFound ? frame.times : null,
          });
        }
      }
    } catch (error) {
      this.fail(error);
    }
  }

  private fail(error: unknown): void {
    // Keep the first message: one failure often sets off others.
    if (getState().phase === 'error') return;
    console.error(error);
    this.running = false;
    this.abort?.abort();
    this.source?.stop();
    this.source = null;
    getState().set({
      phase: 'error',
      error: error instanceof Error ? error.message : 'Something went wrong.',
    });
  }
}

export const session = new Session();
