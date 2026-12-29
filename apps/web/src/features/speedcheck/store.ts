import { create } from 'zustand';
import type { Progress, SpeedReport } from '../../bench/runSpeedCheck';
import type { Facing } from '../../camera/source';
import type { ViewOptions } from '../../render/compositor';
import type { StageTimes } from '../../strand/engine';

export type Phase = 'start' | 'loading' | 'live' | 'checking' | 'report' | 'error';

interface State {
  phase: Phase;
  mode: 'camera' | 'demo';
  /** Share of the first download that has arrived, 0..1. */
  loaded: number;
  facing: Facing;
  mirrored: boolean;
  faceFound: boolean;
  fps: number;
  times: StageTimes | null;
  modelLabel: string;
  view: ViewOptions;
  progress: Progress | null;
  report: SpeedReport | null;
  error: string;
  set(patch: Partial<Omit<State, 'set'>>): void;
}

export const useStore = create<State>((set) => ({
  phase: 'start',
  mode: 'camera',
  loaded: 0,
  facing: 'user',
  mirrored: false,
  faceFound: false,
  fps: 0,
  times: null,
  modelLabel: '',
  view: { guide: true, hairMask: false, modelOutput: false },
  progress: null,
  report: null,
  error: '',
  set: (patch) => set(patch),
}));
