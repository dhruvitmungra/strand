import type { FrameSource } from '../camera/source';
import { Tracker } from '../perception/tracker';
import { Compositor, type Rgb, type ViewOptions } from '../render/compositor';
import { HairGuide } from '../render/hairGuide';
import { cropToFrame, headCrop, invert } from './align';
import {
  createGpu,
  type GpuContext,
  loadManifest,
  type Manifest,
  type ModelKind,
  type ModelSize,
  pickModel,
  StrandModel,
} from './model';

/** Milliseconds spent on each part of one frame. */
export interface StageTimes {
  face: number;
  hair: number;
  guide: number;
  prepare: number;
  model: number;
  draw: number;
  total: number;
}

export interface FrameResult {
  faceFound: boolean;
  /** When the finished frame was ready, on the performance clock. */
  doneAt: number;
  times: StageTimes;
}

export class UnsupportedError extends Error {
  constructor() {
    super('This browser does not offer WebGPU, which the live model needs.');
    this.name = 'UnsupportedError';
  }
}

/** Hair shifts little between frames, so its mask is refreshed every other frame. */
const HAIR_MASK_EVERY = 2;

const HAIR_COLOUR: Rgb = [0.17, 0.12, 0.09];

/** Runs the whole pipeline, one frame at a time. */
export class Engine {
  view: ViewOptions = { guide: true, hairMask: false, modelOutput: false };
  private model: StrandModel | null = null;
  private width = 0;
  private height = 0;
  /** Frames since the hair mask was refreshed. */
  private hairMaskAge = Number.POSITIVE_INFINITY;

  private constructor(
    readonly gpu: GpuContext,
    readonly manifest: Manifest,
    private readonly tracker: Tracker,
    private readonly guide: HairGuide,
    private readonly compositor: Compositor,
  ) {}

  static async create(canvas: HTMLCanvasElement): Promise<Engine> {
    const gpu = await createGpu();
    if (!gpu) throw new UnsupportedError();
    const [manifest, tracker] = await Promise.all([loadManifest(), Tracker.create()]);
    return new Engine(gpu, manifest, tracker, new HairGuide(), new Compositor(gpu, canvas));
  }

  get activeModel(): StrandModel | null {
    return this.model;
  }

  async useModel(kind: ModelKind, size: ModelSize): Promise<StrandModel> {
    const entry = pickModel(this.manifest, { kind, size, f16: this.gpu.f16 });
    if (this.model?.entry.id === entry.id) return this.model;
    // Free the old one first: phones have little GPU memory to spare.
    this.compositor.setModel(null);
    await this.model?.dispose();
    this.model = null;
    const model = await StrandModel.load(this.gpu, entry);
    this.model = model;
    this.compositor.setModel(model);
    return model;
  }

  private async settle(): Promise<number> {
    await this.gpu.device.queue.onSubmittedWorkDone();
    return performance.now();
  }

  /** Processes the source's current frame and draws the result. */
  async step(source: FrameSource): Promise<FrameResult | null> {
    const { width, height } = source.size();
    if (width === 0 || height === 0) return null;
    if (width !== this.width || height !== this.height) {
      this.width = width;
      this.height = height;
      this.guide.resize(width, height);
      this.guide.reset();
      this.compositor.resize(width, height, this.guide.canvas);
    }

    const { element } = source;
    const start = performance.now();
    this.compositor.uploadFrame(element);
    const face = this.tracker.face(element);
    const faceAt = performance.now();

    if (!face) {
      this.guide.reset();
      this.hairMaskAge = Number.POSITIVE_INFINITY;
      this.compositor.draw(null, HAIR_COLOUR, this.view);
      const doneAt = await this.settle();
      return {
        faceFound: false,
        doneAt,
        times: {
          face: faceAt - start,
          hair: 0,
          guide: 0,
          prepare: 0,
          model: 0,
          draw: doneAt - faceAt,
          total: doneAt - start,
        },
      };
    }

    this.hairMaskAge += 1;
    if (this.hairMaskAge >= HAIR_MASK_EVERY) {
      this.compositor.uploadHair(this.tracker.hairMask(element));
      this.hairMaskAge = 0;
    }
    const hairAt = performance.now();

    this.guide.render(face.pose, start / 1000);
    this.compositor.uploadGuide(this.guide.canvas);
    const guideAt = performance.now();

    const toFrame = cropToFrame(headCrop(face.points, width, height), width, height);
    this.compositor.prepareInput(toFrame, HAIR_COLOUR);
    const prepareAt = await this.settle();

    await this.model?.run();
    const modelAt = await this.settle();

    this.compositor.draw(invert(toFrame), HAIR_COLOUR, this.view);
    const doneAt = await this.settle();

    return {
      faceFound: true,
      doneAt,
      times: {
        face: faceAt - start,
        hair: hairAt - faceAt,
        guide: guideAt - hairAt,
        prepare: prepareAt - guideAt,
        model: modelAt - prepareAt,
        draw: doneAt - modelAt,
        total: doneAt - start,
      },
    };
  }

  async dispose(): Promise<void> {
    this.compositor.setModel(null);
    await this.model?.dispose();
    this.compositor.dispose();
    this.guide.dispose();
    this.tracker.close();
  }
}
