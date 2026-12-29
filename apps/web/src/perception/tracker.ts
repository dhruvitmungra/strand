import { FaceLandmarker, ImageSegmenter } from '@mediapipe/tasks-vision';
import { asset } from '../util/asset';

export interface Point {
  x: number;
  y: number;
}

export interface Face {
  /** 478 points in frame coordinates, 0..1. */
  points: readonly Point[];
  /** Column-major 4x4 pose of MediaPipe's canonical head, in centimetres. */
  pose: readonly number[];
}

export const MASK_SIZE = 256;
const HAIR_CLASS = 1;

type Source = HTMLVideoElement | HTMLCanvasElement;

/** Where to read each downloaded file. */
export interface TrackerFiles {
  wasm: string;
  face: string;
  hair: string;
}

async function withFallback<T>(make: (delegate: 'GPU' | 'CPU') => Promise<T>): Promise<T> {
  try {
    return await make('GPU');
  } catch {
    return make('CPU');
  }
}

/** Finds the face, its pose and the existing hair in each frame. */
export class Tracker {
  private readonly small: HTMLCanvasElement;
  private readonly smallCtx: CanvasRenderingContext2D;
  private readonly hair = new Uint8Array(MASK_SIZE * MASK_SIZE);
  private lastStamp = 0;

  private constructor(
    private readonly landmarker: FaceLandmarker,
    private readonly segmenter: ImageSegmenter,
  ) {
    this.small = document.createElement('canvas');
    this.small.width = MASK_SIZE;
    this.small.height = MASK_SIZE;
    const ctx = this.small.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('2D canvas is unavailable');
    this.smallCtx = ctx;
  }

  static async create(files: TrackerFiles): Promise<Tracker> {
    const runtime = {
      wasmLoaderPath: asset('vendor/mediapipe/vision_wasm_internal.js'),
      wasmBinaryPath: files.wasm,
    };
    const landmarker = await withFallback((delegate) =>
      FaceLandmarker.createFromOptions(runtime, {
        baseOptions: { modelAssetPath: files.face, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFacialTransformationMatrixes: true,
      }),
    );
    const segmenter = await withFallback((delegate) =>
      ImageSegmenter.createFromOptions(runtime, {
        baseOptions: { modelAssetPath: files.hair, delegate },
        runningMode: 'VIDEO',
        outputCategoryMask: false,
        outputConfidenceMasks: true,
      }),
    );
    return new Tracker(landmarker, segmenter);
  }

  /** MediaPipe rejects timestamps that do not increase. */
  private stamp(): number {
    this.lastStamp = Math.max(this.lastStamp + 1, performance.now());
    return this.lastStamp;
  }

  face(source: Source): Face | null {
    const result = this.landmarker.detectForVideo(source, this.stamp());
    const points = result.faceLandmarks[0];
    const pose = result.facialTransformationMatrixes[0]?.data;
    return points && pose ? { points, pose } : null;
  }

  /** Existing-hair confidence, 0..255, in a MASK_SIZE square covering the frame. */
  hairMask(source: Source): Uint8Array {
    // Shrinking first keeps the GPU-to-CPU copy of the result small.
    this.smallCtx.drawImage(source, 0, 0, MASK_SIZE, MASK_SIZE);
    this.segmenter.segmentForVideo(this.small, this.stamp(), (result) => {
      const mask = result.confidenceMasks?.[HAIR_CLASS]?.getAsFloat32Array();
      if (!mask) return;
      for (let i = 0; i < this.hair.length; i++) this.hair[i] = (mask[i] ?? 0) * 255;
    });
    return this.hair;
  }

  close(): void {
    this.landmarker.close();
    this.segmenter.close();
  }
}
