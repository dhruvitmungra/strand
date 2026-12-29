import { asset } from '../util/asset';

export type Facing = 'user' | 'environment';

/** Anything that can feed frames to the pipeline. */
export interface FrameSource {
  readonly kind: 'camera' | 'demo';
  readonly element: HTMLVideoElement | HTMLCanvasElement;
  /** True when the preview should read like a mirror (front camera only). */
  readonly mirrored: boolean;
  size(): { width: number; height: number };
  /** Resolves when a new frame is ready to be read. */
  next(): Promise<void>;
  stop(): void;
}

export class CameraError extends Error {
  constructor(
    readonly reason: 'denied' | 'missing' | 'busy' | 'unsupported' | 'unknown',
    message: string,
  ) {
    super(message);
    this.name = 'CameraError';
  }
}

function toCameraError(error: unknown): CameraError {
  const name = error instanceof DOMException ? error.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return new CameraError(
        'denied',
        'Camera access is blocked. Allow the camera for this site in your browser settings, then try again.',
      );
    case 'NotFoundError':
    case 'OverconstrainedError':
      return new CameraError('missing', 'No camera was found on this device.');
    case 'NotReadableError':
    case 'AbortError':
      return new CameraError('busy', 'Another app is using the camera. Close it, then try again.');
    default:
      return new CameraError('unknown', 'The camera could not be started.');
  }
}

export async function openCamera(facing: Facing): Promise<FrameSource> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new CameraError('unsupported', 'This browser cannot open a camera on this page.');
  }

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30 },
      },
    });
  } catch (error) {
    throw toCameraError(error);
  }

  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  try {
    await video.play();
  } catch (error) {
    for (const track of stream.getTracks()) track.stop();
    throw toCameraError(error);
  }

  // Laptops usually ignore facingMode, so trust what the track reports.
  const actual = stream.getVideoTracks()[0]?.getSettings().facingMode;
  let stopped = false;

  return {
    kind: 'camera',
    element: video,
    mirrored: (actual ?? facing) !== 'environment',
    size: () => ({ width: video.videoWidth, height: video.videoHeight }),
    next: () =>
      new Promise((resolve) => {
        if (stopped) resolve();
        else if ('requestVideoFrameCallback' in video) {
          video.requestVideoFrameCallback(() => resolve());
        } else requestAnimationFrame(() => resolve());
      }),
    stop: () => {
      stopped = true;
      for (const track of stream.getTracks()) track.stop();
      video.srcObject = null;
    },
  };
}

const DEMO_SIZE = { width: 720, height: 960 };

/** A synthetic portrait with gentle movement, for people who skip the camera. */
export async function openDemo(): Promise<FrameSource> {
  const image = new Image();
  image.src = asset('demo/face.jpg');
  await image.decode();

  const canvas = document.createElement('canvas');
  canvas.width = DEMO_SIZE.width;
  canvas.height = DEMO_SIZE.height;
  const ctx = canvas.getContext('2d', { alpha: false });
  if (!ctx) throw new Error('2D canvas is unavailable');

  const cover = Math.max(canvas.width / image.width, canvas.height / image.height) * 1.08;
  let last = 0;

  const draw = (now: number): void => {
    const t = now / 1000;
    // Small enough that the picture's edges and the top of the hair stay put.
    const scale = cover * (1.02 + 0.02 * Math.sin(t * 0.7));
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.translate(
      canvas.width / 2 + 45 * Math.sin(t * 0.9),
      canvas.height / 2 + 16 + 8 * Math.sin(t * 1.3),
    );
    ctx.rotate(0.03 * Math.sin(t * 0.8));
    ctx.scale(scale, scale);
    ctx.drawImage(image, -image.width / 2, -image.height / 2);
  };
  draw(0);

  return {
    kind: 'demo',
    element: canvas,
    mirrored: false,
    size: () => DEMO_SIZE,
    // Paced like a 30 fps camera so timings stay comparable.
    next: () =>
      new Promise((resolve) => {
        const tick = (now: number): void => {
          if (now - last < 31) {
            requestAnimationFrame(tick);
            return;
          }
          last = now;
          draw(now);
          resolve();
        };
        requestAnimationFrame(tick);
      }),
    stop: () => {},
  };
}
