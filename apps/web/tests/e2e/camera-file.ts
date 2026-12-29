import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

export const CAMERA_FILE = join(import.meta.dirname, '../../test-results-assets/camera.mjpeg');

/** Chromium can play a file as the camera. MJPEG is just JPEGs in a row. */
export default function globalSetup(): void {
  const face = readFileSync(join(import.meta.dirname, '../../public/demo/face.jpg'));
  mkdirSync(dirname(CAMERA_FILE), { recursive: true });
  writeFileSync(CAMERA_FILE, Buffer.concat(Array.from({ length: 30 }, () => face)));
}
