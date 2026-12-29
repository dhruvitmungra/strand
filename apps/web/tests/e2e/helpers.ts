import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Page } from '@playwright/test';

/** Chromium can play a file as the camera. MJPEG is just JPEGs in a row. */
export function fakeCameraFile(): string {
  const face = readFileSync(join(import.meta.dirname, '../../public/demo/face.jpg'));
  const dir = join(import.meta.dirname, '../../test-results-assets');
  mkdirSync(dir, { recursive: true });
  const path = join(dir, 'camera.mjpeg');
  writeFileSync(path, Buffer.concat(Array.from({ length: 30 }, () => face)));
  return path;
}

/** Collects console errors and every request the page makes. */
export function watch(page: Page): { errors: string[]; requests: string[] } {
  const errors: string[] = [];
  const requests: string[] = [];
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('request', (r) => requests.push(r.url()));
  return { errors, requests };
}
