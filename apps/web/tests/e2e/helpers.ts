import type { Page } from '@playwright/test';

/** Smallest network and shortest run: CI has no real GPU. */
export const QUICK = '?size=256&quick=1';

/** Collects console errors and every request the page makes. */
export function watch(page: Page): { errors: string[]; requests: string[] } {
  const errors: string[] = [];
  const requests: string[] = [];
  page.on('console', (m) => {
    // MediaPipe writes its start-up notes to the error channel.
    if (m.type() === 'error' && !m.text().startsWith('INFO:')) errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('request', (r) => requests.push(r.url()));
  return { errors, requests };
}
