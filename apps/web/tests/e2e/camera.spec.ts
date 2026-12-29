import { expect, test } from '@playwright/test';
import { QUICK, watch } from './helpers';

test('tracks a face, flips and turns the camera off', async ({ page }) => {
  const seen = watch(page);
  await page.addInitScript(() => {
    const tracks: MediaStreamTrack[] = [];
    Object.assign(window, { tracks });
    const open = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (c) => {
      const stream = await open(c);
      tracks.push(...stream.getTracks());
      return stream;
    };
  });
  const states = (): Promise<string[]> =>
    page.evaluate(() =>
      (window as unknown as { tracks: MediaStreamTrack[] }).tracks.map((t) => t.readyState),
    );

  await page.goto(`./${QUICK}`);
  await page.getByRole('button', { name: 'Use my camera' }).click();
  await expect(page.getByText('Face found')).toBeAttached();

  await page.getByRole('button', { name: 'Flip camera' }).click();
  await expect.poll(states).toEqual(['ended', 'live']);

  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByRole('button', { name: 'Use my camera' })).toBeVisible();
  expect(await states()).toEqual(['ended', 'ended']);
  expect(seen.errors).toEqual([]);
});
