import { expect, test } from '@playwright/test';
import { fakeCameraFile, watch } from './helpers';

const QUICK = '?size=256&quick=1';

test('demo mode finds the face, runs the check and stays on its own origin', async ({
  page,
  baseURL,
}, info) => {
  const seen = watch(page);
  await page.goto(`./${QUICK}`);
  await page.getByRole('button', { name: 'Watch the demo face' }).click();
  await expect(page.getByText('Face found')).toBeAttached();
  await expect(page.getByText(/^mobile 256: \d+ ms/)).toBeVisible();
  await page.screenshot({ path: info.outputPath('live.png') });

  const loaded = seen.requests.length;
  await page.getByText('Detected hair').click();
  await page.getByText('Raw model output').click();
  await page.waitForTimeout(3000);
  await page.screenshot({ path: info.outputPath('layers.png') });

  await page.getByRole('button', { name: /Run the speed check/ }).click();
  await expect(page.getByRole('heading', { name: /Fast enough|Too slow/ })).toBeVisible();
  await page.getByText('Full results').click();
  const report = await page.getByTestId('report-text').innerText();
  expect(report).toMatch(/mobile 256 \| \d+\.\d \|/);
  expect(report).not.toContain('FAILED');
  await page.screenshot({ path: info.outputPath('report.png') });
  console.log(report);

  // The privacy promise: nothing is requested once the page is running.
  expect(seen.requests.slice(loaded)).toEqual([]);
  const own = new URL(baseURL ?? '').origin;
  const foreign = seen.requests.filter((u) => !/^(blob|data):/.test(u) && !u.startsWith(own));
  expect(foreign).toEqual([]);
  expect(seen.errors).toEqual([]);
});

test('says how to fix a blocked camera', async ({ page }) => {
  await page.goto('./');
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = () =>
      Promise.reject(new DOMException('denied', 'NotAllowedError'));
  });
  await page.getByRole('button', { name: 'Use my camera' }).click();
  await expect(page.getByRole('alert')).toContainText('Camera access is blocked');
  await expect(page.getByRole('button', { name: 'Use my camera' })).toBeEnabled();
});

test('says so when the browser has no WebGPU', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'gpu', { value: undefined });
  });
  await page.goto('./');
  await page.getByRole('button', { name: 'Watch the demo face' }).click();
  await expect(page.getByRole('alert')).toContainText('WebGPU');
});

test.describe('with a camera', () => {
  test.use({
    permissions: ['camera'],
    launchOptions: async ({ launchOptions }, use) => {
      await use({
        ...launchOptions,
        args: [
          ...(launchOptions.args ?? []),
          '--use-fake-device-for-media-stream',
          `--use-file-for-fake-video-capture=${fakeCameraFile()}`,
        ],
      });
    },
  });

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
});
