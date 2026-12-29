import { expect, test } from '@playwright/test';
import { QUICK } from './helpers';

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

test('explains a failed download and lets people retry', async ({ page }) => {
  await page.route('**/hair_segmenter.tflite', (route) => route.abort());
  await page.goto(`./${QUICK}`);
  await page.getByRole('button', { name: 'Watch the demo face' }).click();
  await expect(page.getByRole('alert')).toContainText('The download stopped');
  await expect(page.getByRole('button', { name: 'Watch the demo face' })).toBeEnabled();
});

test('explains what to do when the device resets its GPU', async ({ page }) => {
  await page.addInitScript(() => {
    const request = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (descriptor) {
      const device = await request.call(this, descriptor);
      Object.assign(window, { device });
      return device;
    };
  });
  await page.goto(`./${QUICK}`);
  await page.getByRole('button', { name: 'Watch the demo face' }).click();
  await expect(page.getByText('Face found')).toBeAttached();
  await page.evaluate(() => (window as unknown as { device: GPUDevice }).device.destroy());
  await expect(page.getByRole('alert')).toContainText('Reload the page');
});
