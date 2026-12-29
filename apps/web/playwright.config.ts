import { defineConfig } from '@playwright/test';
import { CAMERA_FILE } from './tests/e2e/camera-file';

const base = process.env.BASE_PATH ?? '/';

const GPU_ARGS = [
  '--enable-unsafe-webgpu',
  '--use-webgpu-adapter=swiftshader',
  '--enable-unsafe-swiftshader',
  '--ignore-gpu-blocklist',
  // Without Vulkan throughout, headless Chromium crashes when it shows a WebGPU canvas.
  '--enable-features=Vulkan',
  '--use-vulkan=swiftshader',
  '--use-angle=swiftshader',
  // A software GPU is slow enough to look hung, and Chromium would restart it.
  '--disable-gpu-watchdog',
];

export default defineConfig({
  testDir: 'tests/e2e',
  // Software rendering in CI is slow, and one browser at a time keeps it steady.
  timeout: 480_000,
  expect: { timeout: 180_000 },
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  reporter: 'list',
  use: {
    baseURL: `http://localhost:4173${base}`,
    viewport: { width: 393, height: 852 },
    trace: 'retain-on-failure',
    // Full Chromium: the slim headless build has no WebGPU.
    channel: 'chromium',
  },
  globalSetup: './tests/e2e/camera-file.ts',
  projects: [
    {
      name: 'demo',
      testMatch: 'demo.spec.ts',
      use: { launchOptions: { args: GPU_ARGS } },
    },
    {
      name: 'errors',
      testMatch: 'errors.spec.ts',
      use: { launchOptions: { args: GPU_ARGS } },
    },
    {
      name: 'camera',
      testMatch: 'camera.spec.ts',
      use: {
        permissions: ['camera'],
        launchOptions: {
          args: [
            ...GPU_ARGS,
            '--use-fake-device-for-media-stream',
            `--use-file-for-fake-video-capture=${CAMERA_FILE}`,
          ],
        },
      },
    },
  ],
  webServer: {
    command: 'npm run preview',
    url: `http://localhost:4173${base}`,
    reuseExistingServer: !process.env.CI,
  },
});
