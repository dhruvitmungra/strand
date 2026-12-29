import { defineConfig } from '@playwright/test';

const base = process.env.BASE_PATH ?? '/';

export default defineConfig({
  testDir: 'tests/e2e',
  // Software rendering in CI is slow, and one browser at a time keeps it steady.
  timeout: 240_000,
  expect: { timeout: 120_000 },
  workers: 1,
  forbidOnly: Boolean(process.env.CI),
  reporter: process.env.CI ? [['list'], ['html', { open: 'never' }]] : 'list',
  use: {
    baseURL: `http://localhost:4173${base}`,
    viewport: { width: 393, height: 852 },
    trace: 'retain-on-failure',
    // Full Chromium: the slim headless build has no WebGPU.
    channel: 'chromium',
    launchOptions: {
      args: [
        '--enable-unsafe-webgpu',
        '--use-webgpu-adapter=swiftshader',
        '--enable-unsafe-swiftshader',
        '--ignore-gpu-blocklist',
      ],
    },
  },
  webServer: {
    command: 'npm run preview',
    url: `http://localhost:4173${base}`,
    reuseExistingServer: !process.env.CI,
  },
});
