import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defaultClientConditions, type Plugin } from 'vite';
import { defineConfig } from 'vitest/config';
import { noTelemetry } from './scripts/no-telemetry.ts';

// GitHub Pages serves the site from /<repo>/; everything else serves from root.
const base = process.env.BASE_PATH ?? '/';

/**
 * The privacy promise, enforced by the browser: the page may only talk to its
 * own origin, so camera data has nowhere else to go.
 */
const CSP = [
  "default-src 'self'",
  "script-src 'self' 'wasm-unsafe-eval' blob:",
  "worker-src 'self' blob:",
  "style-src 'self' 'unsafe-inline'",
  "img-src 'self' blob: data:",
  "media-src 'self' blob: mediastream:",
  "connect-src 'self' blob: data:",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
].join('; ');

const csp: Plugin = {
  name: 'strand-csp',
  apply: 'build',
  transformIndexHtml: () => [
    {
      tag: 'meta',
      attrs: { 'http-equiv': 'Content-Security-Policy', content: CSP },
      injectTo: 'head-prepend',
    },
  ],
};

export default defineConfig({
  base,
  plugins: [noTelemetry(), react(), tailwindcss(), csp],
  define: { __COMMIT__: JSON.stringify((process.env.GITHUB_SHA ?? 'local').slice(0, 7)) },
  resolve: {
    // Load the GPU runtime's .wasm from our own origin instead of inlining it.
    conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
  },
  build: {
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes('node_modules/three')) return 'three';
          if (id.includes('node_modules/onnxruntime')) return 'onnx';
          if (id.includes('node_modules/@mediapipe')) return 'mediapipe';
          return null;
        },
      },
    },
  },
  test: { include: ['tests/unit/**/*.test.ts'] },
});
