// Puts every runtime file the page needs on our own origin, so nothing is
// loaded from a third party while someone's camera is on.
import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'public', 'vendor');
const mod = (...p) => join(root, 'node_modules', ...p);

const files = [
  [mod('onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs'), 'ort'],
  [mod('onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm'), 'ort'],
  [mod('@mediapipe/tasks-vision/wasm/vision_wasm_internal.js'), 'mediapipe'],
  [mod('@mediapipe/tasks-vision/wasm/vision_wasm_internal.wasm'), 'mediapipe'],
];

const models = [
  {
    name: 'face_landmarker.task',
    url: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    sha256: '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
  },
  {
    name: 'hair_segmenter.tflite',
    url: 'https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite',
    sha256: '2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84',
  },
];

const sha = (buf) => createHash('sha256').update(buf).digest('hex');

for (const [src, dir] of files) {
  const target = join(out, dir);
  await mkdir(target, { recursive: true });
  await cp(src, join(target, src.split('/').pop()));
}

await mkdir(join(out, 'models'), { recursive: true });
await Promise.all(
  models.map(async ({ name, url, sha256 }) => {
    const path = join(out, 'models', name);
    const existing = await readFile(path).catch(() => null);
    if (existing && sha(existing) === sha256) return;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    if (sha(buf) !== sha256) throw new Error(`${name}: checksum mismatch`);
    await writeFile(path, buf);
  }),
);
// The page shows download progress, and servers only report compressed sizes.
const large = [
  'ort/ort-wasm-simd-threaded.asyncify.wasm',
  'mediapipe/vision_wasm_internal.wasm',
  ...models.map(({ name }) => `models/${name}`),
];
const sizes = await Promise.all(
  large.map(async (path) => ({
    path: `vendor/${path}`,
    bytes: (await stat(join(out, path))).size,
  })),
);
await writeFile(join(out, 'files.json'), JSON.stringify(sizes));
console.log('vendor files ready');
