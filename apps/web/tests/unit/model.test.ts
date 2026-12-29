import { expect, it, vi } from 'vitest';

vi.mock('onnxruntime-web/webgpu', () => ({ env: { wasm: {}, webgpu: {} } }));
const { pickModel, sha256Hex } = await import('../../src/strand/model');

const entry = (precision: 'fp16' | 'fp32') => ({
  id: precision, file: '', kind: 'mobile' as const, size: 256 as const, precision,
  bytes: 0, sha256: '', params: 0, macs: 0,
});
const manifest = { version: 't', trained: false, models: [entry('fp16'), entry('fp32')] };

it('matches the precision the GPU supports', () => {
  expect(pickModel(manifest, { kind: 'mobile', size: 256, f16: true }).precision).toBe('fp16');
  expect(pickModel(manifest, { kind: 'mobile', size: 256, f16: false }).precision).toBe('fp32');
});

it('refuses a setting that was not exported', () => {
  expect(() => pickModel(manifest, { kind: 'conv', size: 256, f16: true })).toThrow(/No model/);
});

it('hashes like every other tool', async () => {
  const data = new TextEncoder().encode('abc');
  expect(await sha256Hex(data.buffer as ArrayBuffer)).toBe(
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );
});
