import * as ort from 'onnxruntime-web/webgpu';
import { asset } from '../util/asset';

export const IN_CHANNELS = 10;
export const OUT_CHANNELS = 4;

export type ModelKind = 'mobile' | 'conv';
export type ModelSize = 256 | 384 | 512;

export interface ModelEntry {
  id: string;
  file: string;
  kind: ModelKind;
  size: ModelSize;
  precision: 'fp16' | 'fp32';
  bytes: number;
  sha256: string;
  params: number;
  macs: number;
}

export interface Manifest {
  version: string;
  trained: boolean;
  models: ModelEntry[];
}

export function pickModel(
  manifest: Manifest,
  want: { kind: ModelKind; size: ModelSize; f16: boolean },
): ModelEntry {
  const precision = want.f16 ? 'fp16' : 'fp32';
  const found = manifest.models.find(
    (m) => m.kind === want.kind && m.size === want.size && m.precision === precision,
  );
  if (!found) throw new Error(`No model for ${want.kind} ${want.size} ${precision}`);
  return found;
}

export async function loadManifest(): Promise<Manifest> {
  const res = await fetch(asset('models/manifest.json'), { cache: 'no-cache' });
  if (!res.ok) throw new Error(`Model list failed to load (${res.status})`);
  return (await res.json()) as Manifest;
}

export async function sha256Hex(data: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function fetchVerified(entry: ModelEntry): Promise<ArrayBuffer> {
  // The checksum in the URL stops an old cached file from being reused.
  const res = await fetch(asset(`models/${entry.file}?v=${entry.sha256.slice(0, 12)}`));
  if (!res.ok) throw new Error(`${entry.id} failed to load (${res.status})`);
  const data = await res.arrayBuffer();
  if ((await sha256Hex(data)) !== entry.sha256) {
    throw new Error(`${entry.id} failed its checksum and was not used`);
  }
  return data;
}

export interface GpuContext {
  device: GPUDevice;
  f16: boolean;
  name: string;
}

/** One GPU device shared by our shaders and the model, so frames never leave the GPU. */
export async function createGpu(): Promise<GpuContext | null> {
  const adapter = await navigator.gpu
    ?.requestAdapter({ powerPreference: 'high-performance' })
    .catch(() => null);
  if (!adapter) return null;

  const wanted = ['shader-f16', 'subgroups'] as GPUFeatureName[];
  const { limits } = adapter;
  const device = await adapter.requestDevice({
    requiredFeatures: wanted.filter((f) => adapter.features.has(f)),
    requiredLimits: {
      maxBufferSize: limits.maxBufferSize,
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxStorageBuffersPerShaderStage: limits.maxStorageBuffersPerShaderStage,
      maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
      maxComputeInvocationsPerWorkgroup: limits.maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX: limits.maxComputeWorkgroupSizeX,
      maxComputeWorkgroupSizeY: limits.maxComputeWorkgroupSizeY,
      maxComputeWorkgroupSizeZ: limits.maxComputeWorkgroupSizeZ,
      maxComputeWorkgroupsPerDimension: limits.maxComputeWorkgroupsPerDimension,
    },
  });

  const { vendor, architecture, description } = adapter.info;
  const name = description || [vendor, architecture].filter(Boolean).join(' ') || 'unknown GPU';

  ort.env.wasm.wasmPaths = asset('vendor/ort/');
  // GitHub Pages cannot send the headers that multi-threading needs.
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = 'error';

  return { device, f16: device.features.has('shader-f16'), name };
}

/** A loaded network with fixed GPU input and output buffers. */
export class StrandModel {
  private constructor(
    readonly entry: ModelEntry,
    readonly input: GPUBuffer,
    readonly output: GPUBuffer,
    readonly captured: boolean,
    private readonly session: ort.InferenceSession,
    private readonly feeds: { input: ort.Tensor },
    private readonly fetches: { output: ort.Tensor },
  ) {}

  static async load(gpu: GpuContext, entry: ModelEntry): Promise<StrandModel> {
    const data = await fetchVerified(entry);
    // Graph capture replays recorded GPU commands and cuts per-frame CPU work,
    // but not every device supports it.
    for (const capture of [true, false]) {
      let model: StrandModel | null = null;
      try {
        model = await StrandModel.build(gpu, entry, data, capture);
        for (let i = 0; i < 3; i++) await model.run();
        await gpu.device.queue.onSubmittedWorkDone();
        return model;
      } catch (error) {
        await model?.dispose();
        if (!capture) throw error;
        console.info('Graph capture is unavailable; continuing without it.', error);
      }
    }
    throw new Error('unreachable');
  }

  private static async build(
    { device }: GpuContext,
    entry: ModelEntry,
    data: ArrayBuffer,
    capture: boolean,
  ): Promise<StrandModel> {
    const session = await ort.InferenceSession.create(data.slice(0), {
      // Without `device` the runtime makes its own and cannot see our buffers.
      executionProviders: [{ name: 'webgpu', device, storageBufferCacheMode: 'simple' }],
      graphOptimizationLevel: 'all',
      enableGraphCapture: capture,
      preferredOutputLocation: 'gpu-buffer',
    });
    const n = entry.size;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const input = device.createBuffer({ size: IN_CHANNELS * n * n * 4, usage });
    const output = device.createBuffer({ size: OUT_CHANNELS * n * n * 4, usage });
    return new StrandModel(
      entry,
      input,
      output,
      capture,
      session,
      {
        input: ort.Tensor.fromGpuBuffer(input, {
          dataType: 'float32',
          dims: [1, IN_CHANNELS, n, n],
        }),
      },
      {
        output: ort.Tensor.fromGpuBuffer(output, {
          dataType: 'float32',
          dims: [1, OUT_CHANNELS, n, n],
        }),
      },
    );
  }

  async run(): Promise<void> {
    await this.session.run(this.feeds, this.fetches);
  }

  async dispose(): Promise<void> {
    await this.session.release();
    this.input.destroy();
    this.output.destroy();
  }
}
