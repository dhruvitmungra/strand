import { MASK_SIZE } from '../perception/tracker';
import type { Affine } from '../strand/align';
import type { GpuContext, StrandModel } from '../strand/model';
import { composeShader, prepareShader } from './shaders';

export interface ViewOptions {
  guide: boolean;
  hairMask: boolean;
  modelOutput: boolean;
}

export type Rgb = readonly [number, number, number];

type Pixels = HTMLVideoElement | HTMLCanvasElement;

const UNIFORM_BYTES = 64;

/** Owns every GPU resource except the model itself. */
export class Compositor {
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly prepare: GPUComputePipeline;
  private readonly compose: GPURenderPipeline;
  private readonly sampler: GPUSampler;
  private readonly prepareUniform: GPUBuffer;
  private readonly composeUniform: GPUBuffer;
  private readonly hair: GPUTexture;
  private frame: GPUTexture;
  private guide: GPUTexture;
  private model: StrandModel | null = null;
  private readonly noModel: GPUBuffer;
  private prepareGroup: GPUBindGroup | null = null;
  private composeGroup: GPUBindGroup | null = null;
  private relay: CanvasRenderingContext2D | null = null;

  constructor(
    { device }: GpuContext,
    private readonly canvas: HTMLCanvasElement,
  ) {
    this.device = device;
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('WebGPU canvas is unavailable');
    this.context = context;
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });

    const prepareModule = device.createShaderModule({ code: prepareShader });
    const composeModule = device.createShaderModule({ code: composeShader });
    this.prepare = device.createComputePipeline({
      layout: 'auto',
      compute: { module: prepareModule, entryPoint: 'main' },
    });
    this.compose = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: composeModule, entryPoint: 'vs' },
      fragment: { module: composeModule, entryPoint: 'fs', targets: [{ format }] },
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    const uniform = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.prepareUniform = device.createBuffer({ size: UNIFORM_BYTES, usage: uniform });
    this.composeUniform = device.createBuffer({ size: UNIFORM_BYTES, usage: uniform });
    this.noModel = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
    this.hair = device.createTexture({
      size: [MASK_SIZE, MASK_SIZE],
      format: 'r8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.frame = this.imageTexture(2, 2);
    this.guide = this.imageTexture(2, 2);
  }

  private imageTexture(width: number, height: number): GPUTexture {
    return this.device.createTexture({
      size: [width, height],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  resize(width: number, height: number, guide: HTMLCanvasElement): void {
    this.canvas.width = width;
    this.canvas.height = height;
    this.frame.destroy();
    this.guide.destroy();
    this.frame = this.imageTexture(width, height);
    this.guide = this.imageTexture(guide.width, guide.height);
    this.prepareGroup = null;
    this.composeGroup = null;
  }

  setModel(model: StrandModel | null): void {
    this.model = model;
    this.prepareGroup = null;
    this.composeGroup = null;
  }

  uploadFrame(source: Pixels): void {
    const { width, height } = this.frame;
    if (!this.relay) {
      try {
        this.device.queue.copyExternalImageToTexture(
          { source },
          { texture: this.frame },
          [width, height],
        );
        return;
      } catch {
        // Some browsers cannot copy straight from a video element.
        const canvas = document.createElement('canvas');
        this.relay = canvas.getContext('2d', { alpha: false });
        if (!this.relay) throw new Error('2D canvas is unavailable');
      }
    }
    const { canvas } = this.relay;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    this.relay.drawImage(source, 0, 0, width, height);
    this.device.queue.copyExternalImageToTexture(
      { source: canvas },
      { texture: this.frame },
      [width, height],
    );
  }

  uploadHair(mask: Uint8Array): void {
    this.device.queue.writeTexture(
      { texture: this.hair },
      mask as Uint8Array<ArrayBuffer>,
      { bytesPerRow: MASK_SIZE },
      [MASK_SIZE, MASK_SIZE],
    );
  }

  uploadGuide(canvas: HTMLCanvasElement): void {
    this.device.queue.copyExternalImageToTexture(
      { source: canvas },
      { texture: this.guide, premultipliedAlpha: false },
      [this.guide.width, this.guide.height],
    );
  }

  /** Fills the model's input buffer for the current frame. */
  prepareInput(cropToFrame: Affine, colour: Rgb): void {
    const { model } = this;
    if (!model) return;
    const n = model.entry.size;
    const data = new ArrayBuffer(UNIFORM_BYTES);
    new Float32Array(data).set(rows(cropToFrame), 0);
    new Float32Array(data).set([...colour, 1], 8);
    new Uint32Array(data).set([n, 0, 0, 0], 12);
    this.device.queue.writeBuffer(this.prepareUniform, 0, data);

    this.prepareGroup ??= this.bind(this.prepare, this.prepareUniform, model.input);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.prepare);
    pass.setBindGroup(0, this.prepareGroup);
    pass.dispatchWorkgroups(Math.ceil(n / 8), Math.ceil(n / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Draws the frame. Pass `null` when there is no face to draw on. */
  draw(frameToCrop: Affine | null, colour: Rgb, view: ViewOptions): void {
    const { model } = this;
    const data = new Float32Array(UNIFORM_BYTES / 4);
    if (frameToCrop) data.set(rows(frameToCrop), 0);
    data.set([...colour, frameToCrop ? 1 : 0], 8);
    data.set(
      [
        Number(view.guide),
        Number(view.hairMask),
        Number(view.modelOutput && model !== null),
        model?.entry.size ?? 1,
      ],
      12,
    );
    this.device.queue.writeBuffer(this.composeUniform, 0, data);

    this.composeGroup ??= this.bind(
      this.compose,
      this.composeUniform,
      model?.output ?? this.noModel,
    );
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: 'clear',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(this.compose);
    pass.setBindGroup(0, this.composeGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private bind(
    pipeline: GPUComputePipeline | GPURenderPipeline,
    uniform: GPUBuffer,
    buffer: GPUBuffer,
  ): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: this.frame.createView() },
        { binding: 2, resource: this.hair.createView() },
        { binding: 3, resource: this.guide.createView() },
        { binding: 4, resource: this.sampler },
        { binding: 5, resource: { buffer } },
      ],
    });
  }

  dispose(): void {
    this.context.unconfigure();
    this.frame.destroy();
    this.guide.destroy();
    this.hair.destroy();
    this.prepareUniform.destroy();
    this.composeUniform.destroy();
    this.noModel.destroy();
  }
}

/** A 2x3 matrix as two padded vec4 rows. */
function rows(m: Affine): number[] {
  return [m[0], m[1], m[2], 0, m[3], m[4], m[5], 0];
}
