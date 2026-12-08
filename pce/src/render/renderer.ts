// Native WebGPU renderer: no third-party engine between the scene and the GPU.
// One instanced pipeline for all procedural meshes, a sky pass and a GPU-only precipitation pass.
import { frustumPlanes, invert, lookAt, multiply, perspective, type Vec3 } from '../core/math.ts';
import { getMesh, selectLod, type MeshKind } from '../geometry/meshes.ts';
import { STYLES, type Style } from '../psl/compile.ts';
import type { FrameState } from '../timeline/evaluate.ts';
import type { Obj } from '../world/object.ts';
import { MESH, PRECIP, SKY } from './shaders.ts';

export type LodMode = 'adaptive' | 'low' | 'medium' | 'high' | number;

export interface RenderStats { triangles: number; instances: number; drawCalls: number; culled: number; lodBias: number; }

const FLOATS_PER_INSTANCE = 12;
const SAMPLES = 4;

interface GpuMesh { vbuf: GPUBuffer; ibuf: GPUBuffer; count: number; triangles: number; }

export class Renderer {
  readonly device: GPUDevice;
  // Held so the adapter (and the GPU instance behind it) is never garbage collected.
  readonly adapter: GPUAdapter;
  private ctx: GPUCanvasContext | null;
  private format: GPUTextureFormat;
  private canvas: HTMLCanvasElement | null;
  private offscreen: GPUTexture | null = null;
  private uniform: GPUBuffer;
  private bind: GPUBindGroup;
  private meshPipe: GPURenderPipeline;
  private skyPipe: GPURenderPipeline;
  private precipPipe: GPURenderPipeline;
  private meshes = new Map<string, GpuMesh>();
  private instBuf: GPUBuffer | null = null;
  private instData = new Float32Array(0);
  private color: GPUTexture | null = null;
  private depth: GPUTexture | null = null;
  private adaptiveBias = 0;

  /**
   * With a canvas: live preview presented to the screen.
   * With null: headless rendering into a texture (frame-exact export, tests).
   */
  static async create(canvas: HTMLCanvasElement | null): Promise<Renderer> {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter found.');
    const device = await adapter.requestDevice();
    device.addEventListener('uncapturederror', (e) => console.error('WebGPU:', (e as GPUUncapturedErrorEvent).error.message));
    return new Renderer(canvas, adapter, device);
  }

  private constructor(canvas: HTMLCanvasElement | null, adapter: GPUAdapter, device: GPUDevice) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.ctx = canvas ? canvas.getContext('webgpu')! : null;
    this.format = canvas ? navigator.gpu.getPreferredCanvasFormat() : 'rgba8unorm';
    this.ctx?.configure({ device, format: this.format, alphaMode: 'opaque' });

    this.uniform = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const layout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }],
    });
    this.bind = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: this.uniform } }] });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const ms = { count: SAMPLES };
    const module = (code: string) => device.createShaderModule({ code });

    const sky = module(SKY);
    this.skyPipe = device.createRenderPipeline({
      layout: pl, multisample: ms,
      vertex: { module: sky, entryPoint: 'vs' },
      fragment: { module: sky, entryPoint: 'fs', targets: [{ format: this.format }] },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
    });

    const mesh = module(MESH);
    this.meshPipe = device.createRenderPipeline({
      layout: pl, multisample: ms,
      vertex: {
        module: mesh, entryPoint: 'vs',
        buffers: [
          { arrayStride: 24, attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
          ] },
          { arrayStride: FLOATS_PER_INSTANCE * 4, stepMode: 'instance', attributes: [
            { shaderLocation: 2, offset: 0, format: 'float32x4' },
            { shaderLocation: 3, offset: 16, format: 'float32x4' },
            { shaderLocation: 4, offset: 32, format: 'float32x4' },
          ] },
        ],
      },
      fragment: { module: mesh, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    const precip = module(PRECIP);
    this.precipPipe = device.createRenderPipeline({
      layout: pl, multisample: ms,
      vertex: { module: precip, entryPoint: 'vs' },
      fragment: { module: precip, entryPoint: 'fs', targets: [{
        format: this.format,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        },
      }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });
  }

  private gpuMesh(kind: MeshKind, lod: number): GpuMesh {
    const data = getMesh(kind, lod);
    let m = this.meshes.get(data.key);
    if (!m) {
      const vbuf = this.device.createBuffer({ size: data.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(vbuf, 0, data.vertices);
      const ibuf = this.device.createBuffer({ size: data.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(ibuf, 0, data.indices);
      m = { vbuf, ibuf, count: data.indices.length, triangles: data.triangles };
      this.meshes.set(data.key, m);
    }
    return m;
  }

  private targets(w: number, h: number) {
    if (this.color && this.color.width === w && this.color.height === h) return;
    this.color?.destroy();
    this.depth?.destroy();
    this.offscreen?.destroy();
    const size = { width: w, height: h };
    if (!this.canvas)
      this.offscreen = this.device.createTexture({ size, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.color = this.device.createTexture({ size, sampleCount: SAMPLES, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depth = this.device.createTexture({ size, sampleCount: SAMPLES, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }

  /** Adaptive quality: nudge the LOD bias towards a 60 fps frame budget. */
  feedFrameTime(ms: number) {
    if (ms > 22) this.adaptiveBias = Math.max(-2, this.adaptiveBias - 0.05);
    else if (ms < 14) this.adaptiveBias = Math.min(1, this.adaptiveBias + 0.01);
  }

  render(frame: FrameState, statics: Obj[], style: Style, lodMode: LodMode, size?: { width: number; height: number }): RenderStats {
    let w: number, h: number;
    if (this.canvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    } else {
      w = size?.width ?? 1280;
      h = size?.height ?? 720;
    }
    this.targets(w, h);

    const { camera, env } = frame;
    const proj = perspective(camera.fov, w / h, 0.3, 8000);
    const view = lookAt(camera.eye, camera.target);
    const viewProj = multiply(proj, view);
    const u = new Float32Array(64);
    u.set(viewProj, 0);
    u.set(invert(viewProj), 16);
    u.set([...camera.eye, frame.t], 32);
    u.set([...env.sunDir, env.sunIntensity], 36);
    u.set([...env.sunColor, env.night], 40);
    u.set([...env.zenith, STYLES.indexOf(style)], 44);
    u.set([...env.horizon, env.fogDensity], 48);
    u.set([env.exposure, env.wetness, w, h], 52);
    u.set([env.precip, env.precipSpeed, env.precipLength, env.windX], 56);
    this.device.queue.writeBuffer(this.uniform, 0, u);

    // Culling, LOD selection and bucketing by (mesh, lod).
    const bias = typeof lodMode === 'number' ? 0 : lodMode === 'low' ? -1 : lodMode === 'high' ? 1 : lodMode === 'medium' ? 0 : this.adaptiveBias;
    const planes = frustumPlanes(viewProj);
    const pxPerUnit = h / (2 * Math.tan(camera.fov / 2));
    const fogCull = env.fogDensity > 0 ? 2.6 / env.fogDensity : Infinity;
    const buckets = new Map<string, Obj[]>();
    let culled = 0;
    const eye: Vec3 = camera.eye;
    const consider = (o: Obj) => {
      for (const p of planes) if (p[0] * o.p[0] + p[1] * o.p[1] + p[2] * o.p[2] + p[3] < -o.rad) { culled++; return; }
      const d = Math.hypot(o.p[0] - eye[0], o.p[1] - eye[1], o.p[2] - eye[2]);
      if (d - o.rad > fogCull) { culled++; return; }
      const lod = typeof lodMode === 'number' ? lodMode : selectLod(o.mesh, o.rad, d, pxPerUnit, bias);
      const key = `${o.mesh}:${lod}`;
      let b = buckets.get(key);
      if (!b) buckets.set(key, (b = []));
      b.push(o);
    };
    for (const o of statics) consider(o);
    for (const o of frame.dynamic) consider(o);

    let total = 0;
    for (const b of buckets.values()) total += b.length;
    if (this.instData.length < total * FLOATS_PER_INSTANCE) {
      const cap = Math.max(1024, total * 2);
      this.instData = new Float32Array(cap * FLOATS_PER_INSTANCE);
      this.instBuf?.destroy();
      this.instBuf = this.device.createBuffer({ size: this.instData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    const draws: { mesh: GpuMesh; first: number; count: number }[] = [];
    let n = 0, triangles = 0;
    for (const [key, list] of buckets) {
      const [kind, lod] = key.split(':');
      const mesh = this.gpuMesh(kind as MeshKind, +lod);
      draws.push({ mesh, first: n, count: list.length });
      triangles += mesh.triangles * list.length;
      for (const o of list) {
        this.instData.set([o.p[0], o.p[1], o.p[2], o.r, o.s[0], o.s[1], o.s[2], o.e, o.c[0], o.c[1], o.c[2], o.m], n * FLOATS_PER_INSTANCE);
        n++;
      }
    }
    if (n) this.device.queue.writeBuffer(this.instBuf!, 0, this.instData, 0, n * FLOATS_PER_INSTANCE);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.color!.createView(),
        resolveTarget: (this.ctx ? this.ctx.getCurrentTexture() : this.offscreen!).createView(),
        loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
      depthStencilAttachment: { view: this.depth!.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 1 },
    });
    pass.setBindGroup(0, this.bind);
    pass.setPipeline(this.skyPipe);
    pass.draw(3);
    pass.setPipeline(this.meshPipe);
    if (n) pass.setVertexBuffer(1, this.instBuf!);
    for (const d of draws) {
      pass.setVertexBuffer(0, d.mesh.vbuf);
      pass.setIndexBuffer(d.mesh.ibuf, 'uint32');
      pass.drawIndexed(d.mesh.count, d.count, 0, 0, d.first);
    }
    const drops = Math.round(env.precip * (env.precipSpeed < 5 ? 12000 : 30000));
    if (drops) {
      pass.setPipeline(this.precipPipe);
      pass.draw(drops * 2);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    return { triangles, instances: n, drawCalls: draws.length + 1 + (drops ? 1 : 0), culled, lodBias: bias };
  }

  /** Read back the last headless frame as tightly packed RGBA8. */
  async readPixels(): Promise<{ width: number; height: number; data: Uint8Array }> {
    const tex = this.offscreen;
    if (!tex) throw new Error('readPixels() needs a headless renderer');
    const { width, height } = tex;
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const buf = this.device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow }, { width, height });
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(buf.getMappedRange());
    const data = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) data.set(src.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    buf.unmap();
    buf.destroy();
    return { width, height, data };
  }
}
