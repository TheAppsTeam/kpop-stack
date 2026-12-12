// Native WebGPU renderer: no third-party engine between the scene and the GPU.
//
// Frame graph:
//   shadow cascades (depth): instanced meshes (the terrain shadows itself by heightfield march) ─┐
//   scene: sky, terrain patches, instanced meshes, water, precipitation ─► HDR (MSAA, resolved)
//                        └─► G-buffer (distance, reflectivity, normal)
//   post (each optional): reflections ─► depth of field ─► camera motion blur
//   bloom: downsample chain ─► upsample chain
//   composite: HDR + bloom ─► exposure ─► style tone curve ─► screen or texture
//   (export: N sub-frames inside the shutter are averaged by the composite's blend)
import { add, frustumPlanes, invert, lookAt, multiply, norm, ortho, perspectiveRZ, scale, sub, type Vec3 } from '../core/math.ts';
import { getMesh, selectLod, type MeshKind } from '../geometry/meshes.ts';
import { STYLES, type Style } from '../psl/compile.ts';
import type { CameraState, FrameState } from '../timeline/evaluate.ts';
import type { World } from '../world/generate.ts';
import { MAT, type Obj } from '../world/object.ts';
import type { Chunk } from '../world/stream.ts';
import { patchMesh, selectPatches, type Terrain } from '../world/terrain.ts';
import { lensParams } from './lens.ts';
import { FLOATS_PER_LIGHT, packLights } from './lights.ts';
import { BLOOM, CASCADES, COMPOSITE, MAX_LIGHTS, MESH, POST, PRECIP, SHADOW, SKY, WATER } from './shaders.ts';

export type LodMode = 'adaptive' | 'low' | 'medium' | 'high' | number;

export interface RenderOptions {
  /** Headless output size (ignored with a canvas). */
  size?: { width: number; height: number };
  /** Camera at shutter open: enables screen-space camera motion blur if the camera asks for it. */
  shutterFrom?: CameraState;
  /** Export motion blur: this is sub-frame `index` of `count`, averaged into the output. */
  accumulate?: { index: number; count: number };
  /** Streamed chunks to draw this frame (see streamChunks). */
  chunks?: Chunk[];
}

export interface RenderStats {
  triangles: number; instances: number; drawCalls: number; culled: number; lodBias: number;
  lights: number; shadowCasters: number;
  /** Post passes run this frame, e.g. ['reflect', 'dof']. */
  post: string[];
  /** Terrain patches drawn (quadtree leaves) and streamed chunks in view. */
  terrainPatches: number;
  chunks: number;
}

const FLOATS_PER_INSTANCE = 12;
const UNIFORM_FLOATS = 140;
const SAMPLES = 4;
const HDR: GPUTextureFormat = 'rgba16float';
/** Reversed-Z float depth: precise from the near plane to the horizon. */
const DEPTH: GPUTextureFormat = 'depth32float';
const NEAR = 0.3;
/** Beyond this distance streamed vegetation thins out (low ranks only). */
const THIN_FROM = 260;
/** Terrain detail: a patch splits while it is closer than size x factor. */
const TERRAIN_DETAIL = { low: 1.6, medium: 2.2, high: 3.0 } as const;
const SHADOW_FORMAT: GPUTextureFormat = 'depth32float';
/** Cascade 0 covers the first metres in front of the camera in detail, cascade 1 the rest. */
const CASCADE_SPLIT = 40;
const SHADOW_FAR = 260;

interface GpuMesh { vbuf: GPUBuffer; ibuf: GPUBuffer; count: number; triangles: number; }
interface Draw { mesh: GpuMesh; first: number; count: number; }

export class Renderer {
  readonly device: GPUDevice;
  // Held so the adapter (and the GPU instance behind it) is never garbage collected.
  readonly adapter: GPUAdapter;
  private ctx: GPUCanvasContext | null;
  private format: GPUTextureFormat;
  private canvas: HTMLCanvasElement | null;

  private uniform: GPUBuffer;
  private lightBuf: GPUBuffer;
  private shadowUniforms: GPUBuffer[] = [];
  private sceneLayout: GPUBindGroupLayout;
  private bloomLayout: GPUBindGroupLayout;
  private compLayout: GPUBindGroupLayout;
  private shadowBinds: GPUBindGroup[] = [];
  private sceneBind: GPUBindGroup | null = null;
  /** Bind groups keyed by which texture holds the current image: 0 = hdr, 1 = post. */
  private compBinds: GPUBindGroup[] = [];
  private postBinds: GPUBindGroup[] = [];
  private bloomFirst: GPUBindGroup[] = [];
  private bloomBinds: { down: GPUBindGroup[]; up: GPUBindGroup[] } = { down: [], up: [] };
  private linear: GPUSampler;
  private compare: GPUSampler;

  private skyPipe: GPURenderPipeline;
  private meshPipe: GPURenderPipeline;
  private precipPipe: GPURenderPipeline;
  private shadowPipe: GPURenderPipeline;
  private terrainPipe: GPURenderPipeline;
  private waterPipe: GPURenderPipeline;
  private patch: GpuMesh;
  private patchBuf: GPUBuffer | null = null;
  private patchCap = 0;
  private terrainOf: Terrain | null | undefined = undefined;
  private heightTex: GPUTexture | null = null;
  private roadTex: GPUTexture | null = null;
  private downPipe: GPURenderPipeline;
  private upPipe: GPURenderPipeline;
  private compPipe: GPURenderPipeline;
  private accumPipe: GPURenderPipeline;
  private reflectPipe: GPURenderPipeline;
  private dofPipe: GPURenderPipeline;
  private motionPipe: GPURenderPipeline;

  private meshes = new Map<string, GpuMesh>();
  private instBuf: GPUBuffer | null = null;
  private instData = new Float32Array(0);
  private msaa: GPUTexture | null = null;
  private depth: GPUTexture | null = null;
  private hdr: GPUTexture | null = null;
  private post: GPUTexture | null = null;
  private gbufMsaa: GPUTexture | null = null;
  private gbuf: GPUTexture | null = null;
  private bloom: GPUTexture | null = null;
  private bloomViews: GPUTextureView[] = [];
  private offscreen: GPUTexture | null = null;
  private shadowTex: GPUTexture | null = null;
  private shadowViews: GPUTextureView[] = [];
  private adaptiveBias = 0;
  private staticLightsOf: Obj[] | null = null;
  private staticLights: Obj[] = [];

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

  /** Release everything this renderer owns, its GPU device included. */
  destroy() {
    for (const t of [this.msaa, this.depth, this.hdr, this.post, this.gbufMsaa, this.gbuf, this.bloom, this.offscreen, this.shadowTex, this.heightTex, this.roadTex]) t?.destroy();
    this.msaa = this.depth = this.hdr = this.post = this.gbufMsaa = this.gbuf = this.bloom = this.offscreen = this.shadowTex = null;
    this.heightTex = this.roadTex = null;
    this.instBuf?.destroy();
    this.instBuf = null;
    this.patchBuf?.destroy();
    this.patchBuf = null;
    this.patch.vbuf.destroy();
    this.patch.ibuf.destroy();
    this.instData = new Float32Array(0);
    for (const m of this.meshes.values()) { m.vbuf.destroy(); m.ibuf.destroy(); }
    this.meshes.clear();
    this.device.destroy();
  }

  private constructor(canvas: HTMLCanvasElement | null, adapter: GPUAdapter, device: GPUDevice) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.ctx = canvas ? canvas.getContext('webgpu')! : null;
    this.format = canvas ? navigator.gpu.getPreferredCanvasFormat() : 'rgba8unorm';
    this.ctx?.configure({ device, format: this.format, alphaMode: 'opaque' });

    const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
    this.uniform = device.createBuffer({ size: UNIFORM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.lightBuf = device.createBuffer({ size: MAX_LIGHTS * FLOATS_PER_LIGHT * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.linear = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
    this.compare = device.createSampler({ compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });

    this.sceneLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V | F, buffer: {} },
      { binding: 1, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
      { binding: 2, visibility: F, sampler: { type: 'comparison' } },
      { binding: 3, visibility: F, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: V | F, texture: { sampleType: 'unfilterable-float' } },
      { binding: 5, visibility: V | F, texture: { sampleType: 'unfilterable-float' } },
    ] });
    const shadowLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: V, buffer: {} }] });
    this.bloomLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: F, texture: {} },
      { binding: 1, visibility: F, sampler: {} },
    ] });
    this.compLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V | F, buffer: {} },
      { binding: 1, visibility: F, texture: {} },
      { binding: 2, visibility: F, sampler: {} },
      { binding: 3, visibility: F, texture: {} },
    ] });
    for (let c = 0; c < CASCADES; c++) {
      const buf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.shadowUniforms.push(buf);
      this.shadowBinds.push(device.createBindGroup({ layout: shadowLayout, entries: [{ binding: 0, resource: { buffer: buf } }] }));
    }

    const layout = (l: GPUBindGroupLayout) => device.createPipelineLayout({ bindGroupLayouts: [l] });
    const scenePL = layout(this.sceneLayout);
    const module = (code: string) => device.createShaderModule({ code });
    const ms = { count: SAMPLES };
    const instanceBuffers: GPUVertexBufferLayout[] = [
      { arrayStride: 24, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
      ] },
      { arrayStride: FLOATS_PER_INSTANCE * 4, stepMode: 'instance', attributes: [
        { shaderLocation: 2, offset: 0, format: 'float32x4' },
        { shaderLocation: 3, offset: 16, format: 'float32x4' },
        { shaderLocation: 4, offset: 32, format: 'float32x4' },
      ] },
    ];

    const sky = module(SKY);
    this.skyPipe = device.createRenderPipeline({
      layout: scenePL, multisample: ms,
      vertex: { module: sky, entryPoint: 'vs' },
      fragment: { module: sky, entryPoint: 'fs', targets: [{ format: HDR }, { format: HDR }] },
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'always' },
    });
    const mesh = module(MESH);
    this.meshPipe = device.createRenderPipeline({
      layout: scenePL, multisample: ms,
      vertex: { module: mesh, entryPoint: 'vs', buffers: instanceBuffers },
      fragment: { module: mesh, entryPoint: 'fs', targets: [{ format: HDR }, { format: HDR }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const patchBuffers: GPUVertexBufferLayout[] = [
      { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
      { arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
    ];
    this.terrainPipe = device.createRenderPipeline({
      layout: scenePL, multisample: ms,
      vertex: { module: mesh, entryPoint: 'terrainVs', buffers: patchBuffers },
      fragment: { module: mesh, entryPoint: 'fs', targets: [{ format: HDR }, { format: HDR }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const water = module(WATER);
    this.waterPipe = device.createRenderPipeline({
      layout: scenePL, multisample: ms,
      vertex: { module: water, entryPoint: 'vs' },
      fragment: { module: water, entryPoint: 'fs', targets: [{
        format: HDR,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        },
      }, { format: HDR }] },
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const pm = patchMesh();
    const pv = device.createBuffer({ size: pm.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(pv, 0, pm.vertices);
    const pi = device.createBuffer({ size: pm.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(pi, 0, pm.indices);
    this.patch = { vbuf: pv, ibuf: pi, count: pm.indices.length, triangles: pm.indices.length / 3 };
    const precip = module(PRECIP);
    this.precipPipe = device.createRenderPipeline({
      layout: scenePL, multisample: ms,
      vertex: { module: precip, entryPoint: 'vs' },
      fragment: { module: precip, entryPoint: 'fs', targets: [{
        format: HDR,
        blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        },
      }, { format: HDR, writeMask: 0 }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    const shadow = module(SHADOW);
    this.shadowPipe = device.createRenderPipeline({
      layout: layout(shadowLayout),
      vertex: { module: shadow, entryPoint: 'vs', buffers: instanceBuffers },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: SHADOW_FORMAT, depthWriteEnabled: true, depthCompare: 'less', depthBias: 2, depthBiasSlopeScale: 2 },
    });
    const bloom = module(BLOOM);
    this.downPipe = device.createRenderPipeline({
      layout: layout(this.bloomLayout),
      vertex: { module: bloom, entryPoint: 'vs' },
      fragment: { module: bloom, entryPoint: 'down', targets: [{ format: HDR }] },
    });
    this.upPipe = device.createRenderPipeline({
      layout: layout(this.bloomLayout),
      vertex: { module: bloom, entryPoint: 'vs' },
      fragment: { module: bloom, entryPoint: 'up', targets: [{
        format: HDR,
        blend: { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } },
      }] },
    });
    const comp = module(COMPOSITE);
    this.compPipe = device.createRenderPipeline({
      layout: layout(this.compLayout),
      vertex: { module: comp, entryPoint: 'vs' },
      fragment: { module: comp, entryPoint: 'fs', targets: [{ format: this.format }] },
    });
    // Running average for export motion blur: out = src * k + dst * (1 - k), k = 1 / (i + 1).
    this.accumPipe = device.createRenderPipeline({
      layout: layout(this.compLayout),
      vertex: { module: comp, entryPoint: 'vs' },
      fragment: { module: comp, entryPoint: 'fs', targets: [{
        format: this.format,
        blend: {
          color: { srcFactor: 'constant', dstFactor: 'one-minus-constant' },
          alpha: { srcFactor: 'one', dstFactor: 'zero' },
        },
      }] },
    });
    const post = module(POST);
    const postPipe = (entryPoint: string) => device.createRenderPipeline({
      layout: layout(this.compLayout),
      vertex: { module: post, entryPoint: 'vs' },
      fragment: { module: post, entryPoint, targets: [{ format: HDR }] },
    });
    this.reflectPipe = postPipe('reflectFs');
    this.dofPipe = postPipe('dofFs');
    this.motionPipe = postPipe('motionFs');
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

  private shadowMap(size: number) {
    if (this.shadowTex && this.shadowTex.width === size) return;
    this.shadowTex?.destroy();
    this.shadowTex = this.device.createTexture({
      size: { width: size, height: size, depthOrArrayLayers: CASCADES }, format: SHADOW_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowViews = Array.from({ length: CASCADES }, (_, c) =>
      this.shadowTex!.createView({ dimension: '2d', baseArrayLayer: c, arrayLayerCount: 1 }));
    this.bindScene();
  }

  /** The scene bind group: uniforms, shadow map, lights and the terrain textures. */
  private bindScene() {
    if (!this.shadowTex || !this.heightTex || !this.roadTex) return;
    this.sceneBind = this.device.createBindGroup({ layout: this.sceneLayout, entries: [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: this.shadowTex.createView({ dimension: '2d-array' }) },
      { binding: 2, resource: this.compare },
      { binding: 3, resource: { buffer: this.lightBuf } },
      { binding: 4, resource: this.heightTex.createView() },
      { binding: 5, resource: this.roadTex.createView() },
    ] });
  }

  /** Upload a world's terrain (heights and road profile) when it changes; 1x1 dummies without. */
  private useTerrain(t: Terrain | null) {
    if (this.terrainOf === t && this.heightTex) return;
    this.terrainOf = t;
    this.heightTex?.destroy();
    this.roadTex?.destroy();
    const tex = (w: number, h: number, data: Float32Array) => {
      const texture = this.device.createTexture({ size: { width: w, height: h }, format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.device.queue.writeTexture({ texture }, data as Float32Array<ArrayBuffer>, { bytesPerRow: w * 4 }, { width: w, height: h });
      return texture;
    };
    this.heightTex = t ? tex(t.n, t.n, t.grid) : tex(1, 1, new Float32Array(1));
    this.roadTex = t ? tex(t.road.length, 1, t.road) : tex(1, 1, new Float32Array(1));
    this.bindScene();
  }

  private targets(w: number, h: number) {
    if (this.hdr && this.hdr.width === w && this.hdr.height === h) return;
    for (const t of [this.msaa, this.depth, this.hdr, this.post, this.gbufMsaa, this.gbuf, this.bloom, this.offscreen]) t?.destroy();
    const size = { width: w, height: h };
    const RA = GPUTextureUsage.RENDER_ATTACHMENT, TB = GPUTextureUsage.TEXTURE_BINDING;
    this.msaa = this.device.createTexture({ size, sampleCount: SAMPLES, format: HDR, usage: RA });
    this.depth = this.device.createTexture({ size, sampleCount: SAMPLES, format: DEPTH, usage: RA });
    this.hdr = this.device.createTexture({ size, format: HDR, usage: RA | TB });
    this.post = this.device.createTexture({ size, format: HDR, usage: RA | TB });
    this.gbufMsaa = this.device.createTexture({ size, sampleCount: SAMPLES, format: HDR, usage: RA });
    this.gbuf = this.device.createTexture({ size, format: HDR, usage: RA | TB });
    this.offscreen = this.canvas ? null : this.device.createTexture({ size, format: this.format, usage: RA | GPUTextureUsage.COPY_SRC });
    const bw = Math.max(1, w >> 1), bh = Math.max(1, h >> 1);
    const levels = Math.max(1, Math.min(6, Math.floor(Math.log2(Math.min(bw, bh))) - 2));
    this.bloom = this.device.createTexture({ size: { width: bw, height: bh }, format: HDR, mipLevelCount: levels, usage: RA | TB });
    this.bloomViews = Array.from({ length: levels }, (_, i) => this.bloom!.createView({ baseMipLevel: i, mipLevelCount: 1 }));
    const bind = (view: GPUTextureView) => this.device.createBindGroup({ layout: this.bloomLayout, entries: [
      { binding: 0, resource: view }, { binding: 1, resource: this.linear },
    ] });
    const images = [this.hdr.createView(), this.post.createView()];
    const gbufView = this.gbuf.createView();
    this.bloomBinds = {
      down: this.bloomViews.map((_, i) => bind(i === 0 ? images[0] : this.bloomViews[i - 1])),
      up: this.bloomViews.map((v) => bind(v)),
    };
    this.bloomFirst = images.map((v) => bind(v));
    const fourBindings = (image: GPUTextureView, extra: GPUTextureView) => this.device.createBindGroup({ layout: this.compLayout, entries: [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: image },
      { binding: 2, resource: this.linear },
      { binding: 3, resource: extra },
    ] });
    this.compBinds = images.map((v) => fourBindings(v, this.bloomViews[0]));
    this.postBinds = images.map((v) => fourBindings(v, gbufView));
  }

  /** Adaptive quality: nudge the LOD bias towards a 60 fps frame budget. */
  feedFrameTime(ms: number) {
    if (ms > 22) this.adaptiveBias = Math.max(-2, this.adaptiveBias - 0.05);
    else if (ms < 14) this.adaptiveBias = Math.min(1, this.adaptiveBias + 0.01);
  }

  render(frame: FrameState, world: World, style: Style, lodMode: LodMode, opts: RenderOptions = {}): RenderStats {
    const statics = world.statics, terrain = world.terrain, chunks = opts.chunks ?? [];
    const size = opts.size;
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
    this.useTerrain(terrain);
    this.shadowMap(lodMode === 'low' ? 1024 : 2048);

    const { camera, env } = frame;
    const aspect = w / h;
    const viewProj = multiply(perspectiveRZ(camera.fov, aspect, NEAR), lookAt(camera.eye, camera.target));
    const eye: Vec3 = camera.eye;
    const fogCull = env.fogDensity > 0 ? 2.6 / env.fogDensity : Infinity;
    const bias = typeof lodMode === 'number' ? 0 : lodMode === 'low' ? -1 : lodMode === 'high' ? 1 : lodMode === 'medium' ? 0 : this.adaptiveBias;
    const pxPerUnit = h / (2 * Math.tan(camera.fov / 2));
    const planes = frustumPlanes(viewProj);
    // Every object: the static ones, streamed chunks (culled as a whole first), the moving ones.
    let chunksInView = 0;
    const all = (pl: Float32Array[], maxD: number, fn: (o: Obj) => void) => {
      for (const o of statics) fn(o);
      for (const c of chunks) {
        if (!c.objs.length || !boxVisible(pl, c.min, c.max)) continue;
        const dx = Math.max(c.min[0] - eye[0], 0, eye[0] - c.max[0]), dz = Math.max(c.min[2] - eye[2], 0, eye[2] - c.max[2]);
        if (Math.hypot(dx, dz) > maxD) continue;
        if (pl === planes) chunksInView++;
        for (const o of c.objs) fn(o);
      }
      for (const o of frame.dynamic) fn(o);
    };
    // Streamed vegetation: small parts vanish beyond their range, the rest thins with distance.
    const thinned = (o: Obj, d: number) =>
      (o.far !== undefined && d > o.far) || (o.rank !== undefined && d > THIN_FROM && o.rank > (THIN_FROM / d) ** 1.3);

    // ---- visible instances, bucketed by (mesh, lod) --------------------------------------
    let culled = 0;
    const visible = this.bucket(planes, (o, d) => {
      if (d - o.rad > fogCull || thinned(o, d)) return -1;
      return typeof lodMode === 'number' ? lodMode : selectLod(o.mesh, o.rad, d, pxPerUnit, bias);
    }, eye, (fn) => all(planes, fogCull, fn), () => culled++);

    // ---- terrain patches -------------------------------------------------------------------
    const detailFactor = (typeof lodMode === 'number' ? TERRAIN_DETAIL.medium : lodMode === 'adaptive' ? TERRAIN_DETAIL.medium + bias * 0.4 : TERRAIN_DETAIL[lodMode]);
    const mainPatches = terrain ? selectPatches(terrain, eye, planes, Math.max(1.2, detailFactor), fogCull * 1.05) : new Float32Array(0);

    // ---- shadow cascades ------------------------------------------------------------------
    const shadowFar = Math.min(SHADOW_FAR, fogCull);
    const shadowsOn = env.shadows && env.sunIntensity > 0.05 && shadowFar > 1;
    const split = Math.min(CASCADE_SPLIT, shadowFar * 0.5);
    const cascades: { vp: Float32Array; texel: number; buckets: Map<string, Obj[]> }[] = [];
    let shadowCasters = 0;
    if (shadowsOn) {
      const fwd = norm(sub(camera.target, eye));
      const tanY = Math.tan(camera.fov / 2), tanX = tanY * aspect;
      const splits = [0.3, split, shadowFar];
      const res = this.shadowTex!.width;
      for (let c = 0; c < CASCADES; c++) {
        const near = splits[c], far = splits[c + 1];
        const centre = add(eye, scale(fwd, (near + far) / 2));
        const radius = Math.ceil(Math.hypot((far - near) / 2, far * tanX, far * tanY));
        const vp = this.cascadeMatrix(centre, radius, env.sunDir, res);
        const cp = frustumPlanes(vp);
        const buckets = this.bucket(cp, (o, d) => {
          if (o.m === MAT.ground || thinned(o, d)) return -1;
          return selectLod(o.mesh, o.rad, d, pxPerUnit, bias - 1);
        }, eye, (fn) => all(cp, shadowFar + radius, fn), () => {});
        for (const b of buckets.values()) shadowCasters += b.length;
        cascades.push({ vp, texel: (2 * radius) / res, buckets });
      }
      cascades.forEach((c, i) => this.device.queue.writeBuffer(this.shadowUniforms[i], 0, c.vp));
    }

    // ---- instance data ----------------------------------------------------------------------
    let total = 0;
    for (const list of [visible, ...cascades.map((c) => c.buckets)]) for (const b of list.values()) total += b.length;
    if (this.instData.length < total * FLOATS_PER_INSTANCE) {
      const cap = Math.max(1024, total * 2);
      this.instData = new Float32Array(cap * FLOATS_PER_INSTANCE);
      this.instBuf?.destroy();
      this.instBuf = this.device.createBuffer({ size: this.instData.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    let n = 0, triangles = 0;
    const pack = (buckets: Map<string, Obj[]>, count: boolean): Draw[] => {
      const draws: Draw[] = [];
      for (const [key, list] of buckets) {
        const [kind, lod] = key.split(':');
        const mesh = this.gpuMesh(kind as MeshKind, +lod);
        draws.push({ mesh, first: n, count: list.length });
        if (count) triangles += mesh.triangles * list.length;
        for (const o of list) {
          const k = n * FLOATS_PER_INSTANCE, d = this.instData;
          d[k] = o.p[0]; d[k + 1] = o.p[1]; d[k + 2] = o.p[2]; d[k + 3] = o.r;
          d[k + 4] = o.s[0]; d[k + 5] = o.s[1]; d[k + 6] = o.s[2]; d[k + 7] = o.e;
          d[k + 8] = o.c[0]; d[k + 9] = o.c[1]; d[k + 10] = o.c[2]; d[k + 11] = o.m;
          n++;
        }
      }
      return draws;
    };
    const mainDraws = pack(visible, true);
    const shadowDraws = cascades.map((c) => pack(c.buckets, false));
    if (n) this.device.queue.writeBuffer(this.instBuf!, 0, this.instData, 0, n * FLOATS_PER_INSTANCE);

    // Terrain patch instances.
    const patchCount = mainPatches.length / 4;
    if (patchCount > this.patchCap) {
      this.patchCap = Math.max(256, patchCount * 2);
      this.patchBuf?.destroy();
      this.patchBuf = this.device.createBuffer({ size: this.patchCap * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    }
    if (patchCount) this.device.queue.writeBuffer(this.patchBuf!, 0, mainPatches as Float32Array<ArrayBuffer>);
    triangles += patchCount * this.patch.triangles;

    // ---- lights ---------------------------------------------------------------------------
    const lightCount = this.uploadLights(frame, statics, viewProj, eye);

    // ---- uniforms -------------------------------------------------------------------------
    const u = new Float32Array(UNIFORM_FLOATS);
    u.set(viewProj, 0);
    u.set(invert(viewProj), 16);
    u.set([...eye, frame.t], 32);
    u.set([...env.sunDir, env.sunIntensity], 36);
    u.set([...env.sunColor, env.night], 40);
    u.set([...env.zenith, STYLES.indexOf(style)], 44);
    u.set([...env.horizon, env.fogDensity], 48);
    u.set([env.exposure, env.wetness, w, h], 52);
    u.set([env.precip, env.precipSpeed, env.precipLength, env.windX], 56);
    cascades.forEach((c, i) => u.set(c.vp, 60 + i * 16));
    u.set([split, cascades[0]?.texel ?? 0, cascades[1]?.texel ?? 0, shadowsOn ? 1 : 0], 92);
    // Bloom: a small share of the blurred image (the up chain sums all levels, hence the divide).
    u.set([lightCount, (0.02 + 0.1 * env.bloom) / this.bloomViews.length, shadowFar, 0], 96);
    // Post effects for this frame.
    const styleId = STYLES.indexOf(style);
    const reflect = env.reflections && styleId >= 2;
    const lens = lensParams(camera, h);
    const shutterFrom = camera.motionBlur ? opts.shutterFrom : undefined;
    const shutterVP = shutterFrom
      ? multiply(perspectiveRZ(shutterFrom.fov, aspect, NEAR), lookAt(shutterFrom.eye, shutterFrom.target))
      : viewProj;
    u.set(shutterVP, 100);
    u.set([lens.focus, lens.scale, lens.max, 0], 116);
    u.set([1, env.wind, 0, 0], 120);
    if (terrain) {
      u.set([terrain.origin, terrain.origin, terrain.cell, terrain.n], 124);
      u.set([1, terrain.detailAmp, terrain.roadHalf, terrain.roadSpacing], 128);
      u.set([terrain.water ?? -1e6, terrain.maxH - terrain.minH, terrain.road.length, terrain.noiseSeed], 132);
      u.set([terrain.minH, terrain.maxH, terrain.asphaltHalf, env.snow], 136);
    }
    this.device.queue.writeBuffer(this.uniform, 0, u);

    // ---- encode -------------------------------------------------------------------------
    const enc = this.device.createCommandEncoder();
    const drawAll = (pass: GPURenderPassEncoder, draws: Draw[]) => {
      if (!draws.length) return;
      pass.setVertexBuffer(1, this.instBuf!);
      for (const d of draws) {
        pass.setVertexBuffer(0, d.mesh.vbuf);
        pass.setIndexBuffer(d.mesh.ibuf, 'uint32');
        pass.drawIndexed(d.mesh.count, d.count, 0, 0, d.first);
      }
    };
    shadowDraws.forEach((draws, c) => {
      const pass = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: { view: this.shadowViews[c], depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      });
      pass.setPipeline(this.shadowPipe);
      pass.setBindGroup(0, this.shadowBinds[c]);
      drawAll(pass, draws);
      pass.end();
    });

    const scene = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaa!.createView(), resolveTarget: this.hdr!.createView(),
        loadOp: 'clear', storeOp: 'discard', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }, {
        view: this.gbufMsaa!.createView(), resolveTarget: this.gbuf!.createView(),
        loadOp: 'clear', storeOp: 'discard', clearValue: { r: 60000, g: 0, b: 0, a: 1 },
      }],
      depthStencilAttachment: { view: this.depth!.createView(), depthLoadOp: 'clear', depthStoreOp: 'discard', depthClearValue: 0 },
    });
    scene.setBindGroup(0, this.sceneBind!);
    scene.setPipeline(this.skyPipe);
    scene.draw(3);
    if (patchCount) {
      scene.setPipeline(this.terrainPipe);
      scene.setVertexBuffer(0, this.patch.vbuf);
      scene.setVertexBuffer(1, this.patchBuf!);
      scene.setIndexBuffer(this.patch.ibuf, 'uint32');
      scene.drawIndexed(this.patch.count, patchCount);
    }
    scene.setPipeline(this.meshPipe);
    drawAll(scene, mainDraws);
    const water = terrain?.water !== null && terrain?.water !== undefined;
    if (water) {
      scene.setPipeline(this.waterPipe);
      scene.draw(6);
    }
    const drops = Math.round(env.precip * (env.precipSpeed < 5 ? 12000 : 30000));
    if (drops) {
      scene.setPipeline(this.precipPipe);
      scene.draw(drops * 2);
    }
    scene.end();

    const fullscreen = (view: GPUTextureView, pipe: GPURenderPipeline, bind: GPUBindGroup, load: GPULoadOp) => {
      const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: load, storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bind);
      pass.draw(3);
      pass.end();
    };
    // Post chain: ping-pong between hdr (0) and post (1).
    const postPasses: [string, GPURenderPipeline][] = [];
    if (reflect) postPasses.push(['reflect', this.reflectPipe]);
    if (lens.on) postPasses.push(['dof', this.dofPipe]);
    if (shutterFrom) postPasses.push(['motion', this.motionPipe]);
    const images = [this.hdr!, this.post!];
    let cur = 0;
    for (const [, pipe] of postPasses) {
      fullscreen(images[1 - cur].createView(), pipe, this.postBinds[cur], 'clear');
      cur = 1 - cur;
    }

    const levels = this.bloomViews.length;
    for (let i = 0; i < levels; i++) fullscreen(this.bloomViews[i], this.downPipe, i === 0 ? this.bloomFirst[cur] : this.bloomBinds.down[i], 'clear');
    for (let i = levels - 1; i > 0; i--) fullscreen(this.bloomViews[i - 1], this.upPipe, this.bloomBinds.up[i], 'load');
    const out = (this.ctx ? this.ctx.getCurrentTexture() : this.offscreen!).createView();
    const acc = opts.accumulate;
    if (acc && acc.index > 0) {
      const pass = enc.beginRenderPass({ colorAttachments: [{ view: out, loadOp: 'load', storeOp: 'store' }] });
      const k = 1 / (acc.index + 1);
      pass.setPipeline(this.accumPipe);
      pass.setBlendConstant({ r: k, g: k, b: k, a: k });
      pass.setBindGroup(0, this.compBinds[cur]);
      pass.draw(3);
      pass.end();
    } else {
      fullscreen(out, this.compPipe, this.compBinds[cur], 'clear');
    }
    this.device.queue.submit([enc.finish()]);

    const passes = shadowDraws.length + 1 + levels * 2 + postPasses.length;
    const patchDraws = patchCount ? 1 : 0;
    return {
      triangles, instances: n, culled, lodBias: bias, lights: lightCount, shadowCasters,
      drawCalls: mainDraws.length + shadowDraws.reduce((s, d) => s + d.length, 0) + 1 + (drops ? 1 : 0) + patchDraws + (water ? 1 : 0) + passes - 1,
      post: postPasses.map(([name]) => name),
      terrainPatches: mainPatches.length / 4, chunks: chunksInView,
    };
  }

  /** Frustum-cull and LOD-select objects into (mesh, lod) buckets. `lodOf` returns -1 to skip. */
  private bucket(
    planes: Float32Array[], lodOf: (o: Obj, distance: number) => number, eye: Vec3,
    all: (fn: (o: Obj) => void) => void, onCull: () => void,
  ): Map<string, Obj[]> {
    const buckets = new Map<string, Obj[]>();
    all((o) => {
      for (const p of planes) if (p[0] * o.p[0] + p[1] * o.p[1] + p[2] * o.p[2] + p[3] < -o.rad) { onCull(); return; }
      const d = Math.hypot(o.p[0] - eye[0], o.p[1] - eye[1], o.p[2] - eye[2]);
      const lod = lodOf(o, d);
      if (lod < 0) { onCull(); return; }
      const key = `${o.mesh}:${lod}`;
      let b = buckets.get(key);
      if (!b) buckets.set(key, (b = []));
      b.push(o);
    });
    return buckets;
  }

  /** Light-space matrix for one cascade, snapped to whole texels so shadows don't shimmer. */
  private cascadeMatrix(centre: Vec3, radius: number, sunDir: Vec3, res: number): Float32Array {
    const back = radius + 400;
    const up: Vec3 = Math.abs(sunDir[1]) > 0.99 ? [0, 0, 1] : [0, 1, 0];
    const view = lookAt(add(centre, scale(sunDir, back)), centre, up);
    const proj = ortho(radius, 0.1, back + radius);
    let vp = multiply(proj, view);
    const ox = (vp[12] * res) / 2, oy = (vp[13] * res) / 2;
    proj[12] += ((Math.round(ox) - ox) * 2) / res;
    proj[13] += ((Math.round(oy) - oy) * 2) / res;
    vp = multiply(proj, view);
    return vp;
  }

  /** Upload the lights that matter for this frame; returns how many. */
  private uploadLights(frame: FrameState, statics: Obj[], viewProj: Float32Array, eye: Vec3): number {
    if (this.staticLightsOf !== statics) {
      this.staticLightsOf = statics;
      this.staticLights = statics.filter((o) => o.light);
    }
    const { data, count } = packLights([...this.staticLights, ...frame.dynamic], frame.env.night, frustumPlanes(viewProj), eye, MAX_LIGHTS);
    this.device.queue.writeBuffer(this.lightBuf, 0, data);
    return count;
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

/** Is an axis-aligned box at least partly inside all planes? */
function boxVisible(planes: Float32Array[], min: Vec3, max: Vec3): boolean {
  for (const p of planes) {
    const x = p[0] > 0 ? max[0] : min[0], y = p[1] > 0 ? max[1] : min[1], z = p[2] > 0 ? max[2] : min[2];
    if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
  }
  return true;
}
