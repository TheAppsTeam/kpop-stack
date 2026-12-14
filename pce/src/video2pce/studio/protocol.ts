// Messages between the studio page and its compile worker. The worker reads frames through the
// page (only the page can seek a <video>): it asks for a frame, the page answers with its pixels.
import type { CompileOptions, CompileProgress } from '../compile.ts';
import type { Program } from '../ir.ts';

export type CompileSettings = Omit<CompileOptions, 'onProgress' | 'signal' | 'audio'>;

export type ToWorker =
  | { type: 'compile'; source: { name: string; duration: number; width: number; height: number }; audio: { pcm: Float32Array; sampleRate: number } | null; options: Partial<CompileSettings> }
  | { type: 'frame'; req: number; data: Uint8ClampedArray | null; error?: string }
  | { type: 'demo'; width: number; height: number }
  | { type: 'cancel' };

export type FromWorker =
  | { type: 'frame'; req: number; t: number; w: number; h: number }
  | { type: 'progress'; p: CompileProgress }
  | { type: 'done'; program: Program; seconds: number }
  | { type: 'demo-progress'; done: number; total: number }
  | { type: 'demo'; blob: Blob }
  | { type: 'error'; name: string; message: string };
