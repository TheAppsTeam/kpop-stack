// Minimal MP4 (ISO BMFF) muxer: no dependencies, whole file in memory, `moov` before `mdat`
// ("fast start": playback can begin before the file is fully downloaded).
// Video: H.264 (avc1 + avcC from the encoder). Audio: AAC (mp4a + esds) or Opus (Opus + dOps).
import type { Packet } from './webm.ts';

export interface Mp4Video { codec: 'avc'; width: number; height: number; fps: number; description: Uint8Array; }
export interface Mp4Audio { codec: 'aac' | 'opus'; sampleRate: number; channels: number; description?: Uint8Array; }
export interface Mp4Input { video: Mp4Video; videoPackets: Packet[]; audio?: Mp4Audio; audioPackets?: Packet[]; }

const VIDEO_TIMESCALE = 90_000;
const MOVIE_TIMESCALE = 1000;

// ---- byte helpers ----------------------------------------------------------------------------

type Bytes = Uint8Array;

function concat(parts: Bytes[]): Bytes {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

const u8 = (...xs: number[]) => new Uint8Array(xs);
function u16(x: number): Bytes { const b = new Uint8Array(2); new DataView(b.buffer).setUint16(0, x); return b; }
function i16(x: number): Bytes { const b = new Uint8Array(2); new DataView(b.buffer).setInt16(0, x); return b; }
function u32(x: number): Bytes { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, x >>> 0); return b; }
function i32(x: number): Bytes { const b = new Uint8Array(4); new DataView(b.buffer).setInt32(0, x); return b; }
function u64(x: number): Bytes { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(x)); return b; }
const ascii = (s: string) => new TextEncoder().encode(s);
const zeros = (n: number) => new Uint8Array(n);

function box(type: string, ...body: Bytes[]): Bytes {
  const d = concat(body);
  return concat([u32(8 + d.length), ascii(type), d]);
}
const full = (type: string, version: number, flags: number, ...body: Bytes[]) =>
  box(type, u8(version, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff), ...body);

// Unity transformation matrix (16.16 and 2.30 fixed point).
const MATRIX = concat([u32(0x00010000), u32(0), u32(0), u32(0), u32(0x00010000), u32(0), u32(0), u32(0), u32(0x40000000)]);

// ---- codec helpers -----------------------------------------------------------------------------

/** H.264 High profile with the lowest level that fits the resolution and frame rate. */
export function avcCodec(width: number, height: number, fps: number): string {
  const mbs = Math.ceil(width / 16) * Math.ceil(height / 16), rate = mbs * fps;
  // [level_idc, max macroblocks per frame, max macroblocks per second]
  const levels: [number, number, number][] = [
    [0x1f, 3600, 108_000], [0x20, 5120, 216_000], [0x28, 8192, 245_760], [0x2a, 8704, 522_240],
    [0x32, 22_080, 589_824], [0x33, 36_864, 983_040], [0x34, 36_864, 2_073_600], [0x3c, 139_264, 4_177_920],
  ];
  const lvl = levels.find(([, f, r]) => mbs <= f && rate <= r) ?? levels[levels.length - 1];
  return `avc1.6400${lvl[0].toString(16).padStart(2, '0')}`;
}

/** AAC-LC AudioSpecificConfig, used when the encoder does not supply one. */
export function aacConfig(sampleRate: number, channels: number): Bytes {
  const rates = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
  const fi = Math.max(0, rates.indexOf(sampleRate));
  return u8((2 << 3) | (fi >> 1), ((fi & 1) << 7) | (channels << 3));
}

/** Opus pre-skip from an OpusHead (little-endian) or a default. */
function opusPreSkip(head?: Bytes): number {
  return head && head.length >= 12 && new TextDecoder().decode(head.subarray(0, 8)) === 'OpusHead' ? head[10] | (head[11] << 8) : 312;
}

/** MPEG-4 descriptor: tag, size as 4 bytes of 7 bits, payload. */
function descriptor(tag: number, ...body: Bytes[]): Bytes {
  const d = concat(body);
  const n = d.length;
  return concat([u8(tag, 0x80 | ((n >> 21) & 0x7f), 0x80 | ((n >> 14) & 0x7f), 0x80 | ((n >> 7) & 0x7f), n & 0x7f), d]);
}

// ---- tracks ------------------------------------------------------------------------------------

interface Sample { size: number; ticks: number; key: boolean; offset: number; cto: number; }


/** Run-length encoded sample durations. */
function stts(samples: Sample[]): Bytes {
  const runs: [number, number][] = [];
  for (const s of samples) {
    const last = runs[runs.length - 1];
    if (last && last[1] === s.ticks) last[0]++;
    else runs.push([1, s.ticks]);
  }
  return full('stts', 0, 0, u32(runs.length), ...runs.flatMap(([n, d]) => [u32(n), u32(d)]));
}

function sampleTables(samples: Sample[], entry: Bytes, video: boolean): Bytes {
  const parts = [
    full('stsd', 0, 0, u32(1), entry),
    stts(samples),
  ];
  if (samples.some((s) => s.cto !== 0)) parts.push(full('ctts', 1, 0, u32(samples.length), ...samples.flatMap((s) => [u32(1), i32(s.cto)])));
  if (video && samples.some((s) => !s.key)) {
    const keys = samples.map((s, i) => (s.key ? i + 1 : 0)).filter((i) => i > 0);
    parts.push(full('stss', 0, 0, u32(keys.length), ...keys.map(u32)));
  }
  parts.push(
    full('stsc', 0, 0, u32(1), u32(1), u32(1), u32(1)), // one sample per chunk
    full('stsz', 0, 0, u32(0), u32(samples.length), ...samples.map((s) => u32(s.size))),
    full('co64', 0, 0, u32(samples.length), ...samples.map((s) => u64(s.offset))),
  );
  return box('stbl', ...parts);
}

function trak(id: number, kind: 'vide' | 'soun', timescale: number, samples: Sample[], entry: Bytes, w: number, h: number, edit?: { skip: number }): Bytes {
  const mediaDur = samples.reduce((s, x) => s + x.ticks, 0);
  const visible = mediaDur - (edit?.skip ?? 0);
  const movieDur = Math.round((visible / timescale) * MOVIE_TIMESCALE);
  const tkhd = full('tkhd', 0, 3,
    u32(0), u32(0), u32(id), u32(0), u32(movieDur), zeros(8),
    u16(0), u16(0), u16(kind === 'soun' ? 0x0100 : 0), u16(0), MATRIX, u32(w << 16), u32(h << 16));
  const edts = edit ? box('edts', full('elst', 0, 0, u32(1), u32(movieDur), i32(edit.skip), u32(0x00010000))) : new Uint8Array(0);
  const mdhd = full('mdhd', 0, 0, u32(0), u32(0), u32(timescale), u32(mediaDur), u16(0x55c4) /* und */, u16(0));
  const hdlr = full('hdlr', 0, 0, u32(0), ascii(kind), zeros(12), ascii(kind === 'vide' ? 'VideoHandler\0' : 'SoundHandler\0'));
  const mhd = kind === 'vide' ? full('vmhd', 0, 1, zeros(8)) : full('smhd', 0, 0, zeros(4));
  const dinf = box('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1)));
  return box('trak', tkhd, edts, box('mdia', mdhd, hdlr, box('minf', mhd, dinf, sampleTables(samples, entry, kind === 'vide'))));
}

function avc1(v: Mp4Video): Bytes {
  return box('avc1',
    zeros(6), u16(1), // reserved, data_reference_index
    zeros(16), u16(v.width), u16(v.height),
    u32(0x00480000), u32(0x00480000), u32(0), u16(1),
    zeros(32), u16(0x0018), i16(-1),
    box('avcC', v.description));
}

function audioEntry(a: Mp4Audio): Bytes {
  const head = concat([zeros(6), u16(1), zeros(8), u16(a.channels), u16(16), u16(0), u16(0), u32(a.sampleRate << 16)]);
  if (a.codec === 'aac') {
    const asc = a.description?.length ? a.description : aacConfig(a.sampleRate, a.channels);
    const dcd = descriptor(0x04, u8(0x40, 0x15), u8(0, 0, 0), u32(0), u32(0), descriptor(0x05, asc));
    const esds = full('esds', 0, 0, descriptor(0x03, u16(1), u8(0), dcd, descriptor(0x06, u8(0x02))));
    return box('mp4a', head, esds);
  }
  // dOps is big-endian, unlike the OpusHead the encoder hands out.
  const dOps = box('dOps', u8(0, a.channels), u16(opusPreSkip(a.description)), u32(a.sampleRate), i16(0), u8(0));
  return box('Opus', head, dOps);
}

// ---- file --------------------------------------------------------------------------------------

export function muxMP4(input: Mp4Input): Uint8Array {
  const { video } = input;
  const audio = input.audioPackets?.length ? input.audio : undefined;
  const aPackets = audio ? input.audioPackets! : [];

  // Interleave by time; record each sample's position inside mdat's payload.
  type Tagged = Packet & { track: 1 | 2; order: number };
  const all: Tagged[] = [
    ...input.videoPackets.map((p, order) => ({ ...p, track: 1 as const, order })),
    ...aPackets.map((p, order) => ({ ...p, track: 2 as const, order })),
  ].sort((a, b) => a.timestamp - b.timestamp || a.track - b.track);
  const vPos = new Array<number>(input.videoPackets.length), aPos = new Array<number>(aPackets.length);
  let payload = 0;
  for (const p of all) {
    (p.track === 1 ? vPos : aPos)[p.order] = payload;
    payload += p.data.length;
  }

  /**
   * Decode times are the presentation times in ascending order; a frame shown out of decode
   * order gets a composition offset (ctts). Durations come from consecutive decode times.
   */
  const samplesOf = (ps: Packet[], scale: number, lastDurUs: number, positions: number[], dataStart: number): Sample[] => {
    const pts = ps.map((p) => Math.round((p.timestamp * scale) / 1e6));
    const dts = [...pts].sort((a, b) => a - b);
    return ps.map((p, i) => ({
      size: p.data.length,
      ticks: Math.max(1, i + 1 < ps.length ? dts[i + 1] - dts[i] : Math.round(((p.duration ?? lastDurUs) * scale) / 1e6)),
      key: p.key,
      offset: dataStart + positions[i],
      cto: pts[i] - dts[i],
    }));
  };

  const build = (dataStart: number) => {
    const vs = samplesOf(input.videoPackets, VIDEO_TIMESCALE, 1e6 / video.fps, vPos, dataStart);
    const traks = [trak(1, 'vide', VIDEO_TIMESCALE, vs, avc1(video), video.width, video.height)];
    let durMs = Math.round((vs.reduce((s, x) => s + x.ticks, 0) / VIDEO_TIMESCALE) * MOVIE_TIMESCALE);
    if (audio) {
      const frameUs = audio.codec === 'opus' ? 20_000 : (1024 / audio.sampleRate) * 1e6;
      const as = samplesOf(aPackets, audio.sampleRate, frameUs, aPos, dataStart);
      // Opus: the encoder's priming samples are trimmed by an edit list.
      const skip = audio.codec === 'opus' ? opusPreSkip(audio.description) : 0;
      traks.push(trak(2, 'soun', audio.sampleRate, as, audioEntry(audio), 0, 0, skip ? { skip } : undefined));
      durMs = Math.max(durMs, Math.round(((as.reduce((s, x) => s + x.ticks, 0) - skip) / audio.sampleRate) * MOVIE_TIMESCALE));
    }
    const mvhd = full('mvhd', 0, 0,
      u32(0), u32(0), u32(MOVIE_TIMESCALE), u32(durMs), u32(0x00010000), u16(0x0100), zeros(10), MATRIX, zeros(24), u32(traks.length + 1));
    return box('moov', mvhd, ...traks);
  };

  const ftyp = box('ftyp', ascii('isom'), u32(0x200), ascii('isom'), ascii('iso2'), ascii('avc1'), ascii('mp41'));
  const sizeProbe = build(0).length; // co64 offsets are fixed width: the size does not depend on them
  const moov = build(ftyp.length + sizeProbe + 16);
  // mdat with a 64-bit size header (16 bytes), so files over 4 GB stay valid.
  const mdatHead = concat([u32(1), ascii('mdat'), u64(16 + payload)]);
  const out = new Uint8Array(ftyp.length + moov.length + mdatHead.length + payload);
  out.set(ftyp, 0);
  out.set(moov, ftyp.length);
  out.set(mdatHead, ftyp.length + moov.length);
  let o = ftyp.length + moov.length + mdatHead.length;
  for (const p of all) { out.set(p.data, o); o += p.data.length; }
  return out;
}

// ---- reader (tests) --------------------------------------------------------------------------

export interface Mp4Box { type: string; start: number; size: number; body: Uint8Array; }

const CONTAINERS = new Set(['moov', 'trak', 'mdia', 'minf', 'stbl', 'dinf', 'edts']);

export function readBoxes(b: Uint8Array, start = 0, end = b.length): Mp4Box[] {
  const out: Mp4Box[] = [];
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let o = start;
  while (o + 8 <= end) {
    let size = dv.getUint32(o), head = 8;
    const type = new TextDecoder().decode(b.subarray(o + 4, o + 8));
    if (size === 1) { size = Number(dv.getBigUint64(o + 8)); head = 16; }
    out.push({ type, start: o, size, body: b.subarray(o + head, o + size) });
    o += size;
  }
  return out;
}

/** Find a box by path, e.g. 'moov/trak/mdia/minf/stbl/stsz' (first match at each level). */
export function findBox(b: Uint8Array, path: string, nth = 0): Mp4Box | undefined {
  let level = readBoxes(b);
  let found: Mp4Box | undefined;
  path.split('/').forEach((type, depth) => {
    const matches = level.filter((x) => x.type === type);
    found = depth === 0 || type !== 'trak' ? matches[0] : matches[nth];
    level = found && CONTAINERS.has(type) ? readBoxes(found.body) : [];
  });
  return found;
}
