// Minimal WebM (Matroska) muxer: no dependencies, whole file assembled in memory.
// Writes EBML header, SeekHead, Info, Tracks, Clusters (one per video keyframe, split if a
// cluster would exceed the 16-bit relative timecode) and Cues, so players can seek.

export type VideoCodec = 'vp8' | 'vp9' | 'av1';

export interface VideoTrack { codec: VideoCodec; width: number; height: number; fps: number; description?: Uint8Array; }
export interface AudioTrack { codec: 'opus'; sampleRate: number; channels: number; description?: Uint8Array; }
/** One encoded frame or packet. Times are in microseconds, as WebCodecs reports them. */
export interface Packet { data: Uint8Array; timestamp: number; duration?: number; key: boolean; }

const CODEC_ID: Record<VideoCodec, string> = { vp8: 'V_VP8', vp9: 'V_VP9', av1: 'V_AV1' };
const MAX_CLUSTER_MS = 30_000; // relative block timecode is int16 (ms)

// ---- EBML primitives ------------------------------------------------------------------------

type Bytes = Uint8Array;

function concat(parts: Bytes[]): Bytes {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function idBytes(id: number): Bytes {
  const b: number[] = [];
  for (let v = id; v > 0; v = Math.floor(v / 256)) b.unshift(v & 0xff);
  return new Uint8Array(b);
}

/** EBML variable-length size. `width` forces a fixed length (used for back-patched sizes). */
export function vint(n: number, width?: number): Bytes {
  let len = width ?? 1;
  if (!width) while (n >= 2 ** (7 * len) - 1) len++;
  const out = new Uint8Array(len);
  let v = n;
  for (let i = len - 1; i >= 0; i--) { out[i] = v & 0xff; v = Math.floor(v / 256); }
  out[0] |= 0x80 >> (len - 1);
  return out;
}

function uintBytes(n: number, width?: number): Bytes {
  const b: number[] = [];
  for (let v = n; v > 0; v = Math.floor(v / 256)) b.unshift(v & 0xff);
  while (b.length < (width ?? 1)) b.unshift(0);
  return new Uint8Array(b);
}

const el = (id: number, ...body: Bytes[]): Bytes => { const d = concat(body); return concat([idBytes(id), vint(d.length), d]); };
const u = (id: number, n: number, width?: number) => el(id, uintBytes(n, width));
const str = (id: number, s: string) => el(id, new TextEncoder().encode(s));
const f64 = (id: number, x: number) => { const b = new Uint8Array(8); new DataView(b.buffer).setFloat64(0, x); return el(id, b); };

// ---- Element IDs ---------------------------------------------------------------------------

const ID = {
  EBML: 0x1a45dfa3, EBMLVersion: 0x4286, EBMLReadVersion: 0x42f7, EBMLMaxIDLength: 0x42f2, EBMLMaxSizeLength: 0x42f3,
  DocType: 0x4282, DocTypeVersion: 0x4287, DocTypeReadVersion: 0x4285,
  Segment: 0x18538067, SeekHead: 0x114d9b74, Seek: 0x4dbb, SeekID: 0x53ab, SeekPosition: 0x53ac,
  Info: 0x1549a966, TimecodeScale: 0x2ad7b1, Duration: 0x4489, MuxingApp: 0x4d80, WritingApp: 0x5741,
  Tracks: 0x1654ae6b, TrackEntry: 0xae, TrackNumber: 0xd7, TrackUID: 0x73c5, TrackType: 0x83, FlagLacing: 0x9c,
  CodecID: 0x86, CodecPrivate: 0x63a2, DefaultDuration: 0x23e383, CodecDelay: 0x56aa, SeekPreRoll: 0x56bb,
  Video: 0xe0, PixelWidth: 0xb0, PixelHeight: 0xba, Audio: 0xe1, SamplingFrequency: 0xb5, Channels: 0x9f,
  Cluster: 0x1f43b675, Timecode: 0xe7, SimpleBlock: 0xa3,
  Cues: 0x1c53bb6b, CuePoint: 0xbb, CueTime: 0xb3, CueTrackPositions: 0xb7, CueTrack: 0xf7, CueClusterPosition: 0xf1,
} as const;

/** Opus identification header, used when the encoder does not supply one. */
export function opusHead(channels: number, sampleRate: number, preSkip = 312): Bytes {
  const b = new Uint8Array(19);
  b.set(new TextEncoder().encode('OpusHead'));
  const v = new DataView(b.buffer);
  b[8] = 1;
  b[9] = channels;
  v.setUint16(10, preSkip, true);
  v.setUint32(12, sampleRate, true);
  return b;
}

function opusPreSkip(head: Bytes): number {
  return head.length >= 12 ? head[10] | (head[11] << 8) : 0;
}

export interface MuxInput { video: VideoTrack; videoPackets: Packet[]; audio?: AudioTrack; audioPackets?: Packet[]; app?: string; }

export function muxWebM(input: MuxInput): Uint8Array {
  const { video, videoPackets } = input;
  const audio = input.audioPackets?.length ? input.audio : undefined;
  const audioPackets = audio ? input.audioPackets! : [];
  const app = input.app ?? 'PCE';
  const ms = (us: number) => Math.round(us / 1000);

  // Duration: end of the last video frame (or audio packet).
  const end = (ps: Packet[], dflt: number) => ps.reduce((m, p) => Math.max(m, p.timestamp + (p.duration ?? dflt)), 0);
  const durationMs = Math.max(end(videoPackets, 1e6 / video.fps), end(audioPackets, 20_000)) / 1000;

  const header = el(ID.EBML,
    u(ID.EBMLVersion, 1), u(ID.EBMLReadVersion, 1), u(ID.EBMLMaxIDLength, 4), u(ID.EBMLMaxSizeLength, 8),
    str(ID.DocType, 'webm'), u(ID.DocTypeVersion, 4), u(ID.DocTypeReadVersion, 2));

  const info = el(ID.Info, u(ID.TimecodeScale, 1_000_000), str(ID.MuxingApp, app), str(ID.WritingApp, app), f64(ID.Duration, durationMs));

  const videoEntry = el(ID.TrackEntry,
    u(ID.TrackNumber, 1), u(ID.TrackUID, 1), u(ID.TrackType, 1), u(ID.FlagLacing, 0),
    str(ID.CodecID, CODEC_ID[video.codec]),
    ...(video.description?.length ? [el(ID.CodecPrivate, video.description)] : []),
    u(ID.DefaultDuration, Math.round(1e9 / video.fps)),
    el(ID.Video, u(ID.PixelWidth, video.width), u(ID.PixelHeight, video.height)));
  let audioEntry: Bytes = new Uint8Array(0);
  if (audio) {
    const head = audio.description?.length ? audio.description : opusHead(audio.channels, audio.sampleRate);
    audioEntry = el(ID.TrackEntry,
      u(ID.TrackNumber, 2), u(ID.TrackUID, 2), u(ID.TrackType, 2), u(ID.FlagLacing, 0),
      str(ID.CodecID, 'A_OPUS'), el(ID.CodecPrivate, head),
      u(ID.CodecDelay, Math.round((opusPreSkip(head) / 48000) * 1e9)), u(ID.SeekPreRoll, 80_000_000),
      el(ID.Audio, f64(ID.SamplingFrequency, audio.sampleRate), u(ID.Channels, audio.channels)));
  }
  const tracks = el(ID.Tracks, videoEntry, audioEntry);

  // Interleave packets by time; video first on ties so each cluster opens with its keyframe.
  type Tagged = Packet & { track: 1 | 2 };
  const all: Tagged[] = [
    ...videoPackets.map((p) => ({ ...p, track: 1 as const })),
    ...audioPackets.map((p) => ({ ...p, track: 2 as const, key: true })),
  ].sort((a, b) => a.timestamp - b.timestamp || a.track - b.track);

  // Clusters, with their offset relative to the start of the Segment's data.
  const SEEKHEAD_SIZE = seekHead(0, 0, 0).length; // fixed-width positions, so size is known up front
  let pos = SEEKHEAD_SIZE + info.length + tracks.length;
  const clusters: Bytes[] = [];
  const cues: { time: number; pos: number }[] = [];
  let blocks: Bytes[] = [];
  let clusterTime = -1;
  const flush = () => {
    if (clusterTime < 0) return;
    const c = el(ID.Cluster, u(ID.Timecode, clusterTime), ...blocks);
    cues.push({ time: clusterTime, pos });
    clusters.push(c);
    pos += c.length;
    blocks = [];
  };
  for (const p of all) {
    const t = ms(p.timestamp);
    const newCluster = clusterTime < 0 || (p.track === 1 && p.key) || t - clusterTime > MAX_CLUSTER_MS;
    if (newCluster) { flush(); clusterTime = t; }
    const head = new Uint8Array(4);
    head[0] = 0x80 | p.track; // track number as a 1-byte vint
    new DataView(head.buffer).setInt16(1, t - clusterTime);
    head[3] = p.key ? 0x80 : 0;
    blocks.push(el(ID.SimpleBlock, head, p.data));
  }
  flush();

  const cuesEl = el(ID.Cues, ...cues.map((c) =>
    el(ID.CuePoint, u(ID.CueTime, c.time), el(ID.CueTrackPositions, u(ID.CueTrack, 1), u(ID.CueClusterPosition, c.pos)))));
  const seek = seekHead(SEEKHEAD_SIZE, SEEKHEAD_SIZE + info.length, pos);
  const body = concat([seek, info, tracks, ...clusters, cuesEl]);
  const segment = concat([idBytes(ID.Segment), vint(body.length, 8), body]);
  return concat([header, segment]);
}

function seekHead(infoPos: number, tracksPos: number, cuesPos: number): Bytes {
  const entry = (id: number, p: number) => el(ID.Seek, el(ID.SeekID, idBytes(id)), u(ID.SeekPosition, p, 8));
  return el(ID.SeekHead, entry(ID.Info, infoPos), entry(ID.Tracks, tracksPos), entry(ID.Cues, cuesPos));
}

// ---- Reader (tests and diagnostics) --------------------------------------------------------

export interface EbmlNode { id: number; start: number; size: number; data: Uint8Array; }

function readVint(b: Uint8Array, o: number, keepMarker: boolean): { value: number; len: number } {
  const first = b[o];
  let len = 1;
  while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++;
  let v = keepMarker ? first : first & (0xff >> len);
  for (let i = 1; i < len; i++) v = v * 256 + b[o + i];
  return { value: v, len };
}

/** Children of an EBML master element (or of a whole file when given its bytes). */
export function readChildren(b: Uint8Array, start = 0, end = b.length): EbmlNode[] {
  const out: EbmlNode[] = [];
  let o = start;
  while (o < end) {
    const id = readVint(b, o, true);
    const size = readVint(b, o + id.len, false);
    const dataStart = o + id.len + size.len;
    out.push({ id: id.value, start: o, size: size.value, data: b.subarray(dataStart, dataStart + size.value) });
    o = dataStart + size.value;
  }
  return out;
}

export function readUint(d: Uint8Array): number {
  let v = 0;
  for (const x of d) v = v * 256 + x;
  return v;
}

export { ID as WEBM_ID };
