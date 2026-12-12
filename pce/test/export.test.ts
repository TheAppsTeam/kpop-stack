import { test } from 'node:test';
import assert from 'node:assert/strict';
import { muxWebM, readChildren, readUint, vint, opusHead, WEBM_ID as ID, type Packet } from '../src/export/webm.ts';
import { keyframes, vp9Codec } from '../src/export/film.ts';
import { compile } from '../src/psl/compile.ts';

const find = (nodes: ReturnType<typeof readChildren>, id: number) => nodes.filter((n) => n.id === id);
const one = (nodes: ReturnType<typeof readChildren>, id: number) => {
  const r = find(nodes, id);
  assert.equal(r.length, 1, `expected one element 0x${id.toString(16)}`);
  return r[0];
};

function film(seconds: number, fps: number, gop: number, withAudio: boolean) {
  const videoPackets: Packet[] = [];
  for (let i = 0; i < seconds * fps; i++)
    videoPackets.push({ data: new Uint8Array([i & 0xff, 1, 2, 3]), timestamp: Math.round((i * 1e6) / fps), key: i % gop === 0 });
  const audioPackets: Packet[] = [];
  if (withAudio) for (let us = 0; us < seconds * 1e6; us += 20_000) audioPackets.push({ data: new Uint8Array([9, 9]), timestamp: us, duration: 20_000, key: true });
  return { videoPackets, audioPackets };
}

test('vint: minimal and fixed widths', () => {
  assert.deepEqual([...vint(1)], [0x81]);
  assert.deepEqual([...vint(126)], [0xfe]);
  assert.deepEqual([...vint(127)], [0x40, 0x7f]); // 0xff is reserved for "unknown size"
  assert.deepEqual([...vint(5, 8)], [0x01, 0, 0, 0, 0, 0, 0, 5]);
});

test('webm: header, tracks, clusters per keyframe, cues point at clusters', () => {
  const { videoPackets, audioPackets } = film(5, 30, 60, true);
  const file = muxWebM({ video: { codec: 'vp9', width: 1920, height: 1080, fps: 30 }, videoPackets, audio: { codec: 'opus', sampleRate: 48000, channels: 2 }, audioPackets });
  const top = readChildren(file);
  assert.equal(top.length, 2);
  const docType = one(readChildren(top[0].data), ID.DocType);
  assert.equal(new TextDecoder().decode(docType.data), 'webm');
  const seg = one(top, ID.Segment);
  const kids = readChildren(seg.data);

  const info = readChildren(one(kids, ID.Info).data);
  assert.equal(readUint(one(info, ID.TimecodeScale).data), 1_000_000);
  const dur = new DataView(one(info, ID.Duration).data.slice().buffer).getFloat64(0);
  assert.ok(Math.abs(dur - 5000) < 1, `duration ${dur}`);

  const tracks = find(readChildren(one(kids, ID.Tracks).data), ID.TrackEntry).map((t) => readChildren(t.data));
  assert.equal(tracks.length, 2);
  assert.equal(new TextDecoder().decode(one(tracks[0], ID.CodecID).data), 'V_VP9');
  const v = readChildren(one(tracks[0], ID.Video).data);
  assert.equal(readUint(one(v, ID.PixelWidth).data), 1920);
  assert.equal(new TextDecoder().decode(one(tracks[1], ID.CodecID).data), 'A_OPUS');
  assert.equal(new TextDecoder().decode(one(tracks[1], ID.CodecPrivate).data.subarray(0, 8)), 'OpusHead');

  // 150 frames, keyframe every 60 → 3 clusters, each starting with a video keyframe.
  const clusters = find(kids, ID.Cluster);
  assert.equal(clusters.length, 3);
  let video = 0, audio = 0, prev = -1;
  for (const c of clusters) {
    const ck = readChildren(c.data);
    const base = readUint(one(ck, ID.Timecode).data);
    const blocks = find(ck, ID.SimpleBlock);
    assert.equal(blocks[0].data[0], 0x81, 'cluster opens with video');
    assert.equal(blocks[0].data[3] & 0x80, 0x80, 'cluster opens with a keyframe');
    for (const b of blocks) {
      const t = base + new DataView(b.data.buffer, b.data.byteOffset).getInt16(1);
      assert.ok(t >= prev, 'blocks are in time order');
      prev = t;
      if (b.data[0] === 0x81) video++; else audio++;
    }
  }
  assert.equal(video, 150);
  assert.equal(audio, 250);

  // Cues and SeekHead positions are relative to the Segment data and land on real elements.
  const cues = find(readChildren(one(kids, ID.Cues).data), ID.CuePoint);
  assert.equal(cues.length, 3);
  cues.forEach((cp, i) => {
    const pos = readUint(one(readChildren(one(readChildren(cp.data), ID.CueTrackPositions).data), ID.CueClusterPosition).data);
    assert.equal(pos, clusters[i].start); // both relative to the Segment data
  });
  for (const s of find(readChildren(one(kids, ID.SeekHead).data), ID.Seek)) {
    const sk = readChildren(s.data);
    const target = readUint(one(sk, ID.SeekID).data);
    const pos = readUint(one(sk, ID.SeekPosition).data);
    assert.equal(kids.find((k) => k.start === pos)?.id, target);
  }
});

test('webm: long GOP is split so relative timecodes fit in int16', () => {
  const { videoPackets } = film(70, 10, 10_000, false); // a single keyframe, 70 s
  const file = muxWebM({ video: { codec: 'vp8', width: 64, height: 64, fps: 10 }, videoPackets });
  const kids = readChildren(readChildren(file)[1].data);
  const clusters = find(kids, ID.Cluster);
  assert.ok(clusters.length >= 3);
  for (const c of clusters)
    for (const b of find(readChildren(c.data), ID.SimpleBlock)) assert.ok(new DataView(b.data.buffer, b.data.byteOffset).getInt16(1) >= 0);
  assert.equal(find(readChildren(one(kids, ID.Tracks).data), ID.TrackEntry).length, 1, 'no audio track without audio packets');
});

test('opusHead layout', () => {
  const h = opusHead(2, 48000, 312);
  assert.equal(h.length, 19);
  assert.equal(h[9], 2);
  assert.equal(h[10] | (h[11] << 8), 312);
});

test('vp9 level follows resolution and frame rate', () => {
  assert.equal(vp9Codec(1920, 1080, 30), 'vp09.00.40.08');
  assert.equal(vp9Codec(1920, 1080, 60), 'vp09.00.41.08');
  assert.equal(vp9Codec(3840, 2160, 30), 'vp09.00.50.08');
  assert.equal(vp9Codec(3840, 2160, 60), 'vp09.00.51.08');
});

test('keyframes: first frame, every camera cut, at most 2 s apart', () => {
  const { scene, diagnostics } = compile(`scene("K") {
  duration: 10s
  camera { movement: static start: 0 end: 3 }
  camera { movement: orbit start: 3.5 end: 10 }
}`);
  assert.ok(scene, JSON.stringify(diagnostics));
  const k = keyframes(scene, 30, 300);
  assert.ok(k.has(0) && k.has(105), [...k].join(','));
  const sorted = [...k].sort((a, b) => a - b);
  for (let i = 1; i < sorted.length; i++) assert.ok(sorted[i] - sorted[i - 1] <= 60);
  assert.ok(sorted[sorted.length - 1] < 300);
});
