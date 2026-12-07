#!/usr/bin/env python
"""Two-channel dialogues -> full-duplex training records (self channel + partner channel + VAD).

    python scripts/prepare_dialogs.py --input data/raw/dialogs --out data/dialog --codec pocket:<config> \
        --both-roles --asr gigaam:v3_e2e_rnnt

Input: stereo files (one speaker per channel, e.g. Expresso dialogues or your own two-microphone
recordings). Optional sidecar ``<name>.json``: ``{"speakers": ["me", "anna"], "turns": [{"channel": 0,
"start": 1.2, "end": 3.4, "text": "..."}]}``; without it the self channel can be transcribed with --asr,
or left without text (audio continuation: still teaches timing, backchannels and overlaps).

Each dialogue is cut into windows of ``--chunk-s`` seconds (default 30 s = 375 frames = data.max_frames).
Per window: self latents, partner latents, 50 Hz voice activity of both channels (``vad_file``: npz with
``va`` (N, 2) [self, partner] and ``rate``), prosody features of the self channel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from _common import pick_device, relpath

from gsd.audio import load_audio
from gsd.conversation.full_duplex import frame_voice_activity
from gsd.core.continuous_audio import LatentStats
from gsd.training.dataset import save_latents
from gsd.voice.prosody_engine import extract_prosody

AUDIO_EXT = (".wav", ".flac")


def window_text(turns: list[dict], channel: int, t0: float, t1: float) -> str:
    inside = [t for t in turns if int(t.get("channel", 0)) == channel and t["start"] >= t0 and t["end"] <= t1]
    return " ".join(str(t.get("text", "")).strip() for t in sorted(inside, key=lambda t: t["start"])).strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with stereo dialogue files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--codec", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--self-channel", type=int, default=0)
    ap.add_argument("--both-roles", action="store_true", help="also emit windows with the channels swapped")
    ap.add_argument("--chunk-s", type=float, default=30.0)
    ap.add_argument("--hop-s", type=float, default=20.0)
    ap.add_argument("--vad-threshold-db", type=float, default=-45.0)
    ap.add_argument("--asr", default=None, help="transcribe the self channel per window: hf:<model> | gigaam:<variant>")
    ap.add_argument("--valid-fraction", type=float, default=0.05)
    args = ap.parse_args(argv)

    from gsd.codec.backends import build_backend

    device = pick_device(args.device)
    backend = build_backend(args.codec, device=device)
    sr, fr = backend.sample_rate, backend.frame_rate
    asr = None
    if args.asr:
        from gsd.evaluation.asr import build_asr

        asr = build_asr(args.asr, device=device)
    inp, out = Path(args.input), Path(args.out)
    files = sorted(p for p in inp.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    records: list[dict] = []
    stats = LatentStats()
    for fi, path in enumerate(files):
        wav, _ = load_audio(path, sr, mono=False)
        if wav.ndim != 2 or wav.shape[0] < 2:
            print(f"[skip] {path}: not stereo", file=sys.stderr)
            continue
        side = path.with_suffix(".json")
        meta = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
        turns = meta.get("turns", [])
        speakers = meta.get("speakers") or [f"{path.stem}_ch0", f"{path.stem}_ch1"]
        va_full = np.stack([frame_voice_activity(wav[c], sr, 50.0, args.vad_threshold_db) for c in (0, 1)], axis=-1)
        total_s = wav.shape[1] / sr
        roles = [args.self_channel] + ([1 - args.self_channel] if args.both_roles else [])
        t0 = 0.0
        while t0 < total_s - 2.0:
            t1 = min(t0 + args.chunk_s, total_s)
            a, b = int(t0 * sr), int(t1 * sr)
            seg = wav[:, a:b]
            lats = backend.encode(torch.from_numpy(np.ascontiguousarray(seg[:2]))).float().cpu()  # (2, T, D)
            n_frames = int((b - a) * fr / sr)
            lats = lats[:, :n_frames]
            per = int(round(50.0 / fr))  # 50 Hz VAD frames per latent frame
            va = va_full[int(t0 * 50) : int(t0 * 50) + n_frames * per]
            for me in roles:
                other = 1 - me
                name = f"{path.stem}_{int(t0 * 1000):08d}_ch{me}"
                lat_self, lat_partner = out / "latents" / f"{name}.safetensors", out / "latents" / f"{name}_partner.safetensors"
                save_latents(lat_self, lats[me])
                save_latents(lat_partner, lats[other])
                stats.update(lats[me])
                vad_path = out / "vad" / f"{name}.npz"
                vad_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(vad_path, va=va[:, [me, other]].astype(np.float32), rate=np.float32(50.0))
                pros = extract_prosody(seg[me], sr, frame_hz=50.0)
                feat_path = out / "features" / f"{name}.npz"
                feat_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(feat_path, **pros)
                text = window_text(turns, me, t0, t1) if turns else (asr(seg[me], sr) if asr is not None else "")
                records.append({
                    "path": str(path.resolve()), "start": round(t0, 3), "duration": round(t1 - t0, 3),
                    "transcript": text, "speaker": str(speakers[me]), "audio_filepath": f"{path.resolve()}#ch{me}",
                    "session": f"{path.stem}#ch{me}", "is_end": False,
                    "latents_file": relpath(lat_self, out), "partner_latents_file": relpath(lat_partner, out),
                    "vad_file": relpath(vad_path, out), "features_file": relpath(feat_path, out),
                    "latent_frames": int(n_frames),
                })
            t0 += args.hop_s
        print(f"\r{fi + 1}/{len(files)} files, {len(records)} windows", end="", flush=True)
    print()
    rng = np.random.default_rng(0)
    sessions = sorted({r["path"] for r in records})
    held = {s for s in sessions if rng.random() < args.valid_fraction}
    for split, keep in (("train", lambda r: r["path"] not in held), ("valid", lambda r: r["path"] in held)):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                if keep(r):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if stats.count:
        stats.save(out / "latent_stats.json", codec=args.codec)
    print(f"{len(records)} windows from {len(files)} files -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
