#!/usr/bin/env python
"""Never the same twice, for any engine: the memory of renditions from the command line.

    # 1. the unit of "different": how much your own takes of one text differ (manifest with groups)
    python scripts/novelty.py calibrate data/own/recordings.jsonl --memory voices/me.history.jsonl

    # 2. for every line keep one candidate that sounds like none of the earlier renditions of that text
    #    (wavs of any engine named <line>_<k>.wav: several seeds of a song model, of Pocket TTS, ...)
    python scripts/novelty.py pick --wavs out/acestep --texts eval/prose/texts.txt \
        --memory voices/me.history.jsonl --out out/acestep_picked

    # 3. the voice of the day for engines that clone a voice from a prompt (song models continuing
    #    a recording, Pocket TTS): a random piece of your recordings, slightly higher or lower, brighter
    #    or darker — a continuous change, not a choice from a list
    python scripts/novelty.py vary-prompt data/own/raw/*.wav --seconds 10 --out out/prompt_today.wav

``calibrate`` writes into the memory file the unit of distance (1.0 = median distance between two of
your plain takes of the same text, ``--style neutral``) and the "still you" bounds of the voice of the
moment (from every take, all manners: expressive renditions are still you). ``pick``, the GSD
runtime (``SpeechSession(renditions=...)``, DSL ``history:``) and ``synthesize.py --history`` use them;
several engines can share one memory. Without calibration distances are in raw fingerprint units.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from gsd.audio import load_audio, save_audio
from gsd.voice.novelty import RenditionMemory, audio_fingerprint

NAME = re.compile(r"^(\d+)(?:_(\d+))?$")


def rounded(x: float) -> Optional[float]:
    return None if x is None or math.isinf(x) or math.isnan(x) else round(float(x), 3)


# ----------------------------------------------------------------------------------------------
# calibrate
# ----------------------------------------------------------------------------------------------


def cmd_calibrate(args) -> int:
    from gsd.training.dataset import read_manifests, record_root, resolve_path

    records, root = read_manifests(args.manifest)
    groups: dict[str, list] = defaultdict(list)
    takes = []
    for r in records:
        if r.get("group") is None:
            continue
        if args.limit and len(takes) >= args.limit:
            break
        path = resolve_path(r.get("path") or r["audio_filepath"], record_root(r, root))
        dur = r.get("duration")
        wav, sr = load_audio(path, start=float(r.get("start") or 0.0), duration=float(dur) if dur else None)
        fp = audio_fingerprint(wav, sr)
        takes.append(fp)
        if args.style == "all" or r.get("style") in (None, args.style):
            groups[str(r["group"])].append(fp)
    if not any(len(g) >= 2 for g in groups.values()):
        print(f"calibration needs records sharing a 'group' (record_voice.py writes it: all takes of one text) "
              f"with style '{args.style}' (--style all: every manner)", file=sys.stderr)
        return 2
    memory = RenditionMemory(args.memory)
    stats = memory.calibrate(groups.values(), identity_takes=takes)
    stats["style"] = args.style
    stats["memory"] = str(args.memory)
    print(json.dumps(stats, ensure_ascii=False))
    return 0


# ----------------------------------------------------------------------------------------------
# pick
# ----------------------------------------------------------------------------------------------


def cmd_pick(args) -> int:
    with open(args.texts, encoding="utf-8") as f:
        texts = [line.rstrip("\n") for line in f]
    files: dict[int, list[Path]] = defaultdict(list)
    for fn in sorted(Path(args.wavs).glob("*.wav")):
        m = NAME.match(fn.stem)
        if m and int(m.group(1)) < len(texts) and texts[int(m.group(1))].strip():
            files[int(m.group(1))].append(fn)
    if not files:
        print(f"no <line>_<k>.wav files for the texts in {args.wavs}", file=sys.stderr)
        return 2
    memory = RenditionMemory(args.memory, min_distance=args.novelty, max_identity=args.max_identity)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in sorted(files):
        text, cands = texts[i], files[i]
        fps = [audio_fingerprint(*load_audio(fn)) for fn in cands]
        k = memory.pick(text, fps)
        row = {"line": i, "chosen": cands[k].name, "candidates": len(cands),
               "novelty": rounded(memory.novelty(text, fps[k])),
               "identity": round(memory.identity_distance(fps[k]), 3),
               "acceptable": memory.acceptable(text, fps[k])}
        shutil.copyfile(cands[k], out / f"{i:04d}.wav")
        memory.add(text, fps[k])
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    summary = {"lines": len(rows), "acceptable": sum(r["acceptable"] for r in rows),
               "calibrated": memory.calibrated, "remembered": len(memory), "memory": str(args.memory)}
    with open(out / "picked.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "lines": rows}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


# ----------------------------------------------------------------------------------------------
# vary-prompt
# ----------------------------------------------------------------------------------------------


def _quiet_point(wav: np.ndarray, sr: int, at: int, radius_s: float = 0.5) -> int:
    """The quietest 20 ms frame within ``radius_s`` of sample ``at`` (do not cut a prompt mid-word)."""
    hop = max(1, int(0.02 * sr))
    lo, hi = max(0, at - int(radius_s * sr)), min(len(wav) - hop, at + int(radius_s * sr))
    if hi <= lo:
        return max(0, min(at, len(wav)))
    starts = np.arange(lo, hi, hop)
    energy = [float(np.mean(wav[s : s + hop] ** 2)) for s in starts]
    return int(starts[int(np.argmin(energy))])


def vary_prompt(wav: np.ndarray, sr: int, rng: np.random.Generator, seconds: float = 10.0, pitch: float = 0.3,
                tilt: float = 1.5) -> tuple[np.ndarray, dict]:
    """A continuously varied voice prompt: a random piece (cut at quiet points), shifted by a random
    fraction of a semitone (by resampling: the tempo moves with it by the same 1-2 %) and tilted by a
    random number of dB per octave around 1 kHz (brighter or darker)."""
    from scipy.signal import resample

    n = int(seconds * sr)
    start = 0
    if 0 < n < len(wav):
        start = _quiet_point(wav, sr, int(rng.integers(0, len(wav) - n + 1)))
        end = _quiet_point(wav, sr, min(len(wav), start + n))
        x = wav[start:end] if end - start > sr else wav[start : start + n]
    else:
        x = wav
    p = float(rng.uniform(-pitch, pitch))
    t = float(rng.uniform(-tilt, tilt))
    y = resample(x, max(1, int(round(len(x) / 2.0 ** (p / 12.0)))))
    f = np.fft.rfftfreq(len(y), 1.0 / sr)
    gain = 10.0 ** (t * np.log2(np.clip(f, 100.0, 8000.0) / 1000.0) / 20.0)
    y = np.fft.irfft(np.fft.rfft(y) * gain, len(y)).astype(np.float32)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    return y, {"start_s": round(start / sr, 2), "seconds": round(len(y) / sr, 2), "pitch_st": round(p, 3),
               "tilt_db_per_octave": round(t, 3)}


def cmd_vary_prompt(args) -> int:
    rng = np.random.default_rng(args.seed)
    src = Path(args.references[int(rng.integers(0, len(args.references)))])
    wav, sr = load_audio(src)
    y, info = vary_prompt(wav, sr, rng, args.seconds, args.pitch, args.tilt)
    save_audio(args.out, y, sr)
    print(json.dumps({"source": str(src), "out": str(args.out), **info}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="unit of distance and identity bounds from your real takes")
    c.add_argument("manifest", help="manifest path, glob or comma-separated list; records with 'group'")
    c.add_argument("--memory", required=True, help="memory file (.jsonl), e.g. voices/me.history.jsonl")
    c.add_argument("--limit", type=int, default=0, help="use only the first N takes")
    c.add_argument("--style", default="neutral",
                   help="takes that set the unit (record_voice.py styles; 'all': every manner). The 'still you' "
                        "bounds always use every take")
    p = sub.add_parser("pick", help="keep one candidate per line that sounds like no earlier rendition")
    p.add_argument("--wavs", required=True, help="folder with <line>_<k>.wav candidates")
    p.add_argument("--texts", required=True, help="one text per line")
    p.add_argument("--memory", required=True)
    p.add_argument("--out", required=True, help="folder for the chosen <line>.wav and picked.json")
    p.add_argument("--novelty", type=float, default=0.5, help="minimum distance to earlier renditions")
    p.add_argument("--max-identity", type=float, default=3.0, help="'still you' bound (after calibrate)")
    v = sub.add_parser("vary-prompt", help="today's voice prompt: a continuously varied piece of your recordings")
    v.add_argument("references", nargs="+", help="your recordings")
    v.add_argument("--out", required=True)
    v.add_argument("--seconds", type=float, default=10.0)
    v.add_argument("--pitch", type=float, default=0.3, help="max shift, semitones")
    v.add_argument("--tilt", type=float, default=1.5, help="max spectral tilt, dB per octave")
    v.add_argument("--seed", type=int, default=None, help="default: a new prompt every run")
    args = ap.parse_args(argv)
    return {"calibrate": cmd_calibrate, "pick": cmd_pick, "vary-prompt": cmd_vary_prompt}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
