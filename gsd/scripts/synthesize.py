#!/usr/bin/env python
"""Reading mode: text -> speech with a trained GSD checkpoint.

    python scripts/synthesize.py --checkpoint runs/gsd_small_ru/latest.pt --codec pocket:<config> \
        --reference me_1.wav me_2.wav --save-voice voices/me.pt --text "Привет! Как *ты* сегодня?" --out out/

    python scripts/synthesize.py ... --voice voices/me.pt --text-file chapter.txt --session --out out/chapter
    python scripts/synthesize.py ... --text "Одна и та же фраза." --renditions 5 --variation natural
    python scripts/synthesize.py ... --text "Одна и та же фраза." --renditions 5 --history voices/me.history.jsonl
    python scripts/synthesize.py ... --text "..." --state energy=0.8 rate=0.5 --stream
    python scripts/synthesize.py ... --voice voices/me.pt --text "Привіт! Як справи?" --language uk   # ru+uk model

Each rendition is a new sample of the hierarchical latents (never the same twice unless --seed and
--variation fixed). With ``--history`` it is also never *audibly* the same: every rendition must differ
from the remembered renditions of the same text — earlier in this run and in all earlier runs — by at
least ``--novelty`` (units of your take-to-take spread, see ``scripts/novelty.py calibrate``); up to
``--attempts`` generations per rendition. ``--session`` reads the lines of ``--text-file`` as one
continuous performance (the dynamic state and the speech memory carry over from line to line). Without
``--codec`` only latents are written. ``--language`` (default ``auto``) picks the language of a multilingual model:
detected per line from the letters (і ї є ґ -> uk, ы э ъ ё -> ru), else the previous line's / the first.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from _common import pick_device

from gsd.audio import save_audio
from gsd.runtime.inference import GSDSynthesizer, SpeechSession, generate_novel
from gsd.training.dataset import save_latents


def parse_state(items: list[str]) -> dict:
    out = {}
    for item in items:
        k, _, v = item.partition("=")
        out[k.strip()] = float(v)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--codec", default=None, help="pocket:<lang|config> | gsd:<ckpt>; omit to write latents only")
    ap.add_argument("--text", nargs="*", default=[])
    ap.add_argument("--text-file", default=None, help="one utterance per line")
    ap.add_argument("--out", default="out")
    ap.add_argument("--voice", default=None, help="saved Voice DNA (.pt)")
    ap.add_argument("--reference", nargs="*", default=[], help="recordings to build the Voice DNA from")
    ap.add_argument("--save-voice", default=None, help="store the DNA built from --reference")
    ap.add_argument("--variation", default="natural", help="fixed|deterministic|low|natural|adaptive|high|<number>")
    ap.add_argument("--renditions", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=1.5, help="classifier-free guidance (1 = off)")
    ap.add_argument("--flow-steps", type=int, default=None)
    ap.add_argument("--state", nargs="*", default=[], help="steer the dynamic state: energy=0.8 rate=-0.3 ...")
    ap.add_argument("--session", action="store_true", help="continuous performance across lines")
    ap.add_argument("--stream", action="store_true", help="stream frame by frame and report latency")
    ap.add_argument("--language", default="auto", help="ru | uk | auto (multilingual models)")
    ap.add_argument("--history", default=None, help="memory of renditions (.jsonl): never sound like before")
    ap.add_argument("--novelty", type=float, default=0.5, help="with --history: minimum distance to earlier renditions")
    ap.add_argument("--attempts", type=int, default=3, help="with --history: generations allowed per rendition")
    ap.add_argument("--stress", default="none", choices=["none", "auto", "ruaccent", "ukrainian"],
                    help="stress tool for the input text: as used for the training transcripts")
    ap.add_argument("--lexicon", default=None, help="your stress corrections (word<TAB>stressed form)")
    ap.add_argument("--no-expand", action="store_true", help="keep digits/abbreviations as written")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-ema", action="store_true")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    synth = GSDSynthesizer.from_checkpoint(args.checkpoint, codec=args.codec, device=device, use_ema=not args.no_ema)
    synth.expand_numbers = not args.no_expand
    if args.stress != "none" or args.lexicon:
        from gsd.text.stress import Stresser

        synth.stresser = Stresser(args.stress, args.lexicon)
    texts = list(args.text)
    if args.text_file:
        texts += [ln.strip() for ln in Path(args.text_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not texts:
        ap.error("give --text or --text-file")
    voice = None
    if args.voice:
        voice = GSDSynthesizer.load_voice(args.voice)
    elif args.reference:
        voice = synth.voice_from_audio(args.reference)
        if args.save_voice:
            GSDSynthesizer.save_voice(args.save_voice, voice, references=args.reference)
            print(f"Voice DNA -> {args.save_voice}")
    memory = None
    if args.history:
        if synth.backend is None:
            ap.error("--history compares the sound: it needs --codec")
        from gsd.voice.novelty import RenditionMemory, audio_fingerprint

        memory = RenditionMemory(args.history, min_distance=args.novelty)

    def novelty(value):
        return None if value is None or math.isinf(value) else round(float(value), 3)

    steer = parse_state(args.state) or None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sr = synth.sample_rate
    report = []

    def write(name: str, latents: torch.Tensor, wav=None) -> float:
        save_latents(out / f"{name}.safetensors", latents[0] if latents.dim() == 3 else latents)
        if synth.backend is not None:
            wav = synth.decode(latents if latents.dim() == 3 else latents[None])[0] if wav is None else wav
            save_audio(out / f"{name}.wav", wav, sr)
            return len(wav) / sr
        return latents.shape[-2] / synth.model.cfg.frame_rate

    kw = dict(guidance=args.guidance, flow_steps=args.flow_steps, steer=steer)
    if args.session:
        session = SpeechSession(synth, voice, variation=args.variation, seed=args.seed, language=args.language,
                                renditions=memory, attempts=args.attempts)
        if steer:
            session.set_state(**steer)
        pieces = []
        for i, text in enumerate(texts):
            t0 = time.time()
            lat = session.say_latents(text, guidance=args.guidance, flow_steps=args.flow_steps)
            dur = write(f"{i:04d}", lat)
            report.append({"line": i, "text": text, "language": session.last_language, "seconds": round(dur, 2),
                           "compute_s": round(time.time() - t0, 3), "novelty": novelty(session.last_novelty)})
            if synth.backend is not None:
                pieces.append(synth.decode(lat)[0])
        if pieces:
            save_audio(out / "session.wav", np.concatenate(pieces), sr)
    else:
        previous = None
        for i, text in enumerate(texts):
            lang = synth.resolve_language(text, args.language, previous)
            previous = lang
            for k in range(args.renditions):
                seed = None if args.seed is None else args.seed + k
                name = f"{i:04d}_{k}" if args.renditions > 1 else f"{i:04d}"
                t0 = time.time()
                if args.stream and synth.backend is not None:
                    chunks, first = [], None
                    for chunk in synth.stream(text, voice=voice, variation=args.variation, seed=seed, language=lang, **kw):
                        first = first if first is not None else time.time() - t0
                        chunks.append(chunk)
                    wav = np.concatenate(chunks)
                    save_audio(out / f"{name}.wav", wav, sr)
                    dur = len(wav) / sr
                    rec = {"first_audio_ms": round(first * 1000, 1)}
                    if memory is not None:  # already streamed: remember it, nothing to choose
                        fp = audio_fingerprint(wav, sr)
                        rec["novelty"] = novelty(memory.novelty(text, fp))
                        memory.add(text, fp)
                elif memory is not None:
                    lat, _, wav, nov = generate_novel(synth, text, memory, args.attempts, voice=voice,
                                                      variation=args.variation, seed=seed, language=lang, **kw)
                    dur = write(name, lat, wav)
                    rec = {"novelty": novelty(nov)}
                else:
                    lat, _ = synth.generate_latents(text, voice=voice, variation=args.variation, seed=seed, language=lang,
                                                    **kw)
                    dur = write(name, lat)
                    rec = {}
                compute = time.time() - t0
                report.append({"text": text, "language": lang, "rendition": k, "seconds": round(dur, 2),
                               "compute_s": round(compute, 3),
                               "rtf": round(compute / max(dur, 1e-6), 3), **rec})
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    for r in report:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
