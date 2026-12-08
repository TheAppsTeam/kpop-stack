#!/usr/bin/env python
"""Evaluate a GSD checkpoint against held-out real speech.

    python scripts/evaluate_gsd.py --checkpoint runs/gsd_small_ru/latest.pt --manifest data/ru/gsd/valid_aligned_gsd.jsonl \
        --codec pocket:<config> --asr gigaam:v3_e2e_rnnt --speaker-encoder runs/latent_spk/latest.pt \
        --recognizer runs/latent_asr/latest.pt --n-texts 50 --renditions 4 --out eval/small_400k

What is measured (docs/06_EVALUATION.md has the targets):
  intelligibility  WER/CER of an external ASR on decoded audio (--asr) and/or CER of the latent recogniser
  identity         cosine similarity of latent speaker embeddings, generated vs real (same speaker)
  aliveness        variability of renditions of the same text: latent DTW, F0-contour DTW, duration CV;
  never the same   near repeats: distance of the two most similar renditions of a text and the share of
                   pairs closer than --novelty (audio fingerprints; units of your spread with --memory);
                   ratio to real renditions where the manifest has groups (~1 human-like, <<1 robotic, >>1 chaotic)
  dynamics         autocorrelation time of the dynamic state (should be seconds, not frames)
  distribution     MMD between utterance-level latent statistics of generated and real speech
  speed            real-time factor of generation (+ decoding with a codec)

The chosen texts are written to ``<out>/texts.txt`` (their languages to ``languages.txt``): synthesise
them with another system (e.g. Track A, ``pocket_track_a.py generate --text-file``) and score its wavs
with ``evaluate_wavs.py`` on the same texts.

Languages: every record is synthesised in its own language (``language`` field); ``--asr auto`` picks a
recogniser per language (ru: GigaAM, uk: Whisper large-v3), ``--language uk`` evaluates one language
only. With several languages the summary also has ``metric[lang]`` rows.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from _common import pick_device

from gsd.evaluation.metrics import (
    autocorrelation_time,
    cer,
    duration_cv,
    f0_statistics,
    mmd_rbf,
    pairwise_variability,
    speaker_similarity,
    wer,
)
from gsd.runtime.inference import GSDSynthesizer
from gsd.text.tokenizer import normalize_text, strip_stress
from gsd.training.aux_models import load_aux_checkpoint
from gsd.training.dataset import load_latents, read_manifests, record_root, resolve_path
from gsd.voice.novelty import RenditionMemory, audio_fingerprint, pairwise_distances


def plain(text: str) -> str:
    return strip_stress(normalize_text(text.replace("*", "")))


def utt_features(lat_norm: torch.Tensor) -> np.ndarray:
    x = lat_norm.float()
    return torch.cat([x.mean(0), x.std(0, unbiased=False)]).numpy()


def nanmean(values) -> float:
    v = [x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True, help="held-out GSD manifest (with latents_file)")
    ap.add_argument("--codec", default=None)
    ap.add_argument("--asr", default=None,
                    help="hf:<model> | gigaam:<variant> | auto (per language) | ru=<spec>,uk=<spec> (needs --codec)")
    ap.add_argument("--language", default=None, help="evaluate only records of this language")
    ap.add_argument("--recognizer", default=None, help="latent_asr checkpoint (works without a codec)")
    ap.add_argument("--speaker-encoder", default=None, help="latent_spk checkpoint")
    ap.add_argument("--n-texts", type=int, default=30)
    ap.add_argument("--renditions", type=int, default=4)
    ap.add_argument("--variation", default="natural")
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--flow-steps", type=int, default=None)
    ap.add_argument("--max-dtw-frames", type=int, default=250, help="DTW cost grows quadratically")
    ap.add_argument("--memory", default=None, help="calibrated memory (scripts/novelty.py calibrate): units")
    ap.add_argument("--novelty", type=float, default=0.5, help="pairs closer than this count as near repeats")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    synth = GSDSynthesizer.from_checkpoint(args.checkpoint, codec=args.codec, device=device)
    model, cfg = synth.model, synth.model.cfg
    Da, fr = cfg.latent_dim, cfg.frame_rate
    asr = None
    if args.asr:
        if synth.backend is None:
            ap.error("--asr needs --codec (audio has to be decoded)")
        from gsd.evaluation.asr import ASRPool

        asr = ASRPool(args.asr, device=device)
    recognizer = load_aux_checkpoint(args.recognizer, device) if args.recognizer else None
    spk_enc = load_aux_checkpoint(args.speaker_encoder, device) if args.speaker_encoder else None

    all_records, root = read_manifests(args.manifest)
    default_lang = synth.languages[0]

    def lang_of(r: dict) -> str:
        return str(r.get("language") or default_lang)

    records = [r for r in all_records if r.get("latents_file") and (r.get("transcript") or "").strip()
               and (args.language is None or lang_of(r) == args.language)
               and lang_of(r) in synth.languages]
    if not records:
        ap.error(f"no usable records in {args.manifest} (languages of the model: {list(synth.languages)})")
    by_speaker, by_group = defaultdict(list), defaultdict(list)
    for i, r in enumerate(records):
        by_speaker[str(r.get("speaker", ""))].append(i)
        if r.get("group") is not None:
            by_group[str(r["group"])].append(i)
    rng = random.Random(args.seed)

    def in_group(i: int) -> bool:  # several real renditions of this text exist
        g = records[i].get("group")
        return g is not None and len(by_group[str(g)]) >= 2

    seen_groups, chosen = set(), []
    for i in rng.sample(range(len(records)), len(records)):  # one text per group; grouped texts first
        if in_group(i):
            if str(records[i]["group"]) in seen_groups:
                continue
            seen_groups.add(str(records[i]["group"]))
        chosen.append(i)
    chosen = sorted(chosen, key=lambda i: not in_group(i))[: args.n_texts]

    def real_latents(i: int) -> torch.Tensor:
        return load_latents(resolve_path(records[i]["latents_file"], record_root(records[i], root)), Da)

    def norm(lat: torch.Tensor) -> torch.Tensor:
        return model.normalize(lat.to(device).float()).cpu()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "texts.txt", "w", encoding="utf-8") as f:  # the same texts for other systems (evaluate_wavs.py)
        f.writelines(records[i]["transcript"].replace("\n", " ").strip() + "\n" for i in chosen)
    with open(out / "languages.txt", "w", encoding="utf-8") as f:
        f.writelines(lang_of(records[i]) + "\n" for i in chosen)
    per_text, gen_feats, real_feats = [], [], []
    tot_compute = tot_audio = 0.0
    memory = RenditionMemory(args.memory) if args.memory else None
    scale = memory.scale if memory is not None else 1.0
    calibrated = memory is not None and memory.calibrated
    near_pairs = all_pairs = 0
    for n, i in enumerate(chosen):
        r = records[i]
        text = r["transcript"]
        lang = lang_of(r)
        spk = str(r.get("speaker", ""))
        refs = [j for j in by_speaker[spk] if j != i] or [i]
        ref_lat = real_latents(rng.choice(refs))
        with torch.no_grad():
            voice = model.voice_embedding(ref_lat[None].to(device), None, None, 1)[0]
        real = real_latents(i)
        real_feats.append(utt_features(norm(real)))
        gens, states, durs, f0_contours, hyps, fps = [], [], [], [], [], []
        f0_rows = []
        for k in range(args.renditions):
            traj = []
            t0 = time.time()
            gs, batch = synth.prepare(text, voice=voice, variation=args.variation, seed=args.seed * 1000 + k,
                                      guidance=args.guidance, flow_steps=args.flow_steps, language=lang)
            with torch.no_grad():
                lat, lengths = model.generate(gs, model.max_frames_for_text(batch["n_chars"][0]),
                                              callback=lambda t, x, info: traj.append(info["state"][0].cpu()))
            lat = lat[:, : int(lengths[0])]
            wav = synth.decode(lat)[0] if synth.backend is not None else None
            tot_compute += time.time() - t0
            tot_audio += lat.shape[1] / fr
            gens.append(norm(lat[0]))
            gen_feats.append(utt_features(gens[-1]))
            durs.append(lat.shape[1] / fr)
            if traj:
                states.append(torch.stack(traj).numpy())
            if wav is not None:
                from gsd.voice.prosody_engine import extract_prosody

                pros = extract_prosody(wav, synth.sample_rate, frame_hz=50.0)
                v = pros["vuv"] > 0.5
                f0_contours.append(pros["logf0"][v] - pros["logf0"][v].mean() if v.sum() > 5 else pros["logf0"][:0])
                f0_rows.append(f0_statistics(pros["logf0"], pros["vuv"]))
                fps.append(audio_fingerprint(wav, synth.sample_rate, prosody=pros))
                if asr is not None:
                    hyps.append(asr(wav, synth.sample_rate, lang))
                if k == 0:
                    from gsd.audio import save_audio

                    save_audio(out / f"{n:03d}.wav", wav, synth.sample_rate)
        row: dict = {"text": text, "language": lang, "speaker": spk, "real_s": round(real.shape[0] / fr, 2),
                     "gen_s": [round(d, 2) for d in durs], "duration_cv": duration_cv(durs)}
        clip = args.max_dtw_frames
        row["latent_variability"] = pairwise_variability([g[:clip].numpy() for g in gens])
        if f0_contours:
            row["f0_variability"] = pairwise_variability([c[: clip * 4] for c in f0_contours if len(c)])
            row["f0"] = {k: nanmean([f[k] for f in f0_rows]) for k in f0_rows[0]}
        group = r.get("group")
        if group is not None and len(by_group[str(group)]) >= 2:
            real_r = [norm(real_latents(j))[:clip].numpy() for j in by_group[str(group)][: args.renditions]]
            row["real_latent_variability"] = pairwise_variability(real_r)
            row["variability_ratio"] = row["latent_variability"] / (row["real_latent_variability"] + 1e-9)
        pair_d = pairwise_distances(fps, scale)
        if pair_d:
            row["min_pair_distance"] = min(pair_d)
            row["near_repeats"] = sum(d < args.novelty for d in pair_d) / len(pair_d)
            near_pairs += sum(d < args.novelty for d in pair_d)
            all_pairs += len(pair_d)
        if hyps:
            ref = plain(text)
            row["asr"] = hyps
            row["wer"] = nanmean([wer(ref, plain(h)) for h in hyps])
            row["cer"] = nanmean([cer(ref, plain(h)) for h in hyps])
        if recognizer is not None:
            with torch.no_grad():
                outs = []
                for g in gens:
                    x = g[None].to(device)
                    ids = recognizer.greedy_decode(x, torch.ones(x.shape[:2], dtype=torch.bool, device=device))[0]
                    outs.append(cer(plain(text), plain(synth.tok.decode(ids))))
                row["latent_cer"] = nanmean(outs)
        if spk_enc is not None:
            with torch.no_grad():
                e_real = spk_enc(norm(real)[None].to(device)).cpu().numpy()[0]
                e_gen = [spk_enc(g[None].to(device)).cpu().numpy()[0] for g in gens]
            row["speaker_sim"] = speaker_similarity(e_gen, e_real)["sim_mean"]
        if states:
            n_dims = min(5, states[0].shape[-1])
            taus = [autocorrelation_time(s[:, d]) for s in states for d in range(n_dims)]
            row["state_tau_s"] = nanmean(taus) / fr
        per_text.append(row)
        print(f"[{n + 1}/{len(chosen)}] " + json.dumps({k: v for k, v in row.items() if k not in ("asr", "gen_s")},
                                                       ensure_ascii=False, default=float))

    summary = {
        "texts": len(per_text), "renditions": args.renditions, "variation": args.variation,
        "rtf": tot_compute / max(tot_audio, 1e-9),
        "duration_cv": nanmean([r["duration_cv"] for r in per_text]),
        "latent_variability": nanmean([r["latent_variability"] for r in per_text]),
        "variability_ratio": nanmean([r.get("variability_ratio") for r in per_text]),
        "f0_variability": nanmean([r.get("f0_variability") for r in per_text]),
        "wer": nanmean([r.get("wer") for r in per_text]),
        "cer": nanmean([r.get("cer") for r in per_text]),
        "latent_cer": nanmean([r.get("latent_cer") for r in per_text]),
        "speaker_sim": nanmean([r.get("speaker_sim") for r in per_text]),
        "state_tau_s": nanmean([r.get("state_tau_s") for r in per_text]),
        "length_ratio": nanmean([np.mean(r["gen_s"]) / max(r["real_s"], 1e-6) for r in per_text]),
        "min_pair_distance": nanmean([r.get("min_pair_distance") for r in per_text]),
        "near_repeat_rate": near_pairs / all_pairs if all_pairs else float("nan"),
        "novelty_units": "calibrated" if calibrated else "raw",
    }
    if len(gen_feats) >= 4 and len(real_feats) >= 4:
        summary["mmd_utterance"] = mmd_rbf(np.stack(gen_feats), np.stack(real_feats))
    langs = sorted({r["language"] for r in per_text})
    if len(langs) > 1:
        for lang in langs:
            rows = [r for r in per_text if r["language"] == lang]
            summary[f"texts[{lang}]"] = len(rows)
            for key in ("wer", "cer", "latent_cer", "speaker_sim", "duration_cv", "latent_variability"):
                summary[f"{key}[{lang}]"] = nanmean([r.get(key) for r in rows])
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_text": per_text, "checkpoint": args.checkpoint}, f,
                  ensure_ascii=False, indent=1, default=float)
    with open(out / "summary.md", "w", encoding="utf-8") as f:
        f.write("| метрика | значение |\n|---|---|\n")
        for k, v in summary.items():
            f.write(f"| {k} | {v:.4g} |\n" if isinstance(v, float) else f"| {k} | {v} |\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
