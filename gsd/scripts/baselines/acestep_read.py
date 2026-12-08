#!/usr/bin/env python
"""Reading with ACE-Step 1.5 (an open song model, MIT) — a baseline for scripts/compare_readers.py.

The song model is asked to *read*, not sing: your voice first, then the text (``extend``), or the text with
your voice as a style reference (``text``). Run it inside ACE-Step's own environment (it imports ``acestep``);
the GSD package is found next to this script, no installation needed:

    git clone https://github.com/ACE-Step/ACE-Step-1.5 && cd ACE-Step-1.5 && uv sync
    uv run python ../kpop-stack/gsd/scripts/baselines/acestep_read.py --ace-root . \
        --texts ../kpop-stack/gsd/prompts/compare_prose.txt --voice me_10s.wav --renditions 4 \
        --out ../kpop-stack/gsd/eval/acestep --limit 2          # first: two lines, listen, then the rest
    # the same with the voice of the day: every rendition gets a continuously varied prompt
    uv run python ... --vary rendition --out ../kpop-stack/gsd/eval/acestep_vary

Modes:
  extend  (default) your recording, a short pause, then silence that the model repaints with the text — the
          "extend with a voice at the start" of the UI. The prompt is cut off the result.
  text    text2music: the text as lyrics, your voice as ``reference_audio``.

``--caption`` is a fixed instruction against music and singing, not a variation control: the variation
comes from the seed and, with ``--vary``, from the prompt (scripts/novelty.py vary-prompt).

Output: ``<line>_<rendition>.wav`` (the naming of evaluate_wavs.py), ``texts.txt``, ``languages.txt`` and
``generation.json`` (seed, prompt, compute and audio seconds per file).

API used (docs/en/INFERENCE.md of ACE-Step/ACE-Step-1.5, read Dec 2026): ``AceStepHandler().initialize_service
(project_root, config_path, device)``, ``LLMHandler().initialize(checkpoint_dir, lm_model_path, backend,
device)``, ``GenerationParams(task_type, src_audio, reference_audio, repainting_start, repainting_end,
chunk_mask_mode, caption, lyrics, vocal_language, duration, seed, thinking)``, ``GenerationConfig(batch_size,
use_random_seed, seeds, audio_format)``, ``generate_music(dit, llm, params, config, save_dir)`` ->
``result.audios[i]["tensor"]`` (channels, samples) and ``["sample_rate"]`` (48 kHz); the 5 Hz LM is skipped
for repaint. Not run here (no GPU, no weights): the first run is the test. Whether ``vocal_language``
accepts ru/uk is not documented — ``--vocal-language unknown`` lets the model detect it.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

HERE = Path(__file__).resolve()
for p in (HERE.parents[2], HERE.parents[1]):  # gsd/ (the package) and gsd/scripts/ (novelty.py)
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CAPTION = ("spoken word, one person reading the text aloud in a natural conversational voice, no music, "
           "no singing, no instruments, no beat, dry close microphone")
CHARS_PER_SECOND = 13.0  # unhurried Russian/Ukrainian reading
GAP_S = 0.3


def estimate_seconds(text: str) -> float:
    return round(len(text) / CHARS_PER_SECOND + 1.0, 2)


def mono(x) -> np.ndarray:
    x = np.asarray(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=np.float32)
    return x.mean(axis=0) if x.ndim == 2 else x.reshape(-1)


def extend_source(prompt: np.ndarray, sr: int, seconds: float) -> tuple[np.ndarray, float]:
    """Prompt + pause + silence to repaint; returns (audio, repaint start in seconds)."""
    start = len(prompt) / sr + GAP_S
    return np.concatenate([prompt, np.zeros(int((GAP_S + seconds) * sr), np.float32)]), start


def build_acestep(args) -> Callable[..., tuple[np.ndarray, int]]:
    """generate(**GenerationParams fields) -> (mono audio, sample rate) with one seed."""
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dit = AceStepHandler()
    dit.initialize_service(project_root=str(args.ace_root), config_path=args.dit, device=device)
    llm = LLMHandler()
    if args.lm:
        llm.initialize(checkpoint_dir=str(Path(args.ace_root) / "checkpoints"), lm_model_path=args.lm,
                       backend=args.lm_backend, device=device)
    tmp = tempfile.mkdtemp(prefix="acestep_read_")

    def generate(**kw):
        seed = int(kw.pop("seed"))
        params = GenerationParams(seed=seed, **kw)
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm, params, config, save_dir=tmp)
        if not res.success:
            raise RuntimeError(f"ACE-Step: {res.error}")
        audio = res.audios[0]
        return mono(audio["tensor"]), int(audio["sample_rate"])

    return generate


def read_lines(args, generate, rng: np.random.Generator) -> list[dict]:
    from gsd.audio import load_audio, save_audio
    from gsd.text.languages import detect_language

    texts = Path(args.texts).read_text(encoding="utf-8").splitlines()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    languages = [detect_language(t) or args.default_language for t in texts]
    (out / "texts.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    (out / "languages.txt").write_text("\n".join(languages) + "\n", encoding="utf-8")
    voice, vsr = load_audio(args.voice)  # the whole recording: --vary cuts a random piece of it
    vary = None
    if args.vary != "off":
        from novelty import vary_prompt

        vary = vary_prompt
    run_prompt = vary(voice, vsr, rng, args.prompt_seconds)[0] if args.vary == "run" else \
        voice[: int(args.prompt_seconds * vsr)]
    work = Path(tempfile.mkdtemp(prefix="acestep_src_"))
    rows = []
    lines = [i for i, t in enumerate(texts) if t.strip()][: args.limit or None]
    for i in lines:
        text, lang = texts[i], languages[i]
        for k in range(args.renditions):
            seed = int(rng.integers(0, 2**31 - 1)) if args.seed is None else args.seed + 1000 * i + k
            prompt, prompt_info = run_prompt, {}
            if args.vary == "rendition":
                prompt, prompt_info = vary(voice, vsr, rng, args.prompt_seconds)
            seconds = estimate_seconds(text)
            common = dict(caption=args.caption, lyrics=text, vocal_language=args.vocal_language or lang, seed=seed)
            t0 = time.time()
            if args.mode == "extend":
                src, start = extend_source(prompt, vsr, seconds)
                save_audio(work / "src.wav", src, vsr)
                y, sr = generate(task_type="repaint", src_audio=str(work / "src.wav"), repainting_start=start,
                                 repainting_end=-1, chunk_mask_mode="explicit", **common)
                y = y[int(round(start * sr)):]
            else:
                save_audio(work / "ref.wav", prompt, vsr)
                y, sr = generate(task_type="text2music", reference_audio=str(work / "ref.wav"), duration=seconds,
                                 thinking=bool(args.lm), **common)
            compute = time.time() - t0
            name = f"{i:04d}_{k}.wav"
            save_audio(out / name, y, sr)
            rows.append({"file": name, "line": i, "rendition": k, "language": lang, "seed": seed,
                         "mode": args.mode, "audio_s": round(len(y) / sr, 2), "compute_s": round(compute, 2),
                         **({"prompt": prompt_info} if prompt_info else {})})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    with open(out / "generation.json", "w", encoding="utf-8") as f:
        json.dump({"system": "acestep-1.5", "mode": args.mode, "dit": args.dit, "vary": args.vary,
                   "caption": args.caption, "files": rows}, f, ensure_ascii=False, indent=1)
    return rows


def main(argv: Optional[list[str]] = None, generate: Optional[Callable] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True, help="one text per line (prompts/compare_prose.txt)")
    ap.add_argument("--voice", required=True, help="your recording of plain reading (longer is fine: --vary picks pieces)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--renditions", type=int, default=4)
    ap.add_argument("--mode", choices=["extend", "text"], default="extend")
    ap.add_argument("--vary", choices=["off", "run", "rendition"], default="off",
                    help="voice of the day: a continuously varied prompt per run or per rendition")
    ap.add_argument("--prompt-seconds", type=float, default=10.0)
    ap.add_argument("--caption", default=CAPTION)
    ap.add_argument("--vocal-language", default=None, help="default: ru/uk from the letters; 'unknown' = model decides")
    ap.add_argument("--default-language", default="ru")
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines")
    ap.add_argument("--seed", type=int, default=None, help="default: new random seeds every run")
    ap.add_argument("--ace-root", default=".", help="ACE-Step-1.5 checkout (checkpoints are downloaded there)")
    ap.add_argument("--dit", default="acestep-v15-turbo", help="DiT config (README: model zoo)")
    ap.add_argument("--lm", default=None, help="5 Hz LM for --mode text, e.g. acestep-5Hz-lm-0.6B (repaint skips it)")
    ap.add_argument("--lm-backend", default="pt", help="pt | vllm")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    read_lines(args, generate or build_acestep(args), rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
