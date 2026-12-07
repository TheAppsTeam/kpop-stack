#!/usr/bin/env python
"""Record your own voice for GSD: every text several times, in several manners.

The point is not to store how words sound but to capture *how they vary*: each text is a ``group``
of renditions (takes x styles), which the distribution-matching loss uses to teach the model the
spread of your delivery rather than one "correct" version.

    python scripts/record_voice.py --speaker me --out data/own --plan            # what will be recorded, hours
    python scripts/record_voice.py --speaker me --out data/own --session s01     # record in the terminal
    python scripts/record_voice.py --speaker me --out data/own --import-dir takes/  # files recorded elsewhere,
                                                                  # named <prompt_id>__<style>__<take>.wav
    python scripts/record_voice.py --speaker me --prompts prompts/uk_phonetic.txt --out data/own_uk  # Ukrainian

The language of a prompt file comes from its name (``uk_phonetic.txt`` -> uk, ``ru_...`` -> ru) unless
``--language`` is given; every take carries it in the manifest (``"language": "uk"``). Record both
languages with the same ``--speaker``: one Voice DNA, two languages.

Controls while recording: Enter = start/stop, then Enter = keep, r = redo, p = play back,
s = skip, q = quit (progress is kept; run again to continue). Needs ``pip install sounddevice``.
Afterwards: prepare_manifest.py --format manifest -> align.py -> extract_features.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml
from _common import ROOT

from gsd.audio import load_audio, save_audio

DEFAULT_PROMPTS = [ROOT / "prompts" / "ru_phonetic.txt"]
KNOWN_LANGUAGES = ("ru", "uk", "en")
DEFAULT_MATRIX = ROOT / "prompts" / "variation_matrix.yaml"
CHARS_PER_SECOND = 14.0  # rough reading speed for Russian, to estimate durations


def file_language(fn: Path, default: str = "ru") -> str:
    prefix = Path(fn).stem.split("_")[0].lower()
    return prefix if prefix in KNOWN_LANGUAGES else default


def load_prompts(files: list[Path], language: str | None = None) -> list[dict]:
    """Lines of the prompt files; '#' starts a comment, '## <category>' sets the category of what follows."""
    prompts = []
    for fn in files:
        lang = language or file_language(fn)
        category = "general"
        for n, line in enumerate(Path(fn).read_text(encoding="utf-8").splitlines()):
            s = line.strip()
            if s.startswith("##"):
                category = s.lstrip("#").strip() or "general"
                continue
            if not s or s.startswith("#"):
                continue
            prompts.append({"id": f"{Path(fn).stem}_{n:04d}", "text": s, "category": category, "language": lang})
    return prompts


def selected(prompt_id: str, style: str, share: float) -> bool:
    h = int(hashlib.md5(f"{prompt_id}|{style}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < share


def plan(prompts: list[dict], matrix: dict) -> list[dict]:
    items = []
    for p in prompts:
        for style, spec in matrix["styles"].items():
            cats = spec.get("categories")
            if cats and p["category"] not in cats:
                continue
            if not selected(p["id"], style, float(spec.get("share", 1.0))):
                continue
            for take in range(int(spec.get("takes", 1))):
                items.append({"prompt_id": p["id"], "style": style, "take": take, "text": p["text"],
                              "category": p["category"], "hint": spec.get("hint", ""),
                              "language": p.get("language", "ru")})
    return items


def spoken_text(text: str, style: str) -> str:
    """Emphasis markup is a real label only when the speaker was asked to realise it."""
    return text if style == "emphasis" else text.replace("*", "")


def trim_silence(wav: np.ndarray, sr: int, margin_s: float = 0.3, threshold_db: float = -50.0) -> np.ndarray:
    hop = int(0.01 * sr)
    n = len(wav) // hop
    if n == 0:
        return wav
    level = 10 * np.log10(np.mean(wav[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    active = np.nonzero(level > threshold_db)[0]
    if not len(active):
        return wav
    a = max(0, active[0] * hop - int(margin_s * sr))
    b = min(len(wav), (active[-1] + 1) * hop + int(margin_s * sr))
    return wav[a:b]


def check_level(wav: np.ndarray) -> list[str]:
    warnings = []
    peak = float(np.abs(wav).max()) if len(wav) else 0.0
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(wav**2))) + 1e-9) if len(wav) else -120.0
    if peak > 0.99:
        warnings.append("клиппинг: уменьшите усиление микрофона")
    if rms_db < -40:
        warnings.append(f"тихо ({rms_db:.0f} dBFS): говорите ближе или увеличьте усиление")
    return warnings


def record_take(sr: int, device=None) -> np.ndarray:
    import sounddevice as sd

    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        chunks.append(indata[:, 0].copy())

    input("  Enter — начать запись ")
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=callback, device=device):
        input("  ● запись... Enter — стоп ")
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def play(wav: np.ndarray, sr: int) -> None:
    import sounddevice as sd

    sd.play(wav, sr)
    sd.wait()


def take_path(out: Path, session: str, item: dict) -> Path:
    return out / "wav" / session / f"{item['prompt_id']}__{item['style']}__{item['take']}.wav"


def record_entry(path: Path, item: dict, speaker: str, session: str, duration: float) -> dict:
    return {"path": str(path.resolve()), "start": 0.0, "duration": round(duration, 3),
            "transcript": spoken_text(item["text"], item["style"]), "speaker": speaker,
            "audio_filepath": str(path.resolve()), "session": f"{speaker}/{session}",
            "group": item["prompt_id"], "style": item["style"], "take": item["take"], "is_end": True,
            "language": item.get("language", "ru")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", nargs="*", default=[str(p) for p in DEFAULT_PROMPTS])
    ap.add_argument("--matrix", default=str(DEFAULT_MATRIX))
    ap.add_argument("--session", default="s01")
    ap.add_argument("--plan", action="store_true", help="write plan.csv and print the estimated hours")
    ap.add_argument("--import-dir", default=None)
    ap.add_argument("--styles", nargs="*", default=None, help="record only these styles")
    ap.add_argument("--input-device", default=None, help="sounddevice input device (index or name)")
    ap.add_argument("--language", default=None, help="language of the prompts (default: from the file name)")
    args = ap.parse_args(argv)

    with open(args.matrix, encoding="utf-8") as f:
        matrix = yaml.safe_load(f)
    sr = int(matrix.get("sample_rate", 48000))
    items = plan(load_prompts([Path(p) for p in args.prompts], args.language), matrix)
    if args.styles:
        items = [it for it in items if it["style"] in args.styles]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "recordings.jsonl"

    if args.plan:
        with open(out / "plan.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["prompt_id", "style", "take", "category", "text", "hint", "language"])
            w.writeheader()
            for it in items:
                w.writerow({k: it[k] for k in w.fieldnames})
        per_style: dict[str, float] = {}
        for it in items:
            per_style[it["style"]] = per_style.get(it["style"], 0.0) + len(it["text"]) / CHARS_PER_SECOND / 3600
        total = sum(per_style.values())
        print(f"{len(items)} дублей, ≈{total:.1f} ч чистой речи (≈{total * 2.5:.1f} ч у микрофона с паузами)")
        for style, h in sorted(per_style.items(), key=lambda kv: -kv[1]):
            print(f"  {style:16s} {h:5.2f} ч")
        print(f"план -> {out / 'plan.csv'}")
        return 0

    done = set()
    if manifest.exists():
        with open(manifest, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done.add((r["group"], r["style"], int(r["take"])))
    todo = [it for it in items if (it["prompt_id"], it["style"], it["take"]) not in done]

    if args.import_dir:
        pat = re.compile(r"^(?P<pid>.+)__(?P<style>[^_]+(?:_[^_]+)*)__(?P<take>\d+)$")
        by_key = {(it["prompt_id"], it["style"], it["take"]): it for it in items}
        n = 0
        with open(manifest, "a", encoding="utf-8") as f:
            for fn in sorted(Path(args.import_dir).rglob("*.wav")):
                m = pat.match(fn.stem)
                key = (m["pid"], m["style"], int(m["take"])) if m else None
                if key is None or key not in by_key or key in done:
                    continue
                wav, file_sr = load_audio(fn)
                f.write(json.dumps(record_entry(fn, by_key[key], args.speaker, args.session, len(wav) / file_sr),
                                   ensure_ascii=False) + "\n")
                n += 1
        print(f"импортировано {n} файлов -> {manifest}")
        return 0

    device = int(args.input_device) if args.input_device and args.input_device.isdigit() else args.input_device
    print(f"Осталось {len(todo)} из {len(items)} дублей. Частота {sr} Гц. q — выход (прогресс сохраняется).")
    with open(manifest, "a", encoding="utf-8") as f:
        for k, it in enumerate(todo):
            print(f"\n[{k + 1}/{len(todo)}] стиль: {it['style']} — {it['hint']}\n\n    {it['text']}\n")
            while True:
                wav = trim_silence(record_take(sr, device), sr)
                for msg in check_level(wav):
                    print(f"  ! {msg}")
                cmd = input(f"  {len(wav) / sr:.1f} с. Enter — сохранить, r — заново, p — прослушать, s — пропустить, q — выход: ").strip().lower()
                while cmd == "p":
                    play(wav, sr)
                    cmd = input("  Enter / r / s / q: ").strip().lower()
                if cmd == "r":
                    continue
                if cmd in ("s", "q"):
                    break
                path = take_path(out, args.session, it)
                save_audio(path, wav, sr)
                f.write(json.dumps(record_entry(path, it, args.speaker, args.session, len(wav) / sr), ensure_ascii=False) + "\n")
                f.flush()
                break
            if cmd == "q":
                break
    print(f"манифест записей: {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
