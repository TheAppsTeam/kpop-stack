#!/usr/bin/env python
"""Compare reading engines on the same texts: one table and a blind listening page.

    python scripts/compare_readers.py --texts prompts/compare_prose.txt \
        --system acestep=eval/acestep --system acestep_vary=eval/acestep_vary \
        --system pocket=eval/pocket_wavs --system gsd=eval/gsd_wavs \
        --memory voices/me.history.jsonl --asr auto --out eval/compare --blind

Every system is a folder of ``<line>_<rendition>.wav`` for the lines of --texts (acestep_read.py,
pocket_track_a.py generate, synthesize.py --renditions). For each one ``evaluate_wavs.py`` runs with the same
recogniser and the same calibrated memory (read only), then:

- ``compare.md``  — metrics side by side: legibility (wer, cer, per language), aliveness (duration_cv,
  f0_variability), never the same (min_pair_distance, near_repeat_rate), still you (identity_z,
  speaker_sim with --codec/--speaker-encoder), speed (rtf from generation.json if the folder has it);
- ``listen.html`` — every line with all renditions of every system; with --blind the systems are shown as
  A, B, C… in a new random order on every line (audio copied under neutral names to ``audio/``), the
  key goes to ``key.json`` (open it after listening).

What to listen for: stress and homographs (мука, замок), numbers in words, questions, the repeated line
(«Доброе утро!…» is in the list twice: two readings should not sound the same), beat-like rhythm,
music or reverb left over, whether the voice is still yours.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Optional

NAME = re.compile(r"^(\d+)(?:_(\d+))?$")
METRICS = [
    ("wer", "разборчивость: WER ↓"), ("cer", "CER ↓"), ("wer[ru]", "WER ru ↓"), ("wer[uk]", "WER uk ↓"),
    ("duration_cv", "разброс темпа"), ("f0_variability", "разброс интонации"),
    ("min_pair_distance", "худшая пара исполнений ↑"), ("near_repeat_rate", "доля почти-повторов ↓"),
    ("identity_z", "отход от вашего голоса ↓"), ("speaker_sim", "сходство голоса ↑"), ("rtf", "время / длительность ↓"),
]


def parse_systems(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for item in items:
        name, sep, folder = item.partition("=")
        if not sep or not name or not folder:
            raise SystemExit(f"--system wants name=folder, got {item!r}")
        out.append((name, Path(folder)))
    return out


def rtf_of(folder: Path) -> Optional[float]:
    gen = folder / "generation.json"
    if not gen.exists():
        return None
    files = json.loads(gen.read_text(encoding="utf-8")).get("files", [])
    audio = sum(f.get("audio_s", 0.0) for f in files)
    return sum(f.get("compute_s", 0.0) for f in files) / audio if audio else None


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def wavs_by_line(folder: Path) -> dict[int, list[Path]]:
    out: dict[int, list[Path]] = {}
    for fn in sorted(folder.glob("*.wav")):
        m = NAME.match(fn.stem)
        if m:
            out.setdefault(int(m.group(1)), []).append(fn)
    return out


def listening_page(texts: list[str], systems: list[tuple[str, Path]], out: Path, blind: bool, seed: int) -> dict:
    rng = random.Random(seed)
    files = {name: wavs_by_line(folder) for name, folder in systems}
    key: dict[str, dict[str, str]] = {}
    parts = ["<!DOCTYPE html><html lang='ru'><meta charset='utf-8'><title>Сравнение чтения</title>",
             "<style>body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
             "h3{margin:2rem 0 .3rem;font-weight:600}.sys{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;"
             "margin:.3rem 0}.lab{width:7rem;font-weight:600}audio{height:2rem}</style>",
             "<h1>Сравнение чтения</h1><p>Слушайте по строке: разборчивость, ударения, ритм (не «под бит» ли), "
             "остатки музыки, ваш ли голос и не звучат ли исполнения одинаково.</p>"]
    for i, text in enumerate(texts):
        present = [name for name, _ in systems if files[name].get(i)]
        if not text.strip() or not present:
            continue
        order = present[:]
        if blind:
            rng.shuffle(order)
        parts.append(f"<h3>{i}. {html.escape(text)}</h3>")
        for j, name in enumerate(order):
            label = chr(ord("A") + j) if blind else name
            if blind:
                key.setdefault(str(i), {})[label] = name
            srcs = files[name][i]
            if blind:  # folder names would give the system away: neutral copies
                (out / "audio").mkdir(exist_ok=True)
                copies = [out / "audio" / f"{i:04d}_{label}_{k}{f.suffix}" for k, f in enumerate(srcs)]
                for f, c in zip(srcs, copies):
                    shutil.copyfile(f, c)
                srcs = copies
            players = "".join(f"<audio controls preload='none' src='{html.escape(os.path.relpath(f, out))}'></audio>"
                              for f in srcs)
            parts.append(f"<div class='sys'><span class='lab'>{html.escape(label)}</span>{players}</div>")
    (out / "listen.html").write_text("\n".join(parts) + "\n</html>\n", encoding="utf-8")
    if blind:
        (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    return key


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--system", action="append", required=True, help="name=folder of <line>_<k>.wav (repeat)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--asr", default="auto", help="auto | none | as evaluate_wavs.py")
    ap.add_argument("--memory", default=None, help="calibrated memory: units of your spread, 'still you' bounds")
    ap.add_argument("--codec", default=None, help="with --latent-stats and --speaker-encoder: speaker_sim")
    ap.add_argument("--latent-stats", default=None)
    ap.add_argument("--speaker-encoder", default=None)
    ap.add_argument("--reference", nargs="*", default=[])
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evaluate_wavs

    systems = parse_systems(args.system)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = Path(args.texts).read_text(encoding="utf-8").splitlines()
    summaries: dict[str, dict] = {}
    for name, folder in systems:
        ev = ["--wavs", str(folder), "--texts", args.texts, "--out", str(out / name)]
        if args.asr and args.asr != "none":
            ev += ["--asr", args.asr]
        if args.memory:
            ev += ["--memory", args.memory]
        for flag, value in (("--codec", args.codec), ("--latent-stats", args.latent_stats),
                            ("--speaker-encoder", args.speaker_encoder), ("--device", args.device)):
            if value:
                ev += [flag, value]
        if args.reference:
            ev += ["--reference", *args.reference]
        print(f"== {name}: {folder}", flush=True)
        if evaluate_wavs.main(ev) != 0:
            return 1
        summaries[name] = json.loads((out / name / "report.json").read_text(encoding="utf-8"))["summary"]
        summaries[name]["rtf"] = rtf_of(folder)

    names = [n for n, _ in systems]
    rows = ["| метрика | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in METRICS:
        values = [summaries[n].get(key) for n in names]
        if any(v is not None and not (isinstance(v, float) and v != v) for v in values):
            rows.append(f"| {label} (`{key}`) | " + " | ".join(fmt(v) for v in values) + " |")
    units = {summaries[n].get("novelty_units") for n in names}
    note = ("Расстояния — в единицах вашего разброса (1.0 = как два ваших дубля)." if units == {"calibrated"}
            else "Расстояния в сырых единицах: для единиц вашего разброса передайте --memory после novelty.py calibrate.")
    table = "\n".join(rows) + "\n\n" + note + "\n"
    (out / "compare.md").write_text("# Сравнение чтения\n\n" + table, encoding="utf-8")
    (out / "compare.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    listening_page(texts, systems, out, args.blind, args.seed)
    print(table)
    print(f"Слушать: {out / 'listen.html'}" + (f"; ключ: {out / 'key.json'}" if args.blind else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
