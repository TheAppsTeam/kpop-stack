#!/usr/bin/env python
"""Run a GSD voice script (``voice Nova { ... }`` + calls such as ``Nova.speak(...)``).

    python scripts/run_voice.py examples/nova.gsd
    python scripts/run_voice.py examples/nova.gsd --respond hf:<chat model> --transcribe gigaam:v3_e2e_rnnt

Names used as values in calls (``respond: brain, transcribe: ears``) are looked up in the hooks:
``brain`` = the dialogue brain (``--respond echo`` or a Hugging Face chat model), ``ears`` = the ASR.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _common import pick_device

from gsd.runtime.language_bindings import run_script

PERSONA = ("Ты — голосовой собеседник. Отвечай по-русски, коротко (1–2 фразы), разговорно, "
           "без списков и разметки: твой ответ будет произнесён вслух.")


def build_brain(spec: str, device: str):
    if spec == "echo":
        return lambda text: f"Вы сказали: {text}" if text else None
    kind, _, model = spec.partition(":")
    if kind != "hf":
        raise ValueError("--respond: echo | hf:<model id>")
    from transformers import pipeline

    pipe = pipeline("text-generation", model=model, device=device)
    history: list[dict] = []

    def respond(text: str):
        if not text:
            return None
        history.append({"role": "user", "content": text})
        out = pipe([{"role": "system", "content": PERSONA}] + history[-12:], max_new_tokens=120)
        reply = out[0]["generated_text"][-1]["content"].strip()
        history.append({"role": "assistant", "content": reply})
        return reply

    return respond


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--respond", default="echo", help="echo | hf:<chat model>")
    ap.add_argument("--transcribe", default=None, help="hf:<asr model> | gigaam:<variant>")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    hooks = {"brain": build_brain(args.respond, device)}
    if args.transcribe:
        from gsd.evaluation.asr import build_asr

        hooks["ears"] = build_asr(args.transcribe, device=device)
    voices = run_script(Path(args.script).read_text(encoding="utf-8"), hooks)
    print("voices:", ", ".join(map(repr, voices.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
