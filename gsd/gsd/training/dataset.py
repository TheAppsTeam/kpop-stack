"""Datasets for GSD training.

Manifest format (JSONL, one utterance per line) = the Pocket TTS aligned manifest + optional GSD fields,
so one data preparation serves both tracks (Pocket TTS fine-tuning and GSD):

    {"path": "...mp3|wav", "start": 12.3, "duration": 4.2,        # Pocket TTS raw manifest
     "transcript": "Привет, как дела?", "speaker": "spk01", "audio_filepath": "...",
     "words": [{"word": "привет", "start": 0.12, "end": 0.55}, ...],  # aligned (seconds, rel. to start)
     "latents_file": "latents/ab12cd34/train_00000001.safetensors",  # Pocket TTS precompute_latents
     # ---- GSD extras (written by scripts/extract_features.py etc.) ----
     "features_file": "features/train_00000001.npz",   # 50 Hz logf0 / vuv / energy(dB) / aperiodicity
     "f0_mean": -0.12,                                  # mean normalised log-F0 of the utterance
     "session": "book12/ch03",                          # utterances of one recording / conversation
     "group": "prompt_017",                             # several renditions of the same text (variation)
     "is_end": true,                                    # the utterance ends naturally (stop target)
     "partner_latents_file": "...", "vad_file": "...", # two-channel dialogue (full duplex)
     "artic_file": "...", "semantic_file": "..."}       # optional articulatory / LM features

Paths are absolute, relative to the working directory, or relative to the manifest's folder.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from gsd.config import GSDConfig
from gsd.conversation.speech_memory import PARTNER, SELF
from gsd.conversation.turn_taking import vap_labels
from gsd.core.continuous_audio import orient_latents
from gsd.text.tokenizer import TokenizedText, normalize_text, strip_stress
from gsd.voice.breath_dynamics import detect_pauses_and_breaths
from gsd.voice.prosody_engine import (
    acoustic_prominence,
    normalize_energy,
    normalize_logf0,
    to_subframes,
    upcoming_stats,
)

# ----------------------------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------------------------


def read_jsonl(path: Union[str, Path]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


_REPEAT_SUFFIX = re.compile(r"^(?P<path>.+)@(?P<n>\d+)$")


def manifest_parts(spec: Union[str, Path]) -> list[tuple[str, int]]:
    """``(file, repeat)`` of a manifest spec: a path, a glob (shards ``train_gsd*.jsonl``, corpora
    ``data/*/gsd/train_gsd*.jsonl``) or several of them separated by commas. A part may end in ``@N``:
    its utterances are repeated N times in training (e.g. a few hours of your own recordings mixed with
    a large corpus: ``data/own/gsd/train_gsd*.jsonl@20,data/ru/gsd/train_gsd*.jsonl``)."""
    import glob

    parts: list[tuple[str, int]] = []
    seen: set[str] = set()
    for part in [p.strip() for p in str(spec).split(",") if p.strip()]:
        m = _REPEAT_SUFFIX.match(part)
        pattern, repeat = (m["path"], int(m["n"])) if m else (part, 1)
        if repeat < 1:
            raise ValueError(f"Manifest repeat must be >= 1: '{part}'")
        found = sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
        if not found:
            raise FileNotFoundError(f"No manifest matches '{pattern}'")
        for f in found:
            if f not in seen:
                seen.add(f)
                parts.append((f, repeat))
    if not parts:
        raise FileNotFoundError(f"No manifest in '{spec}'")
    return parts


def manifest_files(spec: Union[str, Path]) -> list[str]:
    """Files of a manifest spec (see :func:`manifest_parts`)."""
    return [f for f, _ in manifest_parts(spec)]


def read_manifests(spec: Union[str, Path]) -> tuple[list[dict], Path]:
    """Records of all manifests of ``spec`` (see :func:`manifest_files`), concatenated.

    Every record remembers the folder of its own manifest in ``_root`` (relative paths resolve against
    it, so corpora in different folders can be mixed) and, for ``file@N`` parts, ``_repeat`` = N (used by
    training datasets only); the second value is the first file's folder.
    """
    parts = manifest_parts(spec)
    records: list[dict] = []
    for fn, repeat in parts:
        root = str(Path(fn).parent)
        for r in read_jsonl(fn):
            r.setdefault("_root", root)
            if repeat > 1:
                r["_repeat"] = repeat
            records.append(r)
    return records, Path(parts[0][0]).parent


def record_root(r: dict, default: Path) -> Path:
    return Path(r["_root"]) if r.get("_root") else default


def write_jsonl(path: Union[str, Path], records: Sequence[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def resolve_path(p: str, root: Path) -> Path:
    path = Path(p)
    if path.is_absolute() or path.exists():
        return path
    return root / path


def load_latents(path: Union[str, Path], latent_dim: int) -> torch.Tensor:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(path))
        x = data["latents"] if "latents" in data else next(iter(data.values()))
    elif suffix in (".pt", ".pth"):
        data = torch.load(path, map_location="cpu", weights_only=False)
        x = data["latents"] if isinstance(data, dict) else data
    elif suffix == ".npy":
        x = torch.from_numpy(np.load(path))
    elif suffix == ".npz":
        x = torch.from_numpy(np.load(path)["latents"])
    else:
        raise ValueError(f"Unsupported latent file: {path}")
    return orient_latents(torch.as_tensor(x), latent_dim).float()


def save_latents(path: Union[str, Path], latents: torch.Tensor) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = latents.detach().cpu().float().contiguous()
    if path.suffix == ".safetensors":
        from safetensors.torch import save_file

        save_file({"latents": x}, str(path))
    elif path.suffix == ".npy":
        np.save(path, x.numpy())
    else:
        torch.save({"latents": x}, path)


def load_features(path: Union[str, Path]) -> dict:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _norm_word(w: str) -> str:
    return re.sub(r"[^\w]", "", strip_stress(normalize_text(w)))


def map_alignment(tok_words: Sequence[str], aligned: Optional[Sequence[dict]]) -> list[Optional[tuple]]:
    """Map tokenizer words to aligned manifest words -> [(start_s, end_s) or None] per tokenizer word."""
    out: list[Optional[tuple]] = [None] * len(tok_words)
    if not aligned:
        return out
    ok = lambda a: a.get("start") is not None and a.get("end") is not None  # noqa: E731
    if len(aligned) == len(tok_words):  # positional (robust to normalisation differences)
        for i, a in enumerate(aligned):
            if ok(a):
                out[i] = (float(a["start"]), float(a["end"]))
        return out
    norm = [_norm_word(a.get("word", "")) for a in aligned]
    j = 0
    for i, w in enumerate(tok_words):
        nw = _norm_word(w)
        for k in range(j, min(j + 4, len(aligned))):
            if norm[k] == nw:
                if ok(aligned[k]):
                    out[i] = (float(aligned[k]["start"]), float(aligned[k]["end"]))
                j = k + 1
                break
    return out


def crop_tokens(tok: TokenizedText, w0: int, w1: int) -> TokenizedText:
    """Keep words w0..w1 (inclusive) and the punctuation that follows them."""
    first = next(i for i, w in enumerate(tok.word_ids) if w == w0)
    nxt = [i for i, w in enumerate(tok.word_ids) if w == w1 + 1]
    last = nxt[0] if nxt else len(tok.ids)
    ids = tok.ids[first:last]
    wids = [w - w0 if w >= 0 else -1 for w in tok.word_ids[first:last]]
    words = tok.words[w0 : w1 + 1]
    return TokenizedText(ids, wids, words, tok.emphasis[w0 : w1 + 1], " ".join(words))


# ----------------------------------------------------------------------------------------------
# Item construction shared by the real and the synthetic dataset
# ----------------------------------------------------------------------------------------------


def prosody_targets(
    feats: Optional[dict],
    a: int,
    T: int,
    k: int,
    frame_rate: float,
    window: int,
    targets: Sequence[str],
    f0_ref: float = 0.0,
) -> dict:
    """Slice 50 Hz features to latent frames [a, a+T) and derive all prosodic supervision."""
    out: dict = {}
    if feats is None:
        return out
    s, e = a * k, (a + T) * k
    logf0 = to_subframes(normalize_logf0(np.asarray(feats["logf0"], dtype=np.float32))[s:e], k, T)
    vuv = to_subframes(np.asarray(feats["vuv"], dtype=np.float32)[s:e], k, T)
    energy_db = to_subframes(np.asarray(feats["energy"], dtype=np.float32)[s:e], k, T)
    energy = normalize_energy(energy_db).astype(np.float32)
    stats = upcoming_stats(logf0, vuv, energy, window, frame_rate, f0_ref)
    out["logf0"] = logf0.astype(np.float32)
    out["vuv"] = vuv.astype(np.float32)
    out["energy"] = energy
    out["state_targets"] = np.stack(
        [stats[name] if name in stats else np.zeros(T, np.float32) for name in targets], axis=-1
    ).astype(np.float32)
    out["breath"] = detect_pauses_and_breaths(energy_db, vuv)
    return out


def word_tensors(spans_s: Sequence[Optional[tuple]], a: int, T: int, frame_rate: float):
    """Seconds (utterance-relative) -> latent-frame spans relative to the crop start ``a``."""
    W = len(spans_s)
    spans = np.zeros((W, 2), dtype=np.int64)
    valid = np.zeros(W, dtype=bool)
    for w, sp in enumerate(spans_s):
        if sp is None:
            continue
        s = int(math.floor(sp[0] * frame_rate)) - a
        e = max(int(math.ceil(sp[1] * frame_rate)) - a, s + 1)
        if s < 0 or e > T:
            continue
        spans[w] = (s, e)
        valid[w] = True
    return spans, valid


# ----------------------------------------------------------------------------------------------
# Real dataset
# ----------------------------------------------------------------------------------------------


def language_repeats(hours: dict, alpha: float, max_repeat: int = 50) -> dict:
    """How many times to repeat the utterances of each language so that its share of the training
    batches is proportional to hours**alpha (temperature sampling as in multilingual LMs).

    The largest language is not repeated; e.g. 1000 h ru + 10 h uk with alpha=0.5 -> uk x10
    (share 1:10 by hours^0.5 instead of 1:100)."""
    if not hours:
        return {}
    weight = {lang: max(h, 1e-9) ** (alpha - 1.0) for lang, h in hours.items()}  # per-hour sampling weight
    base = min(weight.values())
    return {lang: int(min(max_repeat, max(1, round(w / base)))) for lang, w in weight.items()}


def _check_context(feats: np.ndarray, cfg) -> np.ndarray:
    if feats.shape[-1] != cfg.model.context_features:
        raise ValueError(
            f"model.context_features={cfg.model.context_features}, but gsd.text.context gives "
            f"{feats.shape[-1]} features per word: set it to {feats.shape[-1]} (or 0 to switch them off)"
        )
    return feats


class GSDDataset(Dataset):
    def __init__(
        self,
        manifest: Union[str, Path],
        cfg: GSDConfig,
        tokenizer,
        train: bool = True,
        context_max_frames: int = 150,
        context_max_gap_s: float = 5.0,
        context_drop_prob: float = 0.2,
    ):
        self.cfg = cfg
        self.tok = tokenizer
        self.train = train
        self.records, self.root = read_manifests(manifest)
        mc, dc = cfg.model, cfg.data
        self.Da = mc.latent_dim
        self.fr = mc.frame_rate
        self.k = mc.prosody_subframes
        self.max_frames = dc.max_frames
        self.ctx_max = context_max_frames
        self.ctx_gap = context_max_gap_s
        self.ctx_drop = context_drop_prob if train else 0.0
        self.languages = list(mc.languages) or ["ru"]
        self.default_language = dc.default_language or self.languages[0]
        self.index: list[int] = []
        unknown: dict[str, int] = defaultdict(int)
        for i, r in enumerate(self.records):
            if "latents_file" not in r:
                continue
            n = self.frames_of(r)
            if n < dc.min_frames:
                continue
            if n > dc.max_frames and not r.get("words") and "partner_latents_file" not in r:
                continue  # too long and cannot be cropped consistently with the text
            if self.language_of(r) not in self.languages:
                unknown[self.language_of(r)] += 1
                continue
            self.index.append(i)
        if unknown:
            raise ValueError(
                f"{manifest}: records in languages {dict(unknown)} that the model does not have "
                f"(model.languages={self.languages}). Add them to model.languages or filter the manifest."
            )
        self.by_speaker: dict[str, list[int]] = defaultdict(list)
        sessions: dict[str, list[int]] = defaultdict(list)
        for i in self.index:
            r = self.records[i]
            self.by_speaker[str(r.get("speaker", ""))].append(i)
            sess = r.get("session") or r.get("path")
            if sess is not None:
                sessions[str(sess)].append(i)
        self.prev_in_session: dict[int, int] = {}
        for ids in sessions.values():
            ids.sort(key=lambda j: float(self.records[j].get("start", 0.0)))
            for p, c in zip(ids[:-1], ids[1:]):
                gap = float(self.records[c].get("start", 0.0)) - (
                    float(self.records[p].get("start", 0.0)) + float(self.records[p].get("duration", 0.0))
                )
                if gap <= self.ctx_gap:
                    self.prev_in_session[c] = p
        f0s: dict[str, list[float]] = defaultdict(list)
        for i in self.index:
            r = self.records[i]
            if r.get("f0_mean") is not None:
                f0s[str(r.get("speaker", ""))].append(float(r["f0_mean"]))
        self.f0_ref = {s: float(np.mean(v)) for s, v in f0s.items()}
        n_enr = mc.voice.n_enrolled
        self.voice_ids = {s: i for i, s in enumerate(sorted(self.by_speaker)[:n_enr])} if n_enr > 0 else {}
        groups = sorted({str(r["group"]) for r in self.records if r.get("group") is not None})
        self.group_ids = {g: i for i, g in enumerate(groups)}
        self.language_hours: dict[str, float] = defaultdict(float)
        for i in self.index:
            self.language_hours[self.language_of(self.records[i])] += self.frames_of(self.records[i]) / self.fr / 3600
        self.language_repeat = {lang: 1 for lang in self.language_hours}
        if train and len(self.language_hours) > 1 and dc.language_sampling_alpha != 1.0:
            self.language_repeat = language_repeats(
                self.language_hours, dc.language_sampling_alpha, dc.max_language_repeat
            )
        # repetition (training only): language balance x manifest "@N"; copy k of an utterance is kept
        # apart from copy k' in groups(), so a group of renditions never holds the same take twice
        self.copy: list[int] = [0] * len(self.index)
        if train:
            pairs = [
                (i, k)
                for i in self.index
                for k in range(self.language_repeat[self.language_of(self.records[i])] * int(self.records[i].get("_repeat", 1)))
            ]
            self.index = [i for i, _ in pairs]
            self.copy = [k for _, k in pairs]

    # -- helpers ------------------------------------------------------------------------------------
    def language_of(self, r: dict) -> str:
        return str(r.get("language") or self.default_language)

    def frames_of(self, r: dict) -> int:
        if r.get("latent_frames") is not None:
            return int(r["latent_frames"])
        return int(float(r.get("duration", 0.0)) * self.fr)

    def lengths(self) -> list[int]:
        return [min(self.frames_of(self.records[i]), self.max_frames) for i in self.index]

    def groups(self) -> list[int]:
        n = max(1, len(self.group_ids))
        out = []
        for i, k in zip(self.index, self.copy):
            g = self.group_ids.get(str(self.records[i].get("group")), -1)
            out.append(g + k * n if g >= 0 else -1)
        return out

    def _path(self, r: dict, key: str) -> Path:
        return resolve_path(r[key], record_root(r, self.root))

    def _load(self, key: str, r: dict) -> torch.Tensor:
        return load_latents(self._path(r, key), self.Da)

    def __len__(self) -> int:
        return len(self.index)

    def _choose_crop(self, T_full: int, spans_s: list[Optional[tuple]]):
        """Pick a window [a, b) of at most max_frames and the words w0..w1 that lie inside it."""
        if T_full <= self.max_frames:
            return 0, T_full, 0, len(spans_s) - 1
        aligned = [w for w, sp in enumerate(spans_s) if sp is not None]
        if not aligned:  # audio-only material (e.g. a dialogue channel without word alignment)
            a = random.randint(0, T_full - self.max_frames) if self.train else 0
            return a, a + self.max_frames, None, None
        fr = self.fr
        starts = [w for w in aligned if spans_s[w][0] * fr < T_full - 1] or aligned
        w0 = random.choice(starts) if self.train else starts[0]
        a = max(0, int(math.floor(spans_s[w0][0] * fr)) - 1)
        w1 = w0
        for w in aligned:
            if w > w0:
                if int(math.ceil(spans_s[w][1] * fr)) - a <= self.max_frames - 1:
                    w1 = w
                else:
                    break
        end_w1 = int(math.ceil(spans_s[w1][1] * fr))
        b = min(T_full, a + self.max_frames, end_w1 + 1)
        nxt = [w for w in aligned if w > w1]
        if nxt:  # do not include the beginning of the next (excluded) word
            b = min(b, max(int(math.floor(spans_s[nxt[0]][0] * fr)), end_w1))
        return a, max(b, a + 1), w0, w1

    def _reference(self, i: int, r: dict, a: int, b: int, T_full: int, lat: torch.Tensor):
        lo, hi = self.cfg.data.ref_frames
        L = random.randint(lo, hi) if self.train else hi
        cands = [j for j in self.by_speaker.get(str(r.get("speaker", "")), []) if j != i]
        if cands:
            j = random.choice(cands) if self.train else cands[0]
            ref = self._load("latents_file", self.records[j])
        else:  # fall back to a part of the same recording outside the target window
            before, after = lat[:a], lat[b:]
            ref = before if before.shape[0] >= after.shape[0] else after
            if ref.shape[0] < 4:
                return None
        if ref.shape[0] > L:
            o = random.randint(0, ref.shape[0] - L) if self.train else 0
            ref = ref[o : o + L]
        return ref

    def _context(self, i: int, r: dict):
        p = self.prev_in_session.get(i)
        if p is None or (self.train and random.random() < self.ctx_drop):
            return None, SELF
        pr = self.records[p]
        ctx = self._load("latents_file", pr)[-self.ctx_max :]
        role = SELF if str(pr.get("speaker", "")) == str(r.get("speaker", "")) else PARTNER
        return ctx, role

    def _word_context(self, i: int, r: dict, text: str, n_words: int):
        """Discourse features of the words; the previous utterance of the session is the history."""
        if self.cfg.model.context_features <= 0:
            return None
        from gsd.text.context import word_features

        p = self.prev_in_session.get(i)
        history = [self.records[p].get("transcript") or ""] if p is not None else None
        return _check_context(word_features(text, self.language_of(r), n_words, history), self.cfg)

    def __getitem__(self, j: int) -> dict:
        i = self.index[j]
        r = self.records[i]
        lat = self._load("latents_file", r)
        T_full = lat.shape[0]
        text = r.get("transcript") or r.get("text") or ""
        tok = self.tok.encode(text)
        wctx = self._word_context(i, r, text, len(tok.words))
        spans_s = map_alignment(tok.words, r.get("words"))
        a, b, w0, w1 = self._choose_crop(T_full, spans_s)
        if w0 is None:  # duplex material without usable alignment: audio-only continuation
            tok = TokenizedText([], [], [], [], "")
            spans_s = []
            wctx = wctx[:0] if wctx is not None else None
        elif (w0, w1) != (0, len(tok.words) - 1) and tok.words:
            tok = crop_tokens(tok, w0, w1)
            spans_s = spans_s[w0 : w1 + 1]
            wctx = wctx[w0 : w1 + 1] if wctx is not None else None
        x = lat[a:b]
        T = x.shape[0]
        item: dict = {
            "latents": x,
            "tokens": np.asarray(tok.ids, dtype=np.int64),
            "word_ids": np.asarray(tok.word_ids, dtype=np.int64),
            "emphasis": np.asarray(
                [tok.emphasis[w] if w >= 0 else 0.0 for w in tok.word_ids], dtype=np.float32
            ),
            "n_words": len(tok.words),
            "text": tok.text,
            "speaker": str(r.get("speaker", "")),
            "is_end": bool(r.get("is_end", True)) and b == T_full,
            "voice_id": self.voice_ids.get(str(r.get("speaker", "")), -1),
            "lang_id": self.languages.index(self.language_of(r)),
            "group": self.group_ids.get(str(r.get("group")), -1) if r.get("group") is not None else -1,
        }
        if wctx is not None:
            item["word_context"] = wctx
        spans, valid = word_tensors(spans_s, a, T, self.fr)
        item["word_spans"], item["span_mask"] = spans, valid
        feats = None
        if r.get("features_file"):
            feats = load_features(self._path(r, "features_file"))
        f0_ref = self.f0_ref.get(item["speaker"], 0.0)
        pros = prosody_targets(
            feats, a, T, self.k, self.fr, self.cfg.model.state.probe_window, self.cfg.model.state.targets, f0_ref
        )
        item.update(pros)
        if pros and len(tok.words):
            n_chars = np.asarray([len(strip_stress(w)) for w in tok.words])
            item["prominence"] = acoustic_prominence(
                np.where(valid[:, None], spans, 0), pros["logf0"], pros["vuv"], pros["energy"], n_chars
            )
            item["prominence_mask"] = valid.copy()
        item["ref_latents"] = self._reference(i, r, a, b, T_full, lat)
        if self.cfg.data.use_context:
            item["ctx_latents"], item["ctx_role"] = self._context(i, r)
        if r.get("partner_latents_file"):
            partner = self._load("partner_latents_file", r)[a:b]
            if partner.shape[0] < T:
                partner = torch.cat([partner, partner.new_zeros(T - partner.shape[0], self.Da)])
            item["partner_latents"] = partner
            if r.get("vad_file"):
                with np.load(self._path(r, "vad_file")) as vf:
                    va = np.asarray(vf["va"], dtype=np.float32)
                    va_rate = float(vf["rate"]) if "rate" in vf.files else 50.0
                per = int(round(va_rate / self.fr))
                seg = va[a * per : b * per]
                pv = np.zeros(T, np.float32)
                n = min(T, seg.shape[0] // max(per, 1))
                if n > 0:
                    pv[:n] = seg[: n * per, 1].reshape(n, per).mean(1)
                item["partner_vad"] = pv
                labels, ok = vap_labels(va[a * per :], va_rate, self.fr, T, self.cfg.model.vap_bins_s)
                item["vap_labels"], item["vap_valid"] = labels, ok
        if r.get("artic_file"):
            art = np.load(self._path(r, "artic_file")).astype(np.float32)
            A = art.shape[-1]
            sub = art[a * self.k : (a + T) * self.k]
            pad = np.zeros((T * self.k, A), np.float32)
            pad[: sub.shape[0]] = sub
            item["artic"] = pad.reshape(T, self.k * A)
        if r.get("semantic_file"):
            item["semantic"] = np.load(self._path(r, "semantic_file")).astype(np.float32)
        return item


# ----------------------------------------------------------------------------------------------
# Synthetic dataset (smoke tests, debugging the pipeline without any audio)
# ----------------------------------------------------------------------------------------------

_SYLLABLES = ["ма", "ло", "ри", "ка", "ну", "те", "до", "си", "ва", "ле", "по", "зу", "ха", "ми", "ро"]
_SYLLABLES_UK = ["ма", "ло", "ри", "ка", "ну", "те", "до", "сі", "ва", "ле", "по", "зу", "ха", "ми", "ро", "їж", "єв", "ґа"]


class SyntheticDataset(Dataset):
    """Toy 'speech' with real structure: every character has a fixed latent 'sound', every speaker a
    timbre offset, durations vary per rendition, punctuation produces pauses, and F0/energy follow a
    smooth declining contour. Small models learn it in minutes on CPU, so the whole pipeline (text
    alignment, voice conditioning, prosody heads, stop token, streaming generation) can be tested."""

    def __init__(
        self,
        tokenizer,
        cfg: GSDConfig,
        n_items: int = 256,
        n_speakers: int = 4,
        seed: int = 0,
        max_words: int = 5,
        offset: int = 0,
    ):
        """``seed`` defines the toy "language" (sounds and voices); ``offset`` selects other sentences
        of the same language (use a different offset for the validation set)."""
        self.tok = tokenizer
        self.cfg = cfg
        self.n_items = n_items
        self.n_speakers = n_speakers
        self.seed = seed
        self.max_words = max_words
        self.offset = offset
        mc = cfg.model
        rng = np.random.default_rng(seed)
        self.Da = mc.latent_dim
        self.k = mc.prosody_subframes
        self.char_emb = rng.normal(size=(tokenizer.vocab_size, self.Da)).astype(np.float32)
        self.spk_emb = (0.7 * rng.normal(size=(n_speakers, self.Da))).astype(np.float32)
        self.vowels = set("аеёиоуыэюяaeiouyіїє")
        # several languages: the same letters sound different (a per-language shift of every vowel)
        self.languages = list(mc.languages) or ["ru"]
        self.lang_vowel = (0.8 * rng.normal(size=(len(self.languages), self.Da))).astype(np.float32)
        self.lang_vowel[0] = 0.0

    def __len__(self) -> int:
        return self.n_items

    def _word_context(self, text: str, lang: int, n_words: int) -> dict:
        if self.cfg.model.context_features <= 0:
            return {}
        from gsd.text.context import word_features

        return {"word_context": _check_context(word_features(text, self.languages[lang], n_words), self.cfg)}

    def language_for(self, i: int) -> int:
        return i % len(self.languages) if len(self.languages) > 1 else 0

    def text_for(self, i: int, lang: int = 0) -> str:
        rng = np.random.default_rng(self.seed * 100003 + i)
        n_words = int(rng.integers(1, self.max_words + 1))
        syl = _SYLLABLES_UK if self.languages[lang] == "uk" else _SYLLABLES
        words = ["".join(rng.choice(syl, size=int(rng.integers(1, 3)))) for _ in range(n_words)]
        text = " ".join(words)
        if n_words > 2 and rng.random() < 0.5:
            cut = int(rng.integers(1, n_words - 1))
            text = " ".join(words[:cut]) + ", " + " ".join(words[cut:])
        return text + rng.choice([".", "?", "!"])

    def render(self, text: str, speaker: int, rng: np.random.Generator, rate: float = 1.0, lang: int = 0):
        tok = self.tok.encode(text)
        durs = []
        for tid, wid in zip(tok.ids, tok.word_ids):
            ch = self.tok.decode([tid]) if hasattr(self.tok, "decode") else ""
            if wid < 0:
                d = 2 if ch in ",.!?" else 1
            else:
                d = 1 + int(rng.random() < 0.45 * rate)
            durs.append(d)
        T = int(sum(durs))
        x = np.zeros((T, self.Da), np.float32)
        f0 = np.zeros(T * self.k, np.float32)
        vuv = np.zeros(T * self.k, np.float32)
        energy = np.full(T * self.k, -60.0, np.float32)
        spans = np.zeros((len(tok.words), 2), np.int64)
        t = 0
        base = 150.0 * (1.0 + 0.15 * speaker)
        for tid, wid, d in zip(tok.ids, tok.word_ids, durs):
            ch = self.tok.decode([tid])
            for _ in range(d):
                x[t] = self.char_emb[tid] + self.spk_emb[speaker]
                if ch in self.vowels:
                    x[t] += self.lang_vowel[lang]
                s, e = t * self.k, (t + 1) * self.k
                if wid >= 0:
                    voiced = ch in self.vowels or rng.random() < 0.3
                    vuv[s:e] = 1.0 if voiced else 0.0
                    energy[s:e] = -25.0 if voiced else -35.0
                f0[s:e] = base * (1.0 - 0.2 * t / max(T, 1))
                t += 1
        cur = 0
        for wid, d in zip(tok.word_ids, durs):
            if wid >= 0:
                if spans[wid, 1] == 0:
                    spans[wid, 0] = cur
                spans[wid, 1] = cur + d
            cur += d
        x += 0.05 * rng.normal(size=x.shape).astype(np.float32)
        feats = {"logf0": np.log(f0 + 1e-3), "vuv": vuv, "energy": energy}
        return tok, x, feats, spans

    def __getitem__(self, i: int) -> dict:
        i = i + self.offset
        rng = np.random.default_rng(self.seed * 7919 + i + 1)
        speaker = i % self.n_speakers
        lang = self.language_for(i // max(self.n_speakers, 1))
        text = self.text_for(i, lang)
        tok, x, feats, spans = self.render(text, speaker, rng, lang=lang)
        T = x.shape[0]
        mc = self.cfg.model
        pros = prosody_targets(feats, 0, T, self.k, mc.frame_rate, mc.state.probe_window, mc.state.targets)
        ref_text = self.text_for(i + 7919, lang)
        _, ref, _, _ = self.render(ref_text, speaker, rng, lang=lang)
        valid = np.ones(len(tok.words), dtype=bool)
        item = {
            "latents": torch.from_numpy(x),
            "tokens": np.asarray(tok.ids, np.int64),
            "word_ids": np.asarray(tok.word_ids, np.int64),
            "emphasis": np.zeros(len(tok.ids), np.float32),
            "n_words": len(tok.words),
            "text": tok.text,
            "speaker": f"syn{speaker}",
            "is_end": True,
            "voice_id": speaker if mc.voice.n_enrolled > speaker else -1,
            "lang_id": lang,
            "group": -1,
            **self._word_context(text, lang, len(tok.words)),
            "word_spans": spans,
            "span_mask": valid,
            "ref_latents": torch.from_numpy(ref),
            "ctx_latents": None,
            "ctx_role": SELF,
        }
        item.update(pros)
        n_chars = np.asarray([len(w) for w in tok.words])
        item["prominence"] = acoustic_prominence(spans, pros["logf0"], pros["vuv"], pros["energy"], n_chars)
        item["prominence_mask"] = valid.copy()
        return item

    def lengths(self) -> list[int]:
        return [20] * self.n_items

    def groups(self) -> list[int]:
        return [-1] * self.n_items


# ----------------------------------------------------------------------------------------------
# Collation and sampling
# ----------------------------------------------------------------------------------------------


def _pad(arrs: list, length: int, fill=0.0, dtype=torch.float32, trailing: tuple = ()) -> torch.Tensor:
    out = torch.full((len(arrs), length, *trailing), fill, dtype=dtype)
    for b, a in enumerate(arrs):
        if a is None:
            continue
        t = torch.as_tensor(np.asarray(a) if not torch.is_tensor(a) else a).to(dtype)
        n = min(length, t.shape[0])
        if n > 0:
            out[b, :n] = t[:n]
    return out


def _mask(lengths: list[int], length: int) -> torch.Tensor:
    return torch.arange(length)[None, :] < torch.as_tensor(lengths)[:, None]


def collate(items: list[dict]) -> dict:
    B = len(items)
    Da = items[0]["latents"].shape[-1]
    T = max(it["latents"].shape[0] for it in items)
    t_len = [it["latents"].shape[0] for it in items]
    batch: dict = {
        "latents": _pad([it["latents"] for it in items], T, trailing=(Da,)),
        "latent_mask": _mask(t_len, T),
    }
    L = max(1, max(len(it["tokens"]) for it in items))
    l_len = [len(it["tokens"]) for it in items]
    batch["tokens"] = _pad([it["tokens"] for it in items], L, 0, torch.long)
    batch["token_mask"] = _mask(l_len, L)
    batch["word_ids"] = _pad([it["word_ids"] for it in items], L, -1, torch.long)
    batch["emphasis"] = _pad([it["emphasis"] for it in items], L)
    W = max(it["n_words"] for it in items)
    batch["word_mask"] = _mask([it["n_words"] for it in items], W)
    batch["word_spans"] = _pad([it.get("word_spans") for it in items], W, 0, torch.long, (2,))
    batch["span_mask"] = _pad([it.get("span_mask") for it in items], W, False, torch.bool)
    if any(it.get("word_context") is not None for it in items):
        C = next(it["word_context"].shape[-1] for it in items if it.get("word_context") is not None)
        batch["word_context"] = _pad([it.get("word_context") for it in items], W, trailing=(C,))
    if any(it.get("prominence") is not None for it in items):
        batch["prominence"] = _pad([it.get("prominence") for it in items], W)
        batch["prominence_mask"] = _pad([it.get("prominence_mask") for it in items], W, False, torch.bool)
    if any(it.get("logf0") is not None for it in items):
        k = next(it["logf0"].shape[-1] for it in items if it.get("logf0") is not None)
        n = next(it["state_targets"].shape[-1] for it in items if it.get("state_targets") is not None)
        batch["logf0"] = _pad([it.get("logf0") for it in items], T, trailing=(k,))
        batch["vuv"] = _pad([it.get("vuv") for it in items], T, trailing=(k,))
        batch["energy"] = _pad([it.get("energy") for it in items], T, trailing=(k,))
        batch["state_targets"] = _pad([it.get("state_targets") for it in items], T, trailing=(n,))
        batch["breath"] = _pad([it.get("breath") for it in items], T, -100, torch.long)
        has = [it.get("logf0") is not None for it in items]
        batch["prosody_mask"] = batch["latent_mask"] & torch.as_tensor(has)[:, None]
    refs = [it.get("ref_latents") for it in items]
    R = max([0] + [r.shape[0] for r in refs if r is not None])
    batch["ref_latents"] = _pad(refs, R, trailing=(Da,))
    batch["ref_mask"] = _mask([r.shape[0] if r is not None else 0 for r in refs], R)
    batch["voice_ids"] = torch.as_tensor([int(it.get("voice_id", -1)) for it in items], dtype=torch.long)
    batch["lang_ids"] = torch.as_tensor([int(it.get("lang_id", 0)) for it in items], dtype=torch.long)
    ctxs = [it.get("ctx_latents") for it in items]
    C = max([0] + [c.shape[0] for c in ctxs if c is not None])
    batch["ctx_latents"] = _pad(ctxs, C, trailing=(Da,))
    batch["ctx_mask"] = _mask([c.shape[0] if c is not None else 0 for c in ctxs], C)
    batch["ctx_role"] = torch.as_tensor([int(it.get("ctx_role", SELF)) for it in items], dtype=torch.long)
    batch["is_end"] = torch.as_tensor([bool(it.get("is_end", True)) for it in items])
    batch["group"] = torch.as_tensor([int(it.get("group", -1)) for it in items], dtype=torch.long)
    if any(it.get("partner_latents") is not None for it in items):
        batch["partner_latents"] = _pad([it.get("partner_latents") for it in items], T, trailing=(Da,))
        batch["partner_vad"] = _pad([it.get("partner_vad") for it in items], T)
        batch["vap_labels"] = _pad([it.get("vap_labels") for it in items], T, 0, torch.long)
        batch["vap_valid"] = _pad([it.get("vap_valid") for it in items], T, False, torch.bool)
    if any(it.get("artic") is not None for it in items):
        A = next(it["artic"].shape[-1] for it in items if it.get("artic") is not None)
        batch["artic"] = _pad([it.get("artic") for it in items], T, trailing=(A,))
        batch["artic_mask"] = batch["latent_mask"] & torch.as_tensor([it.get("artic") is not None for it in items])[:, None]
    if any(it.get("semantic") is not None for it in items):
        sem = [it.get("semantic") for it in items]
        S = max(s.shape[0] for s in sem if s is not None)
        sd = next(s.shape[-1] for s in sem if s is not None)
        batch["semantic"] = _pad(sem, S, trailing=(sd,))
        batch["semantic_mask"] = _mask([s.shape[0] if s is not None else 0 for s in sem], S)
    batch["texts"] = [it.get("text", "") for it in items]
    batch["speakers"] = [it.get("speaker", "") for it in items]
    return batch


def move_batch(batch: dict, device: Union[str, torch.device]) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


class BucketBatchSampler(Sampler):
    """Batches of similar length (less padding). With ``group_size`` > 1, batches are built from whole
    groups of renditions of the same text, which the distribution-matching (MMD) loss needs."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        groups: Optional[Sequence[int]] = None,
        group_size: int = 0,
        shuffle: bool = True,
        bucket_mult: int = 50,
        seed: int = 0,
        drop_last: bool = False,
    ):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.groups = list(groups) if groups is not None else [-1] * len(self.lengths)
        self.group_size = group_size
        self.shuffle = shuffle
        self.bucket_mult = bucket_mult
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _units(self, rng: random.Random) -> list[list[int]]:
        if self.group_size > 1 and any(g >= 0 for g in self.groups):
            by_group: dict[int, list[int]] = defaultdict(list)
            singles: list[list[int]] = []
            for i, g in enumerate(self.groups):
                if g >= 0:
                    by_group[g].append(i)
                else:
                    singles.append([i])
            units = []
            for members in by_group.values():
                rng.shuffle(members)
                for s in range(0, len(members), self.group_size):
                    units.append(members[s : s + self.group_size])
            return units + singles
        return [[i] for i in range(len(self.lengths))]

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        units = self._units(rng)
        if self.shuffle:
            rng.shuffle(units)
        unit_len = [max(self.lengths[i] for i in u) for u in units]
        order = list(range(len(units)))
        chunk = self.batch_size * self.bucket_mult
        batches: list[list[int]] = []
        for s in range(0, len(order), chunk):
            part = sorted(order[s : s + chunk], key=lambda u: unit_len[u])
            cur: list[int] = []
            for u in part:
                cur.extend(units[u])
                if len(cur) >= self.batch_size:
                    batches.append(cur)
                    cur = []
            if cur and not self.drop_last:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())
