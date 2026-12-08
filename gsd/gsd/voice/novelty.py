"""Never the same twice: the memory of past renditions.

Every level of GSD's variability is continuous — z_conv (the voice of the day), z_utt (the plan of a
phrase), z_word (each word), the frame noise and the drifting dynamic state. A rendition is a point in
a continuous space, so the number of possible renditions is unbounded and an exact repeat has
probability zero. Two things were still missing for the *guarantee* the voice is built around:

1. *New* is not *audibly different*. Random draws in latent space are practically always far apart;
   the real danger is the model mapping different draws to the same sound (collapsed variation, a fixed
   seed). Only the sound itself can tell.
2. Nothing remembered what was said yesterday: ``variation: adaptive`` only knows the last 8 phrases of
   the current session.

``RenditionMemory`` keeps, for every text, the fingerprints of how it was said (the last
``max_per_text``, on disk next to the Voice DNA, append-only JSON lines). A new rendition is
*acceptable* when it is at least ``min_distance`` away from all of them and still sounds like you
(``identity_distance`` <= ``max_identity``). Distances are measured in units of your own spread:
``calibrate`` takes groups of real takes of the same text (the ``group`` field of the recording
manifest) and makes 1.0 the median distance between two of your takes. ``min_distance`` 0.5 then reads
"at least half as different as two of your own takes".

Candidates are i.i.d. samples, so taking the first acceptable one is plain rejection sampling: the
result stays a natural sample (taking the *farthest* would drift to extremes). If none is acceptable,
the most novel one that still sounds like you is taken.

``audio_fingerprint`` works on any waveform, so the same memory serves GSD (``SpeechSession``), Pocket
TTS, song models or anything else that writes a wav (``scripts/novelty.py pick``); renditions of all
engines share one history.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import numpy as np

FRAME_HZ = 50.0
FP_STEPS = 16
# What the "voice" block holds: the voice of the moment, independent of the words.
VOICE_FEATURES = ("pitch_st", "pitch_spread_st", "brightness_st", "tilt_db", "breathiness")
# One unit ~ a clearly audible change: 1 semitone of pitch level, 2 of pitch range, 3 of spectral centroid,
# 3 dB of spectral tilt, 0.1 of aperiodicity.
_VOICE_UNITS = np.array([1.0, 2.0, 3.0, 3.0, 0.1])
# Blocks of the fingerprint and their weights. Every block is scaled by sqrt(weight / size), so the
# Euclidean distance is sqrt(sum_b weight_b * rms_b^2): a 16-point contour weighs as much as one number.
_ORDER = ("intonation", "loudness", "pauses", "tempo", "voice")
_WEIGHTS = {"intonation": 1.0, "loudness": 0.5, "pauses": 0.5, "tempo": 0.5, "voice": 1.0}


def _sizes(steps: int) -> dict:
    return {"intonation": steps, "loudness": steps, "pauses": steps, "tempo": 1, "voice": len(VOICE_FEATURES)}


def _steps_of(fp: np.ndarray) -> int:
    n = len(fp) - 1 - len(VOICE_FEATURES)
    if n <= 0 or n % 3:
        raise ValueError(f"not an audio fingerprint (length {len(fp)})")
    return n // 3


def _assemble(blocks: dict, steps: int) -> np.ndarray:
    sizes = _sizes(steps)
    parts = [np.asarray(blocks[k], dtype=np.float64).reshape(-1) * math.sqrt(_WEIGHTS[k] / sizes[k]) for k in _ORDER]
    return np.concatenate(parts).astype(np.float32)


def fingerprint_block(fp: np.ndarray, name: str) -> np.ndarray:
    """One block of an audio fingerprint in its own units (the weighting undone)."""
    fp = np.asarray(fp, dtype=np.float64).reshape(-1)
    sizes = _sizes(_steps_of(fp))
    start = 0
    for key in _ORDER:
        if key == name:
            return fp[start : start + sizes[key]] / math.sqrt(_WEIGHTS[key] / sizes[key])
        start += sizes[key]
    raise KeyError(f"no block '{name}'; blocks: {_ORDER}")


def _segment_means(x: np.ndarray, steps: int) -> np.ndarray:
    """Time-normalised contour: the mean of each of ``steps`` equal segments (interpolated if shorter)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) == 0:
        return np.zeros(steps)
    if len(x) < steps:
        return np.interp(np.linspace(0.0, len(x) - 1.0, steps), np.arange(len(x)), x)
    return np.array([seg.mean() for seg in np.array_split(x, steps)])


def _spectrum(wav: np.ndarray, sample_rate: int, active: np.ndarray) -> tuple[float, float]:
    """Brightness (spectral centroid, semitones re 1 kHz) and tilt (dB, 1.5–8 kHz vs 80–1500 Hz), medians
    over the active frames. Analysis stops at 8 kHz, so engines with different sample rates compare."""
    hop = int(round(sample_rate / FRAME_HZ))
    win = 2 * hop
    if wav.size < win or hop <= 0:
        return 0.0, 0.0
    frames = np.lib.stride_tricks.sliding_window_view(wav, win)[::hop]
    m = min(len(frames), len(active))
    sel = np.asarray(active[:m], dtype=bool)
    if not sel.any():
        return 0.0, 0.0
    nfft = 1 << (win - 1).bit_length()
    spec = np.abs(np.fft.rfft(frames[:m][sel] * np.hanning(win), nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    band = (freqs >= 80.0) & (freqs <= min(8000.0, sample_rate / 2.0))
    low, high = band & (freqs < 1500.0), band & (freqs >= 1500.0)
    p = spec[:, band]
    centroid = (p * freqs[band]).sum(1) / (p.sum(1) + 1e-12)
    tilt = 10.0 * np.log10((spec[:, high].sum(1) + 1e-12) / (spec[:, low].sum(1) + 1e-12))
    return float(12.0 * math.log2(max(float(np.median(centroid)), 1.0) / 1000.0)), float(np.median(tilt))


def audio_fingerprint(
    wav: np.ndarray, sample_rate: int, steps: int = FP_STEPS, prosody: Optional[dict] = None
) -> np.ndarray:
    """How a rendition sounds — not what it says — from any waveform, as a weighted vector:

    - intonation: F0 contour in semitones around its own median (``steps`` segments);
    - loudness: energy contour in 3 dB units below its loud parts;
    - pauses: share of voiced frames per segment (where the breaks and stretches fall);
    - tempo: 10 * ln(duration of speech): one unit ~ 10 % faster or slower;
    - voice: the voice of the moment — pitch level and range, brightness, spectral tilt, breathiness.

    Leading and trailing silence is ignored. ``prosody``: output of ``extract_prosody`` at 50 Hz if it is
    already computed.
    """
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    blocks = {k: np.zeros(n) for k, n in _sizes(steps).items()}
    if wav.size < int(0.1 * sample_rate):
        blocks["tempo"][0] = 10.0 * math.log(max(wav.size / max(sample_rate, 1), 1e-2))
        return _assemble(blocks, steps)
    if prosody is None:
        from gsd.voice.prosody_engine import extract_prosody

        prosody = extract_prosody(wav, sample_rate, frame_hz=FRAME_HZ)
    energy = np.asarray(prosody["energy"], dtype=np.float64)
    f0 = np.asarray(prosody["f0"], dtype=np.float64)
    vuv = np.asarray(prosody["vuv"]) > 0.5
    aper = np.asarray(prosody.get("aperiodicity", np.zeros_like(energy)), dtype=np.float64)
    n = min(len(energy), len(f0), len(vuv), len(aper))
    top = float(np.percentile(energy[:n], 95)) if n else -100.0
    active = energy[:n] > top - 35.0
    if n == 0 or top < -90.0 or not active.any():  # silence
        blocks["tempo"][0] = 10.0 * math.log(max(n / FRAME_HZ, 1e-2))
        return _assemble(blocks, steps)
    idx = np.flatnonzero(active)
    a, b = int(idx[0]), int(idx[-1]) + 1
    voiced = vuv[a:b] & active[a:b] & (f0[a:b] > 0)
    if voiced.sum() >= 5:
        st = 12.0 * np.log2(f0[a:b][voiced] / 100.0)
        level = float(np.median(st))
        spread = float(np.percentile(st, 90) - np.percentile(st, 10))
        contour = np.interp(np.arange(b - a), np.flatnonzero(voiced), st - level)
        breath = float(np.mean(aper[a:b][voiced]))
    else:  # whisper or noise: no pitch
        level, spread, contour, breath = 0.0, 0.0, np.zeros(b - a), 1.0
    sel = np.zeros(n, dtype=bool)
    sel[a:b] = active[a:b]
    bright, tilt = _spectrum(wav, sample_rate, sel)
    blocks["intonation"] = _segment_means(contour, steps)
    blocks["loudness"] = _segment_means(np.maximum(energy[a:b] - top, -40.0) / 3.0, steps)
    blocks["pauses"] = _segment_means(voiced.astype(np.float64), steps)
    blocks["tempo"][0] = 10.0 * math.log((b - a) / FRAME_HZ)
    blocks["voice"] = np.array([level, spread, bright, tilt, breath]) / _VOICE_UNITS
    return _assemble(blocks, steps)


def pairwise_distances(fps: Sequence[np.ndarray], scale: float = 1.0) -> list[float]:
    """Distances between all pairs of fingerprints, in units of ``scale``."""
    fps = [np.asarray(f, dtype=np.float32).reshape(-1) for f in fps]
    return [float(np.linalg.norm(fps[i] - fps[j])) / scale for i in range(len(fps)) for j in range(i + 1, len(fps))]


# ----------------------------------------------------------------------------------------------
# Memory
# ----------------------------------------------------------------------------------------------

_SPACES = re.compile(r"\s+")


def text_key(text: str) -> str:
    """The memory's key for a text: case, stress marks (+), emphasis markup (*), apostrophe variants and
    spacing do not matter; punctuation does ("Да." and "Да?" are said differently)."""
    t = text.replace("+", "").replace("*", "").replace("’", "'").replace("ʼ", "'").lower()
    return _SPACES.sub(" ", t).strip()


def _encode(fp: np.ndarray) -> str:
    return base64.b64encode(np.asarray(fp, dtype="<f2").tobytes()).decode("ascii")


def _decode(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype="<f2").astype(np.float32)


class RenditionMemory:
    """Fingerprints of how each text was said, kept on disk (append-only JSON lines).

    path: file to load and append to (None: in memory only). min_distance: how far, in units of your own
    take-to-take spread, a new rendition must be from every remembered one. max_per_text: how many
    renditions of one text are remembered (the oldest are forgotten — like a person, who remembers the
    last few times, not every "да" of a lifetime). max_identity: the "still you" bound, in standard
    deviations of your real takes; used only after ``calibrate``.
    """

    def __init__(
        self,
        path: Union[str, Path, None] = None,
        min_distance: float = 0.5,
        max_per_text: int = 64,
        max_identity: float = 3.0,
    ):
        self.path = Path(path) if path else None
        self.min_distance = float(min_distance)
        self.max_per_text = max(1, int(max_per_text))
        self.max_identity = float(max_identity)
        self.scale = 1.0
        self.identity: Optional[dict] = None
        self._items: dict[str, deque] = {}
        self._lines = 0
        if self.path is not None and self.path.exists():
            self._load()

    def __len__(self) -> int:
        return sum(len(q) for q in self._items.values())

    @property
    def calibrated(self) -> bool:
        return self.identity is not None

    def texts(self) -> int:
        return len(self._items)

    # -- queries ----------------------------------------------------------------------------------
    def fingerprints(self, text: str) -> list[np.ndarray]:
        return [fp for _, fp in self._items.get(text_key(text), ())]

    def distances(self, text: str, fp: np.ndarray) -> np.ndarray:
        """Distances (in units of your spread) from ``fp`` to the remembered renditions of ``text``."""
        fp = np.asarray(fp, dtype=np.float32).reshape(-1)
        hist = [h for h in self.fingerprints(text) if h.shape == fp.shape]
        if not hist:
            return np.zeros(0)
        return np.linalg.norm(np.stack(hist) - fp, axis=1) / self.scale

    def novelty(self, text: str, fp: np.ndarray) -> float:
        """Distance to the closest remembered rendition of ``text`` (inf if it was never said)."""
        d = self.distances(text, fp)
        return float(d.min()) if len(d) else math.inf

    def identity_distance(self, fp: np.ndarray) -> float:
        """RMS z-score of the voice block against your real takes (0 before calibration)."""
        if not self.identity:
            return 0.0
        z = (fingerprint_block(fp, "voice") - np.asarray(self.identity["mean"])) / np.asarray(self.identity["std"])
        return float(np.sqrt(np.mean(z**2)))

    def acceptable(self, text: str, fp: np.ndarray) -> bool:
        return self.novelty(text, fp) >= self.min_distance and self.identity_distance(fp) <= self.max_identity

    def pick(self, text: str, fps: Sequence[np.ndarray]) -> int:
        """Index of the candidate to keep: the first acceptable one (rejection sampling: the choice stays a
        natural sample); else the most novel one that still sounds like you; else the one closest to you."""
        if not fps:
            raise ValueError("no candidates")
        nov = [self.novelty(text, f) for f in fps]
        ident = [self.identity_distance(f) for f in fps]
        for i in range(len(fps)):
            if nov[i] >= self.min_distance and ident[i] <= self.max_identity:
                return i
        ok = [i for i in range(len(fps)) if ident[i] <= self.max_identity]
        if ok:
            return max(ok, key=lambda i: nov[i])
        return min(range(len(fps)), key=lambda i: ident[i])

    # -- updates ----------------------------------------------------------------------------------
    def add(self, text: str, fp: np.ndarray, t: Optional[float] = None) -> None:
        """Remember a rendition of ``text`` (appended to the file at once)."""
        fp = np.asarray(fp, dtype=np.float32).reshape(-1)
        key = text_key(text)
        t = time.time() if t is None else float(t)
        self._queue(key).append((t, fp))
        if self.path is not None:
            self._append({"key": key, "t": round(t, 3), "fp": _encode(fp)})

    def calibrate(self, groups: Iterable[Sequence[np.ndarray]], identity_takes: Optional[Sequence[np.ndarray]] = None) -> dict:
        """Set the unit of distance and the "still you" bounds from your real recordings.

        groups: fingerprints of takes of the same text, one list per text (best: plain neutral takes).
        1.0 becomes the median distance between two takes of one text. identity_takes (default: all takes
        of the groups; best: all your takes, every manner): the "still you" bounds are the mean and spread of
        their voice blocks; whispered takes are left out."""
        groups = [[np.asarray(f, dtype=np.float32).reshape(-1) for f in g] for g in groups]
        pairs = [d for g in groups for d in pairwise_distances(g)]
        if not pairs:
            raise ValueError("calibration needs at least one group with two or more takes")
        scale = float(np.median(pairs)) or 1.0
        takes = [f for g in groups for f in g] if identity_takes is None else \
            [np.asarray(f, dtype=np.float32).reshape(-1) for f in identity_takes]
        voiced = [f for f in takes if fingerprint_block(f, "pauses").mean() >= 0.2]
        v = np.stack([fingerprint_block(f, "voice") for f in (voiced if len(voiced) >= 2 else takes)])
        identity = {"mean": v.mean(0).round(4).tolist(), "std": np.maximum(v.std(0), 0.5).round(4).tolist()}
        self.scale, self.identity = scale, identity
        if self.path is not None:
            self._append({"meta": {"scale": scale, "identity": identity}})
        rel = np.asarray(pairs) / scale
        return {
            "groups": sum(1 for g in groups if len(g) >= 2),
            "takes": len(takes),
            "pairs": len(pairs),
            "scale": round(scale, 4),
            "pair_distance_p10": round(float(np.percentile(rel, 10)), 3),
            "pair_distance_p90": round(float(np.percentile(rel, 90)), 3),
            "identity": dict(zip(VOICE_FEATURES, identity["mean"])),
        }

    def compact(self) -> None:
        """Rewrite the file with the calibration and the renditions still remembered."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        n = 0
        with open(tmp, "w", encoding="utf-8") as f:
            if self.identity is not None:
                f.write(json.dumps({"meta": {"scale": self.scale, "identity": self.identity}}) + "\n")
                n += 1
            for key, q in self._items.items():
                for t, fp in q:
                    f.write(json.dumps({"key": key, "t": round(t, 3), "fp": _encode(fp)}, ensure_ascii=False) + "\n")
                    n += 1
        os.replace(tmp, self.path)
        self._lines = n

    # -- storage ----------------------------------------------------------------------------------
    def _queue(self, key: str) -> deque:
        q = self._items.get(key)
        if q is None:
            q = self._items[key] = deque(maxlen=self.max_per_text)
        return q

    def _append(self, rec: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._lines += 1

    def _load(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self._lines += 1
                if "meta" in rec:
                    self.scale = float(rec["meta"].get("scale", self.scale)) or 1.0
                    self.identity = rec["meta"].get("identity", self.identity)
                else:
                    self._queue(rec["key"]).append((float(rec.get("t", 0.0)), _decode(rec["fp"])))
        if self._lines > 2 * len(self) + 1000:  # mostly forgotten renditions: shrink the file
            self.compact()


def history_path_for(dna: Union[str, Path]) -> Path:
    """Default memory file next to a Voice DNA: voices/nova.pt -> voices/nova.history.jsonl."""
    p = Path(dna)
    return p.with_name(p.stem + ".history.jsonl")
