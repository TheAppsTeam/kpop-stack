"""Evaluation metrics (see docs/06_EVALUATION.md for the protocol).

GSD is judged on two axes at once: *is it right* (intelligibility, identity, latency) and *is it alive*
(variability like a human: not robotic, not chaotic). The second axis needs several renditions of the
same text — the analogue of writing the same word many times and comparing the strokes.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Sequence

import numpy as np

from gsd.text.tokenizer import normalize_text, strip_stress

# ----------------------------------------------------------------------------------------------
# Intelligibility
# ----------------------------------------------------------------------------------------------


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def normalize_for_wer(text: str) -> str:
    t = strip_stress(normalize_text(text.replace("*", "")))
    t = t.replace("ё", "е").replace("'", "")  # п'ять = пять for WER (ASR models differ on apostrophes)
    t = re.sub(r"[^\w\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_wer(reference).split()
    hyp = normalize_for_wer(hypothesis).split()
    return edit_distance(ref, hyp) / max(len(ref), 1)


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_wer(reference).replace(" ", "")
    hyp = normalize_for_wer(hypothesis).replace(" ", "")
    return edit_distance(list(ref), list(hyp)) / max(len(ref), 1)


def corpus_wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    errors = sum(edit_distance(normalize_for_wer(r).split(), normalize_for_wer(h).split()) for r, h in zip(references, hypotheses))
    words = sum(len(normalize_for_wer(r).split()) for r in references)
    return errors / max(words, 1)


# ----------------------------------------------------------------------------------------------
# Identity
# ----------------------------------------------------------------------------------------------


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def speaker_similarity(generated: Sequence[np.ndarray], reference: np.ndarray) -> dict:
    sims = np.asarray([cosine(g, reference) for g in generated])
    return {"sim_mean": float(sims.mean()), "sim_min": float(sims.min()), "sim_std": float(sims.std())}


# ----------------------------------------------------------------------------------------------
# Variability ("alive, not robotic, not chaotic")
# ----------------------------------------------------------------------------------------------


def dtw_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Length-normalised DTW distance between two sequences (T, D) or (T,)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return float("nan")
    cost = np.sqrt(((x[:, None, :] - y[None, :, :]) ** 2).sum(-1))
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def pairwise_variability(renditions: Sequence[np.ndarray]) -> float:
    """Mean pairwise DTW distance between renditions of the same text (e.g. log-F0 contours)."""
    k = len(renditions)
    if k < 2:
        return float("nan")
    d = [dtw_distance(renditions[i], renditions[j]) for i in range(k) for j in range(i + 1, k)]
    return float(np.nanmean(d))


def variability_ratio(generated: Sequence[np.ndarray], real: Sequence[np.ndarray]) -> float:
    """~1: human-like spread; << 1: robotic (always the same); >> 1: chaotic."""
    return pairwise_variability(generated) / (pairwise_variability(real) + 1e-9)


def duration_cv(durations: Sequence[float]) -> float:
    d = np.asarray(durations, dtype=np.float64)
    return float(d.std() / (d.mean() + 1e-9)) if len(d) > 1 else float("nan")


def f0_statistics(logf0: np.ndarray, vuv: np.ndarray) -> dict:
    lf = np.asarray(logf0).reshape(-1)
    v = np.asarray(vuv).reshape(-1) > 0.5
    if not v.any():
        return {"f0_mean_hz": float("nan"), "f0_std_semitones": float("nan"), "f0_range_semitones": float("nan")}
    st = 12.0 * lf[v] / math.log(2.0)
    return {
        "f0_mean_hz": float(np.exp(lf[v].mean())),
        "f0_std_semitones": float(st.std()),
        "f0_range_semitones": float(np.percentile(st, 95) - np.percentile(st, 5)),
    }


def autocorrelation_time(series: np.ndarray, max_lag: Optional[int] = None) -> float:
    """Integrated autocorrelation time (frames) of a 1-D series: how slowly it evolves.

    State dimensions should evolve slowly (seconds), frame noise quickly (one frame)."""
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    x = x - x.mean()
    n = len(x)
    if n < 4 or x.var() == 0:
        return float("nan")
    max_lag = max_lag or n // 2
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n] / (x.var() * n)
    tau = 1.0
    for lag in range(1, max_lag):
        if ac[lag] <= 0:
            break
        tau += 2 * ac[lag]
    return float(tau)


# ----------------------------------------------------------------------------------------------
# Distribution distances (embeddings of real vs generated sets)
# ----------------------------------------------------------------------------------------------


def mmd_rbf(x: np.ndarray, y: np.ndarray, scales: Sequence[float] = (0.5, 1.0, 2.0, 4.0)) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x.shape[-1]
    z = np.concatenate([x, y])
    sq = ((z[:, None] - z[None]) ** 2).sum(-1)
    k = sum(np.exp(-sq / (2 * s * s * d)) for s in scales)
    n = len(x)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean())


def _sqrtm_psd(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.T


def frechet_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Fréchet distance between Gaussian fits of two embedding sets (FAD-style)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu1, mu2 = x.mean(0), y.mean(0)
    s1 = np.cov(x, rowvar=False) + 1e-6 * np.eye(x.shape[1])
    s2 = np.cov(y, rowvar=False) + 1e-6 * np.eye(y.shape[1])
    r1 = _sqrtm_psd(s1)
    covmean = _sqrtm_psd(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


# ----------------------------------------------------------------------------------------------
# Real-time behaviour
# ----------------------------------------------------------------------------------------------


def real_time_factor(compute_seconds: float, audio_seconds: float) -> float:
    return compute_seconds / max(audio_seconds, 1e-9)


def latency_report(first_audio_s: Sequence[float]) -> dict:
    a = np.asarray(first_audio_s, dtype=np.float64)
    return {"latency_p50_ms": float(np.percentile(a, 50) * 1000), "latency_p90_ms": float(np.percentile(a, 90) * 1000)}
