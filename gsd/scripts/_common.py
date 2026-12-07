"""Shared helpers for the command-line scripts.

Run scripts from the ``gsd/`` folder (``python scripts/train.py ...``) or after ``pip install -e .``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def parse_shard(spec: Optional[str]) -> tuple[int, int]:
    """``"2/8"`` -> (2, 8): process every 8th record starting at index 2 (for parallel jobs)."""
    if not spec:
        return 0, 1
    i, n = (int(v) for v in spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard '{spec}', expected i/n with 0 <= i < n")
    return i, n


def pick_device(device: Optional[str] = None) -> str:
    import torch

    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def record_audio_path(record: dict, root: Path) -> Path:
    from gsd.training.dataset import resolve_path

    return resolve_path(record.get("path") or record["audio_filepath"], root)


def read_segment(record: dict, root: Path, sample_rate: int) -> np.ndarray:
    """Audio of one manifest record (``path`` + ``start`` + ``duration``) at ``sample_rate``."""
    from gsd.audio import load_audio

    start = float(record.get("start") or 0.0)
    dur = record.get("duration")
    wav, _ = load_audio(record_audio_path(record, root), sample_rate, start=start, duration=float(dur) if dur else None)
    return wav


def append_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def iter_shard(records: list, shard: tuple[int, int]) -> Iterator[tuple[int, dict]]:
    i0, n = shard
    for idx in range(i0, len(records), n):
        yield idx, records[idx]


def relpath(path: Path, start: Path) -> str:
    """Path stored in a manifest: relative to the manifest folder when possible."""
    try:
        return str(Path(path).resolve().relative_to(start.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def progress(i: int, n: int, every: int = 100, prefix: str = "") -> None:
    if n and (i % every == 0 or i == n - 1):
        print(f"\r{prefix}{i + 1}/{n}", end="" if i < n - 1 else "\n", flush=True)
