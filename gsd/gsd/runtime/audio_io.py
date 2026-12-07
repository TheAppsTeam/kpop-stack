"""Audio sources and sinks for the runtime: microphone/speaker (sounddevice) and wav files.

Everything works in float32 mono at the codec sample rate, in blocks of one latent frame (80 ms).
"""

from __future__ import annotations

import queue
from pathlib import Path
from typing import Optional, Union

import numpy as np


class AudioSource:
    sample_rate: int

    def read(self, n: int) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class AudioSink:
    sample_rate: int

    def write(self, chunk: np.ndarray) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MicrophoneSource(AudioSource):
    def __init__(self, sample_rate: int = 24000, block: int = 1920, device=None):
        import sounddevice as sd  # optional dependency

        self.sample_rate = sample_rate
        self.q: "queue.Queue[np.ndarray]" = queue.Queue()
        self.buf = np.zeros(0, dtype=np.float32)

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            self.q.put(indata[:, 0].copy())

        self.stream = sd.InputStream(samplerate=sample_rate, channels=1, blocksize=block, dtype="float32", callback=callback, device=device)
        self.stream.start()

    def read(self, n: int) -> np.ndarray:
        while len(self.buf) < n:
            self.buf = np.concatenate([self.buf, self.q.get()])
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


class SpeakerSink(AudioSink):
    def __init__(self, sample_rate: int = 24000, block: int = 1920, device=None, prebuffer_blocks: int = 2):
        import sounddevice as sd  # optional dependency

        self.sample_rate = sample_rate
        self.q: "queue.Queue[np.ndarray]" = queue.Queue()
        self.buf = np.zeros(0, dtype=np.float32)
        self.started = False
        self.prebuffer = prebuffer_blocks * block

        def callback(outdata, frames, time_info, status):  # noqa: ARG001
            while len(self.buf) < frames:
                try:
                    self.buf = np.concatenate([self.buf, self.q.get_nowait()])
                except queue.Empty:
                    break
            n = min(frames, len(self.buf))
            outdata[:n, 0] = self.buf[:n]
            outdata[n:, 0] = 0.0
            self.buf = self.buf[n:]

        self.stream = sd.OutputStream(samplerate=sample_rate, channels=1, blocksize=block, dtype="float32", callback=callback, device=device)
        self._pending = 0

    def write(self, chunk: np.ndarray) -> None:
        self.q.put(np.asarray(chunk, dtype=np.float32))
        self._pending += len(chunk)
        if not self.started and self._pending >= self.prebuffer:
            self.stream.start()
            self.started = True

    def close(self) -> None:
        import time

        if not self.started:
            self.stream.start()
            self.started = True
        while not self.q.empty() or len(self.buf):
            time.sleep(0.02)
        time.sleep(0.1)
        self.stream.stop()
        self.stream.close()


class WavFileSource(AudioSource):
    """Plays a file as if it were a microphone (zeros after the end)."""

    def __init__(self, path: Union[str, Path], sample_rate: int = 24000):
        from gsd.audio import load_audio

        self.sample_rate = sample_rate
        self.wav, _ = load_audio(path, sample_rate)
        self.pos = 0

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        chunk = self.wav[self.pos : self.pos + n]
        out[: len(chunk)] = chunk
        self.pos += n
        return out

    @property
    def finished(self) -> bool:
        return self.pos >= len(self.wav)


class ArraySource(AudioSource):
    def __init__(self, wav: np.ndarray, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.wav = np.asarray(wav, dtype=np.float32)
        self.pos = 0

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        chunk = self.wav[self.pos : self.pos + n]
        out[: len(chunk)] = chunk
        self.pos += n
        return out

    @property
    def finished(self) -> bool:
        return self.pos >= len(self.wav)


class WavFileSink(AudioSink):
    def __init__(self, path: Union[str, Path], sample_rate: int = 24000):
        self.path = Path(path)
        self.sample_rate = sample_rate
        self.chunks: list[np.ndarray] = []

    def write(self, chunk: np.ndarray) -> None:
        self.chunks.append(np.asarray(chunk, dtype=np.float32))

    def close(self) -> None:
        from gsd.audio import save_audio

        wav = np.concatenate(self.chunks) if self.chunks else np.zeros(0, np.float32)
        save_audio(self.path, wav, self.sample_rate)


class NullSink(AudioSink):
    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self.samples = 0

    def write(self, chunk: np.ndarray) -> None:
        self.samples += len(chunk)


def open_source(spec: Union[str, AudioSource, np.ndarray], sample_rate: int) -> AudioSource:
    if isinstance(spec, AudioSource):
        return spec
    if isinstance(spec, np.ndarray):
        return ArraySource(spec, sample_rate)
    if spec in ("microphone", "mic"):
        return MicrophoneSource(sample_rate)
    return WavFileSource(spec, sample_rate)


def open_sink(spec: Union[str, AudioSink, None], sample_rate: int) -> AudioSink:
    if isinstance(spec, AudioSink):
        return spec
    if spec in (None, "none", "null"):
        return NullSink(sample_rate)
    if spec in ("speaker", "speakers"):
        return SpeakerSink(sample_rate)
    return WavFileSink(spec, sample_rate)
