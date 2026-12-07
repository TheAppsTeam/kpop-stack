"""Live conversation loop (``Voice.converse``).

Ticks every 80 ms (one latent frame):

    mic chunk -> VAD -> partner-turn bookkeeping -> (ASR -> respond() -> reply queue)
              -> partner latent (full-duplex models hear the partner while speaking)
              -> InterruptionPolicy (VAP prediction or VAD fallback) -> speak / continue / fade / stop
              -> model.step -> streaming decoder -> speaker

The dialogue "brain" (what to answer) is outside GSD on purpose: pass ``respond(text) -> reply`` (an
LLM) and ``transcribe(wav, sr) -> text`` (an ASR such as Whisper). GSD owns *how* it is said, when to
start, how to yield, and how the partner's manner colours the reply (speech memory).
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Optional

import numpy as np
import torch

from gsd.conversation.full_duplex import energy_vad
from gsd.conversation.interruption import Action, InterruptionPolicy, PolicyConfig
from gsd.runtime.audio_io import open_sink, open_source

INTERRUPTION_PRESETS = {
    "natural": PolicyConfig(),
    "polite": PolicyConfig(barge_in_prob=0.3, barge_in_frames=1, fade_frames=2),
    "assertive": PolicyConfig(barge_in_prob=0.85, barge_in_frames=8),
    "never": PolicyConfig(barge_in_prob=2.0),
}


class DuplexConversation:
    def __init__(
        self,
        session,
        input="microphone",
        output="speaker",
        interruption: str = "natural",
        respond: Optional[Callable[[str], Optional[str]]] = None,
        transcribe: Optional[Callable[[np.ndarray, int], str]] = None,
        full_duplex: bool = False,
        partner_window_s: float = 1.0,
        end_of_turn_frames: int = 8,
        vad_threshold: float = 0.5,
    ):
        self.session = session
        self.synth = session.synth
        self.model = self.synth.model
        self.backend = self.synth.backend
        if self.backend is None:
            raise RuntimeError("Conversation needs a codec backend")
        self.sr = int(self.backend.sample_rate)
        self.hop = int(self.backend.hop)
        self.src = open_source(input, self.sr)
        self.sink = open_sink(output, self.sr)
        if interruption not in INTERRUPTION_PRESETS:
            raise ValueError(f"interruption must be one of {sorted(INTERRUPTION_PRESETS)}")
        self.policy = InterruptionPolicy(INTERRUPTION_PRESETS[interruption])
        self.respond = respond
        self.transcribe = transcribe
        self.full_duplex = full_duplex and self.model.cfg.duplex
        self.window = np.zeros(int(partner_window_s * self.sr), dtype=np.float32)
        self.end_of_turn = end_of_turn_frames
        self.vad_threshold = vad_threshold
        self.pending: deque = deque()
        self.events: list[dict] = []

    def say(self, text: str) -> None:
        """Queue something to say (e.g. a greeting) without waiting for the partner."""
        self.pending.append(text)

    def run(self, max_seconds: Optional[float] = None) -> list[dict]:
        model, backend, session = self.model, self.backend, self.session
        frame = 0
        silence = 0
        partner_turn: list[np.ndarray] = []
        gs = None
        dec = None
        text = ""
        own: list[torch.Tensor] = []
        fade = 1.0
        limit = 0
        p_future = 0.0
        try:
            while max_seconds is None or frame * self.hop / self.sr < max_seconds:
                chunk = self.src.read(self.hop)
                if getattr(self.src, "finished", False) and gs is None and not self.pending and not partner_turn:
                    break
                self.window = np.concatenate([self.window[len(chunk) :], chunk])
                vad = energy_vad(chunk)
                active = vad > self.vad_threshold
                if active:
                    partner_turn.append(chunk)
                    silence = 0
                else:
                    silence += 1
                    if partner_turn:
                        partner_turn.append(chunk)
                if partner_turn and silence >= self.end_of_turn:
                    wav = np.concatenate(partner_turn)
                    partner_turn = []
                    session.hear(wav, self.sr)
                    heard = self.transcribe(wav, self.sr) if self.transcribe else None
                    self.events.append({"t": frame * self.hop / self.sr, "event": "partner_turn", "text": heard})
                    if heard is not None and self.respond is not None:
                        reply = self.respond(heard)
                        if reply:
                            self.pending.append(reply)
                if not model.cfg.duplex or gs is None:
                    p_future = 1.0 if active else 0.0
                action = self.policy.step(active, p_future, bool(self.pending) or gs is not None)

                if action == Action.START_SPEAKING and gs is None and self.pending:
                    text = self.pending.popleft()
                    gs, batch = self.synth.prepare(text, **session._kwargs(text))
                    limit = model.max_frames_for_text(batch["n_chars"][0])
                    dec = backend.new_stream(1, limit + 8)
                    own, fade = [], 1.0
                    self.events.append({"t": frame * self.hop / self.sr, "event": "start", "text": text})

                if gs is not None and action in (Action.START_SPEAKING, Action.CONTINUE, Action.FADE_OUT):
                    partner = backend.encode(self.window)[:, -1] if self.full_duplex else None
                    pv = torch.tensor([vad], device=self.synth.device)
                    x, info = model.step(gs, partner=partner, partner_vad=pv)
                    audio, dec = backend.decode_step(x[:, None], dec)
                    if action == Action.FADE_OUT:
                        fade = max(0.0, fade - 1.0 / max(1, self.policy.cfg.fade_frames))
                    self.sink.write(audio[0].detach().cpu().numpy() * fade)
                    own.append(x[:, None])
                    if "vap" in info:
                        p_future = float(info["vap"]["p_future"][0, 1])
                    if bool(info["stop_prob"][0] > 0.5) or len(own) >= limit:
                        session._finish(text, torch.cat(own, dim=1), gs)
                        self.events.append({"t": frame * self.hop / self.sr, "event": "end"})
                        gs = None
                elif gs is not None and action == Action.STOP:  # interrupted
                    session._finish(text, torch.cat(own, dim=1) if own else None, gs)
                    self.events.append({"t": frame * self.hop / self.sr, "event": "interrupted"})
                    gs = None
                else:
                    self.sink.write(np.zeros(self.hop, dtype=np.float32))
                frame += 1
        finally:
            self.src.close()
            self.sink.close()
        return self.events
