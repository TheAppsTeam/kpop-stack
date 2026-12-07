"""Interruption / turn policy for live mode.

A small, explicit state machine on top of the VAP predictions — explicit on purpose: it is easy to
inspect and tune, and the same decisions become implicit once the model is trained natively full
duplex. Per 80 ms frame it decides whether the agent starts, continues, yields (fades out) or stops,
and distinguishes a backchannel from the partner ("угу", "ага") from a real barge-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Floor(str, Enum):
    LISTENING = "listening"
    SPEAKING = "speaking"
    YIELDING = "yielding"


class Action(str, Enum):
    STAY_SILENT = "stay_silent"
    START_SPEAKING = "start_speaking"
    CONTINUE = "continue"
    FADE_OUT = "fade_out"
    STOP = "stop"


@dataclass
class PolicyConfig:
    barge_in_prob: float = 0.6  # partner predicted to keep talking -> it's a barge-in
    barge_in_frames: int = 3  # sustained overlap (240 ms) before yielding
    take_turn_prob: float = 0.4  # partner predicted silent below this -> we may start
    min_silence_frames: int = 2  # wait at least 160 ms of partner silence
    fade_frames: int = 2


class InterruptionPolicy:
    def __init__(self, cfg: PolicyConfig | None = None):
        self.cfg = cfg or PolicyConfig()
        self.floor = Floor.LISTENING
        self.overlap = 0
        self.silence = 0
        self.fade_left = 0

    def reset(self) -> None:
        self.__init__(self.cfg)

    def step(self, partner_active: bool, p_partner_future: float, has_pending_speech: bool) -> Action:
        """One frame. ``p_partner_future``: VAP probability the partner talks in the near future."""
        cfg = self.cfg
        self.silence = 0 if partner_active else self.silence + 1
        if self.floor == Floor.LISTENING:
            if (
                has_pending_speech
                and not partner_active
                and self.silence >= cfg.min_silence_frames
                and p_partner_future < cfg.take_turn_prob
            ):
                self.floor = Floor.SPEAKING
                self.overlap = 0
                return Action.START_SPEAKING
            return Action.STAY_SILENT

        if self.floor == Floor.SPEAKING:
            if not has_pending_speech:
                self.floor = Floor.LISTENING
                return Action.STOP
            self.overlap = self.overlap + 1 if partner_active else 0
            if self.overlap >= cfg.barge_in_frames and p_partner_future >= cfg.barge_in_prob:
                self.floor = Floor.YIELDING
                self.fade_left = cfg.fade_frames
                return Action.FADE_OUT
            return Action.CONTINUE  # short overlaps are treated as backchannels

        # YIELDING
        self.fade_left -= 1
        if self.fade_left <= 0:
            self.floor = Floor.LISTENING
            self.overlap = 0
            return Action.STOP
        return Action.FADE_OUT
