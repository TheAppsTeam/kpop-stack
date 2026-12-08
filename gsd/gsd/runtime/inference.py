"""Runtime: synthesiser, persistent speech sessions, streaming (reading and live modes).

    synth = GSDSynthesizer.from_checkpoint("runs/gsd/latest.pt", codec="pocket:english")  # Mimi-VAE codec: language-independent
    dna = synth.voice_from_audio(["me_01.wav", "me_02.wav"])      # Voice DNA, saved once
    session = SpeechSession(synth, dna, variation="adaptive")
    wav = session.say("Привет! Как *ты* сегодня?")                  # *...* = emphasis
    for chunk in session.say_stream("Длинный текст ..."):          # 80 ms chunks
        play(chunk)
    session.say("Привіт! Як справи?", language="uk")               # a ru+uk model: same voice, Ukrainian

    memory = RenditionMemory("voices/me.history.jsonl")            # never the same twice, across days
    session = SpeechSession(synth, dna, renditions=memory)

``language``: a code from ``model.languages``, or ``"auto"``/None — detected from the letters of the
text (і ї є ґ -> uk, ы э ъ ё -> ru); a session falls back to the language of its previous utterance.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence, Union

import numpy as np
import torch

from gsd.audio import load_audio, resample
from gsd.conversation.speech_memory import PARTNER, SELF, MemoryBank
from gsd.model import GenerationState, GSDModel, load_model
from gsd.voice.novelty import RenditionMemory, audio_fingerprint


# ----------------------------------------------------------------------------------------------
# Variation control
# ----------------------------------------------------------------------------------------------


@dataclass
class Variation:
    """Temperatures of the four stochastic levels (+ state noise multiplier)."""

    conv: float = 1.0  # conversation latent (drawn once per session)
    utt: float = 0.8  # utterance latent
    word: float = 0.8  # word latents
    frame: float = 0.7  # flow noise variance (Pocket TTS "temp")
    state: float = 1.0  # dynamic-state noise multiplier
    frame_tau_s: float = 0.0  # >0: temporally correlated frame noise
    adaptive: bool = False  # vary repeated phrases more, like people do

    @classmethod
    def parse(cls, spec: Union[str, float, "Variation", None]) -> "Variation":
        if isinstance(spec, Variation):
            return spec
        if spec is None:
            return cls()
        if isinstance(spec, (int, float)):
            v = float(spec)
            return cls(conv=v, utt=0.8 * v, word=0.8 * v, frame=0.7 * v, state=v)
        presets = {
            "fixed": cls(0.0, 0.0, 0.0, 0.0, 0.0),
            "deterministic": cls(0.0, 0.0, 0.0, 0.0, 0.0),
            "low": cls(0.5, 0.4, 0.4, 0.35, 0.5),
            "natural": cls(),
            "adaptive": cls(adaptive=True),
            "high": cls(1.2, 1.0, 1.0, 0.9, 1.5),
        }
        key = str(spec).strip().lower()
        if key not in presets:
            raise ValueError(f"Unknown variation '{spec}'. Use one of {sorted(presets)} or a number.")
        return presets[key]


# ----------------------------------------------------------------------------------------------
# Synthesiser
# ----------------------------------------------------------------------------------------------


class GSDSynthesizer:
    def __init__(self, model: GSDModel, tokenizer, backend=None, device: Union[str, torch.device] = "cpu"):
        self.model = model.eval().to(device)
        self.tok = tokenizer
        self.backend = backend
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(cls, checkpoint: str, codec: Optional[str] = None, device: str = "cpu", use_ema: bool = True):
        model, _, tok = load_model(checkpoint, device=device, use_ema=use_ema)
        backend = None
        if codec:
            from gsd.codec.backends import build_backend

            backend = build_backend(codec, device=device)
        return cls(model, tok, backend, device)

    @property
    def sample_rate(self) -> int:
        return int(self.backend.sample_rate) if self.backend is not None else 24000

    @property
    def languages(self) -> tuple:
        return tuple(self.model.languages)

    def resolve_language(self, text: str, language: Optional[str] = None, fallback: Optional[str] = None) -> str:
        from gsd.text.languages import resolve_language

        return resolve_language(self.model.languages, language, text, fallback)

    # -- inputs ---------------------------------------------------------------------------------
    expand_numbers = True  # numbers, dates, units, abbreviations -> words (gsd.text.numbers)
    stresser = None  # gsd.text.stress.Stresser: stress tool + your lexicon, as used for the training data

    def normalize(self, text: str, language: Optional[str] = None) -> str:
        """Text as the model reads it: numbers and abbreviations in words (ru/uk), stress marks."""
        lang = language or self.resolve_language(text)
        if self.expand_numbers and lang in ("ru", "uk") and any(ch.isdigit() or ch in ".№%$€₽₴" for ch in text):
            from gsd.text.numbers import expand

            text = expand(text, lang)
        if self.stresser is not None:
            text = self.stresser.apply(text, lang)
        return text

    def text_batch(
        self,
        texts: Sequence[str],
        languages: Optional[Sequence[str]] = None,
        history: Optional[Sequence[str]] = None,
    ) -> dict:
        """Token tensors; with a model trained on discourse features also ``word_context`` (history:
        earlier texts of the conversation, for the "given word" feature)."""
        encoded = [self.tok.encode(t) for t in texts]
        B = len(encoded)
        L = max(1, max(len(e.ids) for e in encoded))
        W = max(len(e.words) for e in encoded)
        tokens = torch.zeros(B, L, dtype=torch.long)
        word_ids = torch.full((B, L), -1, dtype=torch.long)
        emphasis = torch.zeros(B, L)
        token_mask = torch.zeros(B, L, dtype=torch.bool)
        word_mask = torch.zeros(B, W, dtype=torch.bool)
        for b, e in enumerate(encoded):
            n = len(e.ids)
            tokens[b, :n] = torch.as_tensor(e.ids)
            word_ids[b, :n] = torch.as_tensor(e.word_ids)
            token_mask[b, :n] = True
            word_mask[b, : len(e.words)] = True
            emphasis[b, :n] = torch.as_tensor([e.emphasis[w] if w >= 0 else 0.0 for w in e.word_ids])
        out = dict(tokens=tokens, token_mask=token_mask, word_ids=word_ids, word_mask=word_mask, emphasis=emphasis)
        C = int(getattr(self.model.cfg, "context_features", 0) or 0)
        if self.model.context_proj is not None and C > 0:
            from gsd.text.context import word_features

            ctx = torch.zeros(B, W, C)
            for b, (t, e) in enumerate(zip(texts, encoded)):
                lang = (languages[b] if languages else None) or self.resolve_language(t)
                f = word_features(t, lang, len(e.words), history)
                ctx[b, : len(e.words)] = torch.from_numpy(f[:, :C])
            out["word_context"] = ctx
        out = {k: v.to(self.device) for k, v in out.items()}
        out["n_chars"] = [len(e.ids) for e in encoded]
        return out

    def encode_audio(self, wav: Union[np.ndarray, str, Path], sample_rate: Optional[int] = None) -> torch.Tensor:
        """Audio -> raw latents (1, T, D) with the codec backend."""
        if self.backend is None:
            raise RuntimeError("A codec backend is needed to encode audio")
        if isinstance(wav, (str, Path)):
            wav, sample_rate = load_audio(wav, self.backend.sample_rate)
        elif sample_rate is not None and sample_rate != self.backend.sample_rate:
            wav = resample(np.asarray(wav, dtype=np.float32), sample_rate, self.backend.sample_rate)
        return self.backend.encode(wav).to(self.device)

    def decode(self, latents: torch.Tensor) -> np.ndarray:
        if self.backend is None:
            raise RuntimeError("A codec backend is needed to decode latents")
        return self.backend.decode(latents).detach().cpu().numpy()

    # -- Voice DNA -------------------------------------------------------------------------------
    @torch.no_grad()
    def voice_from_audio(self, sources: Sequence[Union[str, Path, np.ndarray]], sample_rate: Optional[int] = None) -> torch.Tensor:
        """Persistent identity from one or more recordings (averaged). Returns (Dv,)."""
        embs = []
        for src in sources:
            lat = self.encode_audio(src, sample_rate)
            embs.append(self.model.voice_embedding(lat, None, None, 1)[0])
        return torch.stack(embs).mean(0)

    @staticmethod
    def save_voice(path: Union[str, Path], dna: torch.Tensor, **meta) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"dna": dna.detach().cpu(), "meta": meta}, path)

    @staticmethod
    def load_voice(path: Union[str, Path]) -> torch.Tensor:
        return torch.load(path, map_location="cpu", weights_only=False)["dna"]

    # -- generation ------------------------------------------------------------------------------
    def prepare(
        self,
        text: str,
        voice: Optional[torch.Tensor] = None,
        variation: Union[str, float, Variation, None] = "natural",
        z: Optional[dict] = None,
        state: Optional[torch.Tensor] = None,
        steer: Optional[dict] = None,
        memory: Optional[tuple] = None,
        guidance: float = 1.0,
        flow_steps: Optional[int] = None,
        lookahead: Optional[int] = -1,
        seed: Optional[int] = None,
        language: Optional[str] = None,
        history: Optional[Sequence[str]] = None,
    ) -> tuple[GenerationState, dict]:
        """history: earlier texts of the conversation/book (discourse features: which words are given)."""
        var = Variation.parse(variation)
        lang = self.resolve_language(text, language)
        batch = self.text_batch([self.normalize(text, lang)], [lang], history)
        gen = None
        if seed is not None:
            torch.manual_seed(seed)
            gen = torch.Generator(device=self.device).manual_seed(seed)
        speech, speech_mask = memory if memory is not None else (None, None)
        gs = self.model.prepare(
            batch["tokens"],
            batch["token_mask"],
            batch["word_ids"],
            batch["word_mask"],
            emphasis=batch["emphasis"],
            voice=voice.to(self.device) if voice is not None else None,
            speech=speech,
            speech_mask=speech_mask,
            z=z,
            temperatures=(var.conv, var.utt, var.word),
            temperature=var.frame,
            guidance=guidance,
            flow_steps=flow_steps,
            frame_noise_tau_s=var.frame_tau_s,
            state=state,
            steer=steer,
            state_noise_scale=self.model.cfg.state.infer_noise * var.state,
            lookahead=lookahead,
            generator=gen,
            lang_ids=self.model.language_ids(lang, 1),
            word_context=batch.get("word_context"),
        )
        gs.extra["language"] = lang
        gs.extra["history"] = list(history or [])
        return gs, batch

    @torch.no_grad()
    def generate_latents(self, text: str, max_frames: Optional[int] = None, **kwargs):
        gs, batch = self.prepare(text, **kwargs)
        max_frames = max_frames or self.model.max_frames_for_text(batch["n_chars"][0])
        latents, lengths = self.model.generate(gs, max_frames)
        n = int(lengths[0])
        return latents[:, :n], gs

    @torch.no_grad()
    def synthesize(self, text: str, **kwargs) -> np.ndarray:
        latents, _ = self.generate_latents(text, **kwargs)
        return self.decode(latents)[0]

    @torch.no_grad()
    def stream(
        self,
        text: str,
        max_frames: Optional[int] = None,
        stop_threshold: float = 0.5,
        frames_per_chunk: int = 1,
        on_state=None,
        **kwargs,
    ) -> Iterator[np.ndarray]:
        """Yield audio as it is generated: one latent frame = 80 ms of audio."""
        if self.backend is None:
            raise RuntimeError("Streaming needs a codec backend")
        gs, batch = self.prepare(text, **kwargs)
        max_frames = max_frames or self.model.max_frames_for_text(batch["n_chars"][0])
        dec = self.backend.new_stream(1, max_frames + 8)
        pending: list[torch.Tensor] = []
        for t in range(max_frames):
            x, info = self.model.step(gs)
            pending.append(x[:, None])
            stop = bool(info["stop_prob"][0] > stop_threshold) and t >= 1
            if len(pending) >= frames_per_chunk or stop:
                audio, dec = self.backend.decode_step(torch.cat(pending, dim=1), dec)
                pending = []
                yield audio[0].detach().cpu().numpy()
            if on_state is not None:
                on_state(gs, info)
            if stop:
                break
        if on_state is not None:
            on_state(gs, None)

    @torch.no_grad()
    def stream_live(
        self,
        text_chunks: Iterable[str],
        voice: Optional[torch.Tensor] = None,
        variation: Union[str, float, Variation, None] = "natural",
        margin_tokens: int = 4,
        stop_threshold: float = 0.5,
        max_frames: int = 3000,
        **kwargs,
    ) -> Iterator[np.ndarray]:
        """Live mode: text arrives incrementally (e.g. from an LLM). Generation starts after the first
        chunk; more text is pulled when the attention position gets close to the end of what is known.
        Train with ``model.text.lookahead`` set for best results."""
        it = iter(text_chunks)
        text = next(it, "")
        exhausted = False
        gs, batch = self.prepare(text, voice=voice, variation=variation, **kwargs)
        dec = self.backend.new_stream(1, max_frames + 8)
        for t in range(max_frames):
            n_tok = int(batch["token_mask"].sum())
            x, info = self.model.step(gs, return_attention=True)
            att = info.get("attention")
            pos = int(att[0, 1 : 1 + n_tok].argmax()) if att is not None and n_tok > 0 else 0
            while not exhausted and pos >= n_tok - margin_tokens:
                nxt = next(it, None)
                if nxt is None:
                    exhausted = True
                    break
                text = text + nxt
                lang = gs.extra.get("language")
                batch = self.text_batch([self.normalize(text, lang)], [lang], gs.extra.get("history"))
                self.model.update_text(
                    gs, batch["tokens"], batch["token_mask"], batch["word_ids"], batch["word_mask"], batch["emphasis"],
                    word_context=batch.get("word_context"),
                )
                n_tok = int(batch["token_mask"].sum())
            audio, dec = self.backend.decode_step(x[:, None], dec)
            yield audio[0].detach().cpu().numpy()
            if exhausted and bool(info["stop_prob"][0] > stop_threshold):
                break


# ----------------------------------------------------------------------------------------------
# Never the same twice
# ----------------------------------------------------------------------------------------------

RETRY_BOOST = 0.15  # every further attempt widens the phrase and word latents by 15 % ...
MAX_BOOST = 1.6  # ... up to 1.6x


def is_fixed(var: Variation) -> bool:
    return var.utt <= 0 and var.word <= 0 and var.frame <= 0


@torch.no_grad()
def generate_novel(synth: GSDSynthesizer, text: str, renditions: RenditionMemory, attempts: int = 3, **kwargs):
    """Generate ``text`` so that it does not sound like any rendition of it that ``renditions`` remembers.

    Up to ``attempts`` generations; each further one draws new noise with the phrase and word latents
    wider (a fixed ``seed`` moves on too, otherwise it would repeat itself). The first acceptable one is
    kept (see ``RenditionMemory.pick``) and remembered. Returns (latents, state, wav, novelty)."""
    var = Variation.parse(kwargs.pop("variation", "natural"))
    seed = kwargs.pop("seed", None)
    tried = []
    for k in range(max(1, int(attempts))):
        f = min(1.0 + RETRY_BOOST * k, MAX_BOOST)
        v = replace(var, utt=var.utt * f, word=var.word * f) if k else var
        latents, gs = synth.generate_latents(text, variation=v, seed=None if seed is None else seed + k, **kwargs)
        wav = synth.decode(latents)[0]
        fp = audio_fingerprint(wav, synth.sample_rate)
        tried.append((latents, gs, wav, fp))
        if renditions.acceptable(text, fp):
            break
    latents, gs, wav, fp = tried[renditions.pick(text, [t[3] for t in tried])]
    novelty = renditions.novelty(text, fp)
    renditions.add(text, fp)
    return latents, gs, wav, novelty


# ----------------------------------------------------------------------------------------------
# Persistent conversation session
# ----------------------------------------------------------------------------------------------


class SpeechSession:
    """One conversation with persistent identity and continuously evolving state.

    - z_conv (mood/manner) is drawn once and kept;
    - the dynamic state S is carried from the end of one utterance to the start of the next;
    - every utterance (own and heard) is compressed into the speech memory;
    - ``set_state(energy=..., f0_level=...)`` steers the state (it drifts, it does not jump);
    - with ``renditions`` (a ``RenditionMemory``), a phrase never sounds like it did before: up to
      ``attempts`` generations until one is far enough from every remembered rendition of the same text
      (reading mode); ``say_stream`` cannot take back what was played, it only remembers.
      ``last_novelty``: distance of the last rendition to the closest earlier one (inf: first time).
    - the last ``discourse_window`` texts are the discourse history: a word heard there is "given"
      and is read de-accented (models trained with ``context_features``).
    """

    discourse_window = 8

    def __init__(
        self,
        synth: GSDSynthesizer,
        voice: Optional[torch.Tensor] = None,
        variation: Union[str, float, Variation, None] = "adaptive",
        continuity: bool = True,
        use_memory: bool = True,
        seed: Optional[int] = None,
        language: Optional[str] = None,
        renditions: Optional[RenditionMemory] = None,
        attempts: int = 3,
    ):
        self.synth = synth
        self.model = synth.model
        self.voice = voice
        self.language = language  # None/"auto": per utterance from the text, else the previous one
        self.variation = Variation.parse(variation)
        self.continuity = continuity
        self.use_memory = use_memory
        self.seed = seed
        self.renditions = renditions
        self.attempts = max(1, int(attempts))
        self.last_novelty: Optional[float] = None
        self.steer: dict = {}
        self.reset()

    def reset(self) -> None:
        cfg = self.model.cfg
        if self.seed is not None:
            torch.manual_seed(self.seed)
        self.z_conv = self.variation.conv * torch.randn(1, cfg.hierarchy.conv_dim, device=self.synth.device)
        self.state: Optional[torch.Tensor] = None
        self.bank = MemoryBank(cfg.memory_max_utts)
        self.history: list[str] = []
        self.last_language: Optional[str] = None

    def set_state(self, **targets: float) -> None:
        self.steer.update(targets)

    def clear_state_targets(self) -> None:
        self.steer.clear()

    def _memory(self):
        if not self.use_memory or len(self.bank) == 0:
            return None
        tokens, valid = self.bank.lists()
        return self.model.speech_memory.assemble(tokens, valid)

    def _variation_for(self, text: str) -> Variation:
        var = self.variation
        if var.adaptive:
            repeats = sum(1 for h in self.history[-8:] if h.strip().lower() == text.strip().lower())
            if repeats:  # people never say the same phrase the same way twice in a row
                var = replace(var, utt=var.utt * (1 + 0.25 * repeats), word=var.word * (1 + 0.25 * repeats))
        return var

    def _kwargs(self, text: str, language: Optional[str] = None) -> dict:
        return dict(
            language=self.synth.resolve_language(text, language or self.language, self.last_language),
            voice=self.voice,
            variation=self._variation_for(text),
            z={"conv": self.z_conv},
            state=self.state if self.continuity else None,
            steer=dict(self.steer) or None,
            memory=self._memory(),
            history=self.history[-self.discourse_window :] if self.discourse_window else None,
        )

    def _finish(self, text: str, latents: Optional[torch.Tensor], gs: GenerationState) -> None:
        self.state = gs.s.detach()
        self.history.append(text)
        self.last_language = gs.extra.get("language", self.last_language)
        if self.use_memory and latents is not None and latents.shape[1] > 0:
            self.bank.add(self.model.compress_utterance(latents, role=SELF))

    def _remembers(self, args: dict) -> bool:
        """Does this utterance go through the rendition memory? (It needs audio; fixed variation repeats
        by design.)"""
        return (self.renditions is not None and self.synth.backend is not None
                and not is_fixed(Variation.parse(args.get("variation"))))

    @torch.no_grad()
    def _render(self, text: str, kwargs: dict, need_wav: bool):
        args = self._kwargs(text, kwargs.pop("language", None))
        args.update(kwargs)
        self.last_novelty = None
        if self._remembers(args):
            latents, gs, wav, self.last_novelty = generate_novel(self.synth, text, self.renditions, self.attempts, **args)
        else:
            latents, gs = self.synth.generate_latents(text, **args)
            wav = self.synth.decode(latents)[0] if need_wav else None
        self._finish(text, latents, gs)
        return latents, wav

    def say_latents(self, text: str, **kwargs) -> torch.Tensor:
        return self._render(text, kwargs, need_wav=False)[0]

    def say(self, text: str, **kwargs) -> np.ndarray:
        return self._render(text, kwargs, need_wav=True)[1]

    @torch.no_grad()
    def say_stream(self, text: str, **kwargs) -> Iterator[np.ndarray]:
        args = self._kwargs(text, kwargs.pop("language", None))
        args.update(kwargs)
        frames: list[torch.Tensor] = []
        chunks: list[np.ndarray] = []
        final: dict = {}

        def on_state(gs, info):
            if info is not None:
                frames.append(gs.prev[:, None].clone())
            else:
                final["gs"] = gs

        for chunk in self.synth.stream(text, on_state=on_state, **args):
            chunks.append(chunk)
            yield chunk
        gs = final.get("gs")
        if gs is not None:
            lat = self.model.denormalize(torch.cat(frames, dim=1)) if frames else None
            self._finish(text, lat, gs)
        self.last_novelty = None
        if chunks and self._remembers(args):  # already played: remember it, nothing to choose
            fp = audio_fingerprint(np.concatenate([np.asarray(c).reshape(-1) for c in chunks]), self.synth.sample_rate)
            self.last_novelty = self.renditions.novelty(text, fp)
            self.renditions.add(text, fp)

    @torch.no_grad()
    def hear(self, wav: Union[np.ndarray, str, Path], sample_rate: Optional[int] = None) -> None:
        """Add the partner's utterance to the speech memory (how they spoke: energy, tempo, mood)."""
        lat = self.synth.encode_audio(wav, sample_rate)
        if self.use_memory and lat.shape[1] > 0:
            self.bank.add(self.model.compress_utterance(lat, role=PARTNER))


def benchmark(synth: GSDSynthesizer, text: str, runs: int = 3, **kwargs) -> dict:
    """First-chunk latency and real-time factor of streaming synthesis."""
    lat, rtf = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        first = None
        n_samples = 0
        for chunk in synth.stream(text, **kwargs):
            if first is None:
                first = time.perf_counter() - t0
            n_samples += len(chunk)
        total = time.perf_counter() - t0
        lat.append(first or total)
        rtf.append(total / max(n_samples / synth.sample_rate, 1e-9))
    return {"first_chunk_ms": 1000 * float(np.median(lat)), "rtf": float(np.median(rtf))}
