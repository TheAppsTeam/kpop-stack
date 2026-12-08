"""Language-level integration: the ``voice`` declaration and its runtime object.

GSD voices are declared, not configured::

    voice Nova {
        identity: persistent;          # Voice DNA stored and reused (persistent | zero_shot)
        generation: stochastic;        # stochastic | deterministic
        context: semantic + acoustic;  # what conditions speech: semantic, acoustic (speech memory)
        continuity: continuous;        # state carried across utterances (continuous | per_utterance)
        variation: adaptive;           # adaptive | natural | low | high | fixed | <number>
        articulation: contextual;      # contextual (full lookahead) | incremental (live lookahead)
        streaming: full_duplex;        # full_duplex | half_duplex | none
        dna: "voices/nova.pt";         # where the persistent identity lives
        reference: "nova_ref.wav";     # recordings to build the DNA from if the file does not exist
        model: "runs/gsd/latest.pt";
        codec: "pocket:english";       # Mimi-VAE of Pocket TTS: encodes any language
        language: auto;                # ru | uk | auto (from the letters of the text) — a ru+uk model
        history: "voices/nova.history.jsonl";  # memory of renditions: never the same twice (default:
                                       # next to dna for a persistent identity; none = off)
        novelty: 0.5;                  # how different from every earlier rendition (units of your spread)
        attempts: 3;                   # generations allowed to get there (reading mode)
    }

    Nova.speak("Привет! Я *Нова*.", output: "hello.wav");
    Nova.speak("Привіт! Я *Нова*.", language: uk);
    Nova.converse(input: microphone, output: speaker, interruption: natural, state: persistent);

Grammar (EBNF)::

    program    = { voice_decl | call } ;
    voice_decl = "voice" IDENT "{" { field } "}" ;
    field      = IDENT ":" value { "+" value } ";" ;
    call       = IDENT "." IDENT "(" [ arg { "," arg } ] ")" [ ";" ] ;
    arg        = [ IDENT ":" ] value ;
    value      = IDENT | STRING | NUMBER ;

The same object is available from Python without the DSL: ``Voice.declare("Nova", identity=...)``.
Other languages integrate through ``gsd.runtime.server`` (JSON lines over TCP).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

# ----------------------------------------------------------------------------------------------
# Declarations
# ----------------------------------------------------------------------------------------------

ALLOWED = {
    "identity": {"persistent", "zero_shot", "ephemeral"},
    "generation": {"stochastic", "deterministic"},
    "context": {"semantic", "acoustic", "none"},
    "continuity": {"continuous", "per_utterance"},
    "variation": {"adaptive", "natural", "low", "high", "fixed"},
    "articulation": {"contextual", "incremental"},
    "streaming": {"full_duplex", "half_duplex", "none"},
}
FREE_FIELDS = {"dna", "reference", "model", "codec", "language", "device", "seed", "guidance", "flow_steps",
               "history", "novelty", "attempts"}


@dataclass
class VoiceSpec:
    name: str
    identity: str = "persistent"
    generation: str = "stochastic"
    context: tuple = ("semantic", "acoustic")
    continuity: str = "continuous"
    variation: Union[str, float] = "adaptive"
    articulation: str = "contextual"
    streaming: str = "half_duplex"
    dna: Optional[str] = None
    reference: tuple = ()
    model: Optional[str] = None
    codec: Optional[str] = None
    language: Optional[str] = None
    device: str = "cpu"
    seed: Optional[int] = None
    guidance: float = 1.0
    flow_steps: Optional[int] = None
    history: Optional[str] = None
    novelty: float = 0.5
    attempts: int = 3

    def validate(self) -> "VoiceSpec":
        if isinstance(self.novelty, bool) or not isinstance(self.novelty, (int, float)) or self.novelty < 0:
            raise ValueError(f"voice {self.name}: 'novelty: {self.novelty}' must be a number >= 0")
        if isinstance(self.attempts, bool) or not isinstance(self.attempts, int) or self.attempts < 1:
            raise ValueError(f"voice {self.name}: 'attempts: {self.attempts}' must be a whole number >= 1")
        if self.language is not None and not re.fullmatch(r"auto|[a-z]{2,3}", str(self.language)):
            raise ValueError(f"voice {self.name}: 'language: {self.language}' must be 'auto' or a code like ru, uk")
        for key, allowed in ALLOWED.items():
            value = getattr(self, key)
            values = value if isinstance(value, tuple) else (value,)
            for v in values:
                if key == "variation" and isinstance(v, (int, float)):
                    continue
                if v not in allowed:
                    raise ValueError(f"voice {self.name}: '{key}: {v}' is not one of {sorted(allowed)}")
        if self.identity == "persistent" and not (self.dna or self.reference):
            raise ValueError(f"voice {self.name}: persistent identity needs 'dna' and/or 'reference'")
        return self

    @property
    def effective_variation(self) -> Union[str, float]:
        return "fixed" if self.generation == "deterministic" else self.variation

    @property
    def history_path(self) -> Optional[str]:
        """Where the memory of renditions lives: ``history``, or next to ``dna`` for a persistent identity;
        None when switched off (``history: none``)."""
        if self.history is not None:
            return None if str(self.history).lower() in ("none", "off") else str(self.history)
        if self.identity == "persistent" and self.dna:
            from gsd.voice.novelty import history_path_for

            return str(history_path_for(self.dna))
        return None


@dataclass
class Call:
    target: str
    method: str
    args: list = field(default_factory=list)
    kwargs: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------------------------------

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<comment>(?:\#|//)[^\n]*)
      | (?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
      | (?P<number>-?\d+(?:\.\d+)?)
      | (?P<ident>[A-Za-z_Ѐ-ӿ][\wЀ-ӿ]*)
      | (?P<op>[{}();:,.+])
    )""",
    re.VERBOSE,
)


_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(1)), s)


def tokenize(src: str) -> list[tuple[str, Any, int]]:
    out, pos, line = [], 0, 1
    src = src.rstrip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            raise SyntaxError(f"line {line}: unexpected character {src[pos]!r}")
        line += src[pos : m.end()].count("\n")
        pos = m.end()
        kind = m.lastgroup
        if kind == "comment":
            continue
        text = m.group(kind)
        if kind == "string":
            out.append(("value", _unescape(text[1:-1]), line))
        elif kind == "number":
            out.append(("value", float(text) if "." in text else int(text), line))
        elif kind == "ident":
            out.append(("ident", text, line))
        else:
            out.append(("op", text, line))
    return out


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self, offset: int = 0):
        j = self.i + offset
        return self.t[j] if j < len(self.t) else ("eof", None, -1)

    def take(self, kind: Optional[str] = None, value: Any = None):
        tok = self.peek()
        if (kind and tok[0] != kind) or (value is not None and tok[1] != value):
            want = value if value is not None else kind
            raise SyntaxError(f"line {tok[2]}: expected {want!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def value(self):
        tok = self.peek()
        if tok[0] in ("value", "ident"):
            self.i += 1
            return tok[1]
        raise SyntaxError(f"line {tok[2]}: expected a value, got {tok[1]!r}")

    def program(self):
        voices, calls = {}, []
        while self.peek()[0] != "eof":
            tok = self.peek()
            if tok[0] == "ident" and tok[1] == "voice":
                spec = self.voice_decl()
                voices[spec.name] = spec
            elif tok[0] == "ident" and self.peek(1)[1] == ".":
                calls.append(self.call())
            else:
                raise SyntaxError(f"line {tok[2]}: expected 'voice' or a call, got {tok[1]!r}")
        return voices, calls

    def voice_decl(self) -> VoiceSpec:
        self.take("ident", "voice")
        name = self.take("ident")[1]
        self.take("op", "{")
        values: dict = {}
        while self.peek()[1] != "}":
            key_tok = self.take("ident")
            key = key_tok[1]
            self.take("op", ":")
            items = [self.value()]
            while self.peek()[1] == "+":
                self.take("op", "+")
                items.append(self.value())
            self.take("op", ";")
            if key not in ALLOWED and key not in FREE_FIELDS:
                raise SyntaxError(f"line {key_tok[2]}: unknown voice field '{key}'")
            values[key] = items
        self.take("op", "}")
        return spec_from_fields(name, values)

    def call(self) -> Call:
        target = self.take("ident")[1]
        self.take("op", ".")
        method = self.take("ident")[1]
        self.take("op", "(")
        args, kwargs = [], {}
        while self.peek()[1] != ")":
            if self.peek()[0] == "ident" and self.peek(1)[1] == ":":
                key = self.take("ident")[1]
                self.take("op", ":")
                kwargs[key] = self.value()
            else:
                args.append(self.value())
            if self.peek()[1] == ",":
                self.take("op", ",")
        self.take("op", ")")
        if self.peek()[1] == ";":
            self.take("op", ";")
        return Call(target, method, args, kwargs)


def spec_from_fields(name: str, values: dict) -> VoiceSpec:
    kw: dict = {}
    for key, items in values.items():
        if key == "context":
            kw[key] = tuple(str(v) for v in items)
        elif key == "reference":
            kw[key] = tuple(str(v) for v in items)
        elif len(items) != 1:
            raise SyntaxError(f"voice {name}: field '{key}' takes one value")
        else:
            kw[key] = items[0]
    return VoiceSpec(name=name, **kw).validate()


def parse(src: str):
    """Parse a GSD script. Returns ({name: VoiceSpec}, [Call])."""
    return _Parser(tokenize(src)).program()


# ----------------------------------------------------------------------------------------------
# Runtime object
# ----------------------------------------------------------------------------------------------


class Voice:
    """A declared voice bound to a model: ``speak``, ``listen``, ``converse``."""

    def __init__(self, spec: VoiceSpec, synth=None):
        self.spec = spec
        self._synth = synth
        self._session = None
        self._dna = None

    # -- construction ---------------------------------------------------------------------------
    @classmethod
    def declare(cls, name: str, **fields_) -> "Voice":
        fields_ = {k: (tuple(v) if isinstance(v, list) else v) for k, v in fields_.items()}
        return cls(VoiceSpec(name=name, **fields_).validate())

    @classmethod
    def from_script(cls, src: str, name: Optional[str] = None) -> "Voice":
        voices, _ = parse(src)
        if not voices:
            raise ValueError("No voice declared")
        spec = voices[name] if name else next(iter(voices.values()))
        return cls(spec)

    # -- lazy resources -------------------------------------------------------------------------
    @property
    def synth(self):
        if self._synth is None:
            from gsd.runtime.inference import GSDSynthesizer

            if not self.spec.model:
                raise ValueError(f"voice {self.spec.name}: 'model' is not set")
            self._synth = GSDSynthesizer.from_checkpoint(self.spec.model, codec=self.spec.codec, device=self.spec.device)
        return self._synth

    @property
    def dna(self):
        if self._dna is None and self.spec.identity != "ephemeral":
            from gsd.runtime.inference import GSDSynthesizer

            if self.spec.dna and Path(self.spec.dna).exists():
                self._dna = GSDSynthesizer.load_voice(self.spec.dna)
            elif self.spec.reference:
                self._dna = self.synth.voice_from_audio(list(self.spec.reference))
                if self.spec.identity == "persistent" and self.spec.dna:
                    GSDSynthesizer.save_voice(self.spec.dna, self._dna, name=self.spec.name)
        return self._dna

    @property
    def session(self):
        if self._session is None:
            from gsd.runtime.inference import SpeechSession
            from gsd.voice.novelty import RenditionMemory

            path = self.spec.history_path
            self._session = SpeechSession(
                self.synth,
                self.dna,
                variation=self.spec.effective_variation,
                continuity=self.spec.continuity == "continuous",
                use_memory="acoustic" in self.spec.context,
                seed=self.spec.seed,
                language=self.spec.language,
                renditions=RenditionMemory(path, min_distance=float(self.spec.novelty)) if path else None,
                attempts=self.spec.attempts,
            )
        return self._session

    def _gen_kwargs(self) -> dict:
        kw: dict = {"guidance": float(self.spec.guidance)}
        if self.spec.flow_steps:
            kw["flow_steps"] = int(self.spec.flow_steps)
        if self.spec.articulation == "incremental":
            kw["lookahead"] = None if self.synth.model.cfg.text.lookahead is None else self.synth.model.cfg.text.lookahead
        return kw

    # -- verbs ------------------------------------------------------------------------------------
    def speak(self, text: str, output: Optional[str] = None, state: str = "persistent", **kwargs):
        """Say ``text``. output: a .wav path, "speaker", or None (return the waveform)."""
        if state != "persistent":
            self.session.reset()
        kw = self._gen_kwargs()
        kw.update(kwargs)
        if output == "speaker":
            from gsd.runtime.audio_io import SpeakerSink

            sink = SpeakerSink(self.synth.sample_rate)
            for chunk in self.session.say_stream(text, **kw):
                sink.write(chunk)
            sink.close()
            return None
        wav = self.session.say(text, **kw)
        if output:
            from gsd.audio import save_audio

            save_audio(output, wav, self.synth.sample_rate)
        return wav

    def listen(self, input: Union[str, Any] = "microphone", seconds: float = 5.0, transcribe=None) -> Optional[str]:
        """Hear the partner: the utterance goes to the speech memory (and to ``transcribe`` if given)."""
        from gsd.runtime.audio_io import open_source

        src = open_source(input, self.synth.sample_rate)
        n = int(seconds * self.synth.sample_rate)
        wav = src.read(n)
        src.close()
        self.session.hear(wav, self.synth.sample_rate)
        return transcribe(wav, self.synth.sample_rate) if transcribe else None

    def converse(
        self,
        input: Union[str, Any] = "microphone",
        output: Union[str, Any] = "speaker",
        interruption: str = "natural",
        state: str = "persistent",
        respond=None,
        transcribe=None,
        max_seconds: Optional[float] = None,
    ):
        """Live conversation loop (see ``gsd.runtime.duplex``). ``respond(text) -> reply text`` is the
        dialogue brain (an LLM); ``transcribe(wav, sr) -> text`` is the ASR."""
        from gsd.runtime.duplex import DuplexConversation

        if state != "persistent":
            self.session.reset()
        conv = DuplexConversation(
            self.session,
            input=input,
            output=output,
            interruption=interruption,
            respond=respond,
            transcribe=transcribe,
            full_duplex=self.spec.streaming == "full_duplex",
        )
        return conv.run(max_seconds=max_seconds)

    def set_state(self, **targets: float) -> None:
        self.session.set_state(**targets)

    def __repr__(self) -> str:
        return f"Voice({self.spec.name}, identity={self.spec.identity}, variation={self.spec.variation})"


def run_script(src: str, hooks: Optional[dict] = None) -> dict:
    """Execute a GSD script: declare voices, then run the calls in order. Returns the Voice objects.

    ``hooks`` may provide callables referenced by name in calls (e.g. respond: my_llm)."""
    hooks = hooks or {}
    voices_spec, calls = parse(src)
    voices = {name: Voice(spec) for name, spec in voices_spec.items()}
    for call in calls:
        if call.target not in voices:
            raise NameError(f"Unknown voice '{call.target}'")
        voice = voices[call.target]
        fn = getattr(voice, call.method, None)
        if fn is None or call.method.startswith("_"):
            raise AttributeError(f"voice has no method '{call.method}'")
        kwargs = {k: hooks.get(v, v) if isinstance(v, str) else v for k, v in call.kwargs.items()}
        fn(*call.args, **kwargs)
    return voices
