"""Language-agnostic runtime protocol: JSON lines over TCP.

Any language (Go, Rust, JS, C#, Swift...) can drive a GSD voice with a socket. One request per line,
responses stream back as lines:

    -> {"id": 1, "cmd": "speak", "text": "Привет!", "voice": "Nova", "variation": "natural"}
       optional: "language": "uk" | "ru" | "auto" (default: the voice's language, else from the text)
    <- {"id": 1, "audio": "<base64 PCM16 mono>", "sample_rate": 24000, "frame": 0}
    <- ... one line per 80 ms ...
    <- {"id": 1, "done": true, "frames": 23}

    -> {"id": 2, "cmd": "set_state", "voice": "Nova", "energy": 0.6, "f0_level": 0.3}
    -> {"id": 3, "cmd": "hear", "voice": "Nova", "audio": "<base64 PCM16>", "sample_rate": 16000}
    -> {"id": 4, "cmd": "reset", "voice": "Nova"}
    -> {"id": 5, "cmd": "voices"}

Voices come from a GSD script with ``voice Name {...}`` declarations (see language_bindings).
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Optional

import numpy as np

from gsd.runtime.language_bindings import Voice, parse


def pcm16_b64(wav: np.ndarray) -> str:
    pcm = (np.clip(np.asarray(wav, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def b64_pcm16(data: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), dtype="<i2").astype(np.float32) / 32767.0


class VoiceServer:
    def __init__(self, voices: dict[str, Voice]):
        self.voices = voices
        self.lock = asyncio.Lock()  # one GPU/CPU model: serialise generation

    @classmethod
    def from_script(cls, src: str) -> "VoiceServer":
        specs, _ = parse(src)
        return cls({name: Voice(spec) for name, spec in specs.items()})

    def _voice(self, req: dict) -> Voice:
        name = req.get("voice") or next(iter(self.voices))
        if name not in self.voices:
            raise KeyError(f"unknown voice '{name}'")
        return self.voices[name]

    async def handle(self, req: dict, send) -> None:
        rid = req.get("id")
        cmd = req.get("cmd")
        if cmd == "voices":
            await send({"id": rid, "voices": {n: repr(v) for n, v in self.voices.items()}})
            return
        voice = self._voice(req)
        if cmd == "speak":
            kwargs = {}
            if "variation" in req:
                kwargs["variation"] = req["variation"]
            if req.get("language"):
                kwargs["language"] = req["language"]
            async with self.lock:
                frame = 0
                sr = voice.synth.sample_rate
                for chunk in voice.session.say_stream(req["text"], **kwargs):
                    await send({"id": rid, "audio": pcm16_b64(chunk), "sample_rate": sr, "frame": frame})
                    frame += 1
                    await asyncio.sleep(0)
            await send({"id": rid, "done": True, "frames": frame})
        elif cmd == "set_state":
            targets = {k: float(v) for k, v in req.items() if k not in ("id", "cmd", "voice")}
            voice.set_state(**targets)
            await send({"id": rid, "ok": True})
        elif cmd == "hear":
            wav = b64_pcm16(req["audio"])
            async with self.lock:
                voice.session.hear(wav, int(req.get("sample_rate", voice.synth.sample_rate)))
            await send({"id": rid, "ok": True})
        elif cmd == "reset":
            voice.session.reset()
            await send({"id": rid, "ok": True})
        else:
            await send({"id": rid, "error": f"unknown command '{cmd}'"})

    async def client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        async def send(obj: dict) -> None:
            writer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            await writer.drain()

        try:
            while line := await reader.readline():
                try:
                    req = json.loads(line)
                    await self.handle(req, send)
                except Exception as exc:  # report and keep the connection
                    await send({"error": f"{type(exc).__name__}: {exc}"})
        finally:
            writer.close()

    async def serve(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        server = await asyncio.start_server(self.client, host, port)
        print(f"GSD voice server on {host}:{port} — voices: {', '.join(self.voices)}", flush=True)
        async with server:
            await server.serve_forever()


def serve(script_path: str, host: str = "127.0.0.1", port: int = 8765, preload: Optional[bool] = True) -> None:
    with open(script_path, encoding="utf-8") as f:
        srv = VoiceServer.from_script(f.read())
    if preload:
        for v in srv.voices.values():
            _ = v.session  # load model, codec and Voice DNA before the first request
    asyncio.run(srv.serve(host, port))
