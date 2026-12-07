#!/usr/bin/env python
"""Voice server for other programs and languages (JSON lines over TCP; protocol in docs/07).

    python scripts/serve.py examples/nova.gsd --port 8765

Requests (one JSON object per line): {"id": 1, "cmd": "speak", "voice": "Nova", "text": "...", "variation": "natural"}
-> audio chunks {"id": 1, "audio": <base64 PCM16 mono>, "sample_rate": 24000, "frame": 0} ... {"id": 1, "done": true};
other commands: "set_state", "hear", "reset", "voices".
"""

from __future__ import annotations

import argparse
import sys

from _common import ROOT  # noqa: F401

from gsd.runtime.server import serve


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help=".gsd file with voice declarations")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lazy", action="store_true", help="load models on the first request")
    args = ap.parse_args(argv)
    serve(args.script, args.host, args.port, preload=not args.lazy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
