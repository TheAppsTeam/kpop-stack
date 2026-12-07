"""GSD — Generative Speech Dynamics.

A speech generation architecture built around one idea: a voice is not a set of stored sounds
but a process that *produces* speech anew every time, conditioned on meaning, context, the
speaker's persistent identity (Voice DNA) and their evolving state.

Package layout (mirrors docs/01_ARCHITECTURE.md):

- ``gsd.core``          causal transformer backbone, flow-matching head, stochastic state machinery
- ``gsd.voice``         Voice DNA, prosody, coarticulation (phonetic context), breath dynamics
- ``gsd.conversation``  speech memory, full-duplex fusion, turn-taking (VAP), interruption policy
- ``gsd.codec``         streaming continuous-latent audio codec + Pocket TTS / Mimi backend
- ``gsd.text``          text normalisation and tokenisation (Russian, Ukrainian, English; stress,
                        emphasis) and the language table (detection, per-language tools)
- ``gsd.training``      datasets, alignment, losses, auxiliary models, trainer
- ``gsd.evaluation``    intelligibility / identity / variability metrics
- ``gsd.runtime``       streaming inference, voice DSL + language bindings, audio I/O, server
"""

__version__ = "0.1.0"

from gsd.config import GSDConfig, ModelConfig, load_config  # noqa: E402

__all__ = ["GSDConfig", "ModelConfig", "load_config", "__version__"]
