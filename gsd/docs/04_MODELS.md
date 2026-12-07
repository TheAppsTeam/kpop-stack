# 04. Модели: на чём стоит GSD

GSD не дообучает чужую модель целиком. Из шести опорных моделей замысла он берёт **идеи**, а **веса** использует только у кодека (Mimi из Pocket TTS) и у вспомогательных моделей: ASR, выравнивание, ударения.

## 1. Шесть опорных моделей замысла

| Модель | Что взято | Где в GSD | Веса нужны? |
|---|---|---|---|
| **Pocket TTS** (Kyutai), [код](https://github.com/kyutai-labs/pocket-tts), [CALM](https://arxiv.org/abs/2509.06926) | Каузальный трансформер + flow-голова на непрерывных латентах Mimi-VAE (32 × 12.5 Гц, 24 кГц). CFG, EOS-голова, нормализация латентов, клонирование голоса по эталону, потоковое декодирование | `core/flow_matching.py`, `core/transformer.py`, `codec/backends.py::PocketTTSBackend`. Track A — их рецепт целиком | Да: Mimi как кодек (`pip install pocket-tts`) |
| **Moshi** (Kyutai), [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) | Два аудиопотока одновременно (свой и собеседника), речь без смены режимов «слушаю/говорю», кодек Mimi | `conversation/full_duplex.py::DuplexFusion` (канал партнёра — вход каждого кадра), `runtime/duplex.py` | Нет |
| **Sesame CSM**, [код](https://github.com/SesameAILabs/csm) | Речь, обусловленная историей диалога: не только текстом прошлых реплик, но и их *звучанием* | `conversation/speech_memory.py` (реплики сжимаются в токены памяти с ролью говорящего) | Нет |
| **StyleTTS 2**, [arXiv:2306.07691](https://arxiv.org/abs/2306.07691) | Стиль как случайная латентная переменная, которую сэмплируют, а не копируют с эталона | `core/stochastic_state.py::HierarchicalLatents` (уровни $z_{conv}$, $z_{utt}$) | Нет |
| **VITS**, [arXiv:2106.06103](https://arxiv.org/abs/2106.06103) | CVAE с выученным приором; стохастические длительности — одна фраза с разным ритмом | пословные латенты $z_{word}$ (длительность, ударение, вариант) с приором по контексту | Нет |
| **Articulatory DDSP**, [arXiv:2409.02451](https://arxiv.org/abs/2409.02451) + **SPARC**, [arXiv:2406.12998](https://arxiv.org/abs/2406.12998) | Речь как *движения* артикуляторов (12 EMA-координат + F0 + громкость), а не как звуки | `model.artic_head` + `extract_features.py --artic sparc` — вспомогательная цель Coarticulation Engine | SPARC — только для разметки данных, опционально |

## 2. Каталог (генерируется: `python scripts/model_registry.py list --markdown`)

| Модель | Роль | Лицензия | Ссылки |
|---|---|---|---|
| Kyutai Pocket TTS (~100M, CPU, 6 языков без русского) | codec + baseline: Mimi-VAE латенты (32 × 12.5 Гц, 24 кГц), Track A — дообучение на русский | код MIT; веса — CC BY 4.0 по зеркалам на HF (проверить карточку); голоса — по своим карточкам ⚠️ | [1](https://github.com/kyutai-labs/pocket-tts), [2](https://huggingface.co/kyutai/pocket-tts), [3](https://arxiv.org/abs/2509.06926) |
| Kyutai Moshi + Mimi | reference: full-duplex (два аудиопотока + inner monologue), кодек Mimi | проверить (у кода и весов разные лицензии) ⚠️ | [1](https://github.com/kyutai-labs/moshi), [2](https://arxiv.org/abs/2410.00037) |
| Sesame CSM | reference: речь, обусловленная историей диалога | проверить ⚠️ | [1](https://github.com/SesameAILabs/csm) |
| StyleTTS 2 | reference: стиль как латент, диффузия стиля | проверить (код) ⚠️ | [1](https://github.com/yl4579/StyleTTS2), [2](https://arxiv.org/abs/2306.07691) |
| VITS | reference: VAE + normalizing flow + стохастические длительности | проверить (код) ⚠️ | [1](https://github.com/jaywalnut310/vits), [2](https://arxiv.org/abs/2106.06103) |
| SPARC (Speech Articulatory Coding) | artic: EMA + F0 + громкость из речи — цели Coarticulation Engine | проверить в репозитории ⚠️ | [1](https://github.com/Berkeley-Speech-Group/Speech-Articulatory-Coding), [2](https://arxiv.org/abs/2406.12998), [3](https://pypi.org/project/speech-articulatory-coding/) |
| Articulatory DDSP vocoder | reference: синтез из EMA+F0+громкости (0.4M параметров) | проверить ⚠️ | [1](https://arxiv.org/abs/2409.02451) |
| GigaAM v3 (Sber) | asr: русский ASR для WER/CER и расшифровки своих записей | MIT (по карточке HF) | [1](https://huggingface.co/ai-sage/GigaAM-v3), [2](https://github.com/salute-developers/GigaAM) |
| T-one (T-Bank) | asr: потоковый русский ASR — `listen()` в Live-режиме | Apache 2.0 | [1](https://huggingface.co/t-tech/T-one), [2](https://github.com/voicekit-team/T-one) |
| wav2vec2-large-xlsr-53-russian | align: CTC-выравнивание слов (`scripts/align.py`) | проверить карточку ⚠️ | [1](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-russian) |
| RUAccent | text: ударения (`+`) и снятие омографии | не подтверждена — проверить LICENSE ⚠️ | [1](https://github.com/Den4ikAI/ruaccent), [2](https://aclanthology.org/2025.coling-main.444) |
| Voice Activity Projection | reference/teacher: предсказание смены реплик | проверить ⚠️ | [1](https://github.com/ErikEkstedt/VoiceActivityProjection), [2](https://arxiv.org/abs/2401.04868) |
| Qwen3-Omni-30B-A3B-Instruct | thinker: «мозг» Live-режима (понимание и ответ, включая русскую речь) | Apache 2.0 | [1](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct), [2](https://github.com/QwenLM/Qwen3-Omni), [3](https://arxiv.org/abs/2509.17765) |
| Chatterbox Multilingual (Resemble AI, 0.5B) | baseline + синтетические собеседники для диалоговых данных (есть русский) | MIT (по карточке HF) | [1](https://huggingface.co/ResembleAI/chatterbox) |
| ESpeech-TTS-1 (F5-TTS, русский) | baseline: русский TTS | Apache 2.0 (по карточке) | [1](https://huggingface.co/ESpeech/ESpeech-TTS-1_SFT-256K) |
| F5-TTS-Russian | baseline: русский TTS | CC BY-NC-SA 4.0 | [1](https://huggingface.co/hotstone228/F5-TTS-Russian) |
| Microsoft VibeVoice | reference: непрерывные токенайзеры 7.5 Гц + next-token diffusion | TTS-код удалён из официального репозитория (ASR и Realtime-0.5B остаются) | [1](https://github.com/microsoft/VibeVoice) |

Скачать то, что лежит на Hugging Face: `python scripts/model_registry.py download <имя> --out models/`.

## 3. Собственные вспомогательные модели (обучаются здесь)

Обе модели работают **в латентном домене**: на латентах Mimi, без декодирования в аудио. Поэтому их градиенты дёшево проходят в GSD через одношаговую оценку flow-головы.

| Модель | Команда | Зачем |
|---|---|---|
| `LatentRecognizer` (CTC по символам) | `train.py --task latent_asr` | Semantic loss (разборчивость) и метрика `latent_cer` |
| `LatentSpeakerEncoder` (AAM-softmax) | `train.py --task latent_spk` | Speaker Identity loss и метрика `speaker_sim` |
| Свой потоковый VAE-кодек | `train.py --task codec` | запасной кодек, если Mimi не устроит |

## 4. Full-Duplex: состояние области (на конец 2026)

Открытые модели 2026 года в основном строятся **поверх Moshi**, а не заменяют его:

- **PersonaPlex** (NVIDIA) — расширение Moshi: управление диалогом текстовым промптом и клонирование голоса. NVIDIA Open Model License, доступ по заявке.
- **LLM-jp-Moshi** — японская адаптация Moshi (NII, Apache 2.0). Пример того, как переносить Moshi на новый язык.
- **Haru-4B** — full-duplex модель (higurashi, Apache 2.0). Архитектуру не проверял.
- **SteerDuplex** — Moshi, дообученный на естественных и синтетических диалогах; управляемость. [arXiv:2609.12623](https://arxiv.org/abs/2609.12623).
- **Human-1** — адаптация Moshi к хинди на 26 000 ч реальных разговоров с раздельными каналами. Ориентир, сколько двухканальных данных нужно для «родного» full duplex. [arXiv:2604.23295](https://arxiv.org/abs/2604.23295).
- **An LLM Is All You Need** — адаптация замороженной LLM к пословному full-duplex диалогу при малом объёме данных, схема thinker–talker. Ближе всего к роли GSD как «talker» при внешнем «мозге». [arXiv:2611.14774](https://arxiv.org/abs/2611.14774).
- Сводный список: [Awesome-Full-Duplex-SDM](https://github.com/Ruiqi-Yan/Awesome-Full-Duplex-SDM).

Вывод для GSD: русских двухканальных данных мало. Поэтому фаза 5 опирается на три вещи:

1. явную политику поверх предсказаний VAP — работает уже с VAD;
2. Expresso и свои диалоги для обучения VAP-головы;
3. внешнюю LLM как «мозг».

«Родной» full duplex, где решения о реплике принимает сама модель, приходит по мере накопления диалогов.

## 5. Что не используем и почему

- **Готовые русские TTS как основу** (ESpeech, F5-TTS-Russian). Это другая архитектура (не потоковая AR по кадру) и другие лицензии. Они остаются как baseline для сравнения.
- **VibeVoice TTS** — код синтеза убран из официального репозитория.
- **Emilia** — в ней нет русского. Только для опционального многоязычного претрейна.
