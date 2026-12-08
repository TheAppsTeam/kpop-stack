# GSD — Generative Speech Dynamics

> PenGPT: не хранить буквы — обучиться писать.
> **GSD: не хранить звучание слов — обучиться говорить.**

GSD — генератор речи, который каждые 80 мс порождает непрерывный латентный кадр аудио (Mimi-VAE, 24 кГц). Кадр зависит от текста, контекста разговора, постоянной идентичности голоса (**Voice DNA**) и **состояния говорящего**, которое непрерывно меняется. Голос всегда тот же, а исполнение каждый раз своё: случайность заложена на четырёх уровнях — разговор, фраза, слово, кадр. Все уровни непрерывные, без меню из тегов, поэтому вариантов бесконечно много. Память исполнений проверяет на слух, что фраза не звучит так же, как раньше, даже через неделю ([01_ARCHITECTURE](docs/01_ARCHITECTURE.md), раздел 12).

Разброс крутится вокруг того, что требует смысл: новое слово выделяется, повторное звучит тише, вопрос «где?» и вопрос «да/нет» поднимают разные слова (раздел 13). Числа, даты и сокращения читаются словами с правильным падежом («до пяти книг», «о десятій тридцять»), ударения сверяются со списком омографов и вашим словарём ([03_DATA](docs/03_DATA.md), раздел 6).

Языки: **русский и украинский** — одна модель, один голос на обоих языках. Английский — для вспомогательных данных.

Проект для личного использования. Лицензии данных и моделей — в [docs/03_DATA](docs/03_DATA.md) и [docs/04_MODELS](docs/04_MODELS.md); пункты с ⚠️ проверьте сами.

## Быстрый старт (CPU, без данных)

```bash
cd gsd
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

python -m pytest -q                                                        # все тесты, CPU
python scripts/train.py --config configs/tiny.yaml --synthetic            # смоук-тест: loss падает
python scripts/train.py --config configs/tiny.yaml --synthetic "model.languages=[ru,uk]" \
    train.run_dir=runs/tiny_ru_uk                                          # то же, двуязычная модель
```

Дополнительные зависимости по задачам:

| Extra | Что даёт |
|---|---|
| `data` | скачивание корпусов, parquet, CTC-выравнивание (transformers) |
| `pocket` | латенты Mimi и Track A (Kyutai Pocket TTS) |
| `ru` | ударения RUAccent, ASR GigaAM (из репозитория: на PyPI старая версия) |
| `uk` | ударения ukrainian-word-stress (при первом запуске качает модели Stanza ~0.5 ГБ), числа словами |
| `eval` | Whisper и CTC-распознаватели для WER |
| `live` | микрофон и динамик: запись голоса, живой разговор |
| `artic` | артикуляторные цели SPARC |

```bash
pip install -e ".[data,pocket,ru,uk,eval,live]"
```

## Путь к своему голосу

| Шаг | Что делать | Документ |
|---|---|---|
| 1. Данные | скачать корпус, манифест (числа → слова), отчёт по ударениям, выравнивание, латенты и признаки | [03_DATA](docs/03_DATA.md) |
| 2. Track A | русский Pocket TTS по рецепту Kyutai — baseline и проверка данных | [02_ROADMAP](docs/02_ROADMAP.md), фаза 1 |
| 3. Ядро GSD | `configs/small.yaml`, затем Semantic и Speaker losses | [05_TRAINING](docs/05_TRAINING.md) |
| 4. Украинский | дообучение `configs/small_ru_uk.yaml` от русской модели | [03_DATA](docs/03_DATA.md), раздел 8 |
| 5. Свой голос | записать 3–10 ч по протоколу, дообучить, сохранить Voice DNA | [08_RECORDING_PROTOCOL](docs/08_RECORDING_PROTOCOL.md) |
| 6. Длинная форма, Live, Duplex | сессии, дыхание, диалоги, сервер | [02_ROADMAP](docs/02_ROADMAP.md), фазы 4–6 |

Каждый шаг заканчивается проверкой по метрикам: [06_EVALUATION](docs/06_EVALUATION.md).

Сжатый конвейер (русский корпус; train и valid готовятся одинаково):

```bash
python scripts/data_registry.py list                        # каталог данных; --language uk — украинские
python scripts/data_registry.py download balalaika --out data/raw/balalaika
python scripts/prepare_manifest.py --format parquet --input data/raw/balalaika \
    --text-column <колонка текста> --speaker-column <колонка диктора> --stress auto --out data/ru
python scripts/align.py data/ru/train.jsonl data/ru/train_aligned.jsonl --device cuda
python scripts/extract_features.py data/ru/train_aligned.jsonl --out data/ru/gsd --name train --codec pocket:english --device cuda
python scripts/train.py --config configs/small.yaml
python scripts/synthesize.py --checkpoint runs/gsd_small_ru/latest.pt --codec pocket:english \
    --reference ref.wav --text "Привет! Сегодня я говорю чуть иначе, чем вчера." --renditions 3 --out out \
    --history voices/me.history.jsonl     # каждое исполнение не похоже на прежние, и между запусками тоже
```

Колонки parquet, форматы других наборов и украинский конвейер — в [03_DATA](docs/03_DATA.md).

## Голос как объявление

```
voice Nova {
    identity: persistent;  generation: stochastic;  context: semantic + acoustic;
    continuity: continuous;  variation: adaptive;  articulation: contextual;  streaming: full_duplex;
    dna: "voices/nova.pt";  model: "runs/gsd_small_ru_uk/latest.pt";  codec: "pocket:english";
    language: auto;  novelty: 0.5;     # память исполнений: voices/nova.history.jsonl
}
Nova.speak("Привет! Я *Нова*.", output: "out/hello.wav");
Nova.speak("Привіт! Я *Нова*.", output: "out/hello_uk.wav");
```

```bash
python scripts/run_voice.py examples/nova.gsd                 # выполнить скрипт
python scripts/serve.py examples/nova.gsd --port 8765         # JSON-строки по TCP для любых языков
```

DSL, Python API и протокол сервера — [07_LANGUAGE_INTEGRATION](docs/07_LANGUAGE_INTEGRATION.md).

## Документация

| | |
|---|---|
| [01_ARCHITECTURE](docs/01_ARCHITECTURE.md) | идея, математика, семь компонентов → модули, языки, неповторяемость, смысловые признаки |
| [02_ROADMAP](docs/02_ROADMAP.md) | фазы с критериями выхода, железо, развилки |
| [03_DATA](docs/03_DATA.md) | корпуса, лицензии, форматы, конвейер подготовки, числа и ударения, украинский |
| [04_MODELS](docs/04_MODELS.md) | опорные модели, каталог, вспомогательные модели по языкам |
| [05_TRAINING](docs/05_TRAINING.md) | команды, семь функций потерь, расписание, второй язык |
| [06_EVALUATION](docs/06_EVALUATION.md) | метрики «правильно ли» и «живо ли», цели, слуховые тесты |
| [07_LANGUAGE_INTEGRATION](docs/07_LANGUAGE_INTEGRATION.md) | DSL `voice … {}`, Python, сервер JSON-строк |
| [08_RECORDING_PROTOCOL](docs/08_RECORDING_PROTOCOL.md) | как записать свой голос на двух языках |

## Структура

```
gsd/
  gsd/            пакет: core, voice, conversation, codec, text, training, evaluation, runtime, model.py
  configs/        tiny (CPU-тест), small (95M), small_ru_uk, base (237M), live, duplex, codec
  scripts/        данные, выравнивание, признаки, обучение, синтез, оценка, запись голоса, сервер
  prompts/        тексты для записи (ru, uk, en) и матрица манер
  examples/       nova.gsd
  docs/           01–08
  tests/          pytest, всё на CPU
```

## Состояние

- Проверено на CPU: все тесты; обучение на синтетических данных (`tiny`, в том числе двуязычное) с сохранением, загрузкой и синтезом; потоковая генерация совпадает с параллельной.
- Не проверено здесь: обучение на реальных корпусах и GPU, загрузка весов с Hugging Face (Mimi, ASR, выравниватели). Их API взяты из документации и карточек, поэтому первые запуски — с маленьким `--limit`.
