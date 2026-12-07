# 03. Данные

## 1. Принцип по лицензиям

Пиратские материалы проект не использует, и в скрипты они не заложены. Необходимости в них нет: для личного некоммерческого проекта законно открыты наборы с лицензиями NC («только некоммерческое»). Среди них:

- Balalaika — CC BY-NC-ND;
- RUSLAN — CC BY-NC-SA;
- Expresso — CC BY-NC;
- OpenSTT — некоммерческая с атрибуцией.

Этого хватает на все фазы плана.

Практические правила:

- **NC** — можно обучать и пользоваться самому. Продавать модель или сервис нельзя.
- **ND** (Balalaika) — не распространять сами данные и их производные. Обученные веса держите у себя: публикация весов, обученных на ND/NC-данных, — серая зона, решайте её отдельно.
- **SA** — если когда-нибудь будете распространять производное, то под той же лицензией.
- **Свои записи** — ваши. Голос собеседника в диалогах — только с его согласия.
- Ставить записи на HF-датасетах — это заявления загрузчиков, а не аудит прав. Пометка ⚠️ в таблице означает «прочитать карточку и лицензию до загрузки».

## 2. Каталог

Таблица генерируется из кода: `python scripts/data_registry.py list --markdown`. Подробности по одному набору: `python scripts/data_registry.py info <имя>`.

| Датасет | Язык | Объём | Лицензия | Роль | Ссылки |
|---|---|---|---|---|---|
| Balalaika | ru | >2000 ч студийной речи; подмножества 100/500/1000 ч | CC BY-NC-ND 4.0 (актуальная карточка; старая ревизия 1000H — CC BY-NC-SA 4.0) | Основной русский TTS-корпус (Track A и B): пунктуация и ударения в разметке | [1](https://huggingface.co/datasets/lab260/Balalaika), [2](https://arxiv.org/abs/2507.13563) |
| Balalaika-Longform | ru | длинные непрерывные записи (объём не проверен) | проверить на карточке ⚠️ | Длинная форма: дыхание, контекст между фразами, Speech Memory, continuity | [1](https://arxiv.org/abs/2610.00658) |
| Golos (SberDevices) | ru | ≈1240 ч (crowd + farfield) | лицензия Sber: исследования и коммерция с атрибуцией и условиями — прочитать PDF в репозитории ⚠️ | Разнообразие голосов и микрофонов: латентные ASR/спикер-модели, претрейн после фильтрации | [1](https://github.com/sberdevices/golos), [2](https://huggingface.co/datasets/SberDevices/Golos) |
| Dusha | ru | ≈350 ч, >300 тыс. записей; эмоции: радость, грусть, злость, нейтраль | открытая лицензия (в папке license репозитория golos) — проверить текст ⚠️ | Эмоциональная вариативность; метки эмоций как наблюдаемые цели для состояния S_t | [1](https://github.com/sberdevices/golos), [2](https://arxiv.org/abs/2212.12266) |
| RUSLAN | ru | 31+ ч, один диктор (мужской голос) | CC BY-NC-SA 4.0 (по статье) | Однодикторный корпус: отладка конвейера, baseline, длинное чтение | [1](https://arxiv.org/abs/1906.11645) |
| Russian Open Speech To Text (OpenSTT) | ru | ≈20 000 ч, ≈16 млн фраз (много доменов, шум) | некоммерческое использование с атрибуцией | Большой шумный ASR-корпус: латентный распознаватель и спикер-энкодер; TTS — только после чистки | [1](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-open-speech-text), [2](https://github.com/snakers4/open_stt) |
| Mozilla Common Voice (ru) | ru | зависит от версии; много дикторов, короткие фразы | CC0; с октября 2025 загрузка только через Mozilla Data Collective (аккаунт + условия) | Много голосов: Voice DNA, спикер-энкодер, проверка zero-shot | [1](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0), [2](https://discourse.mozilla.org/t/common-voice-dataset-segments-now-available-on-mdc/149060) |
| YODAS2 (русская часть) | ru | длинные записи 24 кГц; объём ru не проверен | CC BY 3.0 (только видео YouTube с CC-лицензией) | Спонтанная и диалоговая просодия, длинная форма; субтитры частично автоматические | [1](https://huggingface.co/datasets/espnet/yodas2), [2](https://arxiv.org/abs/2406.00899) |
| Emilia / Emilia-YODAS | en, zh, de, fr, ja, ko (русского нет) | 101k ч + 114k ч | Emilia: CC BY-NC 4.0; Emilia-YODAS: CC BY 4.0; доступ по заявке | Только многоязычный претрейн (опционально) | [1](https://huggingface.co/datasets/amphion/Emilia-Dataset), [2](https://arxiv.org/abs/2501.15907) |
| Expresso | en | ≈47 ч, 4 диктора: чтение (8 стилей) + импровизированные диалоги (26 стилей, стерео) | CC BY-NC 4.0 | Full-Duplex: двухканальные диалоги — VAP, перебивания, backchannel; стили | [1](https://speechbot.github.io/expresso), [2](https://arxiv.org/abs/2308.05725), [3](https://huggingface.co/datasets/ylacombe/expresso) |
| HiFiTTS-2 (данные Pocket TTS) | en | LibriVox 44.1 кГц; Pocket TTS берёт 200–2000 ч | проверить на карточке ⚠️ | Только для воспроизведения рецепта Pocket TTS на английском | [1](https://github.com/kyutai-labs/pocket-tts/tree/main/training) |
| Собственные записи | ru | цель 3–10 ч (минимум 1 ч) | ваши данные | Voice DNA, повторы одного текста (распределение вариативности), дыхание, стили | [08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md) |
| Собственные диалоги (два микрофона) | ru | цель 5–20 ч | ваши данные (+ согласие собеседника) | Full-Duplex на русском: перебивания, поддакивания, паузы, перекрытия | — |

## 3. Что брать на какой фазе

| Фаза | Набор | Зачем |
|---|---|---|
| 1–2 (отладка) | RUSLAN | один голос, быстро видно, работает ли конвейер |
| 1–2 (основа) | Balalaika 100 → 500 → 2000 ч | разборчивость и просодия, ударения в разметке |
| 2 (вспомогательные модели) | Balalaika + Golos + Common Voice | много голосов и микрофонов: латентный ASR и спикер-энкодер |
| 3 | свои записи 3–10 ч + доля Balalaika | ваш голос и *распределение* вашей вариативности |
| 4 | Balalaika-Longform, YODAS2-ru, свои длинные чтения | непрерывность, дыхание, память |
| 4 (эмоции) | Dusha | наблюдаемые цели для состояния (опционально) |
| 5 | Expresso + свои диалоги | turn-taking, перебивания, поддакивания |

## 4. Конвейер подготовки

```bash
# 0. скачать (Hugging Face; некоторые наборы требуют принять условия на сайте и huggingface-cli login)
python scripts/data_registry.py download balalaika --out data/raw/balalaika
python scripts/data_registry.py download yodas2_ru --out data/raw/yodas2 --lang-filter ru

# 1. сырой манифест (формат Pocket TTS + поле session); train/valid по сессиям
python scripts/prepare_manifest.py --format parquet --input data/raw/balalaika \
    --text-column <колонка текста> --speaker-column <колонка диктора> --out data/ru --valid-by session
#    имена колонок смотрите в карточке; при несовпадении скрипт печатает «[skip] файл: columns [...]»
#    --stress ruaccent  — расставить ударения, если их нет (pip install ruaccent)

# 2. выравнивание слов (wav2vec2 CTC для русского; без GPU можно --aligner proportional для отладки)
python scripts/align.py data/ru/train.jsonl data/ru/train_aligned.jsonl --device cuda
python scripts/align.py data/ru/valid.jsonl data/ru/valid_aligned.jsonl --device cuda

# 3a. Track A: латенты считает Pocket TTS (precompute_latents) — см. 02_ROADMAP, фаза 1;
#     затем GSD-признаки на ТЕХ ЖЕ латентах:
python scripts/extract_features.py data/ru/train_aligned_latents.jsonl --out data/ru/gsd --name train \
    --skip-latents --latents-root <путь к checkout pocket-tts>
#     valid, если precompute_latents его не обработал, — тем же Mimi (базовой модели дообучения):
python scripts/extract_features.py data/ru/valid_aligned.jsonl --out data/ru/gsd --name valid --codec pocket:english

# 3b. или GSD сам считает латенты Mimi:
python scripts/extract_features.py data/ru/train_aligned.jsonl --out data/ru/gsd --name train --codec pocket:english --device cuda
python scripts/extract_features.py data/ru/valid_aligned.jsonl --out data/ru/gsd --name valid --codec pocket:english --device cuda
```

Результат — `data/ru/gsd/train_gsd.jsonl`, `valid_gsd.jsonl` и `train_latent_stats.json`. Именно эти пути (через glob) стоят в `configs/small.yaml`, `base.yaml`, `live.yaml`.

Длинные шаги умеют `--shard i/n` (параллельные процессы) и `--resume` (продолжить после обрыва). Шарды пишутся как `train_gsd.shard0of4.jsonl` и т. п. Обучение читает их все по glob `train_gsd*.jsonl`, а статистики латентов из шардов складываются точно (`train_latent_stats*.json`). Не держите в одной папке и шардированный, и цельный вариант одного набора: glob подхватит оба.

Объёмы на диске, по README Pocket TTS: ~60 ГБ на 1000 ч подготовленного аудио и ~6 ГБ латентов на 1000 ч. Признаки GSD на 50 Гц (F0, V/UV, энергия, апериодичность) добавляют порядка гигабайта на 1000 ч.

## 5. Формат манифеста

JSONL, одна реплика на строку. База — манифест Pocket TTS, поэтому одна подготовка данных обслуживает оба трека. Поля GSD опциональны: чего нет, то просто не обучается.

```json
{"path": "/data/ru/audio/0001.wav", "start": 0.0, "duration": 4.2,
 "transcript": "Прив+ет, как дел+а?", "speaker": "spk01", "audio_filepath": "/data/ru/audio/0001.wav",
 "words": [{"word": "привет", "start": 0.12, "end": 0.55}, {"word": "как", "start": 0.61, "end": 0.74}],
 "latents_file": "latents/train_aligned_00000001.safetensors",
 "features_file": "features/train_aligned_00000001.npz", "f0_mean": -0.12, "latent_frames": 53,
 "session": "book12/ch03", "group": "ru_phonetic_0017", "style": "fast", "take": 0, "is_end": true}
```

Поля манифеста:

- `words` — время слов в секундах относительно `start`. `start`/`end` = `null`, если слово не выровнялось. Нужно для пословных латентов, выделенности и обрезки длинных реплик по границам слов.
- `latents_file` — safetensors с ключом `latents`, (T, 32) — тот же формат, что у Pocket `precompute_latents`.
- `features_file` — npz на 50 Гц: `f0`, `logf0`, `vuv`, `energy` (дБ), `aperiodicity`.
- `f0_mean` — средний нормированный log-F0. Из него строится «привычный тон» диктора: `f0_level` состояния отсчитывается от него, так что тон становится *состоянием*, а не идентичностью.
- `session` — реплики одной записи или разговора. Из предыдущих реплик сессии берётся контекст (Speech Memory, $z_{conv}$).
- `group` — несколько исполнений одного текста. Используется для MMD-калибровки разброса (`data.group_batches`).
- `is_end` — реплика естественно закончилась, это цель для головы стопа. Для окон, вырезанных из середины речи, `false`.
- Диалоги: `partner_latents_file` (латенты собеседника), `vad_file` (npz: `va` (N, 2) [я, собеседник] и `rate` 50).
- Опционально: `artic_file` — (F, 14) на 50 Гц, SPARC; `semantic_file` — эмбеддинги LLM.

Пути могут быть абсолютными, относительными к рабочей папке или к папке манифеста.

## 6. Русский текст

- **Ударения.** Ставится `+` перед ударной гласной: `прив+ет`. Это формат Balalaika и RUAccent. Комбинирующий акут (`приве́т`) переводится в эту форму автоматически. Омографы (з+амок / зам+ок) — главная причина ошибок русского TTS: прогоняйте тексты через RUAccent и при обучении (`--stress ruaccent`), и при синтезе.
- **Буква ё** сохраняется. Не заменяйте её на «е».
- **Числа** токенизатор оставляет цифрами. Если корпус пишет числа словами, разворачивайте и входной текст: `num2words(n, lang="ru")`, с учётом падежа.
- **Эмфаза** `*слово*` — подсказка выделенности для конкретного слова. Без разметки модель выбирает выделенность сама, по контексту.
- **Токенизатор** — `char` (по умолчанию: кириллица, латиница, цифры, пунктуация, `+`) или sentencepiece-модель (`data.tokenizer: path/to/tokenizer.model`). Для Track A токенизатор свой; см. `pocket_track_a.py tokenizer`.

## 7. Диалоги для Full-Duplex

```bash
python scripts/prepare_dialogs.py --input data/raw/dialogs --out data/dialog --codec pocket:english \
    --both-roles --asr gigaam:v3_e2e_rnnt
```

- Вход: стерео-файлы, один говорящий на канал. Это Expresso или ваши записи на два микрофона.
- Если транскрипта нет: `--asr` распознаёт канал «я» по окнам. Можно оставить и без текста: тайминг, перекрытия и поддакивания модель учит и так.
- Опционально рядом кладётся `<имя>.json`:

  ```json
  {"speakers": ["я", "анна"], "turns": [{"channel": 0, "start": 1.2, "end": 3.4, "text": "..."}]}
  ```

- Окна по 30 с (375 кадров) с шагом 20 с.
- `--both-roles` даёт вдвое больше данных: каждый собеседник по очереди становится «я».
- Записывайте два микрофона так, чтобы каждый ловил в основном своего говорящего: гарнитуры или разные комнаты по видеосвязи с раздельной записью. Сильное взаимное просачивание ухудшит VAD-разметку.
