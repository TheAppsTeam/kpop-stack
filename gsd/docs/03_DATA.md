# 03. Данные

## 1. Принцип по лицензиям

Пиратские материалы проект не использует, и в скрипты они не заложены. Необходимости в них нет: для личного некоммерческого проекта законно открыты наборы с лицензиями NC («только некоммерческое»). Среди них:

- Balalaika — CC BY-NC-ND;
- RUSLAN — CC BY-NC-SA;
- Expresso — CC BY-NC;
- OpenSTT — некоммерческая с атрибуцией.

Этого хватает на все фазы плана. Украинские наборы ещё свободнее: Lada и Mykyta — Apache 2.0, Open STT uk и FLEURS — CC BY 4.0, Common Voice — CC0 (подробно — раздел 8).

Практические правила:

- **NC** — можно обучать и пользоваться самому. Продавать модель или сервис нельзя.
- **ND** (Balalaika) — не распространять сами данные и их производные. Обученные веса держите у себя: публикация весов, обученных на ND/NC-данных, — серая зона, решайте её отдельно.
- **SA** — если когда-нибудь будете распространять производное, то под той же лицензией.
- **Свои записи** — ваши. Голос собеседника в диалогах — только с его согласия.
- Ставить записи на HF-датасетах — это заявления загрузчиков, а не аудит прав. Пометка ⚠️ в таблице означает «прочитать карточку и лицензию до загрузки».

## 2. Каталог

Таблица генерируется из кода: `python scripts/data_registry.py list --markdown` (только украинские: `--language uk`). Подробности по одному набору: `python scripts/data_registry.py info <имя>`.

| Датасет | Язык | Объём | Лицензия | Роль | Ссылки |
|---|---|---|---|---|---|
| Balalaika | ru | >2000 ч студийной речи; подмножества 100/500/1000 ч | CC BY-NC-ND 4.0 (актуальная карточка; старая ревизия 1000H — CC BY-NC-SA 4.0) | Основной русский TTS-корпус (Track A и B): пунктуация и ударения в разметке | [1](https://huggingface.co/datasets/lab260/Balalaika), [2](https://arxiv.org/abs/2507.13563) |
| Balalaika-Longform | ru | длинные непрерывные записи (объём не проверен) | проверить на карточке (лицензия — заявление загрузчика, не аудит прав) ⚠️ | Длинная форма: дыхание, контекст между фразами, Speech Memory, continuity | [1](https://arxiv.org/abs/2610.00658) |
| Golos (SberDevices) | ru | ≈1240 ч (crowd + farfield) | лицензия Sber: исследования и коммерция с атрибуцией и условиями — прочитать PDF в репозитории ⚠️ | Разнообразие голосов и микрофонов: латентные ASR/спикер-модели, претрейн после фильтрации | [1](https://github.com/sberdevices/golos), [2](https://huggingface.co/datasets/SberDevices/Golos) |
| Dusha | ru | ≈350 ч, >300 тыс. записей; эмоции: радость, грусть, злость, нейтраль | открытая лицензия (в папке license репозитория golos) — проверить текст ⚠️ | Эмоциональная вариативность; метки эмоций как наблюдаемые цели для состояния S_t | [1](https://github.com/sberdevices/golos), [2](https://arxiv.org/abs/2212.12266) |
| RUSLAN | ru | 31+ ч, один диктор (мужской голос) | CC BY-NC-SA 4.0 (по статье) | Однодикторный корпус: отладка конвейера, baseline, длинное чтение | [1](https://arxiv.org/abs/1906.11645) |
| Russian Open Speech To Text (OpenSTT) | ru | ≈20 000 ч, ≈16 млн фраз (много доменов, шум) | некоммерческое использование с атрибуцией; коммерция — по договорённости с авторами | Большой шумный ASR-корпус: латентный распознаватель и спикер-энкодер; TTS — только после чистки | [1](https://learn.microsoft.com/en-us/azure/open-datasets/dataset-open-speech-text), [2](https://github.com/snakers4/open_stt) |
| Mozilla Common Voice (ru) | ru | зависит от версии; много дикторов, короткие фразы | CC0; с октября 2025 загрузка только через Mozilla Data Collective (аккаунт + условия) | Много голосов: Voice DNA, спикер-энкодер, проверка zero-shot | [1](https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0), [2](https://discourse.mozilla.org/t/common-voice-dataset-segments-now-available-on-mdc/149060) |
| YODAS2 (русская часть) | ru | длинные записи 24 кГц; объём ru не проверен | CC BY 3.0 (только видео YouTube с CC-лицензией) | Спонтанная и диалоговая просодия, длинная форма; субтитры частично автоматические | [1](https://huggingface.co/datasets/espnet/yodas2), [2](https://arxiv.org/abs/2406.00899) |
| Emilia / Emilia-YODAS | en, zh, de, fr, ja, ko (русского нет) | 101k ч (Emilia) + 114k ч (Emilia-YODAS) | Emilia: CC BY-NC 4.0; Emilia-YODAS: CC BY 4.0; доступ по заявке (gated) | Только многоязычный претрейн (опционально, Фаза 2) | [1](https://huggingface.co/datasets/amphion/Emilia-Dataset), [2](https://arxiv.org/abs/2501.15907) |
| Expresso | en | ≈47 ч, 4 диктора: чтение (8 стилей) + импровизированные диалоги (26 стилей, стерео) | CC BY-NC 4.0 | Full-Duplex: двухканальные диалоги (по каналу на актёра) — VAP, перебивания, backchannel; стили | [1](https://speechbot.github.io/expresso), [2](https://arxiv.org/abs/2308.05725), [3](https://huggingface.co/datasets/ylacombe/expresso) |
| HiFiTTS-2 (англ., данные Pocket TTS) | en | LibriVox 44.1 кГц; Pocket TTS берёт 200–2000 ч | проверить на карточке ⚠️ | Только для воспроизведения рецепта Pocket TTS на английском (проверка Track A) | [1](https://github.com/kyutai-labs/pocket-tts/tree/main/training) |
| Ukrainian TTS: Lada | uk | ≈10.6 ч принятых записей (+≈1 ч отбракованных), один женский голос, студия | Apache 2.0 (карточка HF; архив также на Zenodo 7396774) | Основной украинский TTS-корпус: чистое чтение, отладка украинской ветки, Track A для uk | [1](https://huggingface.co/datasets/Yehor/ukrainian-tts-lada), [2](https://zenodo.org/records/7396774), [3](https://github.com/egorsmkv/ukrainian-tts-datasets) |
| Ukrainian TTS: Mykyta | uk | 1–10 тыс. фраз, один мужской голос | Apache 2.0 (карточка HF) | Второй студийный украинский голос (мужской): разнообразие тембров | [1](https://huggingface.co/datasets/Yehor/ukrainian-tts-mykyta), [2](https://huggingface.co/datasets/speech-uk/opentts-mykyta) |
| OpenTTS-UK (несколько голосов: kateryna, lada, ...) | uk | несколько голосов; объём проверить | на HF не указана; репозиторий egorsmkv/ukrainian-tts-datasets указывает Apache 2.0 — проверить ⚠️ | Дополнительные украинские голоса для Voice DNA | [1](https://huggingface.co/datasets/Yehor/opentts-uk), [2](https://github.com/egorsmkv/ukrainian-tts-datasets) |
| M-AILABS Speech Dataset: Ukrainian | uk | ≈83 ч, 34 189 фраз, 6 дикторов (5 женских, 1 мужской), аудиокниги | «M-AILABS License» — прочитать текст; украинское аудио предоставлено Nash Format и Gwara Media «только для машинного обучения» ⚠️ | Длинное чтение книг: дыхание, continuity, Speech Memory; многодикторный претрейн uk | [1](https://www.caito.de/2019/01/03/the-m-ailabs-speech-dataset/), [2](https://mfa-models.readthedocs.io/en/latest/corpus/M-AILABS%20Speech%20Dataset%20(Ukrainian).html) |
| Open STT Ukrainian (speech-uk) | uk | 100 тыс.–1 млн фраз (несколько доменов, в т.ч. VOA) | CC BY 4.0 (карточка HF) | Большой ASR-корпус: латентный распознаватель и спикер-энкодер для uk; TTS — только после чистки | [1](https://huggingface.co/datasets/Yehor/openstt-uk) |
| Mozilla Common Voice (uk) | uk | зависит от версии; много дикторов, короткие фразы | CC0; загрузка через Mozilla Data Collective | Много голосов: Voice DNA, спикер-энкодер, zero-shot на украинском | [1](https://commonvoice.mozilla.org/uk/datasets) |
| FLEURS (uk_ua) | uk | ≈12 ч чтения предложений из Википедии на язык, несколько дикторов | CC BY 4.0 | Тестовый набор: WER/CER и сходство голоса на украинском (не для обучения) | [1](https://huggingface.co/datasets/google/fleurs) |
| YODAS2 (украинская часть) | uk | длинные записи 24 кГц; объём uk не проверен | CC BY 3.0 (только видео YouTube с CC-лицензией) | Спонтанная и диалоговая украинская просодия; субтитры частично автоматические | [1](https://huggingface.co/datasets/espnet/yodas2), [2](https://arxiv.org/abs/2406.00899) |
| Собственные записи | ru, uk | цель 3–10 ч на язык (минимум 1 ч) | ваши данные | Voice DNA, повторы одного текста (распределение вариативности), дыхание, стили; один голос на двух языках | [08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md) |
| Собственные диалоги (два микрофона) | ru, uk | цель 5–20 ч | ваши данные (+ согласие собеседника) | Full-Duplex: перебивания, поддакивания, паузы, перекрытия (в т.ч. смешанные ru/uk разговоры) | — |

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
| 2u (украинский) | Lada + Mykyta + M-AILABS uk, затем свои записи на uk | вторая речь того же голоса; после русской модели (раздел 8) |
| 2u (вспомогательные) | Open STT uk + Common Voice uk | украинский в латентном ASR и спикер-энкодере |
| тест uk | FLEURS uk_ua | WER/CER и сходство голоса на украинском |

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
#    числа и сокращения разворачиваются в слова сами (--expand auto, раздел 6.1);
#    --lexicon my_stress.tsv — свои исправления ударений (раздел 6.2)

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

`data.train_manifest` и `data.valid_manifest` принимают:

- путь или glob: `data/ru/gsd/train_gsd*.jsonl`;
- несколько частей через запятую: `data/ru/gsd/train_gsd*.jsonl,data/uk/*/gsd/train_gsd*.jsonl`;
- повтор части при обучении: `data/own/gsd/train_gsd*.jsonl@20` — каждая реплика части 20 раз за эпоху. Так несколько часов своих записей не тонут в сотнях часов корпуса ([08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md), раздел 7). На валидации повторов нет.

Относительные пути внутри манифеста считаются от папки самого манифеста, поэтому корпуса из разных папок смешиваются без правки путей.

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

Пути могут быть абсолютными, относительными к рабочей папке или к папке манифеста. В двуязычной модели у каждой записи есть ещё поле `language` (`"ru"`, `"uk"`; без него — `data.default_language`, по умолчанию первый язык модели), см. раздел 8.

## 6. Русский текст

- **Ударения.** Ставится `+` перед ударной гласной: `прив+ет`. Это формат Balalaika и RUAccent. Комбинирующий акут (`приве́т`) переводится в эту форму автоматически. Омографы (з+амок / зам+ок) — главная причина ошибок русского TTS: прогоняйте тексты через RUAccent и при обучении (`--stress ruaccent`), и при синтезе (`synthesize.py --stress auto`). Проверка и словарь исправлений — раздел 6.2.
- **Буква ё** сохраняется. Не заменяйте её на «е».
- **Числа, даты, сокращения** разворачиваются в слова автоматически, с падежом и родом — раздел 6.1.
- **Эмфаза** `*слово*` — подсказка выделенности для конкретного слова. Без разметки модель выбирает выделенность сама, по контексту.
- **Токенизатор** — `char` (по умолчанию: кириллица с украинскими і ї є ґ, латиница, цифры, пунктуация, `+`) или sentencepiece-модель (`data.tokenizer: path/to/tokenizer.model`). Для Track A токенизатор свой; см. `pocket_track_a.py tokenizer`.

### 6.1. Числа, даты, единицы, сокращения → слова

Модель читает буквы. Цифра в тексте — это либо пропуск, либо выдуманное слово, а неверный падеж («до пять книг») слышен сразу. Поэтому текст нормализуется до обучения и до синтеза одним и тем же кодом, `gsd/text/numbers.py`, без моделей и сети:

| Вход | Русский | Украинский |
|---|---|---|
| согласование | `2 книги, 5 книг, 21 книга` → две книги, пять книг, двадцать одна книга | `2 книги, 5 гривень` → дві книги, п'ять гривень |
| падеж от предлога и существительного | `до 5 книг`, `к 3 часам`, `с 5 друзьями` → до пяти, к трём, с пятью | `з 12 травня` → з дванадцятого травня |
| годы | `в 2024 году`, `5 мая 1985 г.` → в две тысячи двадцать четвёртом году, тысяча девятьсот восемьдесят пятого года | `у 2024 році`, `2024 р.` |
| порядковые с наращением | `2-м этаже`, `в 2-х томах`, `90-е` → втором, двух, девяностые | `3-му поверсі`, `5-та` → третьому, п'ята |
| даты и время | `12.05.2024 в 10:30` → двенадцатого мая … в десять тридцать | `о 10:30` → о десятій тридцять |
| дроби, деньги, проценты, единицы | `3,5 км`, `5,99 руб.`, `15%`, `$5` | `5,99 грн`, `2 тис. грн` |
| века римскими цифрами | `XX век`, `в XXI в.` | `у XXI ст.` |
| сокращения | `т. е.`, `и т. д.`, `напр.`, `на ул. Ленина`, `в г. Москве` | `і т. д.`, `напр.`, `вул.`, `м. Київ` |

- Падеж определяется по предлогу перед числом и по форме существительного после него, род — по существительному. С установленным `pymorphy3` (`pip install pymorphy3 pymorphy3-dicts-ru pymorphy3-dicts-uk`) существительное разбирается по словарю. Без него — по окончаниям: для русского этого почти всегда хватает, для украинского после 2–4 род не определить («дві книги» / «два столи») — ставьте словари.
- Где выбор неоднозначен, берётся самое частое чтение: дата без предлога читается в родительном («пятого мая»), диапазон `5-7` — «пять-семь». Телефоны и коды с ведущим нулём читаются по цифрам.
- `prepare_manifest.py` разворачивает транскрипты по умолчанию (`--expand auto`, до ударений); счётчик `expanded` в отчёте показывает, сколько записей изменилось. `GSDSynthesizer` делает то же со входным текстом (`synth.expand_numbers`, отключается `synthesize.py --no-expand`).
- Проверить строку: `python -c "from gsd.text.numbers import expand; print(expand('В 2024 г. цены выросли на 15%.', 'ru'))"`.

### 6.2. Проверка ударений и свой словарь

Автоматический инструмент ошибается там, где ошибка заметнее всего: омографы, имена, редкие слова. Неверное ударение в обучающих данных учит модель неверному слову. Отчёт по корпусу:

```bash
python scripts/check_stress.py data/ru/balalaika/train.jsonl --out eval/stress_ru
```

В `eval/stress_ru/`:
- `report.md` — доля слов с ударением; проблемы по видам: нет ударения в слове из 2+ слогов, два ударения, «+» не перед гласной; омографы с формами, в которых они размечены;
- `homographs.tsv` — каждое вхождение омографа с текстом и путём к записи: послушайте и проверьте;
- `lexicon_todo.tsv` — самые частые слова без ударения, по строке `слово<TAB>`: впишите ударную форму.

Готовый словарь (`слово<TAB>сл+ово`, `#` — комментарий; ключом может быть и фраза: `в замке<TAB>в зам+ке` чинит омограф только в этом сочетании) подаётся в `prepare_manifest.py --lexicon my_stress.tsv` и в `synthesize.py --lexicon my_stress.tsv`. Словарь применяется после инструмента и побеждает его. Один файл на обучение и синтез — и модель, и текст на входе знают одни и те же ударения. В Python: `gsd.text.stress.Stresser("auto", "my_stress.tsv")`, `synth.stresser = ...`.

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

## 8. Украинский язык

### Одна модель на два языка

GSD учит **одну двуязычную модель** ru+uk, а не две отдельные. Причины:

- голос один: та же Voice DNA говорит на обоих языках, и украинский не начинается с нуля — дыхание, тембр, динамика состояния и выравнивание текста с речью общие;
- украинских TTS-данных мало (десятки часов против тысяч русских): общая модель переносит на украинский то, что выучено на русском;
- смешанные разговоры (реплика по-русски, ответ по-украински) идут в одной сессии без переключения моделей.

Язык — отдельное условие модели (`model.languages: [ru, uk]`): выученный эмбеддинг добавляется к каждому символу текста и к глобальному условию $c$. Без него модели было бы не понять, как читать общие буквы. Украинское «и» близко к русскому «ы», «г» — фрикативное [ɦ], «е» не смягчает согласную, безударное «о» не редуцируется в [а], «в» в конце слога звучит как [ў]. Эмбеддинги начинаются с нуля: модель, дообучаемая из русской (`train.init_from`), стартует ровно с русского поведения.

Алфавит общий: к русскому добавлены `і ї є ґ` — в конец, так что номера старых символов не меняются. Апостроф (`п'ять`, `сім'я`) — часть слова; варианты `` ʼ ’ ‘ ` `` приводятся к `'`. Код: `gsd/text/languages.py`, `gsd/text/tokenizer.py`.

### Данные

`python scripts/data_registry.py list --language uk`:

| Набор | Объём | Лицензия | Для чего |
|---|---|---|---|
| Lada | ≈10.6 ч, женский голос, студия | Apache 2.0 | основной TTS-корпус, отладка украинской ветки, Track A uk |
| Mykyta | 1–10 тыс. фраз, мужской голос | Apache 2.0 | второй студийный голос |
| OpenTTS-UK | несколько голосов | ⚠️ на HF не указана | дополнительные голоса |
| M-AILABS uk | ≈83 ч, 6 дикторов, аудиокниги | ⚠️ «M-AILABS License», аудио — «только для машинного обучения» | длинное чтение: дыхание, continuity, память |
| Open STT uk | 100 тыс.–1 млн фраз | CC BY 4.0 | латентный ASR и спикер-энкодер; TTS — после чистки |
| Common Voice uk | много дикторов | CC0 | Voice DNA, zero-shot |
| FLEURS uk_ua | ≈12 ч | CC BY 4.0 | только тест |
| YODAS2 uk | длинные записи 24 кГц | CC BY 3.0 | спонтанная просодия |
| свои записи | цель 3–10 ч | ваши | `prompts/uk_phonetic.txt`, [08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md) |

Сколько нужно: по опыту Pocket TTS, ~100 ч дают работающую модель языка с нуля, 1000+ ч — сильную. Открытого студийного украинского — порядка десятков часов: Lada ≈10.6 ч, у Mykyta и OpenTTS объём смотрите в карточках. К ним — ≈83 ч книг M-AILABS. Поэтому украинский учится *поверх* русского: начинать со студийных голосов и M-AILABS, затем добавлять свои записи и очищенные куски Open STT / YODAS2.

### Конвейер

Каждый корпус — в своей папке `data/uk/<корпус>/`. Тогда glob в `configs/small_ru_uk.yaml` подхватит их все.

```bash
# 0. скачать
python scripts/data_registry.py download lada --out data/raw
python scripts/data_registry.py download mykyta --out data/raw

# 1. манифест: язык записей, ударения (pip install ukrainian-word-stress; при первом запуске
#    скачивает модели Stanza ~0.5 ГБ), префикс дикторов, чтобы имена разных корпусов не совпали
python scripts/prepare_manifest.py --format parquet --input data/raw/lada --text-column <колонка текста> \
    --language uk --stress auto --speaker lada --out data/uk/lada
#    M-AILABS (распакованный uk_UK.tgz): формат ljspeech ищет metadata.csv рекурсивно,
#    диктор берётся из пути by_book/<пол>/<диктор>/<книга>
python scripts/prepare_manifest.py --format ljspeech --input data/raw/uk_UK/by_book --language uk \
    --stress auto --speaker-prefix mailabs_ --out data/uk/mailabs

# 2. выравнивание: CTC-модель выбирается по полю language (uk: Yehor/w2v-bert-uk-v2.1)
python scripts/align.py data/uk/lada/train.jsonl data/uk/lada/train_aligned.jsonl --device cuda
python scripts/align.py data/uk/lada/valid.jsonl data/uk/lada/valid_aligned.jsonl --device cuda

# 3. латенты Mimi и признаки — так же, как для русского (кодек от языка не зависит)
python scripts/extract_features.py data/uk/lada/train_aligned.jsonl --out data/uk/lada/gsd --name train --codec pocket:english --device cuda
python scripts/extract_features.py data/uk/lada/valid_aligned.jsonl --out data/uk/lada/gsd --name valid --codec pocket:english --device cuda

# 4. обучение (05_TRAINING): двуязычный конфиг
python scripts/train.py --config configs/small_ru_uk.yaml \
    train.init_from=runs/gsd_small_ru/latest.pt train.warmup_steps=500   # после русской модели
```

Колонки текста и диктора в parquet смотрите в карточке набора: при несовпадении скрипт печатает `[skip] файл: columns [...]`.

Балансировка: `data.language_sampling_alpha` задаёт долю языка в батчах ∝ часы^α. В `small_ru_uk.yaml` стоит 0.5: при 1000 ч ru и 100 ч uk украинские реплики повторяются ~3 раза за эпоху, вместо доли 1:10 получается ~1:3. α = 1 — как в данных, α = 0 — поровну (повтор ограничен `data.max_language_repeat`). На валидации балансировки нет.

Нормировку латентов (`data.latent_stats`) берите общую — по русским данным: Mimi одинаково кодирует оба языка, а разные нормировки сломали бы перенос.

### Текст

- **Ударения** — тот же формат `+`. Для украинского их ставит `ukrainian-word-stress` (MIT, проект lang-uk): `--stress auto` выбирает инструмент по языку (ru → RUAccent, uk → ukrainian-word-stress). Он ставит комбинирующий акут, скрипт переводит его в `+`. Слова, в которых инструмент не уверен, остаются без ударения. Украинские омографы: з+амок/зам+ок, м+ука/мук+а, +атлас/атл+ас, +орган/орг+ан, п+ара/пар+а, дор+ога/дорог+а, об+ід/+обід, бр+ати/брат+и, сл+ова/слов+а, р+уки/рук+и.
- **Числа** разворачиваются тем же `gsd/text/numbers.py` (раздел 6.1): «п'ять гривень», «о десятій тридцять», «у двадцять першому столітті». Проверка ударений и словарь — раздел 6.2, они работают и для украинского.
- **Апостроф** пишите любым знаком: токенизатор и WER считают `п'ять`, `пʼять` и `п’ять` одним словом.
- **Смешанный текст** (русская и украинская фраза в одной строке) лучше делить на реплики: язык задаётся на реплику, а не на слово.

### Синтез и язык

`language` — `ru`, `uk` или `auto`. В режиме `auto` язык определяется по буквам: `і ї є ґ` → uk, `ы э ъ ё` → ru. Если букв-признаков нет («так», «добре»), сессия берёт язык прошлой реплики. Язык принимают `synthesize.py --language`, `SpeechSession(language=...)`, поле `language` в DSL (`voice Nova { language: auto; }`) и в запросе сервера (`"language": "uk"`), см. [07_LANGUAGE_INTEGRATION](07_LANGUAGE_INTEGRATION.md).

