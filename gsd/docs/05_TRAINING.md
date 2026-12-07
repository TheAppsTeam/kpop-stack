# 05. Обучение

## 1. Команды

```bash
# смоук-тест без данных (CPU, минуты)
python scripts/train.py --config configs/tiny.yaml --synthetic

# основная модель (режим чтения)
python scripts/train.py --config configs/small.yaml
python scripts/train.py --config configs/small.yaml train.batch_size=32 train.grad_accum=2   # меньше VRAM
python scripts/train.py --config configs/small.yaml --sample-text "Привет! Как дела?" --sample-codec pocket:english

# вспомогательные модели в латентном домене (свои run_dir: runs/latent_asr, runs/latent_spk)
python scripts/train.py --task latent_asr --config configs/small.yaml
python scripts/train.py --task latent_spk --config configs/small.yaml

# дообучение с Semantic и Speaker losses
python scripts/train.py --config configs/small.yaml loss.semantic=0.1 loss.speaker=0.1 loss.guided_attention=0 \
    --aux-recognizer runs/latent_asr/latest.pt --aux-speaker runs/latent_spk/latest.pt

# свой кодек (только если не Mimi)
python scripts/train.py --task codec --config configs/codec.yaml --audio-manifest data/ru/train.jsonl

# двуязычная модель ru + uk: дообучение от русской (рекомендуется) ...
python scripts/train.py --config configs/small_ru_uk.yaml train.init_from=runs/gsd_small_ru/latest.pt train.warmup_steps=500
# ... или с нуля на смеси
python scripts/train.py --config configs/small_ru_uk.yaml
# смоук-тест двуязычной модели без данных
python scripts/train.py --config configs/tiny.yaml --synthetic "model.languages=[ru,uk]"
```

Как устроен запуск:

- Любой ключ YAML переопределяется позиционным аргументом `секция.ключ=значение`. Неизвестный ключ — ошибка, а не молчаливый дефолт.
- Запуск сам продолжается с `<run_dir>/latest.pt`.
- `train.init_from=<ckpt>` — тёплый старт новой стадии: live, duplex, ваш голос, второй язык. Загрузка нестрогая: новые модули инициализируются заново. Если таблица эмбеддингов выросла (новые символы алфавита, новый язык), общие строки копируются, а новые остаются как при инициализации. Что загружено, выросло и пропущено, печатается при старте.
- Конфиг может наследовать другой: `extends: small.yaml` (путь относительно файла) и дальше только отличия. Секции сливаются по ключам; цикл наследования — ошибка. Так устроен `configs/small_ru_uk.yaml`.
- В `<run_dir>` пишутся:
  - `config.yaml`;
  - `log.jsonl` — все потери по шагам;
  - чекпоинты `ckpt_XXXXXXXX.pt` (хранятся последние 3) и `latest.pt`;
  - `samples/` — синтез на каждой оценке, если задан `--sample-text`.

## 2. Семь функций потерь: формулы ↔ код

Итоговая потеря — взвешенная сумма. Веса задаёт секция `loss:` конфига; в скобках — значения `configs/small.yaml`. Всё считается в `GSDModel.compute_losses` (`gsd/model.py`). Обозначения:

- $x$ — нормированные латенты;
- $h_t$ — выход backbone;
- $S_t$ — состояние;
- маски опущены.

### 1) Semantic — разборчивость

Распознаватель $R$ заморожен и работает на латентах. Его CTC-потеря считается на одношаговой оценке кадров flow-головой:

$$\hat x_1 = x_\tau + (1-\tau)\,v_\theta(x_\tau,\tau),\qquad \mathcal L_{sem} = \mathrm{CTC}\big(R(\hat X),\ T\big)$$

Оценка $\hat x_1$ берётся только там, где $\tau > 0.3$ (`aux_min_tau`): при малых $\tau$ она шумная. Для остальных кадров подставляются настоящие. Реплики с выброшенным текстом (CFG dropout) не участвуют.

Код: `training/aux_models.py::LatentRecognizer.ctc_loss`.

Вес: `loss.semantic` (0 → 0.1, когда распознаватель обучен).

**Guided attention** помогает выравниванию в начале обучения:

$$\mathcal L_{ga} = \tfrac1N\sum_{t,l} A_{t,l}\Big(1-e^{-(l/L-t/T)^2/2\sigma^2}\Big),\quad \sigma=0.2$$

Код: `training/losses.py::guided_attention_loss`. Вес: `loss.guided_attention` (0.1 первые ~20k шагов, затем 0).

### 2) Acoustic — звучание

Flow matching (rectified flow) по кадру:

$$x_\tau = (1-\tau)x_0 + \tau x_1,\quad x_0\sim\mathcal N(0,I),\quad \tau = \sigma(\nu),\ \nu\sim\mathcal N(0,1)$$
$$\mathcal L_{flow} = \mathbb E\,\big\|v_\theta(x_\tau,\tau \mid h_t, S_t) - (x_1-x_0)\big\|^2$$

На каждый кадр берётся 4 уровня шума (`flow.batch_multiplier`, приём из CALM): backbone считается один раз, голова — четыре.

При генерации — интегрирование Эйлером из шума за `flow.steps` = 8 шагов, с CFG:

$$v = v_u + w\,(v_c - v_u)$$

Шум кадра задаёт вызывающий код, и он может быть коррелирован во времени (`Variation.frame_tau_s`).

Код: `core/flow_matching.py::FlowHead`. Вес: `loss.flow` (1.0).

Собственный кодек (если обучается) имеет свои потери:

- многомасштабный STFT;
- mel (15);
- адверсариальная (1) и feature matching (2);
- KL (1e-4).

Код: `codec/vae.py`, `training/trainer.py::train_codec`.

### 3) Speaker Identity — тот же человек

$$\mathcal L_{spk} = 1 - \cos\big(E(\hat X),\ \mathrm{sg}[E(X)]\big)$$

$E$ — замороженный латентный спикер-энкодер (ECAPA-подобный, AAM-softmax); $\hat X$ — одношаговые оценки, как в п. 1.

Код: `training/aux_models.py::LatentSpeakerEncoder`. Вес: `loss.speaker` (0 → 0.1).

### 4) Prosody — интонация, ударение, дыхание

На 50 Гц (4 подкадра на латентный кадр):

$$\mathcal L_{pros} = \underbrace{\tfrac{1}{|V|}\sum_{v\in V}\Big(\tfrac{(f_v-\mu_v)^2}{2\sigma_v^2}+\log\sigma_v\Big)}_{\text{NLL log-F0 на вокализованных}} + \underbrace{\mathrm{BCE}(\text{V/UV})}_{\text{вокализация}} + \underbrace{|e-\hat e|_1}_{\text{энергия}}$$

Код: `voice/prosody_engine.py::prosody_loss`. Вес: `loss.prosody` (0.1).

Дополнительно:

- **Выделенность слов**: MSE между предсказанием по $[\text{слово}, z_{word}]$ и автоматически измеренной выделенностью. Она считается по пику F0, энергии и удлинению, нормированным внутри фразы. Вес: `loss.prominence` (0.05).
- **Паузы и вдохи**: кросс-энтропия по 3 классам {речь, пауза, вдох}; голова видит уровень воздуха $L_t$. Вес: `loss.breath` (0.05).

### 5) Temporal Consistency — непрерывность во времени

- **Стоп/EOS**: BCE с `pos_weight` 5, потому что кадр конца редок. Для окон, вырезанных из середины речи, цель конца не ставится (`is_end`). Вес: `loss.stop` (0.1).
- **Пробы состояния**: $\| P(S_t) - y_t \|^2$, где $y_t$ — статистики следующих ~1 с речи (`f0_level`, `f0_range`, `energy`, `activity`, `rate`), а $P$ — диагональная проба по первым 5 измерениям. Вес: `loss.state_probe` (0.05).
- **Гладкость**: $\|S_t - S_{t-1}\|^2$. Вес: `loss.state_smooth` (0.01).
- **Устойчивость**: при обучении в состояние добавляется OU-шум (`state.train_noise` 0.02); опционально шум на вход предыдущего кадра (`model.input_noise`, как в CALM).

Код: `model.py` (секция «temporal»), `core/stochastic_state.py`.

### 6) Distribution Matching — правильный разброс, а не среднее

KL апостериорных распределений иерархии к выученным приорам, с free bits и разогревом:

$$\mathcal L_{KL} = \sum_{\ell\in\{conv,utt,word\}}\ \sum_{d}\max\big(\lambda,\ \overline{\mathrm{KL}}\big(q(z_\ell^d\mid\text{аудио})\,\|\,p(z_\ell^d\mid\text{текст},\dots)\big)\big),\quad \lambda = 0.05$$

Вес растёт линейно от 0 до `loss.kl` (0.01) за `kl_warmup_steps` (10k).

**MMD-калибровка приора.** Внутри группы реальных исполнений одного текста (`group`) распределение $z_{utt}$ из приора должно совпадать с апостериорными $z_{utt}$ реальных исполнений:

$$\mathcal L_{mmd} = \tfrac1{|G|}\sum_{g\in G}\mathrm{MMD}^2_{\text{RBF}}\big(\{\mathrm{sg}[z^{q}_i]\}_{i\in g},\ \{z^{p}_i\}_{i\in g}\big),\quad \text{ширины } \{0.5,1,2,4\}\cdot\sqrt d$$

Это прямое обучение тезиса «не хранить звучание, а уметь говорить по-разному»: модель учится не среднему исполнению, а *разбросу* исполнений. Нужны данные с повторами ([08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md)) и `data.group_batches: true`.

Код: `training/losses.py::grouped_mmd`. Вес: `loss.distribution` (0.05 в `base.yaml`).

### 7) Dialogue Timing — когда говорить

Голова VAP предсказывает голосовую активность обоих собеседников в 4 окнах после кадра (0–0.2, 0.2–0.6, 0.6–1.2, 1.2–2.0 с). Это 8 бит, то есть 256 классов:

$$\mathcal L_{vap} = \mathrm{CE}\big(\mathrm{VAP}(h_t),\ c_t\big),\qquad c_t = \sum_{s,b} 2^{4s+b}\,\mathbb 1\big[\overline{\mathrm{va}}_{s,b}(t) > 0.5\big]$$

Метки берутся только из голосовой активности, без ручной разметки. Код: `conversation/turn_taking.py`. Вес: `loss.vap` (0.1 в `duplex.yaml`).

### + Артикуляторная цель (опционально)

L1 между предсказанием головы и признаками SPARC (12 EMA + F0 + громкость, 50 Гц): `loss.articulatory`. Включается при `model.articulatory_dim: 14` и наличии `artic_file`.

## 3. Расписание (curriculum)

| Стадия | Шаги | Что включено | Конфиг / ключи |
|---|---|---|---|
| A. Выравнивание | 0 → ~20k | flow, stop, prosody, пробы, KL (разогрев), guided attention | `small.yaml` как есть |
| B. Основное | ~20k → 200–400k | то же без guided attention | `loss.guided_attention=0` |
| C. Разборчивость и голос | +50–100k | + semantic 0.1, + speaker 0.1 | `--aux-recognizer/--aux-speaker` |
| U. Украинский | +30–100k от B или C | `model.languages: [ru, uk]`, смесь корпусов с балансом языков | `configs/small_ru_uk.yaml train.init_from=...` |
| D. Ваш голос | +20–50k | + group batches + MMD; смесь своих записей (`@N`) и корпуса | `data.group_batches=true loss.distribution=0.05 train.init_from=...`; команда — [08_RECORDING_PROTOCOL](08_RECORDING_PROTOCOL.md), раздел 7 |
| E. Live | +~60k | lookahead 8 | `configs/live.yaml` |
| F. Duplex | +~100k | канал партнёра + VAP | `configs/duplex.yaml` |

Вспомогательные модели (стадия C) можно обучать параллельно со стадиями A–B на тех же латентах.

### Второй язык (стадия U)

Порядок: сначала русская модель доводится до разборчивости (стадии A–B, лучше и C), затем дообучается на смеси ru + uk. Стадия D (ваш голос) идёт после U, на записях обоих языков.

- **Почему от русской, а не с нуля.** Выравнивание текста и звука, голос и просодия уже выучены. Векторы языка инициализированы нулями ([01_ARCHITECTURE](01_ARCHITECTURE.md), раздел 11), поэтому первый шаг дообучения — та же русская модель. Короткий разогрев (`train.warmup_steps=500`) не даёт большому lr сбить выученное.
- **Баланс языков.** Украинских часов обычно в разы меньше. `data.language_sampling_alpha` (α) повторяет записи редкого языка: вес языка с $h_l$ часами пропорционален $h_l^{\alpha}$, коэффициент повтора — $(h_l / h_{max})^{\alpha - 1}$, не больше `data.max_language_repeat` (50).
  - α = 1 — как в данных, без повторов;
  - α = 0.5 (в `small_ru_uk.yaml`) — 400 ч ru и 100 ч uk дают долю uk около 33% вместо 20%;
  - α = 0 — языки поровну.

  Повторы действуют только на обучающей выборке. `train.py` печатает часы и коэффициенты по языкам.
- **Не забывать русский.** Русский корпус остаётся в смеси. Следите за `wer[ru]` ([06_EVALUATION](06_EVALUATION.md)): если растёт — поднимите α ближе к 1.
- **Статистики латентов** общие и берутся из русских данных (`data.latent_stats`). Латенты Mimi от языка не зависят. Свои статистики для украинского не нужны.
- **Вспомогательные модели** (`latent_asr`, `latent_spk`) обучите заново на смеси, в отдельных папках ([04_MODELS](04_MODELS.md), раздел 3).
- **Записи без поля `language`** берут `data.default_language`, а если оно пустое — первый язык модели. Язык, которого нет в `model.languages`, — ошибка при чтении манифеста.

## 4. Оптимизация (по умолчанию)

- AdamW, `lr` 2e-4, betas (0.9, 0.95), weight decay 0.01 (без decay для норм, смещений и эмбеддингов).
- Разогрев 1000 шагов, затем косинус до 0.1·lr.
- Клиппинг градиента 1.0; EMA весов 0.999 — синтез по умолчанию берёт EMA.
- bf16 на GPU; на CPU принудительно fp32.
- Ненормальные (NaN/inf) градиенты: шаг пропускается с предупреждением.
- Батчи собираются по длине (bucketing), чтобы меньше паддинга.
- CFG-dropout: текст 0.2, голос 0.2 — как у Pocket TTS.

## 5. Что смотреть в `log.jsonl`

| Ключ | Норма | Тревога |
|---|---|---|
| `flow` | монотонно падает, потом плато | рост или скачки — уменьшить lr, проверить статистики латентов |
| `stop` | быстро падает | модель не останавливается при синтезе — `is_end` в данных, `stop_pos_weight` |
| `guided_attention` | падает к ~0.05 за первые тысячи шагов | не падает — проблемы с транскриптами или токенизатором |
| `kl_utt`, `kl_word` (сырые) | заметно выше free bits | ≈ 0 — латенты игнорируются: поднять `hierarchy.free_bits`, удлинить разогрев |
| `mmd` | падает | не падает — в batch нет групп: проверить `group` и `data.group_batches` |
| `state_probe` | падает | не падает — нет `features_file` или неверные F0 |
| `prosody_f0`, `prosody_vuv`, `prosody_energy` | падают | — |
| `semantic`, `speaker` | падают после включения | взрыв — уменьшить вес, проверить `aux_min_tau` |
| `vap` | падает (duplex) | — |
| потери по языкам | в `log.jsonl` их нет, только общие | отставание украинского видно по `wer[uk]` в оценке |

Абсолютные значения `flow` с Pocket TTS не сравнимы: у GSD своя нормализация латентов и своя голова. Ориентир Pocket — `flow_loss` ≈ 0.35–0.4 к ~2k шагов. Сравнивайте тренды, а качество — метриками ([06_EVALUATION](06_EVALUATION.md)).

## 6. Вычисления

| Модель | Параметры | Минимум VRAM (bf16) | Ориентир |
|---|---|---|---|
| `small` | 95M | 24 ГБ при batch 64; 12–16 ГБ при batch 16 × accum 4 | сотни тысяч шагов, дни на одной карте |
| `base` | 237M | 24–48 ГБ (gradient checkpointing включён) | в 2–3 раза дольше `small` |
| `duplex` | 238M | 24–48 ГБ | дообучение ~100k шагов |
| `latent_asr` / `latent_spk` | 12.5M / 5M | 8 ГБ | десятки тысяч шагов |

Цифры VRAM — оценки. Проверьте на своей карте первыми 100 шагами; `nvidia-smi` покажет запас.

Известное ограничение производительности: обновление состояния $S_t$ при обучении идёт циклом по кадрам (GRU-ячейка, до 375 шагов). Если цикл станет узким местом, следующий шаг — `torch.compile` или скриптовый вариант ячейки.
