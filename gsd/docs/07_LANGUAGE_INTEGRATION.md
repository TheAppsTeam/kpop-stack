# 07. Интеграция в языки программирования

Голос GSD **объявляется**, а не настраивается. Есть три уровня доступа:

1. **DSL** — файл `.gsd` с объявлением `voice Имя { … }` и вызовами `Имя.speak(…)`. Запуск: `run_voice.py`; сервер для других программ: `serve.py`.
2. **Python** — объекты `Voice`, `SpeechSession`, `GSDSynthesizer`.
3. **Любой язык** — JSON-строки по TCP (Go, Rust, JavaScript, C#, Swift…).

Код: `gsd/runtime/language_bindings.py` (DSL и `Voice`), `gsd/runtime/inference.py` (синтез и сессия), `gsd/runtime/server.py` (протокол).

## 1. DSL: объявление голоса

```
# examples/nova.gsd
voice Nova {
    identity: persistent;            # Voice DNA сохраняется и переиспользуется
    generation: stochastic;          # каждый раз новое исполнение
    context: semantic + acoustic;    # смысл текста + как звучали прошлые реплики
    continuity: continuous;          # состояние S_t переходит из фразы в фразу
    variation: adaptive;             # повторы звучат иначе
    articulation: contextual;        # полный контекст фразы; incremental — живой режим
    streaming: full_duplex;          # слышит собеседника, пока говорит

    dna: "voices/nova.pt";
    reference: "data/own/wav/s01/ru_phonetic_0010__neutral__0.wav" + "data/own_uk/wav/uk01/uk_phonetic_0010__neutral__0.wav";
    model: "runs/gsd_small_ru_uk/latest.pt";
    codec: "pocket:english";         # Mimi-VAE: кодирует любой язык
    language: auto;                  # ru | uk | auto
    guidance: 1.5;
    novelty: 0.5;                    # не ближе половины вашего разброса ни к одному прежнему исполнению
}

Nova.speak("Привет! Я *Нова*.", output: "out/hello.wav");
Nova.speak("Привіт! Я *Нова*.", output: "out/hello_uk.wav");
Nova.speak("Так.", language: uk, output: "out/tak.wav");
Nova.converse(input: microphone, output: speaker, interruption: natural, respond: brain, transcribe: ears);
```

```bash
python scripts/run_voice.py examples/nova.gsd                                   # speak-вызовы, мозг — эхо
python scripts/run_voice.py examples/nova.gsd --respond hf:<чат-модель> --transcribe gigaam:v3_e2e_rnnt
python scripts/run_voice.py examples/nova.gsd --language uk --transcribe hf:openai/whisper-large-v3
```

### Поля с фиксированными значениями

| Поле | Значения (по умолчанию — первое) | Что делает |
|---|---|---|
| `identity` | `persistent` · `zero_shot` · `ephemeral` | `persistent`: Voice DNA читается из `dna`; если файла нет — строится по `reference` и сохраняется в `dna`. `zero_shot`: строится по `reference` при каждом запуске и не сохраняется. `ephemeral`: без Voice DNA — «нулевой» голос модели, не ваш |
| `generation` | `stochastic` · `deterministic` | `deterministic` = `variation: fixed` |
| `context` | `semantic`, `acoustic`, `none`; можно через `+` | `acoustic` включает Speech Memory: звучание прошлых реплик (своих и услышанных) влияет на следующую. `semantic` зарезервирован под семантические эмбеддинги LLM: вход модели есть, в `Voice` пока не подключён |
| `continuity` | `continuous` · `per_utterance` | переносить ли состояние $S_t$ из реплики в реплику |
| `variation` | `adaptive` · `natural` · `low` · `high` · `fixed` · число | температуры уровней иерархии и шума. `adaptive` = `natural` + рост разброса на повторах той же фразы. Число `v` масштабирует все уровни |
| `articulation` | `contextual` · `incremental` | `incremental` — ограниченное заглядывание вперёд из конфига модели (`text.lookahead`, 8 символов у live-модели) |
| `streaming` | `half_duplex` · `full_duplex` · `none` | `full_duplex` — слушать собеседника во время своей речи (нужна duplex-модель) |

Значение по умолчанию у `streaming` — `half_duplex`; у остальных — первое в списке.

### Свободные поля

| Поле | Тип | Смысл |
|---|---|---|
| `model` | строка | чекпоинт GSD |
| `codec` | строка | `pocket:<язык или конфиг>` (Mimi) или `gsd:<ckpt>` (свой кодек); тот же, на котором обучалась модель |
| `dna` | строка | файл Voice DNA (`.pt`) |
| `reference` | строки через `+` | записи для построения Voice DNA: 5–10 файлов по 3–10 с; лучше обоих языков |
| `language` | `ru`, `uk`, `auto` | язык речи по умолчанию (раздел 4) |
| `device` | строка | `cpu`, `cuda`, `cuda:1` |
| `seed` | число | фиксирует случайность сессии |
| `guidance` | число | CFG; 1 — выключено (быстрее), 1.5 — обычно |
| `flow_steps` | число | шаги flow-головы; меньше — быстрее |
| `history` | строка или `none` | файл памяти исполнений ([01](01_ARCHITECTURE.md), раздел 12). По умолчанию у `identity: persistent` — рядом с `dna` (`voices/nova.pt` → `voices/nova.history.jsonl`); `none` выключает |
| `novelty` | число, 0.5 | насколько новое исполнение должно отличаться от каждого прежнего того же текста; в единицах вашего разброса после `scripts/novelty.py calibrate`, до калибровки — в сырых единицах отпечатка |
| `attempts` | число, 3 | сколько генераций можно потратить, чтобы найти новое исполнение (режим чтения; живой режим только запоминает) |

### Вызовы

| Вызов | Аргументы | Что делает |
|---|---|---|
| `speak(text, …)` | `output`: путь `.wav` или `speaker`; `state`: `persistent` (по умолчанию) или любое другое значение — сброс сессии перед фразой; `language`, `variation`, `guidance`, `flow_steps`, `seed` | синтез с продолжением сессии |
| `listen(…)` | `input` (`microphone` или путь к `.wav`), `seconds`, `transcribe` | услышать собеседника: реплика идёт в Speech Memory; с `transcribe` возвращает текст |
| `converse(…)` | `input`, `output`, `interruption`: `natural` · `polite` · `assertive` · `never`; `state`; `respond`; `transcribe`; `max_seconds` | живой цикл разговора с шагом 80 мс |
| `set_state(…)` | `energy`, `f0_level`, `f0_range`, `activity`, `rate` | сдвинуть «намерение» состояния; оно плывёт к цели, а не прыгает |

**Хуки.** Если значение аргумента — имя из словаря хуков, подставляется объект. `run_voice.py` даёт два:

- `brain` — «мозг» диалога: `respond(text) -> ответ` (`--respond echo` или `hf:<чат-модель>`);
- `ears` — распознавание: `transcribe(wav, sr) -> текст` (`--transcribe`).

Свои хуки: `run_script(src, hooks={"brain": my_llm, "ears": my_asr})`.

### Грамматика (EBNF)

```
program    = { voice_decl | call } ;
voice_decl = "voice" IDENT "{" { field } "}" ;
field      = IDENT ":" value { "+" value } ";" ;
call       = IDENT "." IDENT "(" [ arg { "," arg } ] ")" [ ";" ] ;
arg        = [ IDENT ":" ] value ;
value      = IDENT | STRING | NUMBER ;
```

- Комментарии: `#` или `//` до конца строки.
- Строки: `"…"` или `'…'`; экранирование `\n \t \" \' \\`.
- Идентификаторы: латиница, кириллица (включая `і ї є ґ`), цифры и `_`: `voice Нова { … }` допустим.
- Ошибки останавливают разбор: синтаксические (неизвестное поле, пропущенная `;`) — с номером строки; по значениям (недопустимое значение, `identity: persistent` без `dna` и `reference`) — с именем голоса и поля.

## 2. Python

```python
from gsd.runtime.language_bindings import Voice

nova = Voice.declare(
    "Nova",
    model="runs/gsd_small_ru_uk/latest.pt", codec="pocket:english", device="cuda",
    dna="voices/nova.pt", reference=["ref_ru.wav", "ref_uk.wav"],
    language="auto", guidance=1.5,
)
nova.speak("Привет!", output="out/hi.wav")            # auto -> ru
nova.speak("Привіт!", output="out/hi_uk.wav")         # auto -> uk
nova.set_state(energy=0.6, rate=-0.2)                  # громче и медленнее, с плавным переходом
wav = nova.speak("Добре.")                             # без output — numpy-массив 24 кГц; язык прошлой реплики
```

Ниже уровнем — синтезатор и сессия:

```python
from gsd.runtime.inference import GSDSynthesizer, SpeechSession

synth = GSDSynthesizer.from_checkpoint("runs/gsd_small_ru_uk/latest.pt", codec="pocket:english", device="cuda")
dna = synth.voice_from_audio(["me_ru.wav", "me_uk.wav"])
GSDSynthesizer.save_voice("voices/me.pt", dna, name="me")

session = SpeechSession(synth, dna, variation="adaptive", language="auto")
wav = session.say("Добрий вечір!")                     # uk
for chunk in session.say_stream("А теперь по-русски.", language="ru"):
    ...                                                # куски по 80 мс, float32, synth.sample_rate
session.hear(partner_wav, 16000)                       # реплика собеседника — в память
session.reset()                                        # новый разговор: новая «манера», пустая память
```

Память исполнений: одна фраза никогда не звучит как раньше, в том числе после перезапуска:

```python
from gsd.voice.novelty import RenditionMemory

memory = RenditionMemory("voices/me.history.jsonl", min_distance=0.5)   # калибровка: scripts/novelty.py calibrate
session = SpeechSession(synth, dna, renditions=memory, attempts=3)
for _ in range(3):
    session.say("Доброе утро!")
    print(session.last_novelty)                        # inf в первый раз, дальше — расстояние до ближайшего прежнего
```

Без сессии, по одной фразе: `synth.synthesize(text, voice=dna, variation="natural", language="uk", seed=1)`.

## 3. Любой язык: JSON-строки по TCP

```bash
python scripts/serve.py examples/nova.gsd --port 8765          # модели грузятся при старте
python scripts/serve.py examples/nova.gsd --port 8765 --lazy   # при первом запросе
```

Один запрос — одна строка JSON. Ответы — тоже строки, с тем же `id`.

| Команда | Поля запроса | Ответ |
|---|---|---|
| `speak` | `text`; необязательные `voice` (по умолчанию первый голос скрипта), `variation`, `language` | поток `{"id", "audio", "sample_rate", "frame"}`, затем `{"id", "done": true, "frames": N}` |
| `set_state` | `voice`; цели состояния: `energy`, `f0_level`, `f0_range`, `activity`, `rate` | `{"id", "ok": true}` |
| `hear` | `voice`, `audio` (base64 PCM16), `sample_rate` | `{"id", "ok": true}` |
| `reset` | `voice` | `{"id", "ok": true}` |
| `voices` | — | `{"id", "voices": {имя: описание}}` |

```
-> {"id": 1, "cmd": "speak", "voice": "Nova", "text": "Привіт!", "language": "uk"}
<- {"id": 1, "audio": "<base64>", "sample_rate": 24000, "frame": 0}
<- {"id": 1, "audio": "<base64>", "sample_rate": 24000, "frame": 1}
<- {"id": 1, "done": true, "frames": 14}
```

- Аудио — base64 от PCM 16 бит, моно, little-endian. Один кусок — один латентный кадр, 80 мс (1920 сэмплов при 24 кГц): воспроизводить можно сразу, не дожидаясь `done`.
- Неизвестная команда: `{"id", "error"}`. Исключение при обработке: `{"error": "Тип: текст"}`, соединение остаётся открытым.
- Генерация последовательна: одна модель, один замок. Запросы нескольких клиентов выполняются по очереди.
- Сервер слушает `127.0.0.1` и не проверяет, кто подключился. Не открывайте порт в сеть: через него любой сможет говорить вашим голосом.

### Клиент на Python

```python
import base64, json, socket
import numpy as np

with socket.create_connection(("127.0.0.1", 8765)) as s:
    f = s.makefile("rwb")
    f.write((json.dumps({"id": 1, "cmd": "speak", "text": "Привет!"}, ensure_ascii=False) + "\n").encode())
    f.flush()
    chunks = []
    for line in f:
        msg = json.loads(line)
        if msg.get("done") or "error" in msg:
            break
        chunks.append(np.frombuffer(base64.b64decode(msg["audio"]), dtype="<i2"))
    pcm = np.concatenate(chunks)            # 24 кГц, int16
```

### Клиент на JavaScript (Node.js)

```js
const net = require("net");
const sock = net.connect(8765, "127.0.0.1");
let buf = "";
const pcm = [];
sock.on("data", (d) => {
  buf += d.toString("utf8");
  let i;
  while ((i = buf.indexOf("\n")) >= 0) {
    const msg = JSON.parse(buf.slice(0, i));
    buf = buf.slice(i + 1);
    if (msg.audio) pcm.push(Buffer.from(msg.audio, "base64"));   // PCM16 LE, 24 кГц
    if (msg.done) { require("fs").writeFileSync("out.pcm", Buffer.concat(pcm)); sock.end(); }
  }
});
sock.write(JSON.stringify({ id: 1, cmd: "speak", text: "Привіт!", language: "uk" }) + "\n");
```

### Клиент на Go

```go
conn, _ := net.Dial("tcp", "127.0.0.1:8765")
defer conn.Close()
req, _ := json.Marshal(map[string]any{"id": 1, "cmd": "speak", "text": "Привет!"})
conn.Write(append(req, '\n'))
sc := bufio.NewScanner(conn)
sc.Buffer(make([]byte, 1<<20), 1<<20)
for sc.Scan() {
    var msg struct {
        Audio string `json:"audio"`
        Done  bool   `json:"done"`
        Error string `json:"error"`
    }
    json.Unmarshal(sc.Bytes(), &msg)
    if msg.Done || msg.Error != "" { break }
    pcm, _ := base64.StdEncoding.DecodeString(msg.Audio) // PCM16 LE, 24 кГц
    _ = pcm
}
```

Проверка без кода: `echo '{"id": 1, "cmd": "voices"}' | nc 127.0.0.1 8765`.

## 4. Язык речи: русский и украинский

Язык реплики выбирается по первому заданному из:

1. аргумент вызова: `Nova.speak(…, language: uk)`, `session.say(…, language="uk")`, поле `"language"` запроса сервера, `synthesize.py --language uk`;
2. поле голоса: `language: uk` в DSL, `SpeechSession(language="uk")`;
3. `auto` (или ничего): по буквам текста — `і ї є ґ` → uk, `ы э ъ ё` → ru;
4. если букв-признаков нет («так», «добре», «ну») — язык прошлой реплики сессии;
5. в начале сессии — первый язык модели (`model.languages`).

Модель на один язык принимает только его: `language: uk` для русской модели — ошибка, а не тихий русский синтез. Какие языки знает чекпоинт, показывает `synth.languages`.

В Live-режиме язык ответа задаёт «мозг». `run_voice.py --language auto` просит LLM отвечать на языке собеседника. Whisper (`--transcribe hf:openai/whisper-large-v3`) при `--language auto` сам определяет язык, а при `ru` или `uk` распознаёт только его. GigaAM понимает только русский.

Архитектура языкового условия — [01_ARCHITECTURE](01_ARCHITECTURE.md), раздел 11; данные — [03_DATA](03_DATA.md), раздел 8.
