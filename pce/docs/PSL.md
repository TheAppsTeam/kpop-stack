# PSL: Procedural Scene Language, справочник v0.2

```text
document := block*
block    := IDENT ( '(' "name" ')' )? '{' item* '}'
item     := IDENT ':' value | block | key    // ',' и ';' — необязательные разделители
key      := 10s ':' value curve?             // ключевой кадр, только внутри animate("…")
value    := 12 | 12.5 | 35mm | 2min | "text" | ident | 23:30 | [x, y, z]
```

Комментарии: `// ...` и `# ...`. Значения вне диапазона приводятся к границе с предупреждением. Неизвестные свойства, неверные типы и единицы, ссылки на несуществующие объекты — ошибки с номером строки и подсказкой.

## scene("name")

| Свойство | Тип | По умолчанию |
|---|---|---|
| `seed` | целое | 1 |
| `duration` | секунды (`s`, `min`) | 10 |
| `style` | `low_poly` `cel` `stylized` `realistic` `cinematic` | `stylized` |
| `quality` | `low` `medium` `high` `adaptive` | `adaptive` |

Вложенные блоки: `world`, `environment`, `audio` (по одному); `vehicle`, `object`, `camera` (сколько угодно).

## world

| Свойство | Тип | По умолчанию |
|---|---|---|
| `type` | `procedural_city` `open_field` | `procedural_city` |
| `area` | метры, сторона квадрата (`m`, `km`) | 1000 |
| `buildings` | 0–20000 | 300 |
| `architecture` | `modern` `classic` `mixed` | `modern` |
| `density` | 0–1 | 0.7 |
| `trees` | 0–1 | 0.3 |
| `road_width` | метры | 14 |

## environment

| Свойство | Тип | По умолчанию |
|---|---|---|
| `time` | `HH:MM` | 12:00 |
| `weather` | `clear` `cloudy` `rain` `snow` `fog` | `clear` |
| `rain_intensity` | 0–1 (интенсивность дождя или снега) | 0.5 |
| `fog`, `wind` | 0–1 | 0.05, 0.2 |
| `exposure` | 0.1–8 | 1 |
| `shadows` | `true` `false` (тени от солнца и луны) | `true` |
| `bloom` | 0–1 (свечение ярких источников) | 0.5 |
| `reflections` | отражения в экранном пространстве: мокрый асфальт (сила зависит от дождя), лак и металл машин; стили `stylized` и выше | `true` |

## vehicle("name")

`generator` (`sedan` `suv` `truck`), `color` (имя или `"#rrggbb"`), `material` (`matte` `metallic` `glossy`), `speed` (км/ч; `ms` — м/с), `follow: main_road`, `lane` (смещение по X, м), `start_offset` (м), `headlights` (`true` `false`: фары и стоп-сигналы светят на сцену; днём слабее) — по умолчанию `true`.

## object("name")

`shape` (`box` `sphere` `cylinder`), `position: [x, y, z]`, `size: [x, y, z]`, `rotation` (градусы), `color`, `material`, `emissive` (0–50).

## camera

| Свойство | Тип | По умолчанию |
|---|---|---|
| `lens` | мм (полный кадр) | 35 |
| `movement` | `static` `crane_down` `crane_up` `dolly_in` `dolly_out` `orbit` `follow` `flyover` | `orbit` |
| `target` | имя vehicle или object | — |
| `start`, `end` | секунды | 0, `duration` |
| `distance` | множитель расстояния | 1 |
| `position` | `[x, y, z]` для `static` | — |
| `depth_of_field` | глубина резкости по модели тонкой линзы (полнокадровый сенсор) | `false` |
| `aperture` | диафрагменное число f/N: 1.4 — сильное размытие фона, 16 — почти всё резко | 2.8 |
| `focus` | дистанция фокуса, м; по умолчанию автофокус на `target` | авто |
| `motion_blur` | смаз движения: в превью — от движения камеры, в экспорте — честный, из 8 подкадров внутри выдержки | `false` |
| `shutter` | угол обтюратора, градусы: выдержка = shutter / 360 / fps (180° — киношный стандарт) | 180 |

Несколько блоков `camera` — монтажные планы: активен последний с `start ≤ t`.

## audio

`rain`, `traffic`, `engine`, `wind`: `procedural` | `off`; `spatial` (HRTF); `reverb`: `environment` | `none`; `volume` 0–1.

## animate("свойство"): ключевые кадры

Любое свойство `environment`, `camera`, `vehicle`, `object` и `audio` может меняться во времени. Блок `animate` пишется внутри того блока, чьё свойство меняется:

```text
environment {
    time: 23:30
    animate("time") { 0s: 23:30  100%: 05:40 }             // ночь → рассвет за весь фильм
    animate("rain_intensity") { 0s: 0.8  40s: 0.8  60s: 0 } // дождь держится, потом стихает
    animate("weather") { 0s: rain  75%: cloudy }           // перечисления переключаются в момент ключа
}
vehicle("taxi") { speed: 0  animate("speed") { 0s: 0  6s: 80 ease_in } }   // трогается с места
camera {
    movement: static
    target: taxi
    animate("position") { 0s: [10, 2, -30]  8s: [0, 25, 10]  20s: [-20, 60, 120] }  // сплайновый путь камеры
}
```

| Что | Как |
|---|---|
| Время ключа | секунды (`10s`, `1.5s`, `2min`, `500ms`, число без единиц — секунды) или процент длительности (`50%`) |
| Значение | в синтаксисе самого свойства: число, `23:30`, `[x, y, z]`, цвет, `rain`, `true`, имя объекта |
| Кривая трека | `curve: smooth` (по умолчанию), `linear`, `ease_in`, `ease_out`, `ease_in_out`, `step` |
| Кривая сегмента | слово после ключа задаёт кривую отрезка, который *заканчивается* этим ключом: `6s: 80 ease_in` |

- `smooth` — монотонный кубический сплайн: проходит через ключи не останавливаясь, мягко стартует и финиширует и никогда не выходит за значения ключей (дождь не станет отрицательным, удерживаемое значение удерживается).
- Перечисления, `true`/`false` и имена (`weather`, `headlights`, `target`) держат значение до следующего ключа.
- Время суток всегда идёт вперёд: `23:30 → 05:40` проходит через полночь.
- До первого ключа держится первое значение, после последнего — последнее. Анимация перекрывает статическое свойство.
- Скорость машины интегрируется точно: путь всегда согласован с кривой скорости, без скачков.
- Анимированный `object` двигается каждый кадр (остальные объекты запекаются в мир).
- Нельзя анимировать: `world` целиком, `camera.start/end`, `vehicle.generator/follow/start_offset`.

## Патчи

Патч — тот же PSL. Блок верхнего уровня, отличный от `scene`, применяется внутри сцены. Блоки сопоставляются по `kind` и имени; свойства заменяются; `remove: true` удаляет блок.

```text
environment { weather: snow }          // меняет одно свойство
vehicle("taxi") { color: yellow }      // добавляет новый блок
camera { remove: true }                // удаляет блок
environment { animate("time") { 30s: 02:00 } }        // добавляет или заменяет один ключ (по времени)
environment { animate("time") { remove: true } }      // убирает анимацию
```
