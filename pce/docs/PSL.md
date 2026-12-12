# PSL: Procedural Scene Language, справочник v0.1

```text
document := block*
block    := IDENT ( '(' "name" ')' )? '{' item* '}'
item     := IDENT ':' value | block          // ',' и ';' — необязательные разделители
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

## Патчи

Патч — тот же PSL. Блок верхнего уровня, отличный от `scene`, применяется внутри сцены. Блоки сопоставляются по `kind` и имени; свойства заменяются; `remove: true` удаляет блок.

```text
environment { weather: snow }          // меняет одно свойство
vehicle("taxi") { color: yellow }      // добавляет новый блок
camera { remove: true }                // удаляет блок
```
