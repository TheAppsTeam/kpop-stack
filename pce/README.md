# PCE: Procedural Cinematic Engine

Собственный нативный WebGPU-движок для генерации и редактирования 3D-видео с помощью AI.
Без Three.js, Babylon.js, Unity и Unreal: только TypeScript, WebGPU и WGSL.

> Мы храним формулу фильма, а не сам фильм.

![Один мир, четыре стиля: low poly, cel, stylized, realistic](docs/img/styles.jpg)

*Один и тот же мир, камера и машина. Меняется только слой стиля: low poly (LOD 0), cel, stylized, realistic. Кадры сняты headless-рендером движка.*

![Night City: сцена из примера PSL](docs/img/night-city.jpg)

*«Night City»: дословно сцена из примера PSL ниже. 2 500 процедурных объектов, дождь, ночное освещение, процедурные окна. Ни одного файла модели или текстуры.*

## Что уже работает (v0.1, вертикальный срез)

| Слой | Состояние |
|---|---|
| **PSL**: язык сцен | Лексер, парсер, схема, валидатор с номерами строк и подсказками «did you mean», единицы (`35mm`, `2min`, `3km`, `10ms`), время (`23:30`), патчи (`applyPatch`), принтер |
| **Генераторы** | Город (здания, дорога, тротуары, разметка, фонари, деревья), открытое поле, транспорт (sedan / suv / truck), произвольные объекты |
| **PLOD** | Икосфера и цилиндры на 6 уровнях, выбор уровня по экранному размеру, адаптивный bias по времени кадра |
| **WebGPU-рендер** | Инстансинг, MSAA 4×, frustum и fog culling, небо, звёзды, осадки целиком на GPU, процедурные окна в шейдере |
| **Слой стиля** | `low_poly`, `cel`, `stylized`, `realistic` (GGX PBR), `cinematic` (ACES, виньетка, зерно) переключаются без перегенерации |
| **Таймлайн** | Состояние кадра — чистая функция `(сцена, t)`: перемотка и повторяемость; камеры crane, dolly, orbit, follow, flyover, static |
| **Окружение** | Время суток → солнце, луна, небо, туман; погода clear / cloudy / rain / snow / fog |
| **Звук** | Дождь, ветер, трафик, двигатель (HRTF, тон зависит от скорости), синтезированная реверберация. Без аудиофайлов |
| **Редактор** | PSL-код, живое превью, дорожки событий, панель патчей, переключатели стиля и LOD, статистика, экспорт WebM |
| **AI-режиссёр** | Запрос текстом → Claude пишет PSL → движок проверяет → ошибки с номером строки и подсказкой уходят обратно → модель исправляет (до 3 попыток). Правки приходят патчами. Системный промпт генерируется из схемы языка |
| **Headless** | `Renderer.create(null)` + `readPixels()`: рендер в текстуру, основа покадрового экспорта |

Размер: **54 КБ** минифицированного JS (**22 КБ** gzip) на весь движок и редактор. SDK Anthropic (434 КБ) грузится отдельно, только при первом обращении к AI.

## Запуск

```bash
cd pce
npm install
npm run dev      # http://localhost:8000 (нужен браузер с WebGPU)
npm test         # 26 тестов: язык, патчи, LOD, детерминизм, цикл AI-режиссёра
npm run typecheck
npm run build    # dist/pce.js
```

## AI-режиссёр

1. В PCE Studio откройте «Model settings» и вставьте API-ключ Anthropic (ключ из [Claude Console](https://platform.claude.com/settings/keys)).
2. Опишите сцену или изменение и нажмите Generate (или Ctrl+Enter).

Если сцена уже открыта, модель присылает патч, а не всю сцену. Галочка «новая сцена» просит начать заново. По умолчанию используется `claude-opus-5-5` с effort `medium`. Если классификатор безопасности отклонит запрос, API сам повторит его на подходящей резервной модели (`fallbacks: "default"`).

Ключ хранится только в этом браузере (без галочки «запомнить» — до закрытия вкладки) и уходит напрямую в API Anthropic. PCE Studio — локальный инструмент: не публикуйте страницу с ключом, для общего доступа вызов нужно перенести на свой сервер.

Подключить другую модель (локальную или облачную) можно, реализовав интерфейс `SceneModel` из `src/ai/director.ts`: одна функция `complete(system, turns)`, возвращающая текст.

## Пример

```text
scene("Night City") {
    seed: 84721
    duration: 30
    style: cinematic
    world { type: procedural_city  area: 4000  buildings: 1200  density: 0.85 }
    environment { time: 23:30  weather: rain  rain_intensity: 0.75  fog: 0.12 }
    vehicle("hero_car") { generator: sedan  color: black  material: metallic  speed: 45 }
    camera { lens: 35mm  movement: crane_down  target: hero_car  start: 0  end: 30 }
}
```

AI присылает не всю сцену, а только изменения:

```text
environment { weather: snow }
vehicle("taxi") { generator: suv  color: yellow }
vehicle("hero_car") { remove: true }
```

## Документация

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): слои, поток данных, принципы
- [docs/PSL.md](docs/PSL.md): справочник языка
- [docs/ROADMAP.md](docs/ROADMAP.md): 9 этапов и статус каждого
