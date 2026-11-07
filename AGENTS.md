# Правила работы с проектом

- Сначала определить критерии качества, затем проверить по ним результат и исправить слабые места перед ответом.
- Для кратких пояснений хода работы использовать `## Размышление`, для промежуточных итогов — `## Итог`, для окончательного ответа — `## Ответ`.
- Отвечать по-русски, кратко и структурированно. Важные выводы выделять **жирным**.

## Слияние веток

- Сливать pull request только через **Rebase and merge**; merge-коммиты и squash запрещены.
- Перед локальным слиянием перебазировать рабочую ветку на актуальную целевую ветку (`git fetch origin`, затем `git rebase origin/<целевая-ветка>`). В целевой ветке выполнять только `git merge --ff-only <рабочая-ветка>`.
- При обновлении ветки через `git pull` обязательно использовать `--rebase`.

## Терминология и размер задач

- В интерфейсе, логах и документации **чанк** (`chunk`) — 8³ вокселей (0,8 м), **регион** (`region`) — 32³ вокселя (3,2 м). Слово `brick` пользователю не показывать. В существующем коде внутренние типы пока называются `Brick` и `Chunk` соответственно.
- Разделять единицы хранения, активности симуляции, задач рабочего потока и отрисовки. Мелкий чанк не требует отдельной задачи, блокировки, загрузки на GPU или команды отрисовки.
- Сохранять мелкие маски активности внутри более крупных задач, пропуская неподвижные участки. Размеры задач подбирать по измерениям расходов на планирование, обработку границ и полезной работе, а не только по числу чанков. Изменение размера задач не должно менять скорость производства или сохранение материала.

## Долгие стресс-тесты (опциональны)

- Стресс-тесты **не входят в обязательный набор проверок**: обычная проверка — сборка, `cargo test` и короткие сценарии. Запускать их только по просьбе пользователя или когда без них нельзя оценить риск.
- Уместны после изменений, способных повлиять на нагрузку: масштаба мира или размера вокселя; рендера, шейдеров, GPU-памяти и подгрузки; физики, гравитации и столкновений; симуляции; производственных зданий, конвейеров, элеваторов, портов, скоростей и потоков материалов; новых механик, увеличивающих объём работы.
- Если стресс-тест не запускался, не выдавать производительность за проверенную: прямо указать, что прогона не было.
- Работу производств и зданий на большом масштабе одна линия не подтверждает; при запуске выбирать сценарий и масштаб под изменённую подсистему.
- Не повторять успешный длительный прогон без новых связанных изменений, найденной ошибки или неразрешённого риска.

## Как измерять и описывать производительность

- **Симуляция отдельно:** измерять без рендера время тика p50/p99/max, вклад сыпучих материалов и машин, фактическую частоту обновления, объём обработанной и отложенной работы. Если включён бюджет, явно указывать его и замедление обновлений. Для производства учитывать перенос материалов и выпуск в единицу времени: короткий тик сам по себе не доказывает работу всей фабрики в полном темпе.
- **Рендер отдельно:** измерять неизменяющийся снимок мира при остановленной симуляции; отдельно указывать GPU-время проходов и время полного кадра рендера. Разделять прогрев/подгрузку и установившийся режим.
- **Совместный режим отдельно:** измерять реальный FPS полного цикла с работающей симуляцией, физикой игрока, обменом снимками и загрузками на GPU. Указывать, это окно игры или offscreen-прогон, наличие UI/vsync, фактическую частоту симуляции. Не выдавать `1000 / время GPU` за FPS всей игры.
- Для сравнения фиксировать размер вокселя, масштаб, число реально построенных линий и машин, разрешение, длительность, прогрев, режим бюджета и оборудование. Пропущенные линии указывать явно.
- Не объявлять улучшение производительности только из-за уменьшения объёма обработанной работы. Вместе с задержками показывать отложенную работу и последствия для темпа производства.
- Если прогон завершился ошибкой, нехваткой памяти или не построил весь сценарий, сообщать это прямо. Не придумывать FPS и не считать такой прогон успешным.
- Сохранять команды воспроизведения и логи. В ответе давать краткий отчёт с раздельными результатами симуляции, рендера и совместного режима.

## Чистота рабочей папки

- Сборки, тесты, прогоны, скриншоты, логи, патчи и временные скрипты **не оставляют файлов в репозитории**. Всё временное пишется в системную временную папку (`$env:TEMP\voxel-industry\<задача>` или scratchpad сессии); пути вывода (`--capture`, `--out`, `tee`, `> file`) задавать туда.
- Единственная папка сборки — `target/` (одна, без `CARGO_TARGET_DIR` внутри репозитория и без побочных `target/<имя-проверки>`). Для изолированной сборки использовать `CARGO_TARGET_DIR` во временной папке и удалять её после проверки.
- Не создавать git worktree внутри репозитория (`.claude/worktrees`): после слияния ветки worktree удалять вместе с его `target`.
- После работы проверить `git status --short`: в нём должны быть только намеренные правки. Результаты, которые нужны навсегда, оформляются кратким отчётом в `docs/`, а не сырыми логами и PNG.

## Маршрутизация по проекту

Сначала открывать файл из таблиц ниже, а не искать по репозиторию. Названия указаны без номеров строк (они устаревают): внутри файла искать символ через Grep. Если файл или символ не найден, карта устарела — исправить её в этой же задаче.

### Верхний уровень

- `crates/` — весь код (workspace `crates/*`, версия и общие зависимости в корневом `Cargo.toml`).
- `assets/` — файлы, которые игрок может править рядом с exe (`materials.ron`, `progression.ron`, `impostors.ron`, `footprint.mask`), модели `models/*.glb`, звук `audio/*.ogg`.
- `docs/` — планы и отчёты по рендеру и производительности; `scripts/` — Python-утилиты упаковки и замеров; `diagnostics/` — архив старых проверок (только читать, новые сюда не класть).
- `.github/workflows/release.yml` — сборка macOS ARM64 в CI (Windows и Linux собираются локально).
- Игнорируются и пересоздаются: `target/`, `dist/`, `shots/`, `assets/graphics.user.ron`, `assets/saves/`, `examples/` (локальные артефакты, не код).

### Задача → куда идти

| Задача | Файл (символ) |
|---|---|
| Размер вокселя, блока здания | `vi_core/src/units.rs` (`WORLD_VOXEL_SIZE_M`, `BUILDING_BLOCK_SIZE_M`) |
| Размер и параметры мира, рельеф, слои | `vi_core/src/config.rs` (`WorldConfig`, `TerrainConfig`); генерация — `vi_world/src/generator.rs`; панель в игре — `vi_game/src/worldgen.rs` |
| Материалы (цвет, твёрдость, цена, продукт разлома) | `assets/materials.ron` + `vi_core/src/material.rs` (`Material`, `MaterialRegistry`) |
| Хранение вокселей, чтение/запись, пробуждение симуляции | `vi_world/src/world.rs` (`World::get/set/wake_*/drain_*`), `chunk.rs` (`Brick` = чанк 8³, `Chunk` = регион 32³) |
| Материальное ядро DAG, общие узлы и инкрементальные маски | `vi_world/src/dag.rs` (`MaterialDag`, `DagSnapshot`, `DagDelta`); GPU-подключение — `vi_render/src/voxel_buffers.rs` |
| Луч по миру (прицел, выбор блока) | `vi_world/src/raycast.rs` |
| Летящие вокселя (выбросы, поток при полёте) | `vi_world/src/debris.rs`, `flight.rs`, `sand_ball.rs` |
| Правила сыпучего материала, гравитация клеточного автомата | `vi_sim/src/lib.rs`, `gravity.rs` (таблица соседей) |
| Давление подошвы, след ботинка | `vi_sim/src/footprint.rs` + `assets/footprint.mask`; `vi_core/src/pressure.rs` |
| Гравитация Луны, потеря массы, вращение, орбита, небо | `vi_moon/src/` (`ledger.rs` учёт массы, `body.rs` поле, `spin.rs`, `orbit.rs`, `profile.rs`); в тике — `vi_game/src/moon_step.rs` |
| Движение игрока, капсула, столкновения, реактивный ранец | `vi_physics/src/lib.rs`; ввод и шаги — `vi_game/src/game.rs` (`Game::update`) |
| Инструменты (бур, молоток, лопата, пылесос, динамит), рюкзак | `vi_game/src/tools.rs` (`Tool`); взрывы — `vi_game/src/blast.rs`, `vi_machines/src/mining.rs` |
| Здания: бур, ракета, контейнер, компрессор, платформа | `vi_machines/src/machines.rs` (`MachineKind`), `machines/{flat,ground,rocket}.rs` |
| Правила постановки зданий, автоподъём | `vi_machines/src/machines/ground.rs`, `flat.rs`, `vi_machines/src/placement.rs`; режим строительства — `vi_game/src/build.rs`, `build_pose.rs` |
| Стартовая площадка в кратере | `vi_game/src/game.rs` (`Game::install_starting_capsule`), `vi_machines/src/machines.rs` (`place_crater_capsule_site`), `vi_machines/src/machines/rocket.rs` (`pad_colliders`, `capsule_colliders`) |
| Цены, квоты, награды, уровни ранца | `assets/progression.ron` + `vi_machines/src/progression.rs` |
| Ракета и продажа материала | `vi_machines/src/machines/rocket.rs`, меню — `vi_game/src/hud.rs` (`rocket_menu`) |
| Приёмники квоты на платформе, зоны захвата и их отображение | `vi_machines/src/machines/rocket.rs` (`PAD_INTAKES`), `machines.rs` (`rocket_receiver_zones`, `advance`); отладочные контуры — `vi_game/src/hud.rs` |
| Первое прибытие и обучение | `vi_game/src/tutorial.rs` (`Tutorial`, `LandingCapsule`), `game.rs` (`update_tutorial`, `model_instances`), `hud.rs` (`tutorial_overlay`); сохранение этапа — `save.rs`, `save_file.rs` |
| Пульсирующая обводка материала | `vi_game/src/game.rs` (`highlight_voxels`), `vi_render/src/shaders/world.wgsl` (`same_resource_surface`, `shade_hit_with_normal`) |
| Метеоры | `vi_game/src/meteors.rs` |
| Катаклизм (удар астероида) | `vi_game/src/cataclysm.rs` + `cataclysm/{geometry,physics,sand}.rs` (**только debug-сборка**) |
| Тик симуляции в рабочем потоке, снимки | `vi_game/src/sim_worker.rs`, `game.rs` (`Game::tick`, `poll_simulation`) |
| Главный цикл, окно, ввод, меню Esc | `vi_game/src/app.rs`; главное меню и выбор сохранения — `main_menu.rs`; точка входа — `main.rs` |
| Параметры командной строки | `vi_game/src/args.rs` |
| HUD, меню зданий и ракеты, F3, график кадров | `vi_game/src/hud.rs` |
| Настройки графики и их сохранение | `vi_game/src/graphics.rs` (`GraphicsSettings`, файл `graphics.user.ron`) |
| Пресеты качества, автоподбор по железу | `vi_game/src/quality.rs`; описание — `docs/GRAPHICS_PRESETS.md` |
| Сохранения (формат, автосохранение) | `vi_game/src/save.rs`, `save_file.rs`, `save_container.rs` (`world.sav`); SVDAG — `vi_world/src/svdag.rs`; описание — `docs/SAVES.md` |
| Звук, субтитры звуков, вибрации | `vi_game/src/audio.rs`, `vibrations.rs`, `sound_captions.rs`; модели звука — `assets/audio/` |
| Модели инструментов, игрока, машин | `vi_game/src/tool_model.rs`, `player_model.rs`, `machine_models.rs` |
| Воронка пылесоса | `vi_game/src/suction.rs` → `vi_render/src/vortex.rs` + `shaders/vortex.wgsl` |
| Профилирование, отчёты бенчмарков | `vi_game/src/profiling.rs`, `bench_report.rs`; прогон — `headless.rs` |
| Сценарии для проверок (`--scenario`) | `vi_game/src/scenarios.rs` (**только debug-сборка**) |
| Логи, сбои, версия сборки, телеметрия ОС | `vi_game/src/diagnostics.rs` (+`windows.rs`), `hardware.rs`, `build.rs` |

### Рендер (`vi_render`)

Главный файл — `renderer.rs` (`VoxelRenderer`: `sync` — загрузка мира на GPU, `render` — кадр, `set_objects/set_models/set_vortices`, таймеры проходов, пайплайны режимов). Шейдеры лежат в `vi_render/src/shaders/*.wgsl`; склеиваются через `include_str!`, `common.wgsl` подключается почти везде.

| Тема | Rust | WGSL |
|---|---|---|
| Хранение мира на GPU, раскладка чанков/регионов, диагностический HashDAG (`--hashdag`) | `voxel_buffers.rs` | `common.wgsl` (обход лучом, небо, солнце) |
| Основной проход мира, режимы Standard/Progressive/Samples | `renderer.rs` | `world.wgsl` |
| Cached Progressive: переиспользование пересечений, экранный GI (эталон `--no-hvic`) | `cached.rs` | `cached.wgsl`, `cached_gi.wgsl`, `history_seed.wgsl` |
| HVIC: мировой кэш непрямого света, бюджет лучей, отладочный вид | `hvic.rs` (`Hvic`, `HvicStats`) | `hvic.wgsl` |
| Отладочные виды Alt+F3 (нормали, стоимость лучей, дерево обхода, резидентность, HVIC), `--debug-view` | `vi_game/src/app.rs` (`DebugView`), `renderer.rs` (`structure_debug`, `hvic_debug`) | `world.wgsl` (`structure_color`), `hvic.wgsl` (`fs_hvic_debug`) |
| Samples: бюджет лучей, освещение | `sample_budget.rs`, `sample_lighting.rs` | `sample_lighting.wgsl` |
| Дальнее поле и LOD мира | `clipmaps.rs`, `meshing.rs` | `clipmaps.wgsl`, `common.wgsl` (`lod_level`) |
| Аппаратная трассировка (RT) | `rt/` (`accel.rs` BLAS/TLAS, `occupancy.rs`, `caps.rs`, `frame.rs`, `gi.rs`, `runtime.rs`, `probe.rs`) | `rt_gbuffer.wgsl`, `rt_trace.wgsl`, `rt_light.wgsl`, `rt_gi.wgsl`, `rt/probe.wgsl` |
| Постройки-боксы, детали, ленты | `box_models.rs`, `renderer.rs` | `objects.wgsl` |
| Модели glTF (PBR, скелет, анимация) | `model.rs` (загрузка), `model_gpu.rs` | `model.wgsl`, `model_lighting.wgsl`, `model_shadow.wgsl` |
| SVT текстур моделей, offline baker, UDIM, кеш и feedback | `vi_render/src/vt/` (`VirtualTextureManager`), `bin/vt_bake.rs`, `vi_game/src/svt.rs`; описание — `docs/STREAMING_VIRTUAL_TEXTURES.md` | `virtual_texture.wgsl`, `virtual_texture_sample.wgsl`, `vt_feedback.wgsl` |
| Импосторы (LOD моделей), запекание при сборке | `impostor.rs`, `impostor_gpu.rs`, `impostor_bake.rs` (+`gpu.rs`) | `impostor*.wgsl` |
| Тени моделей (экспериментально) | `scene_shadows.rs` | `model_shadow.wgsl` |
| Частицы, пыль, воронка | `renderer.rs`, `vortex.rs` | `particles.wgsl`, `vortex.wgsl` |
| Тонмаппинг, сетка, гизмо, шлем | `renderer.rs` | `composite.wgsl` |
| Устройство, API, кэш пайплайнов | `gpu.rs`, `shader_cache.rs` | — |
| Экран загрузки | `startup_preview.rs` | `startup_preview.wgsl` |

Новый или изменённый WGSL проверяется при сборке (`vi_render/build.rs`, naga) — GPU для этого не нужен. Тесты рендера лежат внутри файлов (`renderer.rs`, `*_tests.rs`, `rt/tests.rs`, `rt/frame_tests.rs`).

### Крейты и зависимости

```
vi_core                                      (ни от чего не зависит)
vi_moon     → vi_core
vi_world    → vi_core, vi_moon
vi_physics  → vi_core, vi_world
vi_render   → vi_core, vi_world
vi_sim      → vi_core, vi_moon, vi_world
vi_machines → vi_core, vi_moon, vi_world, vi_sim
vi_game     → все крейты (приложение, бинарник voxel-industry)
```

`vi_render` не знает про симуляцию и машины: всё, что ему нужно, передаёт `vi_game` (`SceneParams`, `ObjectInstance`, `ModelInstance`).

| Крейт | Роль |
|---|---|
| `vi_core` | Единицы, материалы, конфигурация мира, шумы, формы столкновений, пути к ресурсам |
| `vi_moon` | Физика Луны как тела: учёт массы, поле тяжести, вращение, орбита |
| `vi_world` | Хранилище вокселей, потоковая подгрузка, генератор, лучи, летящие вокселя |
| `vi_sim` | Клеточный автомат сыпучих материалов (параллельно по чанкам) |
| `vi_physics` | Контроллер первого лица на сферическом мире |
| `vi_machines` | Постройки, добыча и взрывы, прогрессия и экономика |
| `vi_render` | wgpu-рендер: воксели, модели, импосторы, RT, GI |
| `vi_game` | Окно, цикл, HUD, инструменты, сохранения, сценарии, бенчмарки |

### Данные, окружение, сборка

- Переменные окружения: `VI_ASSETS` (папка ресурсов), `VI_DATA` (сохранения и настройки), `VI_LOG_DIR` (логи), `VI_IMPOSTOR_BAKER` (`auto`/`cpu` — как запекать импосторы при сборке).
- `vi_game/build.rs` запекает импосторы по `assets/impostors.ron` через `vi_render` с фичей `impostor-bake` и вшивает коммит в exe; `vi_render/build.rs` проверяет WGSL.
- Только debug-сборка (`cfg(debug_assertions)`): `headless.rs`, `scenarios.rs`, `cataclysm`, флаги `--screenshot`, `--bench-*`, `--scenario`. В release их нет — не искать там.
- Бинарник: `target/debug/voxel-industry(.exe)` после `cargo build -p vi_game`.
- Упаковка: `scripts/package.py` (текущая платформа → `dist/vX.Y.Z/`), `scripts/build-all.py` (все платформы), `scripts/distribution.py` (общий путь вывода).

### Документы (`docs/`): когда читать

| Файл | Читать, если задача про |
|---|---|
| `RENDERING.md` | общий рендер; **много устаревших записей** (ближний растр и старое дальнее поле удалены), смотреть пометки в начале |
| `CACHED_RENDERING.md`, `PROGRESSIVE_RENDERING_PLAN.md`, `SAMPLES_PLAN.md` | режимы Cached Progressive, Progressive, Samples |
| `GRAPHICS_PRESETS.md` | пресеты качества, модель стоимости, автоподбор |
| `SAVES.md` | главное меню, Save ID, world.sav, SVDAG, импорт и восстановление сохранений |
| `VOXEL_ARCHITECTURE.md` | целевая архитектура HashDAG/SVDAG/HVIC, этапы миграции и статус реализации |
| `HASHDAG_GPU_STAGE2.md` | программный GPU HashDAG, формат данных, сравнения Grid/SVO и ограничения этапа 2 |
| `VOXEL_LOD.md`, `IMPOSTOR_LOD.md` | LOD мира и LOD моделей-импостеров |
| `RT_*.md` (`ACCELERATION_STRUCTURES`, `FRAME_PIPELINE`, `BENCHMARK_BASELINE`, `BACKEND_COMPARISON`, `VS_DDA_RESULTS`) | аппаратная трассировка; порядок фаз 3→5 |
| `RENDER_GVOX_COMPARISON.md` | сравнение с gvox_engine |
| `PERFORMANCE.md`, `PROFILING.md` | замеры симуляции, F3, бенчмарки, команды прогонов |
| `SMOOTH_DUST_PLAN.md`, `per-voxel-normals.md` | пыль и режим Smooth, локальные нормали |
| `assets/models/README.md` | экспорт моделей Blockbench/glTF, требования |

### Проверка

Для интерактивной проверки запускай копию debug-приложения из отдельной временной папки: это позволяет пересобрать `target/debug/voxel-industry.exe`, пока копия работает. Каждый запуск получает собственные ресурсы и сохранения: игра создаёт в папке ресурсов служебный маркер и может восстанавливать встроенные файлы.

```powershell
cargo build -p vi_game
if ($LASTEXITCODE -ne 0) { return }
$viRunDir = Join-Path $env:TEMP ("voxel-industry\debug-run-" + [guid]::NewGuid())
New-Item -ItemType Directory -Force -Path $viRunDir | Out-Null
Copy-Item -LiteralPath (Join-Path $PWD 'target\debug\voxel-industry.exe') -Destination (Join-Path $viRunDir 'voxel-industry.exe')
Copy-Item -LiteralPath (Join-Path $PWD 'assets') -Destination (Join-Path $viRunDir 'assets') -Recurse
$env:VI_ASSETS = Join-Path $viRunDir 'assets'
$env:VI_DATA = Join-Path $viRunDir 'data'
$env:VI_LOG_DIR = Join-Path $viRunDir 'logs'
& (Join-Path $viRunDir 'voxel-industry.exe')
```

Переменные действуют в текущем PowerShell: для запуска с обычными сохранениями не задавай `VI_DATA` или используй существующую папку данных только намеренно. После закрытия копии временный каталог можно удалить.

```powershell
cargo build -p vi_game                 # сборка (debug, opt-level = 2)
cargo test --workspace                 # обычный набор
cargo test -p vi_render -- --ignored   # GPU-тесты (нужен Vulkan, часть требует ray query)
cargo test --workspace --features vi_render/impostor-bake   # с проверкой запекания
python -m unittest discover scripts    # тесты Python-скриптов (нужен Pillow)
```

Короткий кадр: `target/debug/voxel-industry --screenshot $env:TEMP\voxel-industry\<задача>\shot.png --scenario <имя>`. Бенчмарки: `--bench-frames`, `--bench-render`, `--bench-sim`, сценарии `--bench-scenario static-world|factory|many-models|voxel-flow|smoke|full-simulation|moon-surface|cave|mass-destruction`. Полный список флагов — `args.rs`.

### Ловушки

- Названия `Brick`/`Chunk` в коде не совпадают с терминами для пользователя (см. «Терминология»).
- Сценарии `transport`, `visual`, `chain`, `pit`, `factory` помечены как ожидающие переделки; конвейеры удалены, документы `diagnostics/conveyor-*` исторические.
- `diagnostics/` содержит старые логи и PNG; новые результаты туда не добавлять (см. «Чистота рабочей папки»).
