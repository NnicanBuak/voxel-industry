# Динамическая воронка: проверка ТЗ

## Критерии качества и результат

| Критерий | Проверка |
|---|---|
| Отдельные неодинаковые пространственные ленты вместо ровной оболочки | 16 лент с разными фазами, длинами, временем жизни, скоростью и кривизной; снимки `vortex-final.png`, `vortex-empty.png` |
| Непрерывное движение к соплу без общего сброса | GPU-проверка 90 последовательных кадров, несколько циклов рождения/поглощения лент |
| Узкая область у сопла | Радиус берётся из модели каждого уровня с учётом масштаба 0,3; финальные снимки после этой правки |
| Плавная реакция на один и несколько вокселей | Взвешенная ось, отдельные локальные влияния, сглаживание 0,18 с; unit-тесты и сцены `suction-one`, `suction-many` |
| Поглощение не сбрасывает эффект | Исчезнувшие влияния затухают на последней относительной позиции; unit-тест |
| Поворот сопла не переворачивает спираль | Перенос поперечного базиса с соплом; unit-тест пересечения мировой оси |
| Перекрытие только реальных фрагментов | Общий Depth32Float, GreaterEqual, запись глубины отключена; GPU-тест передней/задней поверхности и центрального препятствия |
| Боковые ленты сохраняются возле крупного объекта | Побитовое сравнение пикселей вне центрального препятствия в GPU-тесте; `vortex-occlusion-final.png` |
| Мягкие края и пересечения | Premultiplied alpha, затухание ширины/концов/жизни, soft fade по линейной глубине |
| Нет постоянной пересборки мешей на CPU | Общий индексный буфер, процедурные вершины в шейдере, один instanced draw на воронку |
| Ограниченная работа и память | 17 точек оси, 32 пространственные группы влияний, переиспользуемые массивы; тест 10 000 входных вокселей без расширения числа групп |
| Настройка без переписывания кода | `assets/vacuum_vortex.ron`, включён в извлечение встроенных ресурсов и упаковку; тест чтения файла |

## Проверки сборки и тестов

- `cargo build -p vi_game`: успешно (`vortex-build.log`).
- `cargo check -p vi_game`: успешно (`vortex-check.log`).
- `cargo test -p vi_render vortex::tests -- --include-ignored --nocapture`: 6/6, включая реальный GPU и анимацию 90 кадров (`vortex-focused-tests.log`).
- `cargo test -p vi_render vulkan_sparse_timer_queries_survive_pass_changes -- --ignored --nocapture`: успешно, включая новый индекс GPU-таймера (`vortex-timer-gpu-tests.log`).
- Обычные тесты: vi_game 126/126, vi_render 31/31; vi_world 34/34 (`vortex-final-tests.log`, `vortex-world-tests.log`). Пропущенные GPU/служебные тесты отмечены в логах.
- Общий `cargo test --workspace` не зелёный: vi_machines — `elevator_buckets_scoop_at_the_foot_and_the_head_throws_out_its_front`, `forty_eight_belt_lines_deliver_their_full_load_without_loss` (`vortex-workspace-tests.log`).
- Отдельный запуск оставшихся библиотек: vi_physics — `small_voxel_stairs_keep_the_camera_smooth_and_feet_in_contact`, `walking_starts_and_stops_with_the_keys` (`vortex-library-tests.log`); vi_sim — `falling_across_an_area_boundary_does_not_spread_simulation_beyond_it`, `removing_support_wakes_a_sleeping_grain_across_a_chunk_boundary` (`vortex-final-tests.log`). Эти падения наблюдались и при предыдущей правке воронки; исходники физики, машин и симуляции в этой задаче не редактировались.
- Release-сборка не смогла заменить `target/release/voxel-industry.exe`: отказ доступа. Повтор вне песочницы дал ту же ошибку (`vortex-release-build.log`). Обновлённый исполняемый файл — `target/debug/voxel-industry.exe`.
- `git diff --check` для изменённых файлов: успешно.

## Визуальная проверка

Успешно созданы и просмотрены offscreen-снимки:

- `vortex-empty.png`: пустой поток, стандартный рендер.
- `vortex-many.png`, `vortex-final.png`: несколько летящих вокселей; второй снимок использует итоговый радиус сопла.
- `vortex-occlusion.png`, `vortex-occlusion-final.png`: крупный блок, центральная часть закрыта, боковые ленты видимы; второй снимок итоговый.
- `vortex-one-cached-half.png`: один летящий воксель, cached-режим, render scale 0,5. Этот снимок сделан до уточнения радиуса сопла; проверяет совместимость прохода с cached и уменьшенным разрешением.

Интерактивное окно вручную не проверялось. Последовательная анимация проверена GPU-тестом; движение летящих вокселей в игровых снимках зафиксировано.

## Производительность: режимы разделены

- **Симуляция:** не измерялась; бюджет и темп производства не оценивались. Эффект не меняет учёт материала и игровые скорости.
- **Рендер неподвижного снимка:** Ryzen 5 7600, Intel Arc B580, Vulkan, driver 101.8864; dev-сборка, воксель 0,1 м, радиус мира 512 вокселей (51,2 м), 960×720, scale 1,0, standard, GI выключен. Одна воронка, 16 лент, до 32 сегментов, 7 летящих вокселей; 0 производственных линий и машин, 0 резидентных регионов (процедурное представление мира). Симуляция/подгрузка/UI/vsync выключены.
- После 30 кадров прогрева измерено 40 кадров, около 0,40 с: полный кадр offscreen-рендера p50 **9,89 мс**, p99/max **13,85 мс**. GPU последнего кадра: мир **9,09 мс**, объекты **0,15 мс**, воронка **0,02 мс**, composite **0,04 мс**; сумма показанных GPU-проходов **9,30 мс**. Это короткая диагностическая выборка, без сравнения с прежним эффектом; улучшение производительности не заявляется. Лог: `vortex-frozen-render.log`.
- **Совместный режим:** FPS игры с симуляцией, физикой игрока и UI не измерялся. Результат неподвижного снимка за него не выдаётся.
- Стресс-тесты не запускались.

## Воспроизведение (PowerShell, корень проекта)

```powershell
$env:VI_ASSETS = Join-Path $PWD 'assets'
New-Item -ItemType Directory -Force diagnostics/vortex-tmp | Out-Null
$env:TEMP = Join-Path $PWD 'diagnostics/vortex-tmp'
$env:TMP = $env:TEMP
cargo build -p vi_game
cargo test --workspace
cargo test -p vi_render vortex::tests -- --include-ignored --nocapture
cargo test -p vi_render vulkan_sparse_timer_queries_survive_pass_changes -- --ignored --nocapture

$env:RUST_LOG = 'info'
.\target\debug\voxel-industry.exe --radius 512 --scenario suction-many --ticks 35 --size 960x720 --render-mode standard --no-gi --bench-render 40 --screenshot diagnostics/vortex-final.png

$env:VI_CAPTURE_WARMUP = '8'
.\target\debug\voxel-industry.exe --radius 512 --scenario suction-occlusion --ticks 35 --size 960x720 --render-mode standard --no-gi --screenshot diagnostics/vortex-occlusion-final.png
.\target\debug\voxel-industry.exe --radius 512 --scenario suction-one --ticks 35 --size 960x720 --render-mode cached --render-scale 0.5 --no-gi --screenshot diagnostics/vortex-one-cached-half.png
```

Параметры читаются при запуске. Для настройки нужно редактировать RON в выбранном `VI_ASSETS` либо в каталоге `assets` рядом с exe, затем перезапускать игру.
