# Проверка Greedy Meshing и отбора quad — 01.11.2026

Критерии: объединять только сопланарные грани одного материала; сохранять поверхность,
материал и подсветку отдельных вокселей; обновлять разрушенные и восстановленные участки;
отбирать геометрию до растрового draw; менять покрытие wireframe вместе с Near Rasterization;
удалить режим Smooth, сохранив чтение старых настроек.

## Изменения

- GPU Greedy Meshing: прямоугольники внутри срезов региона 32³; обычные грани и greedy
  используют общий формат из двух u32. Переключение режима сбрасывает кэш геометрии.
- Вычислительный проход каждый кадр отбирает грани по стороне, радиусу, экрану и площади
  проекции >= 2 внутренних пикселей². Пересечения ближней плоскости сохраняются консервативно.
  Только выбранные индексы попадают в indirect draw. Маленькие поверхности остаются в трассировке.
- Удалены настройка/CLI Smooth, его шейдеры, GPU-объём, ветви пересечения и варианты конвейеров.
  Освещение по нормалям и обычные дальние LOD сохранены.
- Greedy Meshing по умолчанию выключен. Галочка включает Near 128 вокселей, если был Off.
  Явный CLI `--raster-near 0` сохраняет приоритет.

## Проверки

- `cargo build -p vi_game`: успешно; build.rs валидирует WGSL через naga.
- `cargo test --workspace --no-fail-fast`: 355 успешно, 7 ошибок, 26 пропущено.
  Игра: 133 успешно; рендер: 30 успешно, 17 GPU-тестов по умолчанию пропущены.
  Ошибки находятся в неизменённых crates vi_machines (2), vi_moon (1), vi_physics (2), vi_sim (2).
  Список и причины: greedy-meshing-tests.log. Изменения рендера эти crates не затрагивают.
- Native Vulkan regression `near_raster_matches_tracing_after_incremental_edits`: успешно.
  Сравнивает обычный растр, greedy и трассировку, уменьшение разрешения, радиусы,
  локальное разрушение/строительство и отключение greedy. Допуск: <0,5% пикселей с отличием >16/255.
  Сцена vi_world::test_util::small_world(64), 256×256, render scale 1 и 0,5, без производственных линий.
  Кэш: 78 338 -> 34 787 quad; отправлено в draw: 10 001 -> 4 306.
- Native Vulkan `wireframe_is_monochrome_and_independent_of_lighting_modes`: успешно.
  Проверяет видимые рёбра, радиус, объединение граней и переключение режима.
- Короткий запуск программы с Cached Progressive + GI + Greedy завершился с кодом 0.
  Однако к концу 30 кадров прогрева и 3 кадров снимка кэш/GI ещё не стали активными
  (primary rays/coverage/GI rays = 0), поэтому их исполнение этим запуском НЕ подтверждено.
  В песочнице также недоступна запись дискового кэша шейдеров; предупреждения сохранены в логе.

## Производительность

Оборудование короткого запуска: Intel Arc B580, Vulkan. Сокращение числа quad подтверждено,
ускорение FPS не измерено. Симуляция отдельно и совместный режим не измерялись.
Трёхкадровый offscreen-запуск использован как проверка старта, не как сравнение производительности.
Длительные стресс-тесты не запускались. Формат граней стал 8 байт вместо 4; компактный список
индексов дополнительно занимает до 16 MiB. Уменьшение общего расхода GPU-памяти не заявляется.

## Воспроизведение (PowerShell из корня проекта)

```powershell
cargo build -p vi_game
New-Item -ItemType Directory -Force target/greedy-test-temp | Out-Null
$env:TEMP = Join-Path (Get-Location) 'target/greedy-test-temp'
$env:TMP = $env:TEMP
cargo test --workspace --no-fail-fast
cargo test -p vi_render --lib near_raster_matches_tracing_after_incremental_edits -- --ignored --nocapture
cargo test -p vi_render --lib wireframe_is_monochrome_and_independent_of_lighting_modes -- --ignored --nocapture
$env:RUST_LOG = 'warn,voxel_industry=info,vi_render=info'
& target/debug/voxel-industry.exe --radius 128 --bench-render 3 --size 256x256 --render-mode cached --gi --greedy-meshing --raster-near 64 --backend vulkan --shadows off
```

Логи: greedy-meshing-build.log, greedy-meshing-tests.log, greedy-meshing-gpu.log,
greedy-meshing-wireframe.log, greedy-meshing-cached-gi.log.
