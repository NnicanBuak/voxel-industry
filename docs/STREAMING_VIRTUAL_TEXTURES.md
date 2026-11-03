# Streaming Virtual Texturing текстур моделей

SVT включается явно (`VI_SVT=1` или `--svt on`). Виртуализируются текстуры полигональных GLB/glTF-моделей, для которых есть подготовленный пакет `assets/vt/<имя>.vtmeta/.vtpack`. Модели без пакета и материалы BLEND идут прежним путём. Воксельный рендер, clipmaps и RT не затронуты.

## Что сделано

- Baker (`vt-bake`): страницы 128×128 + border 4 (слот 136²), полная пирамида mip, компактный mip-tail, пять PBR-карт, цветовые mip усредняются в линейном свете, нормали перенормируются, страницы сжаты zstd, `.vtmeta` (bincode) с индексом, `.vtpack` читается выборочно. Пакет хранит RGBA8; сжатие BC7 выполняется на рабочих потоках стримера при загрузке (кодер mode 6 из ветки codex, `vt/compression.rs`).
- Физический кеш: BC7-атласы (4× больше страниц в том же бюджете) при поддержке `TEXTURE_COMPRESSION_BC`, иначе RGBA8; `VI_SVT_FORMAT=rgba8` принудительно включает RGBA8. В BC7-атласе 2 аппаратных mip вместо 3 (34² не кратно блоку), все карты, включая нормали, в BC7 (BC5 не реализован). По одному атласу на слой (одинаковый слот во всех слоях), бюджет 256 MiB по умолчанию, LRU, закреплённые tail-страницы.
- Таблица страниц: один storage-буфер; запись всегда указывает на ближайший резидентный предок, поэтому в шейдере один поиск.
- WGSL: выбор mip по производным UV, trilinear между уровнями, fallback на родителя.
- Streamer: дедупликация, приоритеты (грубые mip первыми), лимит загрузок и запросов в полёте за кадр, prefetch соседей.
- Feedback: depth-проход уменьшенного разрешения, bitset, 3 readback-буфера в кольце.
- UDIM: UDIM-примитивы не разделяются по геометрии при наличии пакета (один draw); без пакета остаётся прежнее разделение.
- Интеграция: OPAQUE/MASK через SVT, BLEND — обычный путь, alpha-тени, skinning, общие текстуры между экземплярами.
- Отладка: `--svt-debug` (virtual, physical, residency, mip, streaming, faults), F3 и поля бенчмарков (VRAM, resident pages, faults, hit rate, uploads/frame, feedback GPU ms, CPU streaming ms, evictions/frame).

## Запуск

```powershell
cargo run -p vi_render --bin vt-bake --release -- assets/models/drill.glb   # результат в assets/vt
$env:VI_SVT = '1'
target/debug/voxel-industry --model C:/models/example.glb --svt-budget 256
```

`scripts/package.py` копирует пары из `assets/vt` в дистрибутив. При изменении модели пакет нужно запечь заново.

## Проверка

```powershell
cargo test -p vi_render --lib vt:: -- --include-ignored   # BC7 (по умолчанию)
$env:VI_SVT_FORMAT = 'rgba8'; cargo test -p vi_render --lib vt:: -- --include-ignored
cargo test --workspace
```

## Сравнение с веткой `codex/streaming-virtual-texturing`

Просмотрена параллельная реализация. Перенесено: упаковка `assets/vt` в `scripts/package.py`, строка в AGENTS.md, BC7-кодер, выводы замеров ниже. Не перенесено (осознанно, объём/риск): BC5 для нормалей, запекание BC в пакет, целочисленные текстуры таблицы страниц, SHA-256 связь пакета с источником, пакет для встроенных машин через `from_embedded`. Это возможные доработки.

## Сквозная проверка

Пакеты `human`, `drill`, `compressor` запечены `vt-bake` во временный каталог (`VI_ASSETS`), в репозиторий не добавлялись. Игра с `--model assets/models/drill.glb` даёт кадр с SVT (BC7) и без неё: средняя разница 0,72/255, 0,8% пикселей отличаются больше чем на 24 — потеря мелких цветных меток тестовой текстуры из-за сжатия BC7 mode 6. Также прошли `cargo test --workspace --features vi_render/impostor-bake` и `python -m unittest discover scripts` (17).

## Границы подтверждения

Производительность и VRAM в этой ветке **не измерялись**, стресс-тесты не запускались; ускорение FPS не заявляется. По замерам в ветке codex (малый набор 2K-карт, `many-models`, один прогон) SVT с кешем 256 MiB увеличил выделения GPU (683→889 MiB) и в совместном режиме снизил FPS (91,7→82,5), при этом в режиме только рендера GPU-время моделей уменьшилось. SVT оправдан для крупных наборов (8K+, UDIM), а не для малых.
