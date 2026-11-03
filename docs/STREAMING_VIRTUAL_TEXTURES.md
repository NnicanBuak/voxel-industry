# Streaming Virtual Texturing текстур моделей

SVT включается явно (`VI_SVT=1` или `--svt on`). Виртуализируются текстуры полигональных GLB/glTF-моделей, для которых есть подготовленный пакет `assets/vt/<имя>.vtmeta/.vtpack`. Модели без пакета и материалы BLEND идут прежним путём. Воксельный рендер, clipmaps и RT не затронуты.

## Что сделано

- Baker (`vt-bake`): страницы 128×128 + border 4 (слот 136²), полная пирамида mip, компактный mip-tail, пять PBR-карт, цветовые mip усредняются в линейном свете, нормали перенормируются, страницы сжаты zstd, `.vtmeta` (bincode) с индексом, `.vtpack` читается выборочно. Формат BC7/BC5 не реализован: только RGBA8.
- Физический кеш: по одному атласу на слой (одинаковый слот во всех слоях), бюджет 256 MiB по умолчанию, LRU, закреплённые tail-страницы.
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
cargo test -p vi_render --lib vt:: -- --include-ignored   # 13 CPU + 1 GPU тест
cargo test --workspace
```

## Сравнение с веткой `codex/streaming-virtual-texturing`

Просмотрена параллельная реализация. Перенесено: упаковка `assets/vt` в `scripts/package.py`, строка в AGENTS.md и выводы замеров ниже. Не перенесено (осознанно, объём/риск): BC7/BC5 (`vt/compression.rs`, требует отдельных атласов и `TEXTURE_COMPRESSION_BC`), целочисленные текстуры таблицы страниц, SHA-256 связь пакета с источником, пакет для встроенных машин через `from_embedded`. Это возможные доработки.

## Границы подтверждения

Производительность и VRAM в этой ветке **не измерялись**, стресс-тесты не запускались; ускорение FPS не заявляется. По замерам в ветке codex (малый набор 2K-карт, `many-models`, один прогон) SVT с кешем 256 MiB увеличил выделения GPU (683→889 MiB) и в совместном режиме снизил FPS (91,7→82,5), при этом в режиме только рендера GPU-время моделей уменьшилось. SVT оправдан для крупных наборов (8K+, UDIM), а не для малых.
