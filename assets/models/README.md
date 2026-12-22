# Полигональные модели glTF

Модели объектов загружаются как треугольные меши glTF 2.0 (`.gltf` и `.glb`).
Воксельная сетка мира не определяет геометрию или детализацию модели.

## Экспорт из Blockbench

1. Создать модель с UV, текстурами, группами и нужными анимациями.
2. Выбрать **File → Export → Export glTF Model**, включить экспорт анимаций.
3. Сохранить экспорт и все внешние `.bin`/PNG/JPEG рядом, сохраняя относительные пути.
   GLB может содержать ресурсы внутри файла. Исходный проект Blockbench хранится отдельно.
4. Проверить экспорт в игре:

```powershell
cargo run -p vi_game -- --radius 128 --model assets/models/animated_cube.glb --model-animation demo
```

Модель появляется в трёх метрах перед игроком. Единица glTF — метр;
`--model-scale 0.5` уменьшает модель вдвое. По умолчанию воспроизводится первый клип,
`--model-animation NAME` выбирает клип по имени. В окне анимация зациклена и следует
игровому времени, поэтому останавливается вместе с игрой. Для снимка можно выбрать
точное время (без зацикливания):

```powershell
cargo run -p vi_game -- --radius 128 --model assets/models/animated_cube.gltf --model-animation demo --model-time 0.5 --screenshot diagnostics/gltf/game.png --size 960x540
```

`--model` — просмотр экспортированного ассета; он не заменяет существующие модели
машин/инструментов и не добавляет коллизии или сохранение модели в мире.

## Поддерживаемые данные

- Индексированные и неиндексированные треугольники, нормали, tangent, vertex color,
  TEXCOORD_0/1, иерархия, произвольные TRS и статические матрицы, отражённый масштаб.
- PNG/JPEG: внешние файлы, data URI и GLB buffer views. Цвет и emission читаются как
  sRGB, normal/metallic-roughness/occlusion — как линейные данные.
- PBR metallic/roughness: base color, metallic/roughness (B/G), normal со scale,
  occlusion со strength, emission и коэффициенты материала. Прямой солнечный свет:
  GGX, Smith visibility, Fresnel Schlick и диффузная составляющая с сохранением энергии.
- OPAQUE, MASK с alpha cutoff, BLEND с сортировкой примитивов по расстоянию,
  doubleSided и KHR_materials_unlit.
  Поддерживается также KHR_materials_emissive_strength.
- Клип по имени, translation/rotation/scale, STEP/LINEAR/CUBICSPLINE; quaternion slerp
  и нормализация кубической интерполяции вращения. Время задано в секундах.
- Скелетная анимация с inverse bind matrices и четырьмя влияниями на вершину.
  Деформирование выполняется на CPU; большие скелетные сцены отдельно не измерялись.
- Модели получают тени от воксельного мира и участвуют в общем depth-тесте и тумане.
  Геометрия и текстуры переиспользуются между кадрами, когда меняется поза экземпляра.

Ограничения: нет morph targets, Draco/Meshopt, KTX2/Basis, дополнительных слоёв
PBR (clearcoat/transmission и т. п.), texture transform, HDR environment/IBL, mipmaps
и отбрасывания теней мешами. Окружающий свет пока приближённый диффузный; зеркальные
отражения окружения отсутствуют. BLEND сортирует примитивы, а не отдельные треугольники.
Материал должен использовать TEXCOORD_0 или TEXCOORD_1. Обязательные неподдерживаемые
расширения и неподдерживаемые типы геометрии/анимации возвращают ошибку.
CLI доступен в нативной версии. Общий renderer API пригоден и для WebGPU, но UI
выбора пользовательского файла в браузере не добавлен.

`VoxelRenderer::model_pbr` позволяет менять коэффициенты, включать карты материала
и просматривать albedo/normal/metallic/roughness/emission без изменения ассета.
`set_world_visible(false)` скрывает воксельную сцену; загруженные полигональные модели
продолжают отображаться для самостоятельных приложений просмотра.

## API

`vi_render::ModelAsset::load(path)` читает экспорт вместе с внешними ресурсами;
`ModelAsset::from_slice(bytes)` — только полностью встроенные ресурсы.
Ассет хранится в `Arc`, `ModelInstance` задаёт преобразование из метров в мировые
воксели, индекс клипа, время и зацикливание. `VoxelRenderer::set_models` обновляет
набор экземпляров и позы перед обычным вызовом `render`.

## Monorail models

The rail GLBs retain their source scene transforms. The renderer fits the small depot to the existing port envelope.

| Archive entry | Repository file | Use |
| --- | --- | --- |
| `Рельс_Заполненный.glb` | `rail_straight.glb` | Straight and curved rail spans |
| `Рельс_90.glb` | `rail_corner.glb` | Reference quarter-turn asset |
| `Рельс_Опора.glb` | `rail_support.glb` | Ground supports |
| `Рельс_Разворот.glb` | `rail_turnaround.glb` | Depot turnarounds |
| `Вагонетка.glb` | `Trolley.glb` | Carts |
| `Заезд_Small.glb` | `Check_in_small.glb` | Machine-port depots |
| `Warehouse.glb` | `warehouse.glb` | Container, 2 × 2 × 5 m. End-panel depth is painted into the base color. |
| `Заезд_Big.glb` | `rail_depot_large.glb` | Available for a future large depot |
| `Аванпост.glb` | `rail_outpost.glb` | Available for a future outpost |
| `Рельс_Подопорник.glb` | `rail_under_brace.glb` | Vertical extension between the support base and the terrain |

## Проверки

`animated_cube.gltf` и `.glb` — собственные синтетические тестовые модели, не экспорт
из Blockbench. Они содержат пять PBR-карт и клип `demo` с движением, вращением и
масштабированием. Пересоздание: `python scripts/generate_gltf_fixture.py`.

```powershell
cargo test --workspace
cargo test -p vi_render gltf_pbr_gpu_regression -- --ignored --nocapture
```

GPU-тест сохраняет фактически отрисованные кадры в `diagnostics/gltf/`.
