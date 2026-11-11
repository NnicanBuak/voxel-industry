# Инварианты базового освещения

Этап 2 плана `docs/render-pipeline-rework-v3.md` (разделы 4, 8.1, инвариант 1A.1 п.1).
Код: `crates/vi_render/src/shaders/{common,world,hvic}.wgsl`.

## Инвариант

Глобальный sky/ambient не зависит от Voxel Distance, LOD, Residency (есть ли GPU-страница, посчитан ли свет) и режима Shadows. **Shadows Off убирает только `CastShadowVisibility`.** Пещеры остаются тёмными.

## Каналы (структура `LightChannels`, `light_channels()` в `common.wgsl`)

| Канал | Где | Зависит от |
|---|---|---|
| SunDiffuse | `sun_diffuse` | нормаль, направление солнца |
| SkyVisibility | `sky_visibility` (`ambient_sky_level`) | световое поле / грубая оценка `coarse_sky_level`; **не** Shadows |
| SkyAmbient | `sky_ambient` | SkyVisibility, день/ночь, нормаль |
| CastShadowVisibility | аргумент `shadow` (`sun_shadow_surface_margin`) | единственный канал, зависящий от Shadows |
| AO | аргумент `ao` | геометрия |
| IndirectIrradiance | HVIC / RT GI отдельным проходом | `fs_hvic_gather` |
| ArtificialLights | `artificial` | лампы, руда, фонарь |

`lighting_with` = `sun_col * sun_diffuse * shadow + sky_ambient * ao + artificial` (математика не менялась).

## Найденные зависимости от камеры/LOD/режима и исправления

1. **`lighting_with`: `levels.x = mix(levels.x, 1.0, far_shadow_fade(dist))`.** Чем дальше камера, тем сильнее небо принудительно =1.0, в том числе в пещерах: ambient дальних пещер светлел от расстояния. *Исправлено:* смесь идёт к `coarse_sky_level` (то же приподнятое на `FAR_SKY_LIFT` значение, что у `far_sun_access`), а не к константе. Открытый рельеф даёт ≈1.0 в обоих представлениях, пещера ≈0.
2. **`sun_shadow_surface_margin`, ветка `fade >= 1.0` возвращала `model`** (без sky-гейта), а внутри полосы fade — `mix(traced, far_sun_access, fade)`. В конце полосы гейт пропадал скачком (вход в дальнюю пещеру светлел). *Исправлено:* `model * far_sun_access(surface)`.
3. **Shadows Off (`params.w < 0`) использовал только `sun_sky_access` по точному полю**, а Shadows On вдали — `far_sun_access`. Режимы расходились на дальней поверхности. *Исправлено:* Off повторяет тот же переход близко→далеко (`mix(sun_sky_access, far_sun_access, fade)`); отличается только отсутствие трассируемой тени.
4. **`surface_sky_level` зависит от `settled` окон света** (`light_origin.w`/`light_far.w` < 0). Это намеренный fallback: пока свет не готов, геометрическая проба `surface_reaches_sky` (радиально вверх, ≤12 шагов) заменяет поле; не 1.0 и не 0.0 вслепую. Остаётся как есть; покрыто тестом `pending_light_uses_geometry...` и новым `base_light_is_stable_*`.
5. **HVIC `is_far`** (`hvic_request`, `hvic_resolve`, `fs_hvic_gather`): за `FAR_FOOTPRINT` GI обнулялся скачком, ambient оставался прежним ⇒ ступенька средней яркости. *Исправлено:* в `fs_hvic_gather` GI гаснет множителем `1 - far_shadow_fade(dist)` на той же полосе, что cast shadows, до нуля ровно к `is_far`. Запросы и лучи вдали по-прежнему не делаются; хеш не менялся. **Остаётся:** средняя яркость вдали = ambient без GI (плавный спад, не скачок); подбор «дальнего заполнителя» требует живой проверки.
6. **Нет данных вне окон света (>~200 м)**: `light_levels3` возвращает «открытое небо» (1,0,0). Известный пробел: интерьеры дальних пещер за пределами каскада читаются как открытое небо; видны только входы. Не менялось (геометрическая проба на каждый дальний пиксель слишком дорога).
7. `far_shadow_fade` теперь только снижает стоимость/контраст cast shadows и переводит ambient в грубую оценку той же величины; не подменяет её константой.

## Стоимость новых операций

- `coarse_sky_level`: одна выборка `light_levels` (≤2 окна × 8 загрузок), мемоизирована по вокселю (`lifted_sky_key`): sun-гейт и ambient одного пикселя платят один раз. Вызывается только при `fade > 0` (последние 30% ближней зоны и вся даль). Для дальних пикселей это **+1 выборка света** на пиксель по сравнению с прежним `fade >= 1` (там гейта не было). Прогона замеров не было.
- Каналы: рефакторинг без новых обращений к памяти.
- Debug-вид: только при включённом режиме.

## Debug-вид каналов

Режим `DebugView` (цикл по клавише в debug-сборке, после HVIC): Light: Sun Diffuse → Sky Visibility → Cast Shadow → AO → Sky Ambient. Биты 13–15 `frame.dims.y` (`light_debug`), едут на пути `normals_debug` (без TAA/кэша). Тень в виде корректна только при встроенном (inline) расчёте теней, не в G-buffer-режимах с буфером теней. Трассируемая освещённость HVIC — в существующем виде HVIC.

## Тесты

- `light_gpu_tests.rs::base_light_is_stable_across_shadows_distance_and_residency` (GPU, `--ignored`): одна точка в комбинациях shadows hard/off × близко/полоса/далеко (по обе стороны `FAR_FOOTPRINT`) × resident/unsettled × edited (запечатанная полость)/pristine (открытая площадка).
- `far_shading.rs`: проверки формы шейдера обновлены по смыслу (нет константы 1.0, гейт на `fade >= 1`, ambient не читает режим теней).

## Требует проверки глазами

- Переход через дальнюю границу на открытой местности: нет ступеньки яркости при включённом GI.
- Вход в дальнюю пещеру: нет внезапного осветления в конце полосы fade.
- Shadows Off vs On на открытой площадке: одинаковая яркость.
- Debug-виды каналов.
