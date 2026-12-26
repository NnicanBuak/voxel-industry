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

## Дополнение: баги по живой проверке

8. **Дальние пещеры светлели после прогрузки.** Пока свет не готов, `surface_sky_level` решала геометрической пробой (пещера тёмная). После `is_settled` дальний каскад (ячейки 32 вокселя) усредняет закрытую полость с небом над тонкой крышей, `coarse_sky_level` брала это значение (даже ≥0.9) и пещера светлела. *Исправлено:* если каскад видит хоть какое-то небо (`> 0.05`), последнее слово за геометрической пробой `surface_reaches_sky`; закрыто → берётся точный свет в этой точке. Settled и pending теперь совпадают для закрытых ячеек. **Цена:** до 12 шагов пробы на дальний пиксель с небом по каскаду (открытая местность выходит из пробы за пару шагов). Тест: `far_cave_stays_dark_when_light_settles`.
9. **Ночью почти чёрные пятна.** Ночной тон ambient умножался на `light_curve(sky)` и в закрытом пространстве исчезал. *Исправлено:* `AMBIENT_FLOOR = 0.4` — доля ночного тона, доходящая в закрытое пространство (дневной член по-прежнему идёт полностью через SkyVisibility). Открытая ночная поверхность не изменилась и одинакова near/far. Пещеры тёмные, но не нулевые (~0.023 против ~0.058 на открытом). Тест: `night_ambient_floor_is_the_same_near_and_far`. **Уровень 0.4 подобран по формуле, а не по глазам** — проверить.
10. **Shadows Off: блики по граням.** Две причины: (а) `hit_shadow_setup.needed` и `dot(n,sun) > 0` обнуляли `shadow` у граней, отвёрнутых от солнца; (б) `sun_diffuse` считался по нормали грани. *Исправлено (требование пользователя приоритетнее формулировки плана):* при Shadows Off sky-гейт считается для каждой грани, а `sun_diffuse` берёт радиальный `up` вместо нормали, поэтому воксель затенён целиком. Это сознательно нарушает «Off == On на освещённой поверхности» для наклонных граней. Тест: `shadows_off_sun_term_ignores_face_normal`. Другие проходы (объекты, частицы, модели) не менялись.
11. **Регрессия: чёрные ступенчатые области вдали (Shadows Off, high).** Геометрическая проба возвращала `false` для «неизвестно» (грубый LOD-прокси, исчерпан бюджет шагов), и неготовый свет трактовал это как укрытие: большие чёрные блоки по сетке ячеек. Проба стала трёхзначной (`surface_sky_probe`: 1 открыто, 0 укрыто явными вокселями или нетронутой породой, 2 неизвестно); «неизвестно» больше не равно укрытию, стартовая грубая ячейка перешагивается. Отладка: `--debug-view light-sun|light-sky|light-shadow|light-ao|light-ambient` (кадр: зелёный = неизвестно, был чёрным). Кадры: `%TEMP%oxel-industry\stage2-shots\` (`mine_high_off.png` до, `mine5_high_off.png`/`mine5_high_hard.png` после). Ночная сторона и терминатор отдельными кадрами не снимались.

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

## Orbital procedural LOD sky receiver

A coarse procedural cell is sampled at its centre, but a primary ray hits its
cube face. That intersection can be several voxels inside the continuous
heightfield. The ordinary sub-voxel sky probe then mistakes the cell's own
approximation error for a roof. During light-window movement, a covered point
outside the fine field has zero fine weight; this can blacken stripes across an
otherwise open moon until the light windows settle.

`procedural_shell_sky_receiver` projects **only** the sky sample for a tagged
procedural LOD hit onto the analytic shell, within the LOD-diagonal/Lipschitz
uncertainty bound. It rejects exact or resident hits, procedural cave-mouth
influence, and any skipped segment containing a non-procedural leaf. The real
geometry, material, depth, shading normal, local/ore light, model silhouette,
and cast-shadow start are unmodified. Inline, cached, RT and split DDA paths
use the same sky gate in Shadows Off and the fully faded cast-shadow band.
The orbital regression switches both light windows between settled and pending
while outside their coverage, checks both shadow modes, rejects exact/deep
receivers, and checks that an edited covered cavity cannot be projected.

### Streamed shell continuity

The procedural-only correction was incomplete: after a generated region
becomes resident the primary hit uses the `32 + level` tag, and the same
self-cover error returned inside rectangular streamed patches. The receiver
now recognizes resident LOD 1–5 only when the region pointer's existing
edited flag is clear. The projected interval may cross pristine resident,
procedural and explicitly empty leaves; uniform solid, table-less coarse, edited and
unproven leaves still stop it. A proven open exterior receiver also wins
over a dark settled coarse light interpolation, without granting daylight
to an edited or underground receiver. No geometric or cache invalidation
rules, shadow origins, materials or world saves are changed.

Orbital terrain ambient uses a separate heightfield normal on proven coarse
generated shell hits. A proxy hit above the projection band can also use it
when it is within the shell error bound and has a clear sky probe. The normal
blends from the local normal with increasing pixel footprint and widens the
derivative at grazing angles. The sky-visibility sample and direct sunlight
keep their existing inputs.

The controlled Vulkan compute regression compares the same generated
surface in procedural, resident and mixed-residency representations with
a deliberately dark cascade, both settled and pending. Edited and unknown
geometry, cave mouths, deep points, exact hits and stale LOD tags must not
receive projection. The streamed-pyramid test checks that the real region
table retains the pristine flag on load and clears eligibility on edit.

### Edited terrain during light-window movement

The pending surface receiver and settled cover check can walk up to 64
geometry steps through edited air. The short probe used by GI retains its
12-step limit. Under cover, a neighbouring open column permits the unlifted
far flood to supply the missing fraction of the fine sample. Unknown far
taps contribute zero. A sealed cavity cannot rely on coarse brightness alone.
The geometry check is bounded, so a wide overhang with no visible adjacent
sky column may still need the fine flood.

GPU light uploads include the second neighbouring slab when an opaque
intermediate cell can relay borrowed light. Recentring invalidates the same
two-slab margin on both sides of each cleared slice, including toroidal wrap.

### Table-backed coarse shell continuity

The coarse streaming flag is not an edit-history flag. A table-backed
coarse pointer retains the same edited-history header as an exact resident;
its untouched shell may use the analytic projection and must remain open
while the light windows move. A missing LOD-1 page may label a coarse
8-voxel silhouette as level zero, so the sky receiver checks that provenance
before treating the hit as exact. The outward probe skips pristine coarse
leaves only when the receiver already starts beyond the conservative generator surface. Edited and table-less
proxies cannot establish open sky. Detail requests still treat coarse data
as requiring refinement. No geometry, light flood or shadow origin changes.

Follow-up: a proven generated LOD shell receiver uses the geometry-gated coarse sky estimate for ambient throughout the near/far transition. Sampling the primary proxy coordinate for the exact part of the blend can reintroduce the self-occlusion that projection removed. The proof flag accompanies the receiver into shared shading (combined, split DDA and RT); regular exact, edited and cave receivers keep their prior near/far blend. Artificial and block lights still sample the actual hit.
