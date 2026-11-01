# Проверка wireframe и дальности объектов

Команды из корня проекта (PowerShell):

```powershell
cargo check --workspace
cargo build --workspace *> diagnostics/object-visibility-build.log
cargo test --workspace *> diagnostics/object-visibility-tests.log
# Первоначальный запуск: ошибки замены файлов во временном каталоге sandbox.
New-Item -ItemType Directory -Force target/test-temp | Out-Null
$env:TEMP = (Resolve-Path target/test-temp).Path
$env:TMP = $env:TEMP
cargo test --workspace --no-fail-fast *> diagnostics/object-visibility-tests-workspace-temp.log
cargo test -p vi_render gltf_pbr_gpu_regression -- --ignored --nocapture *> diagnostics/object-visibility-gpu.log
cargo test -p vi_render wireframe_is_monochrome_and_independent_of_lighting_modes -- --ignored --nocapture *> diagnostics/object-visibility-wireframe.log
cargo test -p vi_machines rotated_building_is_one_block_with_an_invisible_hull -- --exact tests::rotated_building_is_one_block_with_an_invisible_hull *> diagnostics/object-visibility-unrelated-machine.log
```

Результаты:

- Сборка и проверка компиляции успешны.
- vi_render: 33 обычных теста успешны, 17 GPU/длительных тестов по умолчанию пропущены.
- Две явно запущенные короткие GPU-проверки успешны: glTF PBR/wireframe/дальность и wireframe блоков/смена радиуса при неподвижной камере.
- Полный набор: 464 успешных, 5 неуспешных, 26 пропущенных тестов. Все 134 теста vi_game успешны после переноса TEMP/TMP внутрь проекта.
- Падения: vi_machines — rotated_building_is_one_block_with_an_invisible_hull; vi_physics — small_voxel_stairs_keep_the_camera_smooth_and_feet_in_contact, walking_starts_and_stops_with_the_keys; vi_sim — falling_across_an_area_boundary_does_not_spread_simulation_beyond_it, removing_support_wakes_a_sleeping_grain_across_a_chunk_boundary.
- Эти три пакета не зависят от изменённых vi_render и vi_game; их исходники и зависимости не изменены. Падение vi_machines воспроизведено отдельно.
- Симуляция, рендер и совместный режим на производительность не измерялись. Стресс-тесты не запускались.

Поведение: Esc → Graphics → Object draw radius, по умолчанию 64 м, ползунок 16–256 м. Отсечение консервативное по ограничивающей сфере целого объекта; glTF учитывает текущую анимацию, масштаб и skinning. Порог площади в пикселях не используется.
