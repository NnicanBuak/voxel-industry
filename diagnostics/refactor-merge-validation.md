# Слияние refactor/construction-and-buildings в main

- Источник: 7596bdd; main до слияния: 26a11e6.
- В конфликтах app.rs, graphics.rs и renderer.rs сохранены радиус отрисовки и проверки wireframe из main.
- Согласовано ожидание положения выхода буровой с увеличенной глубиной корпуса 4,1 м из refactor: отступ 2,05 м вместо 1,35 м.
- cargo build --workspace — успешно (refactor-merge-build.log).
- cargo test --workspace --no-fail-fast — 465 успешно, 6 неуспешно, 26 пропущено (refactor-merge-tests.log). TEMP и TMP направлены в target/test-temp.
- cargo test -p vi_machines ground_drill_uses_model_sized_hull_and_output — успешно после исправления ожидания (refactor-merge-drill.log).
- Остальные пять падений совпадают с предыдущей проверкой main: rotated_building_is_one_block_with_an_invisible_hull; small_voxel_stairs_keep_the_camera_smooth_and_feet_in_contact; walking_starts_and_stops_with_the_keys; falling_across_an_area_boundary_does_not_spread_simulation_beyond_it; removing_support_wakes_a_sleeping_grain_across_a_chunk_boundary.
- cargo test -p vi_render gltf_pbr_gpu_regression -- --ignored — успешно (refactor-merge-gltf.log).
- cargo test -p vi_render wireframe_is_monochrome_and_independent_of_lighting_modes -- --ignored — успешно (refactor-merge-wireframe.log).
- Стресс-тесты не запускались; производительность симуляции, рендера и совместного режима не измерялась.
