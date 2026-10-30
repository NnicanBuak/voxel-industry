# Проверка переноса песка конвейером

Дата: 2026-10-30.

Критерии: перенос всех слоёв рабочего объёма при любом наклоне; отсутствие осыпания внутри него; сохранение материала; возобновление падения после выхода и демонтажа; восстановление объёма при загрузке сохранения.

- `cargo build`: успешно.
- `cargo test --workspace --no-fail-fast`: 317 успешно, 6 ошибок, 29 пропущено.
- Новый сценарий с физикой песка: 8 ориентаций, включая вертикальные и перевёрнутую; удержание верхних слоёв, перенос, сохранение количества, восстановление сохранения и демонтаж — успешно.
- Перекрывающиеся объёмы удерживают материал до удаления последнего конвейера — успешно.
- Существующие проверки целой кучи, наклонных конвейеров, открытого выхода и производственной цепочки — успешно. В двух проверках исправлены условия: куча теперь внутри текущей ширины ленты; подсчёт материала учитывает исходный грунт.

Оставшиеся ошибки полного набора:

- vi_machines: elevator_buckets_scoop_at_the_foot_and_the_head_throws_out_its_front; forty_eight_belt_lines_deliver_their_full_load_without_loss.
- vi_physics: small_voxel_stairs_keep_the_camera_smooth_and_feet_in_contact; walking_starts_and_stops_with_the_keys.
- vi_sim: falling_across_an_area_boundary_does_not_spread_simulation_beyond_it; removing_support_wakes_a_sleeping_grain_across_a_chunk_boundary.

Ошибка размещения 48 линий (`Overlap`) воспроизведена также с исходной логикой конвейера, см. conveyor-baseline-tests.log. Остальные перечисленные ошибки не исправлялись в рамках этой задачи.

Команды воспроизведения (PowerShell):

```powershell
$env:TEMP = Join-Path (Get-Location) 'diagnostics/conveyor-tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
cargo build
cargo test --workspace --no-fail-fast
```

TEMP/TMP перенесены в рабочий каталог: при первом запуске стандартный временный каталог вызывал отказ в доступе в тестах сохранения. После переноса тесты vi_game прошли.

Логи: conveyor-build.log, conveyor-tests.log, conveyor-baseline-tests.log.

Длительные стресс-тесты не запускались. Производительность симуляции, рендера и совместного режима не измерялась.
