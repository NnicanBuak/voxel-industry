# Проверка спиральной воронки

Критерии: постоянная спираль, плавное движение без перескоков фазы при изменении длины,
видимость открытых лент возле песка, скрытие лент за грунтом и геометрией инструмента.

Изменён только `crates/vi_game/src/suction.rs`: длинные перекрывающиеся спирали,
медленное движение, сглаженная длина и ось, перенос поперечного базиса с соплом,
меньшее притяжение к отдельным частицам. Проверка грунта выполняется по точкам лент,
маска инструмента — по его повёрнутым параллелепипедам.

## Воспроизведение

```powershell
cargo build -p vi_game
cargo test -p vi_game suction::tests
cargo test -p vi_world
.\target\debug\voxel-industry.exe --scenario suction --ticks 60 --size 1000x750 --screenshot diagnostics/suction-spiral.png

# Общие тесты сохранений требуют доступную временную папку:
$env:TEMP = Join-Path $PWD 'diagnostics/suction-tmp'
$env:TMP = $env:TEMP
cargo test --workspace
```

## Результаты

- Сборка dev успешна: `suction-build.log`.
- Все 4 теста воронки успешны, включая песок и повёрнутый инструмент: `suction-tests-targeted.log`.
- Все 32 теста мира успешны: `suction-tests-world.log`.
- Короткий offscreen-сценарий завершился успешно, снимок проверен визуально: `suction-smoke.log`, `suction-spiral.png`.
- Общий набор не прошёл: 2 падения в vi_machines (`suction-tests.log`),
  2 в vi_physics (`suction-tests-remaining.log`), 2 в vi_sim (`suction-tests-libraries.log`).
  При более позднем запуске vi_game также упал тест выравнивания звуковых подписей
  (`suction-tests-game.log`: 111 успешных, 1 падение, 7 пропущено).
  Эти модули данным изменением не редактировались; во время работы в проект параллельно поступали изменения.
- Release-сборка не смогла заменить `target/release/voxel-industry.exe`: отказ доступа,
  в том числе при повторе вне песочницы (`suction-release-build.log`). Обновлён dev-exe.
- Проверка `git diff --check -- crates/vi_game/src/suction.rs` успешна.

## Производительность

Стресс-тесты не запускались. Время симуляции, GPU-проходов и совместный FPS не измерялись.
Offscreen-снимок подтверждает форму эффекта, но не плавность в интерактивном окне и не производительность.
