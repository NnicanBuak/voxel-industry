# Проверка веб-сборки

Критерии: собрать готовый браузерный пакет, проверить WebGPU-кадр, сохранить
нативную сборку и тесты, описать команду запуска и ограничения.

- `python scripts/build-web.py --install-tools --debug` — успешно; установлена
  версия wasm-bindgen-cli, соответствующая Cargo.lock.
- `python scripts/build-web.py` — release-пакет успешно собран в `dist/web/`.
  Финальный лог: `diagnostics/web-validation/web-release-verified.log`.
- `cargo build --offline -p vi_game` — успешно (`diagnostics/web-validation/web-native-final-build.log`).
- `cargo test --workspace --offline` вне песочницы — 270 успешных тестов,
  25 пропущенных, ошибок нет (`diagnostics/web-validation/web-native-tests-unrestricted.log`). Первый запуск
  внутри песочницы получил отказ Windows при замене временных файлов сохранений.
- `cargo run --offline -p vi_game -- --radius 256 --scenario dig --ticks 3 --bench-sim`
  — короткий сценарий успешно завершён (`diagnostics/web-validation/web-native-smoke.log`).
- В браузере проверены загрузка release-пакета, отрисовка мира и HUD,
  изменение размера canvas. Исправлена работа с браузерной поверхностью Unorm:
  рендер использует явно разрешённое sRGB-представление.
- Полный игровой ввод не подтверждён: встроенный тестовый браузер отклонил
  pointer lock (WrongDocumentError в скрытой вкладке и UnknownError в активной).
  Нужна ручная проверка захвата мыши и управления в обычном браузере.
- `git diff --check` и проверка UTF-8 новых исходников — успешно.

Длительные стресс-тесты и измерения производительности симуляции, рендера
и совместного режима не выполнялись. Выводов о производительности нет.

## Архивы и папки версий

- Все упаковщики используют `dist/vX.Y.Z/`, версия берётся из Cargo.toml.
- `python -m unittest discover -s scripts -p test_packaging.py -v` — 8 тестов
  успешно завершены вне песочницы Windows; лог `diagnostics/web-validation/versioned-packaging-tests-unrestricted.log`.
  Проверены разделение версий, сохранность предыдущей версии, проверка SHA-256,
  загрузка вложенного CI-артефакта и ограничения путей распаковки.
- `python scripts/build-web.py --skip-build` — успешно; лог `diagnostics/web-validation/versioned-web-package.log`.
  Созданы `dist/v0.1.0/web/`, `dist/v0.1.0/voxel-industry-web.zip` и `.zip.sha256`.
- Проверены целостность ZIP, точное совпадение трёх файлов с готовым пакетом,
  наличие index.html в корне и соответствие контрольной суммы.
- Полная повторная веб-сборка остановилась на текущей ошибке компиляции
  `crates/vi_render/src/clipmaps.rs:194` (несовпадение аргумента `Update::samples`
  с элементом итератора). Лог `diagnostics/web-validation/versioned-web-build.log`. Для проверки упаковки
  использован WASM предыдущей успешной сборки; новую сборку игры это не подтверждает.
