# Проверка glTF/PBR

Команды воспроизведения:

```powershell
python scripts/generate_gltf_fixture.py
cargo test -p vi_render --offline
cargo test -p vi_render gltf_pbr_gpu_regression --offline -- --ignored --nocapture
cargo check -p vi_game --target wasm32-unknown-unknown --offline
cargo test --workspace --no-fail-fast --offline
```

Проверки загрузки, иерархии, интерполяции, inverse bind и ресурсов из памяти прошли.
Короткий GPU-тест подтвердил видимость текстуры, влияние metallic/roughness/normal,
изменение анимированной позы, отражённый масштаб и скрытие модели за миром.
Результаты рендера: `pbr.png`, `animated.png`; логи — в этой папке.
Проверка wasm32 прошла. Это функциональные проверки; стресс-тесты и измерение
производительности симуляции, рендера или полного цикла не проводились.

Полный набор тестов не зелёный: в запуске вне песочницы осталось 28 ошибок
(vi_game: 8, vi_machines: 14, vi_physics: 2, vi_sim: 2, vi_world: 2).
Подробности: `workspace-tests-unrestricted.log`. В песочнице дополнительно
падали проверки замены файлов сохранения из-за отказа Windows в доступе.
Эти результаты не считаются успешным прохождением полного набора.

Тестовые модели в `assets/models` синтетические. Проверка настоящего пользовательского
экспорта выполняется отдельно в приложении просмотра; файлы игры не зависят от неё.
