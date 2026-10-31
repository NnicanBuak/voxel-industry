# Voxel Industry

Destructible voxel moon (Teardown-style) with 3D falling-sand physics (Sandustry-style) and
mining machines. Custom engine in Rust + wgpu; the world is rendered by GPU raymarching.

## Run

Поддержка полигональных glTF/GLB, анимаций и PBR: [экспорт, запуск и ограничения](assets/models/README.md).

```bash
cargo run --release -p vi_game
```

Smaller moon for quick iteration: `--radius 256`. On startup, the game creates an `assets/`
directory beside its executable and extracts any missing `materials.ron` and `world.ron`
from defaults embedded at build time. Existing defaults and saved user settings are never
overwritten. Distributing the executable alone is sufficient; shaders and the footprint
mask are embedded too. `VI_ASSETS` explicitly selects another directory (also initialized
if missing), for example `VI_ASSETS=assets` to use the repository's source settings.
The selected directory must be writable when resources are missing.

World settings come from `assets/world.ron`. The in-game world generator (F2) edits them
with sliders, previews the surface, builds a new moon in the background and saves to
`assets/world.user.ron`, which takes precedence at start-up; delete it to return to the defaults.

The window opens at once and shows the sky (HUD: "Generating the moon…").
The configured moon is generated and uploaded in the background, on a separate thread
pool below normal priority with one core left free, and appears when it is ready.
Runs with `--scenario`, `--pitch`/`--walk` or a capture/benchmark flag still build the moon first.

Select the graphics API with `--backend auto|vulkan|metal|dx12`.
OpenGL is not supported: the GLSL translator cannot read the depth textures the render passes use.
`auto` (default) means DirectX 12 on Windows and Vulkan on Linux and macOS; on macOS
Metal is the fallback because wgpu ships no Vulkan backend there without MoltenVK.
DX12 compiles shaders with DXC, which needs `dxcompiler.dll` and `dxil.dll` beside the
executable (the FXC fallback rejects the render shaders). Without them `auto` uses Vulkan.
For `cargo run` on Windows, copy them once: `python scripts/package.py --dxc-to target/release`.
The same wgpu renderer and shaders serve the native backends; a forced backend
reports failure rather than silently switching API.

### Метеорит раскалывает планету

```powershell
cargo run -p vi_game -- --scenario cataclysm
```

Сценарии и проверочные режимы доступны в сборке для разработки и исключены из
`cargo build --release`. Окно открывается до расчёта: показывает текущий этап,
прогресс и время ожидания. Подготовка планеты, траекторий и GPU-моделей идёт в фоне.
После завершения начинается шестисекундный подлёт метеорита.

Радиус по умолчанию — **512 вокселей (51,2 м)**; `--radius N` задаёт другой размер.
Используется обычный генератор мира. Сырная порода отделяется одним целым телом,
каменные части разлетаются, поверхностный песок выбрасывается отдельно.
Мышь / WASD вращают камеру, колесо / Space / Ctrl меняют расстояние.
**P** — пауза, **R** — повтор. Esc освобождает мышь и открывает настройки.

Масса песка учитывается пакетами. На экране каждый пакет представлен до 32
нерегулярных частиц размером 0,07–0,13 м. Их рассеивание включено в энергетический
бюджет удара; фиксированной решётки и метровых кубов нет.
Это приближённая физическая модель с оценочными свойствами пород и контактами
по объёмным образцам. [Устройство модели и проверки](diagnostics/cataclysm-physics.md).
Сценарий не изменяет сохранения игры.

Проверочный кадр без окна:

```powershell
cargo run -p vi_game -- --scenario cataclysm --ticks 1800 --size 1280x720 --screenshot diagnostics/cataclysm-sand-fixed.png --hud
```

### Веб-сборка (WebGPU)

```bash
# Первый запуск: установить инструменты, собрать и запустить локальный сервер.
python scripts/build-web.py --install-tools --serve
# Следующие сборки:
python scripts/build-web.py --serve
```

Откройте `http://localhost:8080`. Нужны Python 3.11+, Rust и браузер с WebGPU.
Результат — статические файлы в `dist/v0.1.0/web/`: их можно разместить на HTTPS-хостинге,
в том числе в подкаталоге. Открытие через `file://` не поддерживается.
Каждая сборка также создаёт `dist/v0.1.0/voxel-industry-web.zip` и файл контрольной суммы
`dist/v0.1.0/voxel-industry-web.zip.sha256`. В корне архива лежит `index.html`;
для размещения на хостинге достаточно распаковать архив. CI сохраняет архив
с контрольной суммой и прикладывает их к релизам с тегом `v*`.
`--debug` выбирает сборку для разработки, `--port 8081` меняет порт сервера.
`--skip-build` упаковывает уже собранный WASM выбранного профиля без пересборки.
Проверка компиляции: `cargo check -p vi_game --target wasm32-unknown-unknown`.

Веб-версия хранит настройки в localStorage, а мир в IndexedDB текущего сайта.
Мир сохраняется каждую минуту, при потере фокуса и при выходе из настроек.
При внезапном закрытии вкладки последние изменения могут не успеть сохраниться.
Разные адреса и браузеры используют разные хранилища; очистка данных сайта удаляет сохранения.

Браузер использует общие игровые механики и HUD. Щелчок захватывает курсор,
Backspace открывает и закрывает настройки графики, освобождая курсор;
Esc остаётся браузерной клавишей выхода из fullscreen и захвата мыши.
WASD, мышь, Space, Ctrl, Shift, ЛКМ/ПКМ, цифры и колесо
управляют игроком и инструментами; Tab переключает инструменты и постройки,
E открывает ракету, F удаляет постройки, R вращает постройку, P ставит игру
на паузу, F3 показывает диагностику.

Размеры и настройки нового мира берутся из общего `assets/world.ron` без браузерных
переопределений. Размер вокселя, стартовая платформа с ракетой и баланс производств
совпадают с настольной версией. Симуляция и подготовка рендера
выполняются в потоке браузера, поэтому загрузка может временно задержать страницу.
Canvas автоматически заполняет размер встроенного окна и fullscreen без нижней полосы;
сообщение загрузки исчезает после первого кадра. Настройки графики действуют до перезагрузки.
Файловые сохранения, генератор F2 и системная телеметрия пока доступны
только в настольной версии; прогресс браузерной сессии при перезагрузке теряется.

### Сборка для распространения

Все упаковщики берут версию из `workspace.package.version` в `Cargo.toml` и сохраняют
результаты в `dist/vX.Y.Z/` (сейчас `dist/v0.1.0/`). Разные версии хранятся отдельно;
повторная сборка одной версии обновляет её пакет соответствующей платформы.

Одна команда собирает настольные платформы в `dist/vX.Y.Z/<платформа>/` (`windows-x64`, `linux-x64`,
`macos-arm64`); в каждой папке только исполняемый файл, `assets/` (стандартные ресурсы,
они же встроены в бинарник) и на Windows `dxcompiler.dll`, `dxil.dll` и `licenses/`
(лицензии DXC). Rust нужен только сборщику:

```bash
python scripts/build-all.py          # Windows + Web локально, Linux через WSL, macOS через Actions
python scripts/build-all.py --local  # Windows + Linux через WSL + Web, без Actions
python scripts/build-all.py --platforms windows-x64  # только Windows
python scripts/build-all.py --local --linux-builder cross  # Windows + Linux + Web без WSL, с кросс-тулчейном
python scripts/build-all.py --local --platforms web --install-tools  # только Web, с установкой инструментов
```

Web также собирается локально в `dist/vX.Y.Z/web/`; нужны WASM target и соответствующая
версия `wasm-bindgen-cli` (флаг `--install-tools` устанавливает их через `build-web.py`).
При сборке через Actions с незакоммиченными изменениями, включая новые неигнорируемые
файлы, скрипт предупреждает о различии результатов и продолжает без вопроса.
Локальные сборки включают изменения рабочей папки, macOS из Actions — только запушенный коммит.

На Windows сборка Windows идёт напрямую, Linux — в локальной Ubuntu WSL (нужны Rust,
Python 3.11+, C-компилятор и `strip`; другая дистрибуция задаётся через `--wsl-distro`).
WSL не обязателен: `--linux-builder cross` использует настроенный в Windows кросс-тулчейн
для `x86_64-unknown-linux-gnu`. Одного `rustup target add` недостаточно: нужны Linux-линкер,
целевые C-библиотеки и C-компилятор для нативных зависимостей. Линкер задаётся средствами Cargo,
например `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER`; инструмент удаления отладочных символов —
через `--linux-strip-tool` (по умолчанию `x86_64-linux-gnu-strip`).
Совместимость Linux-пакета зависит от glibc выбранной дистрибуции; текущая Ubuntu использует
glibc 2.39. На Linux локально собираются Linux и Web, macOS загружается из Actions; Windows в этом
случае нужно собирать отдельно на Windows. На macOS локально собираются macOS и Web.
Workflow **Release builds** собирает и упаковывает только macOS ARM64, без запуска тестов.
Для загрузки macOS на Windows/Linux нужен `gh` с авторизацией, а коммит должен быть отправлен
в `origin`: CI собирает именно его. Скрипт сохраняет скачанный архив и SHA-256 в `dist/vX.Y.Z/`,
проверяет контрольную сумму и распаковывает пакет. `package.py` также кладёт рядом с папкой
архив (`.zip` на Windows, `.tar.gz` на Linux и macOS, он сохраняет бит исполнения) и SHA-256.
Упаковать уже существующую папку без пересборки: `python scripts/package.py --archive-only linux-x64`
(также поддерживаются `windows-x64` и `macos-arm64`). Это не обновляет её бинарник и ресурсы.
DXC скачивается из
официального релиза Microsoft (версия и SHA-256 закреплены) в `target/dxc`.
На macOS нужны Xcode Command Line Tools (`xcode-select --install`), бинарник подписывается
ad-hoc, без Apple notarization.

Публикация релиза: тег `v*` в `main` (`git tag v0.1.0 && git push origin v0.1.0`) запускает
workflow, и после успешной сборки архивы macOS и веба с контрольными суммами появляются
на странице Releases репозитория. Windows/Linux нужно собрать локально и добавить командой
`gh release upload v0.1.0 dist/v0.1.0/voxel-industry-windows-x64.zip dist/v0.1.0/voxel-industry-windows-x64.zip.sha256 dist/v0.1.0/voxel-industry-linux-x64.tar.gz dist/v0.1.0/voxel-industry-linux-x64.tar.gz.sha256`.
Без тега macOS доступна как артефакт запуска Actions
(`gh run download <id>`), они хранятся ограниченное время.

API выбирается в меню Esc → Graphics → Graphics API и сохраняется в
`assets/graphics.user.ron`; после смены игра сразу перезапускается (текущая луна не
сохраняется). Если сохранённый API не запускается, игра сбрасывает его на Auto.
Флаг `--backend` перекрывает сохранённый выбор на один запуск.
Сборка не подтверждает работоспособность шейдеров или скорость на конкретном компьютере:
для этого нужен запуск игры на нём. Для явного выбора API: `./voxel-industry --backend metal`.

Each launch automatically creates a separate `logs/game-<timestamp>-<pid>.log` beside the
executable. It records Windows edition/build, CPU, RAM, selected GPU and driver, graphics
limits, shader compilation errors, device loss and Rust panics (including worker-thread
backtraces). Fatal startup errors are recorded too. `RUST_LOG` controls the console;
disk logs always retain errors and startup system information.
The log header and every panic or native-exception report carry the build identity:
`commit=<git sha>` (`+dirty` with uncommitted edits) and `sha256=<hash of the executable>`.
Equal executable hashes mean the same binary. Packaging writes a separate `.sha256`
for the entire distribution archive; verify it against the archive, not the executable.
If the executable directory is not writable, logs fall back to
`%LOCALAPPDATA%/voxel-industry/logs`, then the temporary directory. `VI_LOG_DIR` overrides
the preferred directory. The actual log path is printed at startup.
On Windows, unhandled native exceptions also attempt to write a `.dmp` beside the log.
Send the log and any matching dump when reporting a crash; keep the matching build's
`.pdb` for symbolication. Native reports are best effort: forced process termination,
fail-fast errors and severe stack/heap corruption can prevent crash handlers from running.

Graphics settings are available on **Esc**: VSync, frame limit, render resolution,
fullscreen, progressive rendering, the player model and ray traversal diagnostics.
Changes apply immediately and are saved to `assets/graphics.user.ron` when resuming or
closing the window. Defaults are **100% render resolution and VSync on**. With VSync
disabled, the default software limit is 60 FPS; set it to 0 for no software limit.
Command-line flags override saved settings: `--no-vsync --fps-limit 120` sets a 120 FPS
limit without VSync; `--vsync` enables synchronization. Captures and benchmarks use
defaults plus explicit flags, independently of saved window preferences.

**Shadows** offers Hard (default) and Off; `--shadows hard|off` overrides it.
Legacy saved Soft shadows load as Hard. **Render mode** offers Standard and Cached
Progressive: full-resolution primary intersections are reprojected and reused,
with local edits and a four-frame refresh deadline during motion. Legacy Samples,
2×2 and 4×4 preferences migrate to Cached Progressive. Standard remains the default.
**GI** is an independent, optional diffuse bounce, disabled by default.
Use `--render-mode standard|cached` and `--gi|--no-gi`.
**Near rasterization** offers Off or 6.4/12.8/25.6 m and works with Standard
and Cached Progressive. Faces are selected before the indirect draw: backfaces,
offscreen faces and quads below 2 internal pixels² use tracing instead. Wireframe
respects the selected radius; Off retains a 12.8 m diagnostic mesh.
**Greedy Meshing (experimental)** merges coplanar faces of the same material into
rectangles within each 32³ region. Destruction rebuilds affected regions and their
boundary neighbours. The checkbox enables a 12.8 m near radius when it was Off.
Use `--greedy-meshing --raster-near 128` to reproduce it. Fewer quads do not by
themselves establish a speedup; meshing cost and complete frame time also matter.
The Smooth voxels mode and `--smooth` have been removed. Old saved fields are ignored.
See [cached rendering](CACHED_RENDERING.md) for diagnostics and current limitations,
and [GVOX comparison](RENDER_GVOX_COMPARISON.md) for renderer tradeoffs.

**Dust** adds sparse transparent puffs alongside moving voxel grains.
Use `--dust` or `--no-dust` for captures and runs. Dust is visual only; it does not
replace grains or change their destinations, simulation or material totals.

**Volumetric Fog** start distance follows the planet's radius: **25 m** for the
Moon's default radius of **1024 voxels**, scaling proportionally for other sizes.
Distance is not a user preference. Density and color remain available in **Esc**.
Defaults: **0.020 per metre**, **RGB(198, 220, 234)** (sRGB).
A density of zero disables fog. The volume follows the moon and softens distant
terrain without filling empty space. Captures can override density with `--fog-density N`.

### Controls

| Key | Action |
|---|---|
| Window focus / Click | capture / recapture mouse |
| Esc | open graphics settings / save and resume |
| WASD, Space, Shift | walk, jump, sprint; once the jetpack card is taken (levels I-IV), Space held in the air thrusts up and Ctrl thrusts down: the overload gauge fills with thrust, at 100% it cuts out and takes 15 s on the ground to fall back to 0 |
| F (hold, build menu only) | mark a red zone from the aimed block or ground to the crosshair; releasing removes every building in it, keeping the selected building |
| F7 | fly (Space / Ctrl up and down). Far from the moon W/S/A/D orbit it and Space/Ctrl zoom |
| F1 | show/hide the player's body and first-person arms |
| F2 | world generator: sliders, live preview, generate a new moon, save settings |
| Tab | switch the hotbar between hand tools and the build menu; each bar remembers its last pick |
| Mouse wheel, 1–6 | switch slot on the open bar. Tools (as they are unlocked): Shovel, Hammer, Vacuum, Hand drill, Dynamite. Build (as they are unlocked): Block, Conveyor belt, Elevator, Drill rig, Hover drill rig, Gravity generator |
| Alt + mouse wheel | choose the backpack resource to pour |
| E at the rocket (within 3 m) | open the quota and upgrade-card menu; the cursor is freed and movement and tools are off, the simulation keeps running. Elsewhere E still turns the build ghost |
| LMB / RMB | use tool (hammer / hand drill: break rock; shovel: LMB scoops one portion onto the blade, RMB pours it out, changing tool drops it; vacuum: hold LMB to pull loose matter from the nozzle towards the aim point into the backpack, releasing lets the remaining material finish flying into the backpack, RMB blows the selected resource out; dynamite: LMB throws a charge of the current level that blows after 2.5 s) |
| ←/→, ↑/↓, Q/E | rotate the build ghost: yaw (←/→, Q/E), pitch (↑/↓) by 15° (5° with Alt); Alt+Q/E selects pitch; beside a building's grid every turn is 90° and lines up with it; R = yaw, G = reset |
| Ctrl + wheel | elevator height, or roll of other build ghosts (wheel up tips them away from you) |
| Build tools | LMB click: one block; hold LMB and drag: a row; RMB: cancel the row, or open/close the aimed belt wall |
| M | test aid: ship 5 % of the moon's mass off-world without digging |
| N | test aid: the rocket shuts its bays and launches now with whatever it holds |
| P, F3 | pause simulation, toggle debug menu |
| Ctrl+Alt+Shift+F12 | debug: grant all equipment upgrades at level IV, unlock all buildings, and maximize credits |
| Alt+F3 | cycle active sim chunks, triangle wireframe, ray traversal cost, normal view (independent of F3) |
| F11 | toggle borderless fullscreen |

The Settings menu has a **Day / night cycle** switch, enabled by default. Turning it off freezes the Moon’s orbit and rotation, the Sun’s apparent movement, and Earth’s rotation at their current positions; turning it on resumes them. The default celestial clock runs at about 1967× real time (approximately 20 minutes per rotation) (configurable in the world generator). Existing world settings retain their chosen clock speed.

## Gameplay loop

The player starts on the launch deck beside a cargo rocket 6.8 m tall.
The deck is built from ordinary orange building blocks on the rocket's grid: 17 blocks
(8.5 m) across with cut corners, a girder under its rim and across its middle, and pillars
down to the floor of a level crater 3 m below: a core under the rocket, a pier behind each
flight of stairs, one in each corner and four between them. Player buildings join that grid,
but the launch site's blocks cannot be removed or blasted. On the four bay sides a flight of
stairs, three blocks wide with one-block (0.5 m) steps the player walks up, leads from the
crater floor to the deck; a white ring marks the collection zone, from which the rocket pulls
loose matter into its bays. The rocket is the only buyer: its four bays at the foot stay
open while it loads, and loose matter is taken aboard when it lands within about half a
metre in front of a bay (the end of a belt pointing at it, an elevator's spout) or flies past
a bay mouth (blown by the vacuum or poured from the bucket). A hologram follows the player's
direction around the rocket at fixed standing eye height above the deck and shows the quota
within 20 m. Once the quota is aboard the bays shut, the hologram goes out, the engines
light and the rocket leaves; it lands 30 s after lift-off, pays the cargo's price in credits
and opens with the next quota. The cargo leaves the moon's mass at lift-off. The
rocket cannot be demolished, and nothing can be built where it lands while it is away.
Scenario runs (`--scenario`) have no launch site.

Rock never disappears when mined: it turns into loose rubble of its own layer, which falls,
slides and piles up. Deeper layers are denser, harder (slower to break) and worth more; the
core is cheese. The hand drill stops at hardness 7, so iron-nickel and cheese need a drill rig.
Buildings use a 0.5 m placement grid (an elevator is a column of blocks): block (a plain
orange block that does nothing; hold LMB and drag over the ground to lay a platform of up to
16 × 16 blocks, drag upwards for a column), drill rig (bores a
shaft of its footprint and lays the rubble out through its front face as a 15 cm layer onto
the belt in front), conveyor (carries forward the loose matter resting on it, including a pile
up to 0.5 m above its walls; always running), elevator (at least 3 blocks: the boot and every
shaft block take rubble pressed against their sides, excavator-style buckets lift it, and the
closed head block throws it out through its front face).
Drill rigs and elevators only fill that output layer, no wider than the belt between its
walls, so they never mine or lift more than the belt in front carries away; when the slot in
front is full or covered by another building, a rig stops completely and so does an elevator,
until there is room again. A rig or elevator head facing an elevator is not blocked: it hands
its output straight into that elevator's buckets. Belts move at 0.75 m/s and carry resting
objects such as a burning dynamite stick along with the sand. All buildings are orange; belt
and elevator shaft blocks are cages of eight edges (four posts, four top edges), and belts
keep opaque orange side walls.
A belt bed is one world voxel (10 cm) thick, with no pedestal. Its smooth orange base and
moving treads stay inside the building slot at every angle: the underside is flush with
the block's lower face, and the rubber lane and markings fit between the side walls.
An invisible voxel hull provides conservative sand collisions at tilted seams.
The bottom grain carries its entire contiguous column against local gravity, including
diagonal gravity, rather than against the belt's own up direction. Every carried layer
takes the same step; an obstacle blocks or diverts the whole column without splitting it.
The belt occupies a full building slot: the thin bed rests at its bottom, and side walls
end at the top of the slot.
Belts have side walls two voxels thick so that sand cannot slip through them
however the belt is turned against the voxel lattice, and carry matter along their own
direction at any heading; a wall opens by itself where a belt or machine feeds in from
that side, and RMB on a belt side opens or closes it by hand. Hold LMB and drag to build a row:
belts turn to run the way you drag, an elevator dragged up gets that tall (3 blocks or more). Blocks stand along
local gravity where aimed, freely on the ground or 3 m ahead in the air. Aiming at a building
or into an empty cell against one of its faces joins that building's grid and rotation, even
when the view ray misses the building itself. Terrain blocks this grid selection; away from
adjacent cells placement stays free. Smooth boxes render full buildings; invisible world
hulls provide their collisions and shadows, including those of belt beds.

A row can start freely and join an existing grid during the drag: hold LMB, aim its end into
an empty cell beside the existing blocks, then release. The whole row shifts and rotates to
that grid, with its end attached to the aimed cell. The crosshair readout shows **Grid aligned**
or **Free placement**; aiming away restores the original free start until the row is built.

Grains fall straight along local gravity, not along the nearest of the 26 lattice directions:
each step advances the dominant axis and steps sideways where the gravity line crosses a cell
boundary, so sand falls parallel to the camera's vertical at any spot on the moon.

Falling grains and blast debris are animated by simulation tick: every automaton move is a
one-tick `Flight` (see `vi_world::flight`), drawn as a cube lerped from its old to its new cell
by the fraction of the tick elapsed; blast ejecta flies a multi-tick arc and is written into the
grid on landing. While a cube is in the air, the GPU copy of the grid holds air in its destination
cell, so rays need no per-step lookup to avoid drawing the grain twice.

The world is a cube that extends `margin_voxels` beyond the surface on every side; that cube
is the build limit.

## Physics of a dying moon

The moon is a physical body whose mass is booked voxel by voxel (`vi_moon`, tuned in the
`physics` block of `assets/world.ron`). Digging a shaft to the cheese core barely changes it;
taking the whole moon apart forces the industry to be rebuilt for near-weightlessness.

| What changes | How it is modelled |
|---|---|
| Gravity weakens | The intact moon is a symmetric sphere calibrated to `surface_gravity` (1.62 m/s²). Every write to the voxel grid goes into a mass ledger, so gravity follows the mass that is left. Rubble, machine buffers, the cargo of a rocket on its pad and the backpack still count; only **shipped** cargo (a rocket's lift-off, grains that leave the world) is gone. |
| Direction changes | Mass removed unevenly pulls from where it really was (per 64-voxel block, with a dipole correction). Local "up" leans towards the heavy side; buildings, the player and falling rubble follow it. |
| Spin changes | A free rigid body: angular momentum is conserved and only leaves with shipped cargo, which takes the momentum of the rotating ground it was sold from. Rock mined deep and lifted to the surface slows the moon, mass sinking inwards spins it up, off-axis holes make it precess. Earth and the sun in the sky follow the spin; a tidally locked moon keeps Earth still. |
| Orbit stays | The orbit around Earth does not depend on the moon's mass, and rocket impulses are ignored, so the sky keeps its schedule. |
| Flyers lose orbits | Blast ejecta are real grains in free flight (`vi_world::debris`) in the live gravity field. With less mass the same blast throws rock farther, orbits widen and fast grains leave the world box for good (counted as shipped mass). `vi_moon::Orbit` classifies a state as stable, suborbital or escaping. |
| Ground machinery slips | A drill rig works at `local gravity / original gravity` of its power. The **Hover drill rig** runs at a fixed 55 %, so it overtakes the ground rig once gravity falls below about half. The player's steering grip fades too, and jumps carry higher. |
| Artificial gravity | **Gravity generators** add a 1.62 m/s² field (24 m reach) pulling towards their base. Below 30 % of normal gravity loose matter settles slowly and below 1 % it hangs in place, so rubble only reaches belts, rocket bays and elevators inside a generator's field; ground rigs regain their grip there. |

The HUD shows local gravity, remaining mass, spin and the lean of gravity. Spin is exact but
slow at real-time rates (a 27-day orbit); raise `time_scale` in the `physics` block to watch
the sky drift. Rotation is simulated about the moon's centre: the motion of its centre of mass
under uneven mining is not.

## Layout

| Crate | Role |
|---|---|
| `vi_core` | materials (`assets/materials.ron`), world config (`assets/world.ron`), noise |
| `vi_moon` | the moon as a body: mass ledger, gravity field, artificial gravity, rotation and sky, orbit classification |
| `vi_world` | region/chunk storage, moon generator, procedural (unmaterialized) regions, ray picking, flying debris |
| `vi_sim` | granular cellular automaton: live gravity field, parallel region batches, chunk activity and sleep |
| `vi_render` | sparse GPU voxel buffers and the raymarching shader |
| `vi_physics` | first-person controller under local gravity |
| `vi_machines` | mining, explosions, machines (drill rigs, hover rigs, belts, gravity generators) |
| `vi_game` | window, HUD, tools, offscreen captures |

User-facing terminology: 8³ voxels form a chunk (0.8 m); 32³ voxels form a region (3.2 m).
Internal Rust types remain `Brick` and `Chunk`, respectively. Storage uses 32³ regions of 8³ chunks, each uniform or dense (`u8` material ids). Buried regions
stay procedural until needed. The default moon is 204.8 m across, with
0.1 m voxels (R = 1024) and 256 m of building airspace. World coordinates and GPU ray
traversal use one voxel as one unit; physical settings in metres are converted at the boundary.
Camera ray coefficients, LOD distances and Earth disk constants are prepared on the CPU.
Voxel and building block sizes are engine constants in `vi_core::units`: all worlds use
0.1 m world voxels and a separate 0.5 m building grid (5 voxels per block). World files
choose the planet radius and build margin. An uploaded cube-map height field supplies the
coarse silhouette everywhere; the shader requests visible detail through asynchronous GPU
feedback. A sparse macro grid avoids a planet-sized table of fine regions. Detail generation
runs in the background with 32 jobs in flight; the render cache targets 4096 detail regions.
Regions unseen for 240 frames return to the silhouette unless simulation needs them. Recently
visible regions stay resident under cache pressure; both terrain and rasterized buildings
request their own detail, including building hulls used for shadows. Edited
regions retain a coarse proxy and lossless RLE (or raw bytes when smaller), and restore exactly
when read or interacted with. The cache target excludes regions held by active simulation
and is soft for currently visible detail.

## Verification

```bash
cargo test --release --workspace
```

Offscreen capture and scripted scenarios (no window):

```bash
cargo run -p vi_game -- --scenario pit --ticks 900 --screenshot shots/pit.png
```

Views: `--view surface|high|space`. Scenarios: `explode`, `dig`, `chain` (drill rig →
conveyor with an open end), `pit` (quarry → elevator → conveyor with an open end), `factory` (48 production
lines per `--scale` unit, including 8 m towers, cascades and open belt ends), `dismantle` (quarry a
flank and ship the rock off-world; logs gravity, lean and spin before and after).
`rocket` lays the launch site; `launch` also sends the rocket off at once, so `--ticks` picks
the moment of the flight (lift-off at 150, touchdown at 1950). `--hud` draws the in-game HUD,
including the rocket's hologram, over the capture:
`--scenario launch --ticks 1965 --view surface --hud --screenshot shots/landed.png`.
`visual` builds one idle belt viewed from its lit side to check planar shadows after the
detail cache has aged. Set `VI_CAPTURE_WARMUP=360` for that check. See [RENDERING.md](RENDERING.md).

The interactive game runs simulation on a worker thread with one tick in flight. Player
physics and rendering read complete snapshots; input clicks remain pending until accepted.
Active 8³ chunks have independent sleep timers. A worker task processes active chunks
inside a 32³ region; storage granularity does not imply one task per small chunk. Each tick prioritizes nearby chunks and
machines, and deferred work gains priority with age. The granular budget is 4096 chunks or
12 ms, followed by machines using the remaining tick time (4 ms reserved for overhead).
A running parallel batch or machine update finishes before checking the deadline, so these
are soft time limits. Under overload distant work updates less often. The HUD and scenario
reports expose deferred work; a low tick time does not imply every machine ran that tick.
Drill shafts are implicit: only the current digging layer is built, rather than all 48 m.
Machine ownership is also stored in 8³ chunks: uniform interiors use one machine id, boundary
chunks keep shared per-voxel ids. Removing a building walks its occupied chunks.

```bash
# Tick timings: p50/p99/max, active chunks and deferred work.
cargo run -p vi_game -- --scenario factory --scale 10 --ticks 900 --bench-sim
# Compare complete simulation work with budgets disabled.
cargo run -p vi_game -- --scenario factory --scale 1 --ticks 90 --bench-sim --sim-unlimited
# CPU + GPU frame loop with background simulation, after 60 warm-up frames.
cargo run -p vi_game -- --scenario factory --scale 1 --ticks 90 --bench-frames 180 --size 1600x900
# Frozen render snapshot: 30 warm-up frames, no simulation or streaming during measurement.
# Repeat with dx12 to compare APIs on the same adapter and scene.
cargo run -p vi_game -- --backend vulkan --scenario factory --scale 1 --ticks 0 --bench-render 120 --size 1600x900
```

The frame benchmark has one GPU frame in flight and reports actual elapsed frames/second,
frame percentiles, simulation ticks/second, and CPU stages. It is offscreen without UI or
vsync. GPU pass time alone is not a measurement of the full game's FPS. Set `RUST_LOG=info`
if the shell overrides the default logging filter.

## Campaign progression

The campaign state lives in the simulation and is tuned in `assets/progression.ron`
(level tables, quota schedule, building prices, meteor classes). Progress lasts for the
current session only.

- **Start:** shovel I, hammer I, the plain block and 100 credits.
- **Quotas:** each trip needs a list of voxels per resource (regolith from quota 1; breccia 4,
  anorthosite 7, basalt 10, ilmenite 13, olivine 16, iron-nickel 19). Each starts at 100
  and grows as 100 × n², where n is the number of trips since that resource appeared. Cheese never counts towards a quota, is accepted
  without limit and is sold with the cargo.
- **Cards:** choose one of three distinct upgrades per quota. Odd quotas offer equipment,
  even quotas offer buildings; a completed category gives way to the remaining category.
  The offer stays fixed for the quota. Equipment follows shovel I-IV -> vacuum I-IV,
  hammer I-IV -> hand drill I-IV -> dynamite I-IV, backpack I-IV after the vacuum,
  and jetpack I-IV. Conveyor, elevator, ground drill, hover drill and gravity generator
  each have levels I-IV. Machine speed/work or generator range scales x1/x2/x4/x8.
  F toggles a camera flashlight in tool mode; it has no upgrade levels.
- **Economy:** buildings cost credits (block 10, belt 50, elevator 100 per block of height,
  drill rig 1000, hover rig 2500, gravity generator 2000); demolishing refunds what was paid.
- **Meteors:** a separate simulation event system drops small, medium and large meteors at
  uniformly random points of the planet. Their sizes follow the enabled crater sizes in the world
  generator; impact energy scales with the target crater volume. Terrain resistance affects the
  resulting crater. Impacts break and scatter existing matter only.

Wireframe shows the near voxel mesh (at least 128 voxels around the camera), building boxes and flying voxel triangles as white edges on black, with hidden edges occluded. Ray-traced distant terrain and smooth implicit surfaces have no triangle mesh; this diagnostic uses the near voxel mesh even when smooth rendering is enabled.

The F3 panel shows the CPU model, active GPU model/API, CPU system/game utilization and the game's busiest GPU engine utilization. Samples refresh once per second on a worker while F3 is open. CPU game load is normalized to total CPU capacity; GPU engines are not summed. Windows GPU counters may be unavailable on some drivers. No in-game help panel or H shortcut is shown.

Chosen upgrades wait for the player to open the rocket interface after its return. Opening it grants the waiting upgrades once and plays a full-screen reveal for each in order. Pending upgrades and building levels persist in saves.

Required resources are capped at the quota. The hologram lists every requirement, requests upgrade selection when full, and displays the countdown before lift-off.
