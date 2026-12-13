# Эталон детерминизма перед переносом на Bevy

Снят на коммите `de6164f` (ветка `Bevy`, до любых правок зависимостей и имён), rustc 1.99.1, glam 0.30.

## Как устроена проверка

- Записи (`--replay`) хешей не содержат у синтетических прогонов, а живых записей в репозитории нет (они лежат в папке данных игры) — эталон по записям снять нечем.
- Тест `bevy_replays_match_the_reference_ticks` в `crates/vi_game/src/replay_tests.rs` сравнивает 13 контрольных точек с разделом для `e2c3e70`. Другие тесты сравнивают прогоны при разном числе потоков, порядке работы и загрузке мира.
- Поэтому добавлен ignored-тест `print_baseline_hashes`: печатает абсолютные `StateHashes` на фиксированных сценариях (4 потока rayon; результат от числа потоков не зависит — это проверяют соседние тесты).

## Команда

```powershell
cargo test -p vi_game print_baseline_hashes -- --ignored --nocapture 2>&1 | Select-String '^HASH'
```

Дважды подряд — одинаковый вывод. Хеши — hex, `StateHashes` по подсистемам.

## Значения

```
HASH scenario_90 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=341dcee7d17e1dd7 machines=4e737b7d2f4717cd tools=54e861855a274d14 meteors=8ab10b85cd895005 total=7473648b3855cc19
HASH scenario_90 tick=60 voxels=73462294dae80d76 granular=c8a1a423a2287bee grains=1eeddb94483008b6 body=5f967e798a8683a4 machines=ba5e9a8574ebdccd tools=1195bad75054fa64 meteors=cdce56bdac710cf5 total=6d509913a510e2a6
HASH scenario_90 tick=90 voxels=fd5ffece7621e2cb granular=fdbc2fb752e19568 grains=1eeddb94483008b6 body=89d9d6b5e702c2a6 machines=ed5b5c8067733481 tools=03eec22361d0c438 meteors=72a4ded2195365bb total=d42483227254b7ce
HASH scenario_budget7_60 tick=20 voxels=15f0191bfa96bef6 granular=cfeb4d7c27825779 grains=1eeddb94483008b6 body=12bb22dda7259adc machines=ec2bbff6113dc76a tools=e686cede7df6d9c0 meteors=a68829a8a2d2ca72 total=166bd5f55de5493e
HASH scenario_budget7_60 tick=40 voxels=902f532b2d75d8f3 granular=d5cd220e302e67a1 grains=1eeddb94483008b6 body=36b9755178ebbd6a machines=ed48e456ced6469e tools=e63178456c201f0b meteors=1f80a543d4dfda57 total=06733d1b318ee1b2
HASH scenario_budget7_60 tick=60 voxels=e05b3fa707c24b39 granular=de15b9a5851f5423 grains=1eeddb94483008b6 body=effee52922f9c97b machines=b7cfd3d1f14683eb tools=4b92ff0046d391cb meteors=cdce56bdac710cf5 total=08e24351f7168504
HASH throw_45 tick=15 voxels=83d31077d95db5f1 granular=a253ca46c9bd47c7 grains=1eeddb94483008b6 body=e1161b973bf68af2 machines=626cdd0c46cc6678 tools=f24f25be07f45c7f meteors=c96b246aec10dfd7 total=58d511c433fd9ab2
HASH throw_45 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=341dcee7d17e1dd7 machines=4e737b7d2f4717cd tools=54e861855a274d14 meteors=8ab10b85cd895005 total=7473648b3855cc19
HASH throw_45 tick=45 voxels=31cae37156be5f5c granular=ddc6eb86d8bf5871 grains=1eeddb94483008b6 body=c7af174f0a56383f machines=c5f0e49dc800b232 tools=4b4dc64a52f5adc1 meteors=b5edba8ab8c057e9 total=09dc1b16e55ddccc
HASH rail_200 tick=50 voxels=f61e6a90de4b508a granular=6fc3e63add33e693 grains=1eeddb94483008b6 body=a2f02a34d735c4d7 machines=b97f7586c5a354eb tools=82b127a6f8047387 meteors=ebc7a95d4d7cbe1a total=05973cae8b61cc1b
HASH rail_200 tick=100 voxels=8f858bc90e7e5a67 granular=256e19cf83a20360 grains=1eeddb94483008b6 body=b72179c2bdcf46a2 machines=deee965709edc537 tools=00e12fdfd223eb70 meteors=7606f7af841484ae total=55ed273c747f3995
HASH rail_200 tick=150 voxels=60090d44ba12ab91 granular=9f821f59dca4b9ef grains=1eeddb94483008b6 body=c7a6e2c5ae9e4a35 machines=f9f21a7592ca7693 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=863ac57cda87f0df
HASH rail_200 tick=200 voxels=f65de5781c5f82cd granular=0fa4d7f20195b42e grains=dfe94d7dafabf334 body=bdcfbb59607d9498 machines=36e088aa57a837ea tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=bbef185ef6db92a4
```

## Эталон для Bevy (glam 0.33)

Снят на glam 0.33.12 (`Cargo.lock`), rust-version 1.97.1. **С этого момента сверка идёт с ним**; эталон `de6164f` (glam 0.30) выше остаётся для истории.

Расхождение со старым эталоном — только подсистема `body` (и зависящий от неё `total`); `voxels`, `granular`, `grains`, `machines`, `tools`, `meteors` совпали бит-в-бит.

Причина: `DMat3::determinant` (glam 0.33.8, PR #828/#836, выравнивание с `Mat4`). Раньше `z_axis.dot(x_axis.cross(y_axis))`, теперь `x_axis.dot(y_axis.cross(z_axis))`; `inverse` переписан через `inverse_checked`. Математически то же, но порядок сложений в f64 другой, и последний бит меняется. Вызывается в `vi_moon::spin::step` (`inertia.determinant()` и `inertia.inverse()`), шаг вращения тела. Бисекция: glam 0.31.1, 0.32.1, 0.33.0, 0.33.7 дают старые хеши, 0.33.8 и 0.33.12 — новые. Код под старое поведение не подгонялся.

Детерминизм на glam 0.33.12: два прогона подряд, `RAYON_NUM_THREADS=1` и `=8` дают одинаковый вывод (тест сам строит пул из 4 потоков; независимость от числа потоков отдельно проверяют тесты `thread_count_does_not_change_any_tick` и др.).

```
HASH scenario_90 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=4e737b7d2f4717cd tools=54e861855a274d14 meteors=8ab10b85cd895005 total=b18f87d549271e78
HASH scenario_90 tick=60 voxels=73462294dae80d76 granular=c8a1a423a2287bee grains=1eeddb94483008b6 body=5f967e798a8683a4 machines=ba5e9a8574ebdccd tools=1195bad75054fa64 meteors=cdce56bdac710cf5 total=6d509913a510e2a6
HASH scenario_90 tick=90 voxels=fd5ffece7621e2cb granular=fdbc2fb752e19568 grains=1eeddb94483008b6 body=a7697b2f55aabb31 machines=ed5b5c8067733481 tools=03eec22361d0c438 meteors=72a4ded2195365bb total=5a0e489dc5c0cd85
HASH scenario_budget7_60 tick=20 voxels=15f0191bfa96bef6 granular=cfeb4d7c27825779 grains=1eeddb94483008b6 body=12bb22dda7259adc machines=ec2bbff6113dc76a tools=e686cede7df6d9c0 meteors=a68829a8a2d2ca72 total=166bd5f55de5493e
HASH scenario_budget7_60 tick=40 voxels=902f532b2d75d8f3 granular=d5cd220e302e67a1 grains=1eeddb94483008b6 body=feb801d5d6f3876e machines=ed48e456ced6469e tools=e63178456c201f0b meteors=1f80a543d4dfda57 total=1513ce7fa56f274b
HASH scenario_budget7_60 tick=60 voxels=e05b3fa707c24b39 granular=de15b9a5851f5423 grains=1eeddb94483008b6 body=8628268cfe2b7e82 machines=b7cfd3d1f14683eb tools=4b92ff0046d391cb meteors=cdce56bdac710cf5 total=4f0a8fc16ee4c0b2
HASH throw_45 tick=15 voxels=83d31077d95db5f1 granular=a253ca46c9bd47c7 grains=1eeddb94483008b6 body=e1161b973bf68af2 machines=626cdd0c46cc6678 tools=f24f25be07f45c7f meteors=c96b246aec10dfd7 total=58d511c433fd9ab2
HASH throw_45 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=4e737b7d2f4717cd tools=54e861855a274d14 meteors=8ab10b85cd895005 total=b18f87d549271e78
HASH throw_45 tick=45 voxels=31cae37156be5f5c granular=ddc6eb86d8bf5871 grains=1eeddb94483008b6 body=c7af174f0a56383f machines=c5f0e49dc800b232 tools=4b4dc64a52f5adc1 meteors=b5edba8ab8c057e9 total=09dc1b16e55ddccc
HASH rail_200 tick=50 voxels=f61e6a90de4b508a granular=6fc3e63add33e693 grains=1eeddb94483008b6 body=3298fed447ebfd4b machines=b97f7586c5a354eb tools=82b127a6f8047387 meteors=ebc7a95d4d7cbe1a total=aecc3d4ae1bc26ec
HASH rail_200 tick=100 voxels=8f858bc90e7e5a67 granular=256e19cf83a20360 grains=1eeddb94483008b6 body=b72179c2bdcf46a2 machines=deee965709edc537 tools=00e12fdfd223eb70 meteors=7606f7af841484ae total=55ed273c747f3995
HASH rail_200 tick=150 voxels=60090d44ba12ab91 granular=9f821f59dca4b9ef grains=1eeddb94483008b6 body=79525b49cc6c09d2 machines=f9f21a7592ca7693 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=8489e256cc52565a
HASH rail_200 tick=200 voxels=f65de5781c5f82cd granular=0fa4d7f20195b42e grains=dfe94d7dafabf334 body=fe09b5623bfe64e3 machines=36e088aa57a837ea tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=f32897e61b0ddd7a
```

## Эталон для Bevy после обновления из main (`e2c3e70`)

Ветка `Bevy` перенесена на `main` `e2c3e70`. **Сверка идёт с этим блоком.** От предыдущего блока отличается только `machines` (и `total`): в `main` появилась задержка стройки зданий (`68e8856`, таймер `build_ticks` входит в состояние машин). Остальные подсистемы совпали бит-в-бит.

```
HASH scenario_90 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=e2ee5f7fc4fc3f6a tools=54e861855a274d14 meteors=8ab10b85cd895005 total=3988dc26504d398f
HASH scenario_90 tick=60 voxels=73462294dae80d76 granular=c8a1a423a2287bee grains=1eeddb94483008b6 body=5f967e798a8683a4 machines=b67f3c0d8f317487 tools=1195bad75054fa64 meteors=cdce56bdac710cf5 total=c130429dbde7e72c
HASH scenario_90 tick=90 voxels=fd5ffece7621e2cb granular=fdbc2fb752e19568 grains=1eeddb94483008b6 body=a7697b2f55aabb31 machines=5f1d50f424f1aeff tools=03eec22361d0c438 meteors=72a4ded2195365bb total=6e2a93f46dd2a3d9
HASH scenario_budget7_60 tick=20 voxels=15f0191bfa96bef6 granular=cfeb4d7c27825779 grains=1eeddb94483008b6 body=12bb22dda7259adc machines=28b0c0fbeb01c2c9 tools=e686cede7df6d9c0 meteors=a68829a8a2d2ca72 total=ae3f3d9864437184
HASH scenario_budget7_60 tick=40 voxels=902f532b2d75d8f3 granular=d5cd220e302e67a1 grains=1eeddb94483008b6 body=feb801d5d6f3876e machines=db3af61ce399be4c tools=e63178456c201f0b meteors=1f80a543d4dfda57 total=0eb7ee1b94f095ff
HASH scenario_budget7_60 tick=60 voxels=e05b3fa707c24b39 granular=de15b9a5851f5423 grains=1eeddb94483008b6 body=8628268cfe2b7e82 machines=3182e42f28413bfc tools=4b92ff0046d391cb meteors=cdce56bdac710cf5 total=e61c16eae6884ccf
HASH throw_45 tick=15 voxels=83d31077d95db5f1 granular=a253ca46c9bd47c7 grains=1eeddb94483008b6 body=e1161b973bf68af2 machines=9f8f83e7cac2e247 tools=f24f25be07f45c7f meteors=c96b246aec10dfd7 total=d0e951a3e3585ac2
HASH throw_45 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=e2ee5f7fc4fc3f6a tools=54e861855a274d14 meteors=8ab10b85cd895005 total=3988dc26504d398f
HASH throw_45 tick=45 voxels=31cae37156be5f5c granular=ddc6eb86d8bf5871 grains=1eeddb94483008b6 body=c7af174f0a56383f machines=dadf5fe618539080 tools=4b4dc64a52f5adc1 meteors=b5edba8ab8c057e9 total=80ef32397c68c152
HASH rail_200 tick=50 voxels=f61e6a90de4b508a granular=6fc3e63add33e693 grains=1eeddb94483008b6 body=3298fed447ebfd4b machines=faee22b896b65539 tools=82b127a6f8047387 meteors=ebc7a95d4d7cbe1a total=d3b9bde671cf73af
HASH rail_200 tick=100 voxels=8f858bc90e7e5a67 granular=256e19cf83a20360 grains=1eeddb94483008b6 body=b72179c2bdcf46a2 machines=9476b4774ec1e10c tools=00e12fdfd223eb70 meteors=7606f7af841484ae total=370b7ddd5558c903
HASH rail_200 tick=150 voxels=60090d44ba12ab91 granular=9f821f59dca4b9ef grains=1eeddb94483008b6 body=79525b49cc6c09d2 machines=0498440132b9ad6f tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=2fcd20b50104d8b1
HASH rail_200 tick=200 voxels=f65de5781c5f82cd granular=0fa4d7f20195b42e grains=dfe94d7dafabf334 body=fe09b5623bfe64e3 machines=a75ab6a263f2ffbf tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=dc5a666b507b58d0
```
