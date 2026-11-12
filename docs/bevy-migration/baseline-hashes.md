# Эталон детерминизма перед переносом на Bevy

Снят на коммите `de6164f` (ветка `Bevy`, до любых правок зависимостей и имён), rustc 1.99.1, glam 0.30.

## Как устроена проверка

- Записи (`--replay`) хешей не содержат у синтетических прогонов, а живых записей в репозитории нет (они лежат в папке данных игры) — эталон по записям снять нечем.
- Тесты `crates/vi_game/src/replay_tests.rs` сравнивают хеши только между прогонами (потоки, повтор, воркер, residency) — абсолютных значений в них нет.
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
