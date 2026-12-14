# Р­С‚Р°Р»РѕРЅ РґРµС‚РµСЂРјРёРЅРёР·РјР° РїРµСЂРµРґ РїРµСЂРµРЅРѕСЃРѕРј РЅР° Bevy

РЎРЅСЏС‚ РЅР° РєРѕРјРјРёС‚Рµ `de6164f` (РІРµС‚РєР° `Bevy`, РґРѕ Р»СЋР±С‹С… РїСЂР°РІРѕРє Р·Р°РІРёСЃРёРјРѕСЃС‚РµР№ Рё РёРјС‘РЅ), rustc 1.99.1, glam 0.30.

## РљР°Рє СѓСЃС‚СЂРѕРµРЅР° РїСЂРѕРІРµСЂРєР°

- Р—Р°РїРёСЃРё (`--replay`) С…РµС€РµР№ РЅРµ СЃРѕРґРµСЂР¶Р°С‚ Сѓ СЃРёРЅС‚РµС‚РёС‡РµСЃРєРёС… РїСЂРѕРіРѕРЅРѕРІ, Р° Р¶РёРІС‹С… Р·Р°РїРёСЃРµР№ РІ СЂРµРїРѕР·РёС‚РѕСЂРёРё РЅРµС‚ (РѕРЅРё Р»РµР¶Р°С‚ РІ РїР°РїРєРµ РґР°РЅРЅС‹С… РёРіСЂС‹) вЂ” СЌС‚Р°Р»РѕРЅ РїРѕ Р·Р°РїРёСЃСЏРј СЃРЅСЏС‚СЊ РЅРµС‡РµРј.
- РўРµСЃС‚ `bevy_replays_match_the_reference_ticks` РІ `crates/vi_game/src/replay_tests.rs` СЃСЂР°РІРЅРёРІР°РµС‚ 13 РєРѕРЅС‚СЂРѕР»СЊРЅС‹С… С‚РѕС‡РµРє СЃ СЂР°Р·РґРµР»РѕРј РґР»СЏ `e2c3e70`. Р”СЂСѓРіРёРµ С‚РµСЃС‚С‹ СЃСЂР°РІРЅРёРІР°СЋС‚ РїСЂРѕРіРѕРЅС‹ РїСЂРё СЂР°Р·РЅРѕРј С‡РёСЃР»Рµ РїРѕС‚РѕРєРѕРІ, РїРѕСЂСЏРґРєРµ СЂР°Р±РѕС‚С‹ Рё Р·Р°РіСЂСѓР·РєРµ РјРёСЂР°.
- РџРѕСЌС‚РѕРјСѓ РґРѕР±Р°РІР»РµРЅ ignored-С‚РµСЃС‚ `print_baseline_hashes`: РїРµС‡Р°С‚Р°РµС‚ Р°Р±СЃРѕР»СЋС‚РЅС‹Рµ `StateHashes` РЅР° С„РёРєСЃРёСЂРѕРІР°РЅРЅС‹С… СЃС†РµРЅР°СЂРёСЏС… (4 РїРѕС‚РѕРєР° rayon; СЂРµР·СѓР»СЊС‚Р°С‚ РѕС‚ С‡РёСЃР»Р° РїРѕС‚РѕРєРѕРІ РЅРµ Р·Р°РІРёСЃРёС‚ вЂ” СЌС‚Рѕ РїСЂРѕРІРµСЂСЏСЋС‚ СЃРѕСЃРµРґРЅРёРµ С‚РµСЃС‚С‹).

## РљРѕРјР°РЅРґР°

```powershell
cargo test -p vi_game print_baseline_hashes -- --ignored --nocapture 2>&1 | Select-String '^HASH'
```

Р”РІР°Р¶РґС‹ РїРѕРґСЂСЏРґ вЂ” РѕРґРёРЅР°РєРѕРІС‹Р№ РІС‹РІРѕРґ. РҐРµС€Рё вЂ” hex, `StateHashes` РїРѕ РїРѕРґСЃРёСЃС‚РµРјР°Рј.

## Р—РЅР°С‡РµРЅРёСЏ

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

## Р­С‚Р°Р»РѕРЅ РґР»СЏ Bevy (glam 0.33)

РЎРЅСЏС‚ РЅР° glam 0.33.12 (`Cargo.lock`), rust-version 1.97.1. **РЎ СЌС‚РѕРіРѕ РјРѕРјРµРЅС‚Р° СЃРІРµСЂРєР° РёРґС‘С‚ СЃ РЅРёРј**; СЌС‚Р°Р»РѕРЅ `de6164f` (glam 0.30) РІС‹С€Рµ РѕСЃС‚Р°С‘С‚СЃСЏ РґР»СЏ РёСЃС‚РѕСЂРёРё.

Р Р°СЃС…РѕР¶РґРµРЅРёРµ СЃРѕ СЃС‚Р°СЂС‹Рј СЌС‚Р°Р»РѕРЅРѕРј вЂ” С‚РѕР»СЊРєРѕ РїРѕРґСЃРёСЃС‚РµРјР° `body` (Рё Р·Р°РІРёСЃСЏС‰РёР№ РѕС‚ РЅРµС‘ `total`); `voxels`, `granular`, `grains`, `machines`, `tools`, `meteors` СЃРѕРІРїР°Р»Рё Р±РёС‚-РІ-Р±РёС‚.

РџСЂРёС‡РёРЅР°: `DMat3::determinant` (glam 0.33.8, PR #828/#836, РІС‹СЂР°РІРЅРёРІР°РЅРёРµ СЃ `Mat4`). Р Р°РЅСЊС€Рµ `z_axis.dot(x_axis.cross(y_axis))`, С‚РµРїРµСЂСЊ `x_axis.dot(y_axis.cross(z_axis))`; `inverse` РїРµСЂРµРїРёСЃР°РЅ С‡РµСЂРµР· `inverse_checked`. РњР°С‚РµРјР°С‚РёС‡РµСЃРєРё С‚Рѕ Р¶Рµ, РЅРѕ РїРѕСЂСЏРґРѕРє СЃР»РѕР¶РµРЅРёР№ РІ f64 РґСЂСѓРіРѕР№, Рё РїРѕСЃР»РµРґРЅРёР№ Р±РёС‚ РјРµРЅСЏРµС‚СЃСЏ. Р’С‹Р·С‹РІР°РµС‚СЃСЏ РІ `vi_moon::spin::step` (`inertia.determinant()` Рё `inertia.inverse()`), С€Р°Рі РІСЂР°С‰РµРЅРёСЏ С‚РµР»Р°. Р‘РёСЃРµРєС†РёСЏ: glam 0.31.1, 0.32.1, 0.33.0, 0.33.7 РґР°СЋС‚ СЃС‚Р°СЂС‹Рµ С…РµС€Рё, 0.33.8 Рё 0.33.12 вЂ” РЅРѕРІС‹Рµ. РљРѕРґ РїРѕРґ СЃС‚Р°СЂРѕРµ РїРѕРІРµРґРµРЅРёРµ РЅРµ РїРѕРґРіРѕРЅСЏР»СЃСЏ.

Р”РµС‚РµСЂРјРёРЅРёР·Рј РЅР° glam 0.33.12: РґРІР° РїСЂРѕРіРѕРЅР° РїРѕРґСЂСЏРґ, `RAYON_NUM_THREADS=1` Рё `=8` РґР°СЋС‚ РѕРґРёРЅР°РєРѕРІС‹Р№ РІС‹РІРѕРґ (С‚РµСЃС‚ СЃР°Рј СЃС‚СЂРѕРёС‚ РїСѓР» РёР· 4 РїРѕС‚РѕРєРѕРІ; РЅРµР·Р°РІРёСЃРёРјРѕСЃС‚СЊ РѕС‚ С‡РёСЃР»Р° РїРѕС‚РѕРєРѕРІ РѕС‚РґРµР»СЊРЅРѕ РїСЂРѕРІРµСЂСЏСЋС‚ С‚РµСЃС‚С‹ `thread_count_does_not_change_any_tick` Рё РґСЂ.).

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

## Р­С‚Р°Р»РѕРЅ РґР»СЏ Bevy РїРѕСЃР»Рµ РѕР±РЅРѕРІР»РµРЅРёСЏ РёР· main (`e2c3e70`)

Р’РµС‚РєР° `Bevy` РїРµСЂРµРЅРµСЃРµРЅР° РЅР° `main` `e2c3e70`. **РЎРІРµСЂРєР° РёРґС‘С‚ СЃ СЌС‚РёРј Р±Р»РѕРєРѕРј.** РћС‚ РїСЂРµРґС‹РґСѓС‰РµРіРѕ Р±Р»РѕРєР° РѕС‚Р»РёС‡Р°РµС‚СЃСЏ С‚РѕР»СЊРєРѕ `machines` (Рё `total`): РІ `main` РїРѕСЏРІРёР»Р°СЃСЊ Р·Р°РґРµСЂР¶РєР° СЃС‚СЂРѕР№РєРё Р·РґР°РЅРёР№ (`68e8856`, С‚Р°Р№РјРµСЂ `build_ticks` РІС…РѕРґРёС‚ РІ СЃРѕСЃС‚РѕСЏРЅРёРµ РјР°С€РёРЅ). РћСЃС‚Р°Р»СЊРЅС‹Рµ РїРѕРґСЃРёСЃС‚РµРјС‹ СЃРѕРІРїР°Р»Рё Р±РёС‚-РІ-Р±РёС‚.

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

## Rules v4 reference

The original v3 simulation at 6963846 reproduced all 13 v3 rows. An isolated
control with only RAIL_SCALE, BUILDING_SCALE, DRILL_MODEL_SCALE and DRILL_BORE_M
set to 1.0 and SIMULATION_RULES_VERSION set to 4 reproduced all 13 rows below
including every subsystem, independently of the model, pose and save changes.
Each scenario places a larger drill. Its hull and bore affect world edits,
granular activity, body mass, machine state and tool interactions. The rail
scenario also changes container footprints, port positions and cart motion.
Meteor hashes are identical throughout. Individual grains differ only at rail
tick 200. The v3 reference is retained for comparison.

```text
HASH scenario_90 tick=30 voxels=86a39bb16f16b173 granular=0f757c1198ba5922 grains=1eeddb94483008b6 body=ef57783688bac598 machines=463c7dbb9c629941 tools=dca3b2f0b76ef3c2 meteors=8ab10b85cd895005 total=a9a6ff7ca2f4ae46
HASH scenario_90 tick=60 voxels=d7e14ff2b3b4a49b granular=5d1afd18b24f4e58 grains=1eeddb94483008b6 body=2464a7b977ad7083 machines=25003bedcd6c8a0d tools=57a3ec07b40317a2 meteors=cdce56bdac710cf5 total=f0554ef8ae44ee65
HASH scenario_90 tick=90 voxels=9074f494519d6b7b granular=59bb6a6d95df302c grains=1eeddb94483008b6 body=63d898db9ad0c58d machines=0cedbca7d67fcd59 tools=1019ef5718153f51 meteors=72a4ded2195365bb total=edba70b85a322f31
HASH scenario_budget7_60 tick=20 voxels=f53309b55deb871b granular=61f5fc9333b0f55e grains=1eeddb94483008b6 body=8ca67e936f68947a machines=89c4f0a8ed08b2aa tools=a308e7b1d703a527 meteors=a68829a8a2d2ca72 total=f8cb2a0514aa62c4
HASH scenario_budget7_60 tick=40 voxels=be71bb684566e293 granular=4fb1e88547f6af73 grains=1eeddb94483008b6 body=04590ed4882ba872 machines=c1ebb41279ae6196 tools=f428d68cd12d3b3a meteors=1f80a543d4dfda57 total=8fa77b5db3eee539
HASH scenario_budget7_60 tick=60 voxels=39897d41cf366ecf granular=305ff67dea01a300 grains=1eeddb94483008b6 body=c9cb396ea4b9f35f machines=9ee9f274b564817f tools=60030836618cb9eb meteors=cdce56bdac710cf5 total=1ab70df02a825370
HASH throw_45 tick=15 voxels=fd947395246fdb76 granular=a2e01be960f5efbf grains=1eeddb94483008b6 body=b953e6245aa977b2 machines=342e8484142d3f00 tools=8e35f803c2c44c15 meteors=c96b246aec10dfd7 total=11d32f7c447e98e6
HASH throw_45 tick=30 voxels=86a39bb16f16b173 granular=0f757c1198ba5922 grains=1eeddb94483008b6 body=ef57783688bac598 machines=463c7dbb9c629941 tools=dca3b2f0b76ef3c2 meteors=8ab10b85cd895005 total=a9a6ff7ca2f4ae46
HASH throw_45 tick=45 voxels=bb46fafac1e7d295 granular=c8a1d09924f78720 grains=1eeddb94483008b6 body=d6feb45c65baa66f machines=d005cb0df848c1e5 tools=5423f91fdfbf0f95 meteors=b5edba8ab8c057e9 total=bc8963960ef4304e
HASH rail_200 tick=50 voxels=e3c6951898c2ed8a granular=2b7f96e11a202bec grains=1eeddb94483008b6 body=9ec278dadb5b7b88 machines=b652c9538ce46cbc tools=bbe74f7ff26a4ffa meteors=ebc7a95d4d7cbe1a total=21237e48c267cc1d
HASH rail_200 tick=100 voxels=3e477fcf1beb9b2a granular=ff3d74515bb134da grains=1eeddb94483008b6 body=ceb61b0390fd1729 machines=a4e8e4d9fd6c2f6c tools=2c3cfc83a1c9d999 meteors=7606f7af841484ae total=4053b77860dc91fe
HASH rail_200 tick=150 voxels=b77f292ef43e2c94 granular=7e141ee31322a5a3 grains=1eeddb94483008b6 body=e06019d91bfeaf17 machines=293ff29492108ced tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=3da428b7d9817f61
HASH rail_200 tick=200 voxels=e37b475aa6fe3a7a granular=44ec355f9a065f26 grains=6cf09dcff79d44b3 body=e2b15610abe5604d machines=28bd5176fbc6fc30 tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=599d6c784faceb53
```

## Эталон для правил версии 3

Обновлены размеры буровой, рельсов и портов. Во всех четырёх сценариях есть буровая, поэтому изменились хеши машин и результаты добычи. В rail_200 центры контейнеров разнесены с 12,8 до 19,2 м, чтобы между увеличенными депо осталось место для пути. Старые значения сохранены выше.

```
HASH scenario_90 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=db8ee64becaafeb9 tools=54e861855a274d14 meteors=8ab10b85cd895005 total=b91e96f102dff545
HASH scenario_90 tick=60 voxels=f1c5a16a8fa2dc62 granular=aae7f975bc32006a grains=1eeddb94483008b6 body=9957f8010772d3e9 machines=98b85b9a1592e5fa tools=2b23c647a4662cd5 meteors=cdce56bdac710cf5 total=6018c91c5c1fbdc6
HASH scenario_90 tick=90 voxels=f77e5cf60a05b3f5 granular=d165124fae5533a1 grains=1eeddb94483008b6 body=f9f2c314b1465590 machines=4f01e1b854f181e5 tools=38eaa3195d2fb34c meteors=72a4ded2195365bb total=4ad7808f2cd1fc75
HASH scenario_budget7_60 tick=20 voxels=15f0191bfa96bef6 granular=cfeb4d7c27825779 grains=1eeddb94483008b6 body=12bb22dda7259adc machines=c05aa7dd52afb71e tools=e686cede7df6d9c0 meteors=a68829a8a2d2ca72 total=e222cf1b7c6cfadc
HASH scenario_budget7_60 tick=40 voxels=a848d2a4a7929161 granular=d5cd220e302e67a1 grains=1eeddb94483008b6 body=4997338809583203 machines=268529db1619501d tools=e63178456c201f0b meteors=1f80a543d4dfda57 total=8ebc99e149c4da66
HASH scenario_budget7_60 tick=60 voxels=a9fe30ccc59e0439 granular=e17838a1b29bd7b3 grains=1eeddb94483008b6 body=6813b07737b51e08 machines=b148a18bac1e5f52 tools=3d2890db59ae5cf1 meteors=cdce56bdac710cf5 total=0736d85d2fbcb4e6
HASH throw_45 tick=15 voxels=83d31077d95db5f1 granular=a253ca46c9bd47c7 grains=1eeddb94483008b6 body=e1161b973bf68af2 machines=830b6ad677d96642 tools=f24f25be07f45c7f meteors=c96b246aec10dfd7 total=fdf0b17d1348fc95
HASH throw_45 tick=30 voxels=17d746875aa6b48d granular=77b4066d19f17f96 grains=1eeddb94483008b6 body=332a2d63d3097f35 machines=db8ee64becaafeb9 tools=54e861855a274d14 meteors=8ab10b85cd895005 total=b91e96f102dff545
HASH throw_45 tick=45 voxels=77e6ebbdd77ae19d granular=3bf3f7f2c8affa10 grains=1eeddb94483008b6 body=1da2bc19039a0dcf machines=88cee0ecbcb741a5 tools=5fad2b1ad7e25bc2 meteors=b5edba8ab8c057e9 total=43210d75db7f3e1b
HASH rail_200 tick=50 voxels=8b88378e69458dce granular=e6203acc31edb956 grains=1eeddb94483008b6 body=5b2647596b39c6a7 machines=101deb93e9326de1 tools=297eb5b37041d01c meteors=ebc7a95d4d7cbe1a total=c0c11dadb4575da0
HASH rail_200 tick=100 voxels=caa976aadfe97096 granular=5f29f5bb98223780 grains=1eeddb94483008b6 body=dfb2b033dc69cd2b machines=79e1c4343196b72d tools=d916d640d0f78358 meteors=7606f7af841484ae total=46dcd705ae3c253d
HASH rail_200 tick=150 voxels=80ba795096ef9e54 granular=d31a5edfe93ce139 grains=1eeddb94483008b6 body=30b1b88f1b5db641 machines=2cb5f3fd51166259 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=09f8b43cae40cec5
HASH rail_200 tick=200 voxels=be69969c730717d8 granular=a22e6e10b51ae742 grains=d4c7c29120f55c71 body=ed1fc0bbbfc9b5bd machines=c0ca90c00e338f34 tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=b82bcab72b4f777a
```
