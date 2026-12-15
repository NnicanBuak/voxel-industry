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

## Rules v7 reference

Single-track carts transfer cargo without turnaround loops. Restoring just tick_rails and rail_cart_pose from v6 reproduced all non-machine subsystem hashes at every checkpoint. Rail machine state also drops automatic loops. Totals include the rules version.

```text
HASH scenario_90 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=da39e800022f32cc
HASH scenario_90 tick=60 voxels=23d50cf86ba6b723 granular=a57e53c1069a967e grains=1eeddb94483008b6 body=6e4a2a99576f439e machines=3c4eddbb1478d2d9 tools=150c39c12dcaf085 meteors=cdce56bdac710cf5 total=7f414ab6f660486c
HASH scenario_90 tick=90 voxels=db456a1f873fb2fa granular=becb679830b96bb8 grains=1eeddb94483008b6 body=3eb599a600651575 machines=f70476712b45b0d8 tools=8547db45b67febb8 meteors=72a4ded2195365bb total=6d043dc58c79d195
HASH scenario_budget7_60 tick=20 voxels=405ab24fdbc5e577 granular=a713fcbb84f1ed86 grains=1eeddb94483008b6 body=9d1b89e8ce57b565 machines=04e34cc97887ff05 tools=ee8ecf4ad42502b5 meteors=a68829a8a2d2ca72 total=10b66a147960ee75
HASH scenario_budget7_60 tick=40 voxels=41392d436f5a02b3 granular=a26fd750bbe1edaf grains=1eeddb94483008b6 body=2a113a041c1548a1 machines=f75855048353ce75 tools=356659ac16a132f5 meteors=1f80a543d4dfda57 total=17d3e65e45e2931a
HASH scenario_budget7_60 tick=60 voxels=3326fd3a1c3d0392 granular=3ea1ecb6aa9e0ed7 grains=1eeddb94483008b6 body=8ad20bd297e66f12 machines=0e530839fd57fda2 tools=c5141a34c5b8c3db meteors=cdce56bdac710cf5 total=b91bfc8015224695
HASH throw_45 tick=15 voxels=b0eb653f3ac01daa granular=4ef1fd092f2899cf grains=1eeddb94483008b6 body=511fffc4ffdbfe31 machines=bbf45fcb4d851a2c tools=6ed825d09696341f meteors=c96b246aec10dfd7 total=4766910f03eea752
HASH throw_45 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=da39e800022f32cc
HASH throw_45 tick=45 voxels=65eaec19dcea3645 granular=b9953f05b57a70f7 grains=1eeddb94483008b6 body=80b538005702fe01 machines=d25733fa7344b0e8 tools=2bba16d69277e41c meteors=b5edba8ab8c057e9 total=cc33bacdd04d1f28
HASH rail_200 tick=50 voxels=ae9f784d811c834c granular=38d4830c7e613235 grains=1eeddb94483008b6 body=eb47b112df35b611 machines=4c31db0ebf9082e4 tools=326ae43e2d08fac5 meteors=ebc7a95d4d7cbe1a total=df10361808491a72
HASH rail_200 tick=100 voxels=b06aa123e6798abf granular=702bf7784efbf70a grains=1eeddb94483008b6 body=e66347dd98c50199 machines=8f42c75dbdfa13a9 tools=1453a1fdc32477a0 meteors=7606f7af841484ae total=2f6c73c216b5c250
HASH rail_200 tick=150 voxels=a89b85d98c9480ed granular=e4fcad7dd6948e79 grains=1eeddb94483008b6 body=1db0913a6d6c5d82 machines=7f6c659e95d686d6 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=96dcf9c74bf4f1c4
HASH rail_200 tick=200 voxels=1119570e231d4fde granular=3e3d11baddbfe67e grains=59d8513fe780c7c2 body=74888475f8d9540a machines=c14739d0aa06b4a4 tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=9c5377222aa44ded
```

## Rules v6 reference

Placement preserves terrain and excavators sweep the wheel rim. Removing drill backpressure changes the rail scenario at ticks 100, 150 and 200 as drilling continues. Restoring only the previous buffer limit reproduced all seven v5 subsystem hashes at every checkpoint. The total includes the rules version.

```text
HASH scenario_90 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=95ff93b912ffd1cb
HASH scenario_90 tick=60 voxels=23d50cf86ba6b723 granular=a57e53c1069a967e grains=1eeddb94483008b6 body=6e4a2a99576f439e machines=3c4eddbb1478d2d9 tools=150c39c12dcaf085 meteors=cdce56bdac710cf5 total=b730692a7dd9645a
HASH scenario_90 tick=90 voxels=db456a1f873fb2fa granular=becb679830b96bb8 grains=1eeddb94483008b6 body=3eb599a600651575 machines=f70476712b45b0d8 tools=8547db45b67febb8 meteors=72a4ded2195365bb total=e0f71927f3e0010b
HASH scenario_budget7_60 tick=20 voxels=405ab24fdbc5e577 granular=a713fcbb84f1ed86 grains=1eeddb94483008b6 body=9d1b89e8ce57b565 machines=04e34cc97887ff05 tools=ee8ecf4ad42502b5 meteors=a68829a8a2d2ca72 total=83e3fc97a0d1560d
HASH scenario_budget7_60 tick=40 voxels=41392d436f5a02b3 granular=a26fd750bbe1edaf grains=1eeddb94483008b6 body=2a113a041c1548a1 machines=f75855048353ce75 tools=356659ac16a132f5 meteors=1f80a543d4dfda57 total=e4932ad15f7dfdb9
HASH scenario_budget7_60 tick=60 voxels=3326fd3a1c3d0392 granular=3ea1ecb6aa9e0ed7 grains=1eeddb94483008b6 body=8ad20bd297e66f12 machines=0e530839fd57fda2 tools=c5141a34c5b8c3db meteors=cdce56bdac710cf5 total=820773ba1cf823c1
HASH throw_45 tick=15 voxels=b0eb653f3ac01daa granular=4ef1fd092f2899cf grains=1eeddb94483008b6 body=511fffc4ffdbfe31 machines=bbf45fcb4d851a2c tools=6ed825d09696341f meteors=c96b246aec10dfd7 total=4cd6d7224a4c878d
HASH throw_45 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=95ff93b912ffd1cb
HASH throw_45 tick=45 voxels=65eaec19dcea3645 granular=b9953f05b57a70f7 grains=1eeddb94483008b6 body=80b538005702fe01 machines=d25733fa7344b0e8 tools=2bba16d69277e41c meteors=b5edba8ab8c057e9 total=6a67e0e49bccbf3d
HASH rail_200 tick=50 voxels=d524f9aa7cd39c0d granular=da7276d687dc5eb3 grains=1eeddb94483008b6 body=aab36197766a3b3f machines=83d605408b31f291 tools=87e38968bd5c6c37 meteors=ebc7a95d4d7cbe1a total=4005fe157cbf37d9
HASH rail_200 tick=100 voxels=c405350c67ff8441 granular=ca2130ef21762fbe grains=1eeddb94483008b6 body=9344f7fc7b1dd885 machines=c15a11fca49043ee tools=b04588f6352affbe meteors=7606f7af841484ae total=a6166b7cc8b17c4d
HASH rail_200 tick=150 voxels=4c1dbd526a6ff9e1 granular=4f5d2a87b9abde85 grains=1eeddb94483008b6 body=ccda67cb1f1fe59a machines=46e63911f2dc487b tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=3aab1e0746f0500c
HASH rail_200 tick=200 voxels=f608e657749390ce granular=d65b1a51535032da grains=6814a0dfdc20e7fb body=1eda983ef78f8851 machines=c8fc542fd9ffb12c tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=eec3dd8f2442d918
```

## Rules v5 reference

The v4 control now uses two circular cuts with a 1.2 m radius and a 0.15 m
wall. The new rail exports use 2.8993952 for the station geometry and
2.8943176 for the return track. Cart speed stays at 2 m/s. The independent
control encodes the new straight section as integer 4 in the save stream.
The old straight section used 1. This last change affects only machine and
total hashes in the four rail checkpoints.

```text
HASH scenario_90 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=7fe0defea9189084
HASH scenario_90 tick=60 voxels=23d50cf86ba6b723 granular=a57e53c1069a967e grains=1eeddb94483008b6 body=6e4a2a99576f439e machines=3c4eddbb1478d2d9 tools=150c39c12dcaf085 meteors=cdce56bdac710cf5 total=da27f5744d870f35
HASH scenario_90 tick=90 voxels=db456a1f873fb2fa granular=becb679830b96bb8 grains=1eeddb94483008b6 body=3eb599a600651575 machines=f70476712b45b0d8 tools=8547db45b67febb8 meteors=72a4ded2195365bb total=f9deed3a9e814c01
HASH scenario_budget7_60 tick=20 voxels=405ab24fdbc5e577 granular=a713fcbb84f1ed86 grains=1eeddb94483008b6 body=9d1b89e8ce57b565 machines=04e34cc97887ff05 tools=ee8ecf4ad42502b5 meteors=a68829a8a2d2ca72 total=47b8e11e45ec6bcc
HASH scenario_budget7_60 tick=40 voxels=41392d436f5a02b3 granular=a26fd750bbe1edaf grains=1eeddb94483008b6 body=2a113a041c1548a1 machines=f75855048353ce75 tools=356659ac16a132f5 meteors=1f80a543d4dfda57 total=ea830778586448c2
HASH scenario_budget7_60 tick=60 voxels=3326fd3a1c3d0392 granular=3ea1ecb6aa9e0ed7 grains=1eeddb94483008b6 body=8ad20bd297e66f12 machines=0e530839fd57fda2 tools=c5141a34c5b8c3db meteors=cdce56bdac710cf5 total=aaa69e85ff84ae95
HASH throw_45 tick=15 voxels=b0eb653f3ac01daa granular=4ef1fd092f2899cf grains=1eeddb94483008b6 body=511fffc4ffdbfe31 machines=bbf45fcb4d851a2c tools=6ed825d09696341f meteors=c96b246aec10dfd7 total=e45f96e1669eebb7
HASH throw_45 tick=30 voxels=a51a9661ce2d38fc granular=f0d9df597d447a31 grains=1eeddb94483008b6 body=c259001e1f8da41c machines=3330b234f1d59ddf tools=a00fe8514cc91b65 meteors=8ab10b85cd895005 total=7fe0defea9189084
HASH throw_45 tick=45 voxels=65eaec19dcea3645 granular=b9953f05b57a70f7 grains=1eeddb94483008b6 body=80b538005702fe01 machines=d25733fa7344b0e8 tools=2bba16d69277e41c meteors=b5edba8ab8c057e9 total=9ff9dcdf82c72e4b
HASH rail_200 tick=50 voxels=d524f9aa7cd39c0d granular=da7276d687dc5eb3 grains=1eeddb94483008b6 body=aab36197766a3b3f machines=83d605408b31f291 tools=87e38968bd5c6c37 meteors=ebc7a95d4d7cbe1a total=563e8691ce0d93a3
HASH rail_200 tick=100 voxels=f8752343720190a5 granular=902707aeac1e862d grains=1eeddb94483008b6 body=941c251361d48150 machines=76f72f0e104645df tools=a929a77d1d9aa220 meteors=7606f7af841484ae total=e63cfa6b74c80c7e
HASH rail_200 tick=150 voxels=cfb47b86d08dab41 granular=226d265aec0115e2 grains=1eeddb94483008b6 body=f915a6e34ed288ca machines=b4d84859d7235ee8 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=fcdfdee733314eb2
HASH rail_200 tick=200 voxels=02312e52c35c6116 granular=8902e830cdb59e40 grains=22d6744ec5577616 body=cda1be1677fe416f machines=05f24c34cdea232d tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=e8c1429a54ccfd72
```

## Rules v4 reference

The original v3 simulation at 6963846 reproduced all 13 v3 rows. An isolated
control with RAIL_SCALE, BUILDING_SCALE, DRILL_MODEL_SCALE and DRILL_BORE_M
set to 1.0, SIMULATION_RULES_VERSION set to 4 and the old output branch
disabled was first checked with a single bore. Translating its samples and
pickup windows to x = 0.002414 m, z = ±2.442906 m reproduced the twin-head
behavior. Adding the mini excavator to the granted building set and upgrade
order changed only the machine and total hashes at all 13 checkpoints.
This control reproduced the reference below without the new rig behavior,
model transforms or save migration.
Each scenario places a larger drill. Its hull and bore affect world edits,
granular activity, body mass, machine state and tool interactions. The rail
scenario also changes container footprints, port positions and cart motion.
Meteor hashes are identical throughout. Before adding the second head,
retaining output alone changed eight checkpoints, starting after tick 30.
The v3 reference is retained for comparison.

```text
HASH scenario_90 tick=30 voxels=4aa877365f60e23a granular=6c76821a00a7eef4 grains=1eeddb94483008b6 body=122f5cbf712e640c machines=7a0d7e4918d5ef06 tools=8436c70efec0c44e meteors=8ab10b85cd895005 total=e027a32e4203f486
HASH scenario_90 tick=60 voxels=4e3ec23717c1f0c1 granular=4599925e88947dc0 grains=1eeddb94483008b6 body=4b6e4dd004b8756f machines=7911afbde41e5b90 tools=2e6317e49b610db6 meteors=cdce56bdac710cf5 total=2e4472e0265abe91
HASH scenario_90 tick=90 voxels=c207440d5c77bf3c granular=d21ec543c6726c77 grains=1eeddb94483008b6 body=1570d109d6aaecbe machines=d40179a7a249e2ad tools=0000a1a475427a03 meteors=72a4ded2195365bb total=7b8297e5b242e2fa
HASH scenario_budget7_60 tick=20 voxels=6654ecbc84a3eb65 granular=aa5489b6641b4921 grains=1eeddb94483008b6 body=16164c4171c2a734 machines=819d9bc4517cedc6 tools=244a497084b8912a meteors=a68829a8a2d2ca72 total=d427e54c2a977737
HASH scenario_budget7_60 tick=40 voxels=7e7e49ca94f3e983 granular=7f628137bcee185e grains=1eeddb94483008b6 body=149530fb2e46061d machines=2277afcd05bf9f01 tools=46b0389e413d28f5 meteors=1f80a543d4dfda57 total=8fdd4b474348f5c2
HASH scenario_budget7_60 tick=60 voxels=ce94f3919bcbfedc granular=a305069d99497cdc grains=1eeddb94483008b6 body=5da3787616f57749 machines=5ad9317422ed1082 tools=6b3365e993e8e879 meteors=cdce56bdac710cf5 total=e529212df6f3e188
HASH throw_45 tick=15 voxels=abc2853e3d6ec02e granular=6f4dce7326ec2534 grains=1eeddb94483008b6 body=ca27f7b1729e6883 machines=0f12974a19a887cc tools=9f247c179f52c258 meteors=c96b246aec10dfd7 total=7b5b64593f94e073
HASH throw_45 tick=30 voxels=4aa877365f60e23a granular=6c76821a00a7eef4 grains=1eeddb94483008b6 body=122f5cbf712e640c machines=7a0d7e4918d5ef06 tools=8436c70efec0c44e meteors=8ab10b85cd895005 total=e027a32e4203f486
HASH throw_45 tick=45 voxels=1d6ed8853c764f72 granular=b356918c1ac0f39f grains=1eeddb94483008b6 body=785ff2132bf138cb machines=26b612c552cc91e4 tools=4b0d003cdfe9456e meteors=b5edba8ab8c057e9 total=6c1d97131c853600
HASH rail_200 tick=50 voxels=839be4b376089794 granular=40b595e582f1fb6a grains=1eeddb94483008b6 body=88194a08b60b8b75 machines=d36e06a114718258 tools=34a76954e4c38395 meteors=ebc7a95d4d7cbe1a total=59707280fa3725b1
HASH rail_200 tick=100 voxels=b4e9391a9de567c9 granular=ba4b7b2b1c48626d grains=1eeddb94483008b6 body=2352a3835be5c5eb machines=662db8069e0d64c3 tools=726aaae634159e28 meteors=7606f7af841484ae total=95a5db3acb7e6d65
HASH rail_200 tick=150 voxels=6f06f1fb45172735 granular=2c1ebadae9c31ec2 grains=1eeddb94483008b6 body=1d14fb4168da2128 machines=4a04c9fd9ef737b4 tools=ce3c23e09d928534 meteors=d0f99b7982b2578a total=dc172f1dda18cd99
HASH rail_200 tick=200 voxels=efad88af70510eb0 granular=4e4c84d811cbccb5 grains=857732550d5d427d body=570520aded9ef701 machines=4872d2d9d1edc894 tools=ce3c23e09d928534 meteors=7d540bea3f04e09a total=7edc34e9fa342995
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
