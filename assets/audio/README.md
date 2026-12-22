# Default suit loops

- `suit_breathing_loop.ogg` — continuous breathing; source:
  `human_breathing_underwater_or_space_bright_gear_024.mp3` (user supplied).
- `suit_movement_loop.ogg` — walking/jumping suit movement; source:
  `912a0afbcfffd6c.mp3` (user supplied).

Both are Ogg Vorbis, mono, 32 kHz, nominal 32 kbit/s. Original MP3 files are
unchanged. Short 25 ms fades at the recording boundaries prevent loop clicks.
Combined size: 255,107 bytes, versus 635,288 bytes for the supplied MP3s (~60% less).

The files are embedded in native and web executables. Native interactive play
starts breathing automatically; the browser starts audio after the first click
to capture the mouse. Movement fades in during walking or airborne movement and
fades out at rest; noclip is silent. Both tracks pause with the simulation or when
the window loses focus. Native gains: breathing 0.05625, movement 0.17.
Headless captures and benchmarks do not open an audio device.

Reproduce conversion (PowerShell; run from repository root, replace input paths):

```powershell
ffmpeg -i "$breathingMp3" -map_metadata -1 -vn -ac 1 -ar 32000 -c:a libvorbis -b:a 32k -af 'afade=t=in:d=0.025,afade=t=out:st=61.87:d=0.025' assets/audio/suit_breathing_loop.ogg
ffmpeg -i "$movementMp3" -map_metadata -1 -vn -ac 1 -ar 32000 -c:a libvorbis -b:a 32k -af 'afade=t=in:d=0.025,afade=t=out:st=32.98:d=0.025' assets/audio/suit_movement_loop.ogg
```

## Spatial effects and voice

Run `python scripts/generate_suit_audio.py` with NumPy and ffmpeg available to synthesize
the four continuous motor/air loops and four finite action clips at 24 kHz.
The sand contact cue `suit_collision.ogg` is the archived recording from before
`0507333`. The generator leaves it in place.
The nearest meteor drives a quieter, size- and distance-dependent 21-second
airflow loop: overlapping broadband noise, slow irregular turbulence, and
only a subtle approach-speed pitch shift. Its impact is a separate 1.8-second
low rock thump, crunch and scattering-grit sample without a tonal metallic
ring. The mixer releases the strike voice when the clip ends.
Rebuild only those two recordings with
`python scripts/generate_suit_audio.py --only meteor meteor_hit`.
The two supplied recordings above are untouched. Playback uses Rodio.
Clustered terrain cells and machine collision boxes approximate walls. Ten
listener rays estimate the room response. Direct rays reduce level and treble
behind obstacles. Neither source nor listener needs ground contact.

Windows EOS lobbies are isolated by game, wire and simulation-rules versions. Transient speech uses an independent
unreliable channel (19), 20 ms mono frames and session/sequence validation.
Audio goes to session peers. Distance and obstruction are playback effects,
so distance is not a privacy boundary. The microphone defaults to off.

## Listening comfort

Native gameplay effects (ambience, movement, tools, jetpack, contact, meteor
and blast sounds) feed a dedicated stereo mix. A gentle high-shelf attenuation
and linked soft-knee peak control reduce harsh treble and overlapping peaks
without changing sound speed, spatial direction or the user's volume setting.
Finite recordings and procedural action cues receive an 8 ms attack and
24 ms release; continuous loops keep their original boundaries. The sand hit
still lasts 110 ms. Multiplayer voice uses the direct output and is unaffected.
There are currently no separate credit-transaction or UI sound assets hooked
up in the native game.
