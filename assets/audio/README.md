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
the window loses focus. Default gains: breathing 0.45, movement 0.65.
Headless captures and benchmarks do not open an audio device.

Reproduce conversion (PowerShell; run from repository root, replace input paths):

```powershell
ffmpeg -i "$breathingMp3" -map_metadata -1 -vn -ac 1 -ar 32000 -c:a libvorbis -b:a 32k -af 'afade=t=in:d=0.025,afade=t=out:st=61.87:d=0.025' assets/audio/suit_breathing_loop.ogg
ffmpeg -i "$movementMp3" -map_metadata -1 -vn -ac 1 -ar 32000 -c:a libvorbis -b:a 32k -af 'afade=t=in:d=0.025,afade=t=out:st=32.98:d=0.025' assets/audio/suit_movement_loop.ogg
```
