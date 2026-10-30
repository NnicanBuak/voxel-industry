"""Rebuild the soft, structure-borne suit loops. Requires ffmpeg on PATH."""
import math
import random
import struct
import subprocess
import io
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE = 22050
SECONDS = 12


def render(name, cutoff, tone, seed):
    rng = random.Random(seed)
    alpha = 1 - math.exp(-2 * math.pi * cutoff / RATE)
    dc = 0.0
    samples = []
    # Warm the filters before recording; four poles remove the hiss above the rumble.
    poles = [0.0] * 4
    for i in range(RATE * (SECONDS + 2)):
        x = rng.uniform(-1, 1)
        for j in range(4):
            poles[j] += alpha * (x - poles[j])
            x = poles[j]
        dc += 0.001 * (x - dc)
        t = (i - RATE * 2) / RATE
        # Very shallow, slow movement instead of the old 2–9 Hz tremolo.
        modulation = 0.94 + 0.04 * math.sin(2 * math.pi * t / 6) + 0.02 * math.sin(2 * math.pi * t / 4)
        x = ((x - dc) * 5 + 0.035 * math.sin(2 * math.pi * tone * t)) * modulation
        if i >= RATE * 2:
            samples.append(x)
    # Overlap one second with equal-amplitude weights for a continuous loop seam.
    overlap = RATE
    for i in range(overlap):
        blend = 0.5 - 0.5 * math.cos(math.pi * i / (overlap - 1))
        samples[i] = samples[-overlap + i] * (1 - blend) + samples[i] * blend
    samples = samples[:-overlap]
    rms = math.sqrt(sum(x*x for x in samples) / len(samples))
    target_rms = 0.19 if name in ("suit_impact", "suit_collision", "suit_landing") else 0.095
    peak_limit = 0.75 if name in ("suit_impact", "suit_collision", "suit_landing") else 0.5
    gain = min(target_rms / rms, peak_limit / max(abs(x) for x in samples))
    wav = io.BytesIO()
    with wave.open(wav, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(b''.join(struct.pack('<h', round(x * gain * 32767)) for x in samples))
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', 'pipe:0', '-c:a', 'libvorbis', '-q:a', '5', str(ROOT / 'assets/audio' / (name + '.ogg'))], input=wav.getvalue(), check=True)



if __name__ == '__main__':
    for settings in [('suit_drill', 190, 62, 1), ('suit_conveyor', 115, 42, 2), ('suit_tool', 240, 83, 3), ('suit_impact', 95, 34, 4), ('suit_jetpack', 360, 56, 5), ('suit_collision', 420, 105, 6), ('suit_jump', 500, 130, 7), ('suit_landing', 240, 68, 8)]:
        render(*settings)
