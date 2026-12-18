"""Original mono effects. Rebuild with Python, NumPy and ffmpeg on PATH."""
import math
import random
import numpy as np
import subprocess
from pathlib import Path

RATE = 24000
ROOT = Path(__file__).resolve().parents[1] / "assets/audio"


def tone(cycles):
    return math.sin(math.tau * cycles)


# Resonant noise bands (centre Hz, width Hz, relative spectral amplitude).
# No periodic motor beat or sustained oscillator. Broad upper bands preserve
# air and texture even when the game pitches up the hand tool.
BANDS = {
    "meteor": [(180, 95, .60), (365, 130, .45), (590, 52, .23), (880, 68, .14),
               (1310, 330, .17), (2170, 530, .08)],
    "drill": [(132, 29, 1), (202, 15, .55), (330, 49, .43), (575, 155, .21), (940, 240, .08)],
    "tool": [(198, 41, .85), (292, 22, .58), (440, 46, .42), (620, 150, .26), (1030, 270, .1)],
    "jetpack": [(145, 85, .82), (285, 114, .58), (480, 170, .37), (850, 330, .22), (1450, 475, .09)],
}


def atmosphere(name, seconds, seed):
    rng = np.random.default_rng(seed)
    n = round(seconds * RATE)
    t = np.arange(n) / n
    hz = np.fft.rfftfreq(n, 1/RATE)
    bed = np.zeros(n)
    for centre, width, level in BANDS[name]:
        spectrum = np.fft.rfft(rng.standard_normal(n))
        spectrum *= np.exp(-0.5*((hz-centre)/width)**2) * (1-np.exp(-(hz/75)**2))
        # Integer cycles keep both the texture and its slow evolution seamless.
        drift = sum(amp*np.sin(math.tau*(cycles*t+rng.random()))
                    for cycles, amp in [(1,.11),(2,.065),(5,.03)])
        bed += level * np.fft.irfft(spectrum, n) * (1+drift)
    return bed


def action(name, seconds, seed):
    rng = random.Random(seed)
    samples = []
    air = body = velvet = 0.0
    for i in range(round(seconds * RATE)):
        t = i / RATE
        noise = rng.uniform(-1, 1)
        air += 0.32 * (noise - air)
        body += 0.085 * (air - body)
        velvet += 0.24 * (air - velvet)
        hiss = velvet - body
        if name == "jump":
            x = (body + 0.7*hiss)*min(1,t*55) + 0.055*tone(294*t + 120*t*t)
        elif name == "landing":
            x = body*1.6 + 0.21*tone(105*t + 0.5*(1-math.exp(-45*t)))
            x += hiss*(0.6*math.exp(-34*t)+0.4*math.exp(-45*abs(t-0.058)))
        elif name == "collision":
            x = velvet*1.1 + sum(a*tone(f*t)*math.exp(-d*t) for a,f,d in
                [(0.19,247,11), (0.09,494,16), (0.04,741,21)])
        else:
            x = (body*2 + 0.19*tone(62*t + 1.6*(1-math.exp(-33*t))))*math.exp(-2.2*t)
            x += hiss*(0.88*math.exp(-15*t) + 0.35*math.exp(-2*t))
        x *= min(1, t*170)*math.exp(-2*t/seconds)*min(1,(seconds-t)*50)
        samples.append(x)
    return np.array(samples)


def meteor_impact(seconds, seed):
    """Air displacement, crumbling rock and a diffuse metallic after-ring."""
    rng = np.random.default_rng(seed)
    n = round(seconds * RATE)
    t = np.arange(n) / RATE
    hz = np.fft.rfftfreq(n, 1/RATE)

    def band(centre, width):
        wave = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) *
                            np.exp(-0.5*((hz-centre)/width)**2), n)
        return wave / np.std(wave)

    body = band(115, 64)*np.exp(-3.3*t) + .58*band(390, 180)*np.exp(-6*t)
    body += .56*band(1260, 580)*np.exp(-16*t)
    for centre in (295, 441, 742):
        body += .13*band(centre, 9)*(1-np.exp(-14*t))*np.exp(-2.6*t)
    chips = band(1760, 650)
    for start in rng.uniform(.06, .83, 22):
        body += chips*.18*np.exp(-start*2-85*np.abs(t-start))
    return body * np.minimum(1, t*220) * np.minimum(1, (seconds-t)*8)


def render(name, seconds, seed):
    loop = name in BANDS
    samples = (meteor_impact(seconds, seed) if name == "meteor_hit"
               else (atmosphere if loop else action)(name, seconds, seed))
    rms = np.sqrt(np.mean(samples**2))
    gain = min((0.063 if loop else 0.105)/rms, 0.72/np.max(np.abs(samples)))
    pcm = np.round(samples*gain*32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg","-v","error","-y","-f","s16le","-ar",str(RATE),"-ac","1",
                    "-i","pipe:0","-c:a","libvorbis","-q:a","6",str(ROOT/f"suit_{name}.ogg")],
                   input=pcm, check=True)


if __name__ == "__main__":
    for seed, (name, duration) in enumerate([
        ("drill", 23), ("tool", 19), ("impact", 2.4), ("jetpack", 29),
        ("collision", 0.45), ("jump", 0.26), ("landing", 0.55),
        ("meteor", 17), ("meteor_hit", 2.4)
    ]):
        render(name, duration, seed)
