"""Original mono effects. Rebuild with Python, NumPy and ffmpeg on PATH."""
import argparse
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


def broadband(rng, hz, n, lo, hi, slope=3):
    """Circular filtered white noise, with overlapping gradual passbands."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    low = 1 / np.sqrt(1 + (hz / hi)**(2*slope))
    high = 1 / np.sqrt(1 + (lo / np.maximum(hz, 1.e-6))**4)
    wave = np.fft.irfft(spectrum * low * high, n)
    return wave / np.std(wave)


def meteor_entry(seconds, seed):
    """Deep turbulent airflow, not a pitched rocket motor or howling oscillator.

    The gain swell is provided by world distance during playback. A long
    circular noise bed has no predetermined rhythm, and weak, irregular
    gusts keep it alive without an audible repeating pulse.
    """
    rng = np.random.default_rng(seed)
    n = round(seconds * RATE)
    hz = np.fft.rfftfreq(n, 1/RATE)
    rumble = broadband(rng, hz, n, 38, 250)
    rush = broadband(rng, hz, n, 130, 980)
    air = broadband(rng, hz, n, 520, 1950)
    gust = np.tanh(broadband(rng, hz, n, .11, 1.8)) * .12
    flutter = np.tanh(broadband(rng, hz, n, .30, 5.2)) * .07
    return (.78*rumble + .38*rush*(1+flutter) + .11*air) * (1+gust)


def meteor_impact(seconds, seed):
    """One solid low rock thump, an abrupt crunch and falling grit.

    No tonal metallic after-ring: the short irregular debris contacts are
    filtered noise, and the low tail drops away rather than oscillating.
    """
    rng = np.random.default_rng(seed)
    n = round(seconds * RATE)
    t = np.arange(n) / RATE
    hz = np.fft.rfftfreq(n, 1/RATE)
    attack = 1 - np.exp(-t/.003)
    thump = broadband(rng, hz, n, 35, 185)
    crush = broadband(rng, hz, n, 150, 1000)
    tail = broadband(rng, hz, n, 50, 340)
    result = attack * (1.45*thump*np.exp(-11*t) + .67*crush*np.exp(-22*t)
                       + .30*tail*np.exp(-5.4*t))
    grit = broadband(rng, hz, n, 430, 2100)
    # Staggered, increasingly quiet tiny impacts; not evenly spaced or pitched.
    for start in rng.uniform(.045, .78, 20):
        elapsed = np.maximum(0, t-start)
        envelope = (t >= start) * (1-np.exp(-elapsed/.0025)) * np.exp(-70*elapsed)
        result += grit * rng.uniform(.13, .32)*np.exp(-3.1*start)*envelope
    return result * np.clip((seconds-t)*20, 0, 1)


def render(name, seconds, seed):
    loop = name in BANDS or name == "meteor"
    if name == "meteor":
        samples = meteor_entry(seconds, seed)
    elif name == "meteor_hit":
        samples = meteor_impact(seconds, seed)
    else:
        samples = (atmosphere if loop else action)(name, seconds, seed)
    rms = np.sqrt(np.mean(samples**2))
    gain = min((0.063 if loop else 0.105)/rms, 0.72/np.max(np.abs(samples)))
    pcm = np.round(samples*gain*32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg","-v","error","-y","-f","s16le","-ar",str(RATE),"-ac","1",
                    "-i","pipe:0","-c:a","libvorbis","-q:a","6",str(ROOT/f"suit_{name}.ogg")],
                   input=pcm, check=True)


if __name__ == "__main__":
    clips = [
        ("drill", 23), ("tool", 19), ("impact", 2.4), ("jetpack", 29),
        ("collision", 0.45), ("jump", 0.26), ("landing", 0.55),
        ("meteor", 21), ("meteor_hit", 1.8)
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=[name for name, _ in clips],
                        help="regenerate selected clips without touching the others")
    chosen = parser.parse_args().only
    for seed, (name, duration) in enumerate(clips):
        if chosen is None or name in chosen:
            render(name, duration, seed)
