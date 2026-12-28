"""Checks that the program does the same on every system:

    python tools/same_sound.py run PROGRAM FOLDER     cleans a made-up sound
    python tools/same_sound.py compare FOLDER...      the first is the reference
"""
import array
import math
import os
import random
import subprocess
import sys
import time

RATE, SECONDS = 44100, 6
WAYS = {"default": [], "small": ["--small"], "voices": ["--voices-only"], "more": ["--more-sounds"]}


def sound():
    """A buzzing voice with vowels, chords behind it, and some noise."""
    r = random.Random(1)
    out, phase, low = array.array("f"), 0.0, 0.0
    for i in range(RATE * SECONDS):
        t = i / RATE
        phase += (120 + 20 * math.sin(3 * t)) / RATE
        vowel = 500 + 300 * math.sin(5 * t)
        voice = sum(math.sin(2 * math.pi * phase * k) / (1 + ((k * 120 - vowel) / 200) ** 2) for k in range(1, 16))
        voice *= 0.1 * max(0.0, math.sin(4 * t))
        chord = sum(math.sin(2 * math.pi * f * t) for f in (220, 277, 330)) * 0.05
        low += 0.1 * (r.uniform(-0.1, 0.1) - low)
        out.extend((voice + chord + low, voice + 0.7 * chord - low))
    return out


def run(program, folder):
    program = os.path.abspath(program + (".exe" if os.name == "nt" else ""))
    data = sound().tobytes()
    os.makedirs(folder, exist_ok=True)
    print(f"{os.cpu_count()} processor threads")
    for name, options in WAYS.items():
        start = time.time()
        got = subprocess.run([program, "pipe", *options], input=data, stdout=subprocess.PIPE, check=True).stdout
        took = time.time() - start
        assert len(got) == len(data), "wrong length"
        with open(os.path.join(folder, name), "wb") as f:
            f.write(got)
        print(f"{name:8} {took:5.1f} s for {SECONDS} s of sound")


def compare(reference, *folders):
    def read(folder, name):
        with open(os.path.join(folder, name), "rb") as f:
            return array.array("f", f.read())

    good = True
    for folder in folders:
        for name in WAYS:
            a, b = read(reference, name), read(folder, name)
            error = sum((x - y) ** 2 for x, y in zip(a, b)) / sum(x * x for x in a)
            db = 10 * math.log10(error + 1e-20)
            good &= len(a) == len(b) and db < -50
            print(f"{os.path.basename(folder):16} {name:8} difference {db:6.1f} dB")
    sys.exit(0 if good else "the results are not the same")


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
