"""Makes assets/sound.wav, or with "ar" the Arabic assets/sound-ar.wav: clicks, air, paper and a quiet night. No music: no notes, chords or beat.
The narrator (assets/narration.mp3, words in narration.txt) was spoken by Higgs Audio (Boson AI)."""
import subprocess
import sys
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile
SR, END = 48000, 44
N = SR * END; T = np.arange(N) / SR; rng = np.random.default_rng(7)
mix = np.zeros((N, 2))
def band(x, lo, hi, order=2): return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)
def noise(n, lo, hi): x = band(rng.standard_normal((n, 2)), lo, hi); return x / (np.abs(x).max() + 1e-9)
def env(*ks): return np.interp(T, [k[0] for k in ks], [k[1] for k in ks])[:, None]
def add(t, x, g=1.0, pan=0.0):
    i = int(t * SR); x = x[: N - i]; x = x if x.ndim == 2 else np.column_stack([x, x])
    mix[i:i + len(x)] += x * g * np.array([1 - max(pan, 0), 1 + min(pan, 0)])
def hit(t, lo, hi, decay, g, pan=0.0):
    n = int(decay * 8 * SR); add(t, noise(n, lo, hi) * np.exp(-np.arange(n) / SR / decay)[:, None], g, pan)
def click(t, g=0.5): hit(t, 1500, 6500, 0.004, g); hit(t + 0.085, 2200, 8000, 0.003, g * 0.6)
def whoosh(t, d, g, lo=250, hi=2600):
    n = int(d * SR); u = np.arange(n) / n; add(t, noise(n, lo, hi) * (np.sin(np.pi * u ** 0.7) ** 2)[:, None], g)
# the room, then the night air
mix += noise(N, 60, 420) * env((0, 0), (1, .035), (29, .03), (31, .05), (43, .05), (44, 0))
slow = 0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * T + 1)[:, None]
mix += noise(N, 300, 1500) * slow * env((0, 0), (29.5, 0), (32, .075), (42, .06), (44, 0))
# keys
for a, b in ((1.7, 4.3), (18.5, 19.7)):
    t = a
    while t < b: hit(t, 900, 4200, 0.006, 0.16 + 0.1 * rng.random(), rng.uniform(-.2, .2)); t += rng.uniform(.09, .27)
# the laptop turning round
for t in (4.6, 13.0, 19.5, 29.6): whoosh(t, 0.95, 0.2)
# the disturbance: a dull, shapeless pressure that grows (noise only), cut off when the switch turns
wob = np.interp(T, np.arange(0, END, .23), rng.uniform(.45, 1, len(np.arange(0, END, .23))))[:, None]
press = env((6.5, 0), (7.6, .3), (8.35, .32), (8.5, .02), (9.1, .02), (9.9, .45), (10.75, .45), (10.9, .03), (11.2, .05), (12, .65), (13.2, .8), (15, 1), (16.9, 1), (17.9, .4), (19.6, .3), (20.4, .18), (24, .2), (25, .42), (26.68, .5), (27.0, 0))
mix += (noise(N, 90, 700) * 0.30 + noise(N, 1800, 5200) * 0.085) * wob * press
# threads pulled like paper
t = 6.7
while t < 26.6:
    p = press[int(t * SR), 0]
    if p > .08: whoosh(t, rng.uniform(.12, .4), 0.16 * p, 1400, 6500)
    t += rng.uniform(.1, .5)
for t in (8.35, 10.75, 22.15): click(t)
whoosh(24.0, 0.6, 0.16)
click(25.95, 0.7); hit(26.7, 70, 260, 0.07, 0.5); whoosh(26.7, 1.9, 0.34, 180, 1500)
# night: a few crickets, far away
t = 31.0
while t < 41.5:
    for k in range(rng.integers(3, 6)): n = int(.03 * SR); add(t + k * .052, noise(n, 4100, 4700) * (np.sin(np.pi * np.arange(n) / n) ** 2)[:, None], 0.028, 0.5)
    t += rng.uniform(.7, 1.9)
# tea glass: lifted, set down
hit(32.2, 2600, 7800, 0.018, 0.12, -.2); hit(35.45, 1900, 6400, 0.022, 0.2, -.2); hit(35.52, 2600, 7600, 0.014, 0.08, -.2)
whoosh(37.0, 1.1, 0.16); hit(38.1, 80, 320, 0.06, 0.3)
mix = np.tanh(mix * 2.8); mix *= 0.7 / np.abs(mix).max()
# the narrator: (where the line is in the recording, where it goes in the ad, longest pause kept inside it)
LINES = [(0.00, 5.89, 0.4, .45), (8.84, 11.56, 7.0, .4), (14.61, 15.75, 14.7, .4), (18.68, 19.73, 17.7, .4), (22.68, 25.97, 20.7, .5),
         (28.85, 29.63, 25.0, .4), (32.55, 35.29, 27.1, .55), (38.17, 46.04, 31.1, .36), (48.95, 53.36, 38.7, .55)]
AR = "-ar" if "ar" in sys.argv[1:] else ""
if AR:
    LINES = [(0.08, 5.60, 0.4, .35), (8.50, 12.83, 6.9, .35), (15.76, 17.58, 14.5, .35), (20.48, 22.13, 17.5, .35), (25.10, 30.43, 19.7, .25),
             (33.45, 34.69, 25.1, .35), (37.65, 40.91, 27.05, .3), (43.85, 51.66, 30.9, .3), (54.65, 58.84, 38.6, .35)]
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"assets/narration{AR}.mp3", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
talk = sosfilt(butter(2, 70, "high", fs=SR, output="sos"), np.frombuffer(raw, np.float32).astype(float))
H = SR // 100
voice = np.zeros(N)
for a, b, at, longest in LINES:
    x = talk[max(0, int((a - .08) * SR)):int((b + .2) * SR)].copy()
    f = len(x) // H; quiet = np.sqrt((x[:f * H].reshape(f, H) ** 2).mean(1)) < 0.0126
    parts, i, last = [], 0, 0
    while i < f:
        j = i
        while j < f and quiet[j]: j += 1
        if i and j < f and (j - i) * H > longest * SR:  # cut out the middle of a long pause
            half = int(longest * SR / 2); parts.append(x[last:i * H + half]); last = j * H - half
        i = max(j, i + 1)
    parts.append(x[last:]); fade = np.linspace(0, 1, 480)
    for p in parts: p[:480] *= fade; p[-480:] *= fade[::-1]
    x = np.concatenate(parts); i = int(at * SR); voice[i:i + len(x)] += x
    print(f"{at:5.1f} to {at + len(x) / SR:5.1f} s")
loud = np.abs(voice) > 0.01
voice *= 0.14 / np.sqrt((voice[loud] ** 2).mean()); voice = np.tanh(voice * 1.25) / 1.25
k = int(.18 * SR); near = np.convolve(np.pad(np.abs(voice), (k, k)), np.ones(k) / k, "same")[k:-k]
duck = 1 - (0.85 if AR else 0.55) * np.clip(sosfilt(butter(1, 4, "low", fs=SR, output="sos"), near) / 0.03, 0, 1)  # the rest steps back while he speaks
mix = mix * duck[:, None] + voice[:, None]; mix *= 0.85 / np.abs(mix).max()
wavfile.write(f"assets/sound{AR}.wav", SR, (mix * 32767).astype(np.int16))
