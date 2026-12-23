"""Score the program on clips with known speech, effects and music.

    python tools/evaluate.py CLIPS_DIR SECONDS [options for mute-music pipe ...]

Every clip folder holds speech.flac, sfx.flac and music.flac. Reports, in dB:
  gain   improvement in SI-SDR of speech+effects over the untouched mix
  cut    how much quieter the music gets where nothing else is playing
  harm   SI-SDR of speech+effects when there is no music at all (higher = safer)
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

EXE = Path(__file__).resolve().parent.parent / "target/release/mute-music"


def run(x, opts):
    raw = np.repeat(x.astype("<f4")[:, None], 2, 1).tobytes()
    p = subprocess.run([EXE, "pipe", *opts], input=raw, capture_output=True, check=True)
    y = np.frombuffer(p.stdout, "<f4").reshape(-1, 2)[:, 0]
    assert len(y) == len(x)
    return y


def sisdr(e, t):
    a = e @ t / (t @ t)
    return 10 * np.log10((a * t @ (a * t)) / ((e - a * t) @ (e - a * t) + 1e-12))


def clip(d, opts, secs):
    s, f, m = (resample_poly(sf.read(d / f"{n}.flac", dtype="float32", frames=48000 * secs)[0], 147, 160) for n in ("speech", "sfx", "music"))
    t, mix = s + f, s + f + m
    y, clean = run(mix, opts), run(t, opts)
    n = 4410
    def db(v):
        k = len(v) // n
        return 10 * np.log10((v[:k * n].reshape(k, n) ** 2).mean(1) + 1e-10)
    only = (db(t) < -60) & (db(m) > -45)
    cut = float(np.median((db(mix) - db(y))[only])) if only.sum() > 5 else float("nan")
    return sisdr(mix, t), sisdr(y, t), cut, sisdr(clean, t)


def main():
    dirs = sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir())
    secs, opts, t = int(sys.argv[2]), sys.argv[3:], time.time()
    with ThreadPoolExecutor(3) as ex:
        r = np.array(list(ex.map(lambda d: clip(d, opts + ["--threads", "4"], secs), dirs)))
    if not opts:
        for d, v in zip(dirs, r):
            print(f"  {d.name}: mix {v[0]:5.1f} -> {v[1]:5.1f} dB, cut {v[2]:5.1f}, harm {v[3]:5.1f}")
    print(f"{' '.join(opts) or 'defaults':55s} gain {np.mean(r[:, 1] - r[:, 0]):5.2f}  cut {np.nanmean(r[:, 2]):5.1f}  "
          f"harm {np.mean(r[:, 3]):5.1f}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
