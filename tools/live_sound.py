"""Tests live mode with real sound on GitHub's Mac and Windows computers.

    live_sound.py PROGRAM STEP...

The computer needs a virtual sound card that gives back what is played to it, as
its only output, and ffmpeg with ffplay. This changes volumes and starts and stops
programs, so it runs only there. Needs numpy and sounddevice.
"""
import json, math, os, re, subprocess, sys, tempfile, threading, time, urllib.request, wave
import numpy as np

MAC = sys.platform == "darwin"
RATE = 48000
PROGRAM = os.path.abspath(sys.argv[1])
TMP = tempfile.mkdtemp()
at = lambda name: os.path.join(TMP, name)


def write(name, x):
    x = np.repeat((np.clip(x, -1, 1) * 32767).astype("<i2")[:, None], 2, 1)
    with wave.open(at(name), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(x.tobytes())
    return at(name)


def read(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"], stdout=subprocess.PIPE, check=True).stdout
    # Not mixed by ffmpeg, which makes the sum of both sides 3 dB louder.
    return np.frombuffer(raw, "<f4").reshape(-1, 2).mean(1).astype(float)


def speech(seconds):
    """Somebody speaking, by the computer's own voice."""
    words = ("Peace be upon you. This is a test with a human voice. Every word of it should still be there at the end, clear and complete. "
             "Nothing is said twice, so that each moment can be found again. Rain fell on the old bridge while seven travellers waited for morning. "
             "One of them carried bread, another a lamp, and the youngest knew the road through the hills. By noon they had reached the river, and nobody was tired. "
             "A fisherman lent them his boat and asked for a story in return. They told him of a garden behind white walls, where lemons ripen in winter. "
             "He laughed, then gave them salt, two blankets and good advice. Before evening the wind turned cold and clouds covered the mountains. "
             "The oldest traveller found a cave, dry and wide enough for everyone. They shared their supper, counted the stars, and slept until dawn. ")
    out = at("words.aiff" if MAC else "words.wav")
    if MAC:
        subprocess.run(["say", "-o", out, words], check=True)
    else:
        subprocess.run(["powershell", "-NoProfile", "-Command", "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.SetOutputToWaveFile('{out}'); $s.Speak('{words}'); $s.Dispose()"], check=True)
    x = read(out)[: seconds * RATE]
    x = np.pad(x, (0, seconds * RATE - len(x)))
    return x * 0.3 / np.abs(x).max()


def tones(seconds):
    """Plucked tones, such as an instrument has."""
    t = np.arange(seconds * RATE) / RATE
    x = np.zeros_like(t)
    for i in range(seconds * 4):
        hz = [220, 277.2, 329.6, 440, 554.4, 659.3][i * 5 % 6]
        s = np.maximum(t - i / 4, 0)
        x += (s > 0) * np.exp(-3 * s) * sum(np.sin(2 * math.pi * hz * k * s) / k for k in range(1, 8))
    return x * 0.3 / np.abs(x).max()


class Player:
    def __init__(self, path):
        p = ["afplay", path] if MAC else ["ffplay", "-v", "error", "-nodisp", "-autoexit", path]
        self.p = subprocess.Popen(p)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if not MAC:
            # The player may have been started by a small program of the same name.
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.p.kill(), self.p.wait()


def microphone():
    """The other end of the virtual sound card, and its sample rate."""
    import sounddevice

    if MAC:
        return "BlackHole 2ch", RATE
    for i, d in enumerate(sounddevice.query_devices()):
        if "CABLE Output" in d["name"] and "WASAPI" in sounddevice.query_hostapis(d["hostapi"])["name"]:
            return i, int(d["default_samplerate"])
    raise SystemExit(f"the virtual sound card is missing: {sounddevice.query_devices()}")


def holes(times, rate):
    """Where a recording misses sound: (second, ms) for each place. `times` has, for
    each block, when it came and how many samples there were by then. Blocks may come
    late, but if all that follow are later than before, something is missing."""
    late = np.array([(n / rate, 1000 * (t - times[0][0] - n / rate)) for t, n in times])
    each = [late[(late[:, 0] >= s) & (late[:, 0] < s + 1), 1] for s in range(int(late[-1, 0]))]
    best = np.array([x.min() for x in each if len(x)])
    if len(best) < 4:
        return []
    # The sound card may have a clock of its own, but not one that is far off.
    best -= np.clip(np.median(np.diff(best)), -0.5, 0.5) * np.arange(len(best))
    steps = [(i, best[i:].min() - best[:i].max()) for i in range(1, len(best))]
    return [(i, ms) for i, ms in steps if ms > 4]


def heard(seconds):
    """What comes out of the speakers from now on."""
    # Not with ffmpeg: on a busy computer it loses pieces of what it records.
    import sounddevice

    device, rate = microphone()
    got, times = [], []
    with sounddevice.InputStream(rate, device=device, channels=2, latency=1.0) as s:
        for i in range(seconds * 50):
            got.append(s.read(rate // 50))
            times.append((time.perf_counter(), (i + 1) * (rate // 50)))
    over = sum(o for _, o in got)
    heard.lost = [f"{ms:.0f} ms near second {i}" for i, ms in holes(times, rate)] + [f"{over} times, says the sound system"] * (over > 0)
    if heard.lost:
        print("   the recorder itself lost sound:", ", ".join(heard.lost), flush=True)
    x = np.concatenate([x for x, _ in got]).mean(1).astype(float)
    return x if rate == RATE else np.fft.irfft(np.fft.rfft(x), seconds * RATE) * RATE / rate


def whole(record):
    """A recording in which the recorder lost nothing, if one of three is."""
    for _ in range(3):
        y = record()
        if not heard.lost:
            break
    return y


# GitHub's computers stand still now and then: on its Macs about one recording in eight
# has a fault for that reason. What is always wrong is wrong in each of these tries.
TRIES = 5


class Live:
    def __init__(self, *options):
        self.p = subprocess.Popen([PROGRAM, "live", "--tied", *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.lines = []
        running.append(self.p)
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        for line in self.p.stdout:
            self.lines.append(line.strip())
            print("   |", line.rstrip(), flush=True)

    def wait(self, start, seconds=120):
        # Trying out the models may take a minute on GitHub's Macs, without a word.
        end = time.time() + seconds
        while time.time() < end:
            for line in self.lines:
                if line.startswith(start):
                    return line
            if self.p.poll() is not None:
                break
            time.sleep(0.05)
        if MAC and self.p.poll() is None:
            # Shows whether it is still working or stuck, and where.
            subprocess.run(["sudo", "sample", str(self.p.pid), "2", "-file", at("stuck.txt")], stdout=subprocess.DEVNULL, timeout=60)
            with open(at("stuck.txt"), errors="replace") as f:
                print(f.read(12000), flush=True)
        how = "ended and" if self.p.poll() is not None else f"runs for {seconds} s but"
        raise SystemExit(f"live mode {how} did not say '{start}', only {self.lines}")

    def settle(self):
        """Waits until the cleaned sound has arrived."""
        time.sleep(2 + float(re.search(r"Delay ([\d.]+)", self.wait("Delay")).group(1)))

    def stop(self):
        self.p.stdin.close()
        assert self.p.wait(10) == 0, "live mode ended with an error"


def level(x):
    return 20 * math.log10(np.sqrt(np.mean(x**2)) + 1e-9)


def place(x, y):
    """Where the piece y begins in x."""
    n = 1 << (len(x) + len(y)).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)[: len(x)]
    return int(np.argmax(np.abs(c)))


def like(x, y):
    """How far what differs lies below y, in dB, for the best loudness and place, also between samples."""
    f = np.fft.rfftfreq(len(y))
    best = -99
    X, Y = np.fft.rfft(x), np.fft.rfft(y)
    for shift in np.arange(-1, 1.01, 0.05):
        z = np.fft.irfft(X * np.exp(2j * math.pi * f * shift), len(y))[2000:-2000]
        w = y[2000:-2000]
        gain = np.dot(z, w) / np.dot(z, z)
        best = max(best, level(w) - level(w - gain * z))
    return best


def jumps(places):
    """Where the sound jumps, from (second, place in the original in seconds)."""
    return [(at, 1000 * (b - a)) for (_, a), (at, b) in zip(places, places[1:]) if abs(b - a) > 0.002]


def tell(found):
    for at, ms in found:
        print(f"   at {at:.1f} s: {abs(ms):.1f} ms of the sound {'missing' if ms > 0 else 'too much'}", flush=True)


def follow(x, y):
    """Where the middle of each half second of y is in x, less where it should be."""
    # By its start: all of it is nowhere if the speed is a little different.
    i, half = place(x, y[: 2 * RATE]), RATE // 2
    n, t, out = 1 << (4 * half).bit_length(), np.arange(half), []
    for k in range(0, len(y) - half + 1, half):
        near = min(max(i + k - half, 0), len(x) - 3 * half)
        X, best = np.fft.rfft(x[near : near + 3 * half], n), (0, 0)
        # At the speed at which it is found best; otherwise a fast piece is nowhere.
        for speed in np.linspace(-0.002, 0.002, 9):
            piece = np.interp(half / 2 + (t - half / 2) / (1 + speed), t, y[k : k + half])
            c = np.abs(np.fft.irfft(X * np.conj(np.fft.rfft(piece, n)), n)[: 2 * half])
            best = max(best, (float(c.max()), int(np.argmax(c))))
        out.append((k / RATE, (near + best[1] - k) / RATE))
    return out


def plain(all_, words):
    """The same without live mode, on a busy computer: what is wrong here is not its
    fault."""
    busy = subprocess.Popen([PROGRAM, "clean", "--overwrite", "-o", at("busy.wav"), all_], stdout=subprocess.DEVNULL)
    running.append(busy)

    def record():
        with Player(all_):
            time.sleep(2)
            return heard(8)[RATE:]

    places = follow(read(all_), whole(record))
    busy.kill(), busy.wait()
    found = jumps(places)
    (start, a), (end, b) = places[0], places[-1]
    faster = (b - a - sum(ms for _, ms in found) / 1000) / (end - start)
    print(f"   without live mode: {len(found)} jumps, {1e6 * faster:+.0f} millionths faster", flush=True)
    tell(found)


# Where speakers and recording have clocks of their own, live mode plays up to this much
# faster or slower to keep its delay, which nobody hears. On a Mac it never does.
SPEED = 0.0001 if MAC else 0.002


def steady(places):
    """The speed of the sound, as its share above the usual one at the start and how that
    changes each second, and how many ms are missing (+) or too much (-) besides."""
    t, p = np.array(places).T
    step, middle = np.diff(p) / np.diff(t), (t[1:] + t[:-1]) / 2
    # Where it jumps is not its speed.
    usual = np.median(step)
    near = np.abs(step - usual) < 0.001
    change, start = np.polyfit(middle[near], step[near], 1) if near.sum() > 6 else (0.0, usual)
    # A little more, because it is not measured exactly.
    if max(abs(usual), abs(start), abs(start + change * t[-1])) > 1.1 * SPEED:
        change = start = 0.0
    return start, change, 1000 * (p[-1] - p[0] - start * (t[-1] - t[0]) - change * (t[-1] ** 2 - t[0] ** 2) / 2)


def even(y, start, change):
    """The sound y at the usual speed, if it has the one that `steady` found."""
    n = np.arange(len(y)) / RATE
    # Where each moment is in y.
    t = np.interp(n, n + start * n + change * n**2 / 2, n) * RATE
    t = t[(t > 40) & (t < len(y) - 40)]
    i, near = t.astype(int), np.arange(-31, 33)
    off = (t - i)[:, None] - near
    return (y[i[:, None] + near] * np.sinc(off) * np.cos(math.pi * off / 66) ** 2).sum(1)


def say(ok, text):
    print("  ok  " if ok else " FAIL ", text, flush=True)
    failed.append(text) if not ok else None


failed, running = [], []


def usual(all_, after):
    """Everything plays as if live mode had never run: as loud, only once, and then nothing more."""
    x = read(all_)
    with Player(all_):
        time.sleep(1.5)
        z = heard(3)
    here = x[place(x, z) :][: len(z)]
    # A busy computer may lose a moment, but nothing may play twice.
    say(-3 < level(z) - level(here) < 0.5, f"{after}, everything plays as usual: {level(z):.1f} of {level(here):.1f} dB")
    time.sleep(1)
    left = level(heard(1))
    say(left < -80, f"{after}, silence when nothing plays: {left:.0f} dB")
    if MAC and left > -80:
        subprocess.run("ps axo pid,ppid,stat,command | grep -E 'afplay|mute-music' | grep -v grep", shell=True)


def denied(all_, words):
    # Long enough to still play after a slow start: it asks only while something plays.
    with Player(write("longer.wav", np.tile(read(all_), 4))):
        live = Live()
        live.wait("Waiting for permission")
        time.sleep(1)
        x = heard(3)
        say(abs(level(x) - level(read(all_))) < 3, f"without permission everything plays as usual: {level(x):.1f} dB")
        live.stop()


def exact(all_, words):
    """With all music left in, the sound must come out as it went in, only later."""
    x = read(all_)
    live = Live("--keep-music", "100", "--delay", "1")
    if not MAC:
        live.wait("Delay")

    def record():
        with Player(all_):
            live.settle()
            y = heard(8)
            time.sleep(0.2)
        return y[RATE:]

    def alike(y):
        # In short pieces: on Windows the speed follows another clock, a little.
        pieces = [y[i : i + RATE // 4] for i in range(0, 4 * RATE, RATE // 4)]
        return float(np.median([like(x[k : k + len(p)], p) for p in pieces for k in [place(x, p)]]))

    for tries in range(1, TRIES + 1):
        y = whole(record)
        places = follow(x, y)
        start, change, apart = steady(places)
        quality = alike(even(y, start, change))
        z, first = y[: 2 * RATE], round(places[0][1] * RATE)
        louder = level(z) - level(x[first : first + len(z)])
        fastest = max(start, start + change * len(y) / RATE, key=abs)
        if abs(apart) < 3 and quality > 30 and abs(louder) < 0.3:
            break
        print(f"   {apart:.2f} ms apart, what differs lies {quality:.1f} dB lower, {louder:+.2f} dB; each half second, in ms:", *(f"{1000 * (b - places[0][1]):.2f}" for _, b in places), flush=True)
    live.stop()
    print(f"   live mode plays at most {1e6 * fastest:+.0f} millionths faster", flush=True)
    say(abs(apart) < 3, f"nothing missing or doubled: {apart:.2f} ms apart (try {tries} of {TRIES})")
    say(quality > 30, f"the same sound: what differs lies {quality:.1f} dB lower")
    say(abs(louder) < 0.3, f"as loud as before: {louder:+.2f} dB")


def quick(all_, words):
    """The same as `removes`, with the delay the program chooses."""
    removes(all_, words, "--small")


def removes(all_, words, options="--delay 2 --small"):
    x, w, m = read(all_), read(words), read(at("tones.wav"))
    subprocess.run([PROGRAM, "clean", "--overwrite", "-o", at("clean.wav"), all_], check=True, stdout=subprocess.DEVNULL)
    clean, half = read(at("clean.wav")), RATE // 2
    # GitHub's Macs are slow.
    live = Live(*options.split())
    if not MAC:
        live.wait("Delay")

    def record():
        with Player(all_):
            live.settle()
            return heard(8)[RATE:]

    def parts(y):
        """How much of the voice and of the tones is left, how much of the voice in the
        file, and where the sound jumps."""
        # In pieces, each at its own place: when the computer is too busy, the sound gets
        # later. Compared with the file cleaned at leisure, because the networks do not
        # keep all of an artificial voice.
        i, voice, left, file, places = place(w, y), [], [], [], []
        for k in range(0, len(y) - half, half):
            near = i + k - half
            if near < 0 or near + 3 * half > len(w):
                continue
            j = near + place(w[near : near + 2 * half], y[k : k + half])
            a, b = w[j : j + half], m[j : j + half]
            if len(a) < half or level(a) < level(w) - 3:
                continue
            share = lambda z: np.abs(np.linalg.lstsq(np.stack([a, b], 1), z, rcond=None)[0])
            (v, t), (f, _) = share(y[k : k + half]), share(clean[j : j + half])
            voice.append(v), left.append(t), file.append(f), places.append((k / RATE, (j - k) / RATE))
        return voice, left, file, jumps(places)

    for tries in range(1, TRIES + 1):
        voice, left, file, found = parts(whole(record))
        tell(found)
        stays = len(voice) >= 4 and np.median(voice) > 0.85 * np.median(file)
        go = len(left) > 0 and np.median(left) < 0.1
        if stays and go and len(found) <= 2:
            break
        print(f"   {len(voice)} pieces, {len(found)} gaps, the voice {'stays' if stays else 'does not stay'}, the tones {'go' if go else 'do not go'}", flush=True)
    say(stays, f"the voice stays: {100 * np.median(voice):.0f} %, in a file {100 * np.median(file):.0f} % ({len(voice)} pieces)")
    say(go, f"the tones go: {100 * np.median(left):.1f} % left")
    say(len(found) <= 2, f"in one piece: {len(found)} gaps (try {tries} of {TRIES})")
    live.stop()
    if len(found) > 2:
        plain(all_, words)
    usual(all_, "after the end")


def killed(all_, words):
    full = level(read(all_))
    live = Live("--keep-music", "100")
    with Player(all_):
        live.wait("Delay")
        time.sleep(2)
        live.p.kill()
        time.sleep(2)
        z = heard(3)
        say(abs(level(z) - full) < 3, f"killed, and what plays goes on as usual: {level(z):.1f} of {full:.1f} dB")
    usual(all_, "killed")


def app(all_, words):
    """The app turns live mode on and off, and if it is killed, live mode ends too."""
    for how in ["quit", "killed"]:
        env = {**os.environ, "XDG_CONFIG_HOME": tempfile.mkdtemp()}
        p = subprocess.Popen([PROGRAM, "app", "--hidden", "--port", "0"], stdout=subprocess.PIPE, text=True, env=env)
        running.append(p)
        url = re.search(r"http://\S+", p.stdout.readline()).group(0)

        def ask(what, method="POST"):
            r = urllib.request.Request(url + "api/app" + what, method=method, headers={"X-Mute-Music": "1"}, data=b"" if method == "POST" else None)
            return json.load(urllib.request.urlopen(r, timeout=10))

        # GitHub's Macs sometimes need half a minute to start.
        with Player(write("long.wav", np.tile(read(all_), 2))):
            ask("?on=1&quality=small&delay=2")
            end, seen = time.time() + 70, []
            while time.time() < end and "on" not in seen:
                state = ask("", "GET")["state"]
                seen += [state] if state not in seen else []
                time.sleep(0.1)
            say(seen[-1] == "on", f"the switch turns it on: {' '.join(seen)}")
            if how == "quit":
                ask("?on=0")
                time.sleep(3)
                say(ask("", "GET")["state"] == "off", "and off")
                ask("/quit")
                p.wait(10)
            else:
                p.kill()
                time.sleep(4)
        usual(all_, f"app {how}")


def closed(all_, words):
    """A program that is closed while it is turned down must be back when it opens again."""
    for how in ["ended", "killed"]:
        live = Live()
        with Player(all_):
            live.wait("Delay")
            time.sleep(2)
        time.sleep(1)
        live.stop() if how == "ended" else live.p.kill()
        time.sleep(2.5)
        usual(all_, f"opened again after live mode {how}")


if os.environ.get("GITHUB_ACTIONS") != "true":
    sys.exit("This is made for GitHub's computers only.")
w, m = speech(45), tones(45)
words, _, all_ = write("speech.wav", w), write("tones.wav", m), write("all.wav", w + m)
for step in sys.argv[2:]:
    print(step, flush=True)
    try:
        globals()[step](all_, words)
    except (Exception, SystemExit) as e:
        say(False, f"{type(e).__name__}: {e}")
    for p in running:
        p.kill()
sys.exit(f"{len(failed)} failed" if failed else 0)
