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


class Live:
    def __init__(self, *options, env=None):
        self.p = subprocess.Popen([PROGRAM, "live", "--tied", *options], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
    """Where each half second of y is in x, less where it should be."""
    # By its start: all of it is nowhere if the speed is a little different.
    i, half = place(x, y[: 2 * RATE]), RATE // 2
    out = []
    for k in range(0, len(y) - half, half):
        near = min(max(i + k - half, 0), len(x) - 3 * half)
        out.append((k / RATE, (near + place(x[near : near + 3 * half], y[k : k + half]) - k) / RATE))
    return out


def plain(all_, words):
    """The same without live mode, on a busy computer: what is wrong here is not its
    fault. Returns by how much the computer itself plays faster than it should."""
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
    return faster


def slower(y, faster):
    """The sound at the speed it would have on a computer that is not too fast."""
    t = 40 + np.arange(int((len(y) - 80) * (1 + faster)) - 80) / (1 + faster)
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

    # GitHub's computers pause now and then; what is wrong here would be so each time.
    for again in [True, False]:
        y = whole(record)
        first, last = place(x, y[: 2 * RATE]), place(x, y[-2 * RATE :]) - (len(y) - 2 * RATE)
        apart = 1000 * (last - first) / RATE
        z = y[: 2 * RATE]
        quality = alike(y)
        louder = level(z) - level(x[first : first + len(z)])
        if abs(apart) < 3 and quality > 30 and abs(louder) < 0.3:
            break
        way = [1000 * b for _, b in follow(x, y)]
        print(f"   {apart:.2f} ms apart, what differs lies {quality:.1f} dB lower, {louder:+.2f} dB; each half second, in ms:", *(f"{b - way[0]:.2f}" for b in way), flush=True)
        if again:
            # After a pause the speed is a little different until the delay is as before.
            time.sleep(40)
    live.stop()
    if quality <= 30:
        # After a jump the virtual sound card may have another speed from then on. Only
        # as much as it has without live mode is taken out.
        quality = alike(slower(y, plain(all_, words)))
    say(abs(apart) < 3, f"nothing missing or doubled: {apart:.2f} ms apart")
    say(quality > 30, f"the same sound: what differs lies {quality:.1f} dB lower")
    say(abs(louder) < 0.3, f"as loud as before: {louder:+.2f} dB")


def quick(all_, words):
    """The same as `removes`, with the delay the program chooses."""
    removes(all_, words, "--small")


def removes(all_, words, options="--delay 2 --small"):
    x, w, m = read(all_), read(words), read(at("tones.wav"))
    # GitHub's Macs are slow.
    live = Live(*options.split())
    if not MAC:
        live.wait("Delay")

    def record():
        with Player(all_):
            live.settle()
            return heard(8)[RATE:]

    y = whole(record)
    subprocess.run([PROGRAM, "clean", "--overwrite", "-o", at("clean.wav"), all_], check=True, stdout=subprocess.DEVNULL)
    i, half = place(w, y), RATE // 2
    voice, left, file, places = [], [], [], []
    # In pieces, each at its own place: when the computer is too busy, the sound gets
    # later. Compared with the file cleaned at leisure, because the networks do not keep
    # all of an artificial voice.
    clean = read(at("clean.wav"))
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
    found = jumps(places)
    tell(found)
    say(len(voice) >= 4 and np.median(voice) > 0.85 * np.median(file), f"the voice stays: {100 * np.median(voice):.0f} %, in a file {100 * np.median(file):.0f} % ({len(voice)} pieces)")
    say(np.median(left) < 0.1, f"the tones go: {100 * np.median(left):.1f} % left")
    say(len(found) <= 2, f"in one piece: {len(found)} gaps")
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


def noise(seconds):
    """A sound in which every moment can be told from all others."""
    n = seconds * RATE
    f = np.fft.rfftfreq(n, 1 / RATE)
    x = np.fft.irfft(np.fft.rfft(np.random.default_rng(7).normal(size=n)) * ((f > 100) & (f < 3000)), n)
    return x * 0.3 / np.abs(x).max()


def events(x, y):
    """What is wrong in y, a recording of x: (second, ms missing (+) or too much (-), ms
    that are damaged) for each place, and by how many millionths it is too fast."""
    part, near = RATE // 40, RATE // 5
    X = np.concatenate([[0], np.cumsum(x**2)])

    def find(k, around, near=near):
        """The place of a piece of y, less where it is in y, and how alike they are."""
        a = max(around + k - near, 0)
        b = min(around + k + part + near, len(x))
        if b - a < 2 * part:
            return 0, 0.0
        n, p = 1 << (b - a + part).bit_length(), y[k : k + part]
        c = np.fft.irfft(np.fft.rfft(x[a:b], n) * np.conj(np.fft.rfft(p, n)), n)[: b - a - part]
        size = np.sqrt(np.maximum(X[a + part : b] - X[a : b - part], 1e-9) * max(np.dot(p, p), 1e-9))
        i = int(np.argmax(c / size))
        return a + i - k, float((c / size)[i])

    # Where it starts, by the first short piece that fits.
    for start in range(0, len(y) - part, RATE // 2):
        offset = place(x, y[start : start + 2 * part]) - start
        if find(start, offset)[1] > 0.95:
            break
    else:
        return None, 0
    good, lost = [], 0
    for k in range(start, len(y) - part, part):
        # After a long break it may be far away.
        at_, alike = find(k, offset, near if lost < 10 or lost % 10 else 10 * RATE)
        lost += 1
        if alike > 0.95:
            offset, lost = at_, 0
            good.append((k, at_))
    found, slope = [], []
    if start:
        found.append((0, 0, 1000 * start // RATE))
    for (k, a), (l, b) in zip(good, good[1:]):
        # Two neighbours may differ a little where the speed does.
        if l - k > part or abs(b - a) > RATE // 2000:
            found.append((round(l / RATE, 2), round(1000 * (b - a) / RATE, 2), round(1000 * (l - k - part) / RATE)))
        else:
            slope.append(b - a)
    rest = len(y) - good[-1][0] - part
    if rest > 2 * part:
        found.append((round(good[-1][0] / RATE, 2), 0, round(1000 * rest / RATE)))
    return found, 1e6 * sum(slope) / max(part * len(slope), 1)


def who(all_, words):
    """Who loses the sound? Records the same sound in turn with and without live mode,
    on a quiet and on a busy computer, and says what is wrong in each recording."""
    import random

    x = noise(150)
    path, n = write("noise.wav", x), 30
    end, turn = time.time() + 60 * float(os.environ.get("MINUTES", 15)), 0
    while time.time() < end:
        kinds = [(kind, busy) for kind in ("none", "old", "big") for busy in (False, True)]
        random.shuffle(kinds)
        for kind, busy in kinds:
            app = kind != "none"
            load = live = None
            on = [True]

            def work():
                # Again and again, as long as the recording lasts.
                while on[0]:
                    p = subprocess.Popen([PROGRAM, "clean", "--overwrite", "-o", at("busy.wav"), at("load.wav")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    while on[0] and p.poll() is None:
                        time.sleep(0.1)
                    p.kill(), p.wait()
                    rounds.append(1)

            rounds = []
            if busy:
                load = threading.Thread(target=work, daemon=True)
                load.start()
            try:
                if app:
                    live = Live("--keep-music", "100", "--delay", "1", env={**os.environ, **({"MUTE_BIG": "1"} if kind == "big" else {})})
                    if not MAC:
                        live.wait("Delay")
                with Player(path):
                    live.settle() if app else time.sleep(3)
                    # Shows when the computer itself stands still.
                    late, here = [], [True]

                    def watch():
                        began = last = time.perf_counter()
                        while here[0]:
                            time.sleep(0.005)
                            now = time.perf_counter()
                            if now - last > 0.03:
                                late.append((round(now - began, 2), round(1000 * (now - last - 0.005))))
                            last = now

                    t = threading.Thread(target=watch, daemon=True)
                    t.start()
                    started = len(live.lines) if app else 0
                    y = heard(n)
                    here[0] = False
                    # To find the turns of the app that belong to this recording.
                    ended = len(live.lines) if app else 0
                    t.join()
                found, faster = events(x, y[RATE // 2 :])
                lines = live.lines if app else []
                print("RESULT", json.dumps({"turn": turn, "app": app, "kind": kind, "busy": busy, "rounds": len(rounds), "events": found, "faster": round(faster), "recorder": heard.lost, "late": sorted(late, key=lambda e: -e[1])[:6], "lates": len(late), "said": [s for s in lines if "busy" in s], "turns": [s[5:] for s in lines[started : ended + 2] if s.startswith("TURN")], "most": [s[5:] for s in lines if s.startswith("MOST")][-1:], "buffer": [s for s in lines if "BUFFER" in s]}), flush=True)
                if app:
                    live.stop()
            except (Exception, SystemExit) as e:
                print("RESULT", json.dumps({"turn": turn, "app": app, "kind": kind, "busy": busy, "error": f"{type(e).__name__}: {e}"}), flush=True)
            on[0] = False
            if load:
                load.join()
            if live and live.p.poll() is None:
                live.p.kill(), live.p.wait()
            time.sleep(1)
        turn += 1


if os.environ.get("GITHUB_ACTIONS") != "true":
    sys.exit("This is made for GitHub's computers only.")
w, m = speech(45), tones(45)
words, _, all_ = write("speech.wav", w), write("tones.wav", m), write("all.wav", w + m)
write("load.wav", np.tile(w + m, 20))
for step in sys.argv[2:]:
    print(step, flush=True)
    try:
        globals()[step](all_, words)
    except (Exception, SystemExit) as e:
        say(False, f"{type(e).__name__}: {e}")
    for p in running:
        p.kill()
sys.exit(f"{len(failed)} failed" if failed else 0)
