"""Tests live mode with real sound on GitHub's Mac and Windows computers.

    live_sound.py PROGRAM STEP...

The computer needs a virtual sound card that gives back what is played to it, as
its only output, and ffmpeg with ffplay. This changes volumes and starts and stops
programs, so it runs only there. Needs numpy, and sounddevice on the Mac.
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


def heard(seconds):
    """What comes out of the speakers from now on."""
    if MAC:
        # Not with ffmpeg: on a busy Mac it loses pieces of what it records.
        import sounddevice

        with sounddevice.InputStream(RATE, device="BlackHole 2ch", channels=2, latency=1.0) as s:
            got = [s.read(RATE // 10) for _ in range(seconds * 10)]
        if lost := sum(over for _, over in got):
            print(f"   the recorder itself lost sound {lost} times", flush=True)
        return np.concatenate([x for x, _ in got]).mean(1).astype(float)
    out = at("heard.wav")
    source = ["-f", "dshow", "-audio_buffer_size", "50", "-i", "audio=CABLE Output (VB-Audio Virtual Cable)"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *source, "-t", str(seconds), "-ac", "2", "-ar", str(RATE), "-c:a", "pcm_f32le", out], check=True, stdin=subprocess.DEVNULL, timeout=seconds + 30)
    return read(out)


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
    apart = []
    # GitHub's computers pause now and then; what is wrong here would be so each time.
    while len(apart) < 2 and not any(abs(a) < 3 for a in apart):
        with Player(all_):
            live.settle()
            y = heard(8)
            time.sleep(0.2)
        y = y[RATE:]
        first, last = place(x, y[: 2 * RATE]), place(x, y[-2 * RATE :]) - (len(y) - 2 * RATE)
        apart.append(1000 * (last - first) / RATE)
    say(abs(apart[-1]) < 3, "nothing missing or doubled: " + ", then ".join(f"{a:.2f} ms apart" for a in apart))
    z = y[: 2 * RATE]
    # In short pieces: on Windows the speed follows another clock, a little.
    pieces = [y[i : i + RATE // 4] for i in range(0, 4 * RATE, RATE // 4)]
    quality = float(np.median([like(x[k : k + len(p)], p) for p in pieces for k in [place(x, p)]]))
    say(quality > 30, f"the same sound: what differs lies {quality:.1f} dB lower")
    say(abs(level(z) - level(x[first : first + len(z)])) < 0.3, f"as loud as before: {level(z) - level(x[first : first + len(z)]):+.2f} dB")
    live.stop()


def quick(all_, words):
    """The same as `removes`, with the delay the program chooses."""
    removes(all_, words, "--small")


def removes(all_, words, options="--delay 2 --small"):
    x, w, m = read(all_), read(words), read(at("tones.wav"))
    # GitHub's Macs are slow.
    live = Live(*options.split())
    if not MAC:
        live.wait("Delay")
    with Player(all_):
        live.settle()
        y = heard(8)[RATE:]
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
        voice.append(v), left.append(t), file.append(f), places.append((j - k) / RATE)
    jumps = int(np.sum(np.abs(np.diff(places)) > 0.002))
    say(len(voice) >= 4 and np.median(voice) > 0.85 * np.median(file), f"the voice stays: {100 * np.median(voice):.0f} %, in a file {100 * np.median(file):.0f} % ({len(voice)} pieces)")
    say(np.median(left) < 0.1, f"the tones go: {100 * np.median(left):.1f} % left")
    say(jumps <= 2, f"in one piece: {jumps} gaps")
    live.stop()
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
