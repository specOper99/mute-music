<div align="center">

<img src="site/icon.svg" width="88" alt="">

# Mute Music · كتم الموسيقى

**Keep the words. Let the music go.**

﴿ الَّذِينَ يَسْتَمِعُونَ الْقَوْلَ فَيَتَّبِعُونَ أَحْسَنَهُ ﴾

*Those who listen to the word and follow the best of it* (the meaning of Quran 39:18)

[Web page](https://specoper99.github.io/mute-music/) ·
[Download](https://github.com/specOper99/mute-music/releases/latest) ·
[بالعربية](#بالعربية)

</div>

So much good knowledge arrives with a sound you never asked for. Mute Music
removes the instruments from what you play and keeps every voice, spoken, shouted
or sung. Other sounds (footsteps, doors, rain, crowds) stay too, unless you ask
for voices only.

* **An app that stays with you**: one switch, an icon in the taskbar, English and
  Arabic. Close the window and it keeps working.
* **Live**, for everything your computer plays, on Linux, Windows and macOS. On
  Linux the picture is kept in step too
* **Files**: videos and recordings, without touching the picture
* **For the whole household**: host the page on one computer, and every phone at
  home can clean its files there
* **Private**: no account, no advertising, no internet connection. Nothing you
  play leaves your computer.

It is one program of about 30 MB (larger on a Mac) with the models inside. It needs no graphics
card.

| | Files | A browser tab, in Chrome or Edge | Everything the computer plays | App with taskbar icon |
|---|---|---|---|---|
| Linux (PC, ARM) | yes | yes | yes, with PipeWire | yes |
| Windows (PC, ARM) | yes | yes | yes, from Windows 10 version 2004 | yes |
| macOS 11 or newer | yes | yes | yes, from macOS 14.2 | yes |

## Install

Get the file for your computer from the
[latest release](https://github.com/specOper99/mute-music/releases/latest) and
unpack it. Nothing else has to be installed: what cleaning files and the strong model
need, the app gets with one click.

* **Linux**: run `./mute-music app`. With `./mute-music app --install` it also
  appears in your menu of apps; keep the program where it is afterwards.
* **Windows**: open `mute-music.exe`. The program is not signed, so Windows may
  ask first: *More info*, then *Run anyway*.
* **macOS**: open *Mute Music*. The app is not signed by Apple, so the first try
  is refused; allow it in *System Settings, Privacy & Security*. The
  `mute-music` next to it is a link into the app, for use in a terminal: keep the
  two together, or run `"Mute Music.app/Contents/MacOS/mute-music"` directly.

To build it yourself you need [Rust](https://rustup.rs) 1.89 or newer:

```bash
cargo install --path .
```

## Use

### The app

```bash
mute-music app
```

opens a window with three places:

* **This computer**: one large switch for everything the computer plays
* **Files**: drop them in, and get cleaned copies
* **Browser tab**: listen to one tab, with its picture in step

Each has its own options for quality and what to keep. Closing the window does not
stop anything: the app stays in the taskbar (the menu bar on a Mac), and files go
on. *Start with the computer* is off until you choose it.

While music is being removed, *Right now* shows the numbers, with charts of the last
two minutes:

| | Meaning |
|---|---|
| Delay | how late you hear the sound. The chart also shows when it is ready; if that takes much longer, there is a gap |
| Load | the part of the time spent working. Below about 70 % works well |
| Music taken out | its share of what is playing at the moment |
| Interruptions | how often the computer was too busy and the sound broke off |

If something is missing, the window offers to get it, with one click:

| | What the app does |
|---|---|
| *Strong* quality | checks the graphics chip, downloads the [strong model](#the-strong-model) (913 MB) and prepares it. On Linux it also installs the graphics driver, if there is none; the system asks for your password |
| *Files* | downloads ffmpeg and ffprobe (about 60 MB), unless the computer has them. They go into the app's own folder |
| A new version | downloads it, checks it, puts it in place of the old one and starts again with the same choices |

Once a day the app asks GitHub whether there is a new version, and nothing is
installed until you press *Update now*. It sends nothing about you or what you
listen to; turn it off with *Look for a new version once a day*. Apart from that, the
app uses the internet only for downloads that you ask for. Every download is checked
against its SHA-256 checksum.

The icon is green while music is removed, grey when it is off, and has a dot when it
is getting ready (orange) or something did not work (red). Its menu shows what is
happening, turns the switch, and changes quality, what to keep and the delay without
opening the window. On Windows and most Linux desktops, a click with the middle
button turns the switch too.

Only one app runs at a time. Starting it again opens the window of the one that is
already running, and a new window takes the place of the old one.

The window is a page shown by your browser, which only this computer can open. On
GNOME the icon needs the *AppIndicator* extension, which Ubuntu already has.

| Your computer | Quality |
|---|---|
| slow, or without a fan | *Light* |
| normal | *Normal*: the program picks what fits |
| with a good graphics chip | *Strong*, for the clearest voices ([one download](#the-strong-model)) |

### A browser tab

In the app's window, or on the page that `mute-music serve` opens, press *Choose a
tab*, pick the tab and turn on *share tab audio*. You hear the tab there without
its music and see its picture in step with the sound. Tabs have their own options,
which you can change while you listen; the browser remembers them:

| Option | Meaning |
|---|---|
| Without music / Original | switch between the two at any moment to compare |
| Quality | *Light*, *Normal* or *Strong*, as above |
| What to keep | voices and sounds, voices only, more sounds, or no singing |
| Delay | *Automatic*, *Quickest*, or half a second, 1, 2 or 4 seconds; see [How late the sound is](#how-late-the-sound-is) |
| Music left in | from none to all of it |
| Volume | up to one and a half times as loud |
| Show the picture | turn it off if you only listen |

After a new quality, delay or choice of what to keep, the sound you had goes on
until the new one is ready. That takes a few seconds the first time.

Everything below works without the app, from a terminal.

### Everything this computer plays

```bash
mute-music live
```

Press Ctrl+C to stop; then everything plays as before. Nothing is installed or
left behind.

The sound arrives a little late, because the model needs to hear a moment before
it can judge it: about 0.35 s on a fast desktop computer with Linux, up to about
1 s on slower ones. You can [choose](#how-late-the-sound-is). Calls and games are
not a good fit: they cannot wait that long.

* **Linux** (with PipeWire): a new output device called **No Music** appears and
  becomes the default. It announces the delay, so players that ask for it (Chrome
  does) shift the picture to match. If yours does not, set its audio delay by hand.
* **Windows**: every other program is turned down until it cannot be heard, and
  you hear the cleaned sound instead. Your settings in the volume mixer still
  count. The volumes are put back when you stop, also if Mute Music is killed. If
  the computer itself goes off, open Mute Music once afterwards, or programs may
  stay silent.
* **macOS**: your Mac asks once whether Mute Music may record system audio; that is
  how it hears what the others play. If you missed the question, look under *System
  Settings, Privacy & Security, Screen & System Audio Recording*. In a terminal, the
  permission is that of the terminal. After an update of Mute Music your Mac may
  ask again. Until you allow it, everything plays as usual.

**Videos on Windows and macOS:** these systems give a program no way to tell players
about the delay, so the picture runs ahead of the sound. For a video in the browser,
[listen to its tab](#a-browser-tab) instead: there picture and sound stay together.
Some players, such as VLC, can delay their picture by hand.

#### How late the sound is

The app and the page let you choose under *Delay*; in a terminal, use `--delay`:

| Choice | In a terminal | Meaning |
|---|---|---|
| *Automatic* | nothing, or `--delay auto` | as quick as this computer can without losing quality: about 0.35 s on a fast desktop computer with Linux, up to about 1 s on slower ones. It takes many short steps, which is more work |
| *Quickest* | `--delay 0.3` | about 0.27 s there. A little more music stays, mostly in the first seconds of a sound |
| *Half a second* | `--delay 0.5` | longer steps, so less work for a fast computer. Slow ones then use the small models only |
| *1 second* | `--delay 1` | a little cleaner, on fast computers |
| *2 seconds*, *4 seconds* | `--delay 2`, `--delay 4` | cleaner still: the models hear more of what follows. Slower computers also get time for the full models |

The strong model always takes at least about a second. On a computer too slow for the
delay you choose, the sound comes later rather than in pieces. While it runs, the
program says how late the sound is.

| Option | Meaning |
|---|---|
| `--voices-only` | keep voices and nothing else: lets the least music through |
| `--strong` | voices only, found by a much larger model on the graphics chip: clearer voices ([one download](#the-strong-model)) |
| `--more-sounds` | keep more of the deep and quiet sounds that can go with the music, but let more music through |
| `--delay SECONDS` | how late the sound may be, see [above](#how-late-the-sound-is) |
| `--keep-music 20` | leave 20 % of the music in |
| `--middle` | use only the small models, three times: half of the work, a little more music left |
| `--small` | use one small model once: a fifth of the work, more music left |
| `--remove-singing` | treat singing as music, so songs go mostly quiet |
| `--no-default` | only for apps you point at "No Music" yourself |
| `--output NAME` | play through another device (names: `wpctl status -n`) |

### Files

```bash
mute-music clean talk.mp4
```

writes `talk.nomusic.mp4`. The original is never changed.

### Web page

```bash
mute-music serve
```

Open <http://127.0.0.1:8765>. To let your other devices use it:

```bash
mute-music serve --host 0.0.0.0
```

There is no password, so do this only on a network you trust. Cleaning files
then works on every device. Listening to a browser tab needs Chrome or Edge on
a computer, and browsers allow it only over https or on the computer that runs
the server. Uploaded files are deleted when you remove them, two hours after
you last used them, or at the next start.

### Other programs

`mute-music pipe` filters raw audio (32-bit float, stereo, 44100 Hz) from
standard input to standard output, with unchanged length and timing.

### The strong model

`--strong` keeps voices only and finds them with a model 25 times as large, on
the graphics chip. It works with `live`, `clean` and `pipe`, and with `serve` for
the choice "Voices only".

You need:

* a good graphics chip and about 1 GB of free memory. On Linux and Windows the chip
  needs a Vulkan 1.3 driver; on a Mac nothing more, but only an M1 or newer has the
  instructions that make it fast;
* the model, which is too large to be part of this program. Choose *Strong* in the
  app and press *Download and set up*, or run this once:

```bash
mute-music get strong
```

It checks the graphics chip first. Then it downloads `MelBandRoformer.ckpt` (913 MB)
from <https://huggingface.co/KimberleyJSN/melbandroformer> and makes a file of
457 MB from it, for which it needs 1.4 GB of free space for a moment. If the download
breaks off, the next try goes on from there.

If the graphics chip is late because something else keeps it busy, the usual voice
models do that part, so the sound does not stop.

It loses less of the voice and leaves it clearer. The music left behind the voice
is about the same. Measured on the same 24 mixes as below, and on 18 with Arabic
speech:

| | Music left behind speech | Voice lost | Clarity (SI-SDR, higher is better) |
|---|---|---|---|
| `--voices-only` | -23.6 dB | 0.4 dB | 11.4 dB |
| `--strong` | -23.3 dB | 0.2 dB | 13.2 dB |
| `--strong --delay 2` | -24.4 dB | 0.2 dB | 13.6 dB |
| `--strong`, files | -24.6 dB | 0.2 dB | 14.0 dB |
| Arabic, `--voices-only` | -21.7 dB | 0.4 dB | 13.0 dB |
| Arabic, `--strong` | -20.9 dB | 0.1 dB | 15.3 dB |

On the graphics chip of an AMD Ryzen AI Max+ 395 (Radeon 8060S) one step takes
0.18 s: 41 % of the time at the normal delay, 13 % with `--delay 2`. Files are
cleaned at 10 times their playing speed. `mute-music bench --strong` shows this
for your computer.

## How well it works

For the cleanest result, use:

```bash
mute-music live --voices-only --delay 4
```

Measured with live settings on 24 mixes of 10 seconds for each kind, with
speech, sounds and music that were kept out of our own training. "Music left"
counts only spots where the music is much louder than the rest (lower is
better); "sounds lost" is how much quieter other sounds get while music plays
and nobody speaks (0 is best):

| | Music left behind speech | Music left behind other sounds | Sounds lost | Music alone |
|---|---|---|---|---|
| default | -23.7 dB | -21.4 dB | 3.0 dB | -47 dB |
| default with `--delay 0.3`, if fast enough | -22.5 dB | -19.4 dB | 3.1 dB | -38 dB |
| default with `--delay 0.5`, if fast enough | -23.9 dB | -21.3 dB | 2.8 dB | -47 dB |
| default with `--delay 1` | -24.4 dB | -22.0 dB | 2.6 dB | -48 dB |
| default with `--delay 2` | -24.4 dB | -22.8 dB | 2.9 dB | -50 dB |
| default with `--delay 4`, and files | -25.2 dB | -23.4 dB | 2.9 dB | -50 dB |
| `--middle` | -23.2 dB | -21.9 dB | 3.9 dB | -48 dB |
| `--middle --delay 0.5` | -23.3 dB | -21.9 dB | 3.4 dB | -48 dB |
| `--small` | -20.8 dB | -19.5 dB | 2.5 dB | -49 dB |
| `--small --delay 0.5` | -21.1 dB | -19.6 dB | 2.4 dB | -50 dB |
| `--more-sounds` | -18.3 dB | -15.1 dB | 0.7 dB | -31 dB |
| `--more-sounds --small` | -16.9 dB | -14.5 dB | 0.6 dB | -25 dB |
| `--voices-only` | -25.0 dB | | all | -56 dB |
| `--voices-only --small` | -22.0 dB | | most | -35 dB |

All settings make speech only 0.4 to 0.7 dB quieter. With Arabic speech
(18 mixes, measured with an earlier version), the default left -18.7 dB of music,
`--small` -16.2, `--more-sounds` -15.4, and the last two together -13.8. Take the
numbers as a guide, not as a benchmark.

What to expect:

* **Some sounds are mistaken for music.** It happens while music plays and nobody
  speaks, mostly to deep rumbling and thumping. In 2 of 24 tests such a sound
  nearly disappeared. Without music, natural sounds stay almost as they are.
* **`--more-sounds` avoids most of that, but lets more music through.** It uses
  an older model that takes some music for background noise, mostly slow, steady
  tones. On one of the five pieces of music tested it removed almost nothing.
* Choirs and singers in the background count as voices and stay.
* Traces of loud instruments can remain under a voice.
* With `--voices-only`, animal sounds, applause and all other sounds go too.

### Removing singing as well

`--remove-singing` does not use the voice models. The music model removes most
singing that has instruments with it, and a pitch tracker silences voices that
hold steady notes. Solo singing is only partly removed (2 to 16 dB quieter), and
melodic recitation may be silenced by mistake.

## Speed

Share of the available time that live mode needs on one fast desktop processor
(AMD Ryzen AI Max+ 395); below about 70 % works well:

| Threads | Default: full | middle | small | `--more-sounds`: full | small | `--voices-only`: full | small |
|---|---|---|---|---|---|---|---|
| 1 | 162 % | 79 % | 26 % | 258 % | 192 % | 109 % | 27 % |
| 2 | 84 % | 41 % | 13 % | 133 % | 98 % | 57 % | 14 % |
| 4 | 47 % | 23 % | 8 % | 71 % | 53 % | 31 % | 8 % |
| 8 | 31 % | 16 % | 5 % | 44 % | 33 % | 20 % | 6 % |

This is for steps of 0.19 s, or 0.5 s with `--more-sounds`, as with `--delay 0.5` or
longer. For the shortest delay, *Automatic* takes steps of 0.09 s where it can. The
full models then need almost twice as much: about 60 % with 8 threads. This is with
music and voices at once. Without music, or with music alone, *Default*
needs about half of it, because most networks rest then.

Files take about a fifth of their playing time with 8 threads. Live mode uses
up to 600 MB of memory, about 300 MB with `--middle` and 170 MB with `--small`.

Live mode measures the computer when it starts and picks the best models that
fit the delay; if none fit, it makes the delay longer. On the processor above,
the full models fit an automatic delay of about 0.35 s with 8 threads and 0.5 s
with 4. On slower computers live mode uses only the small models, three times
(`--middle`) or once (`--small`). If the computer gets busy later, it switches to
lighter models for a while. A step that is up to 0.1 s late is bridged; after a
longer slowdown there can be one short gap.

`mute-music bench` shows the numbers for your computer. While nothing plays,
the model rests.

## What has been tested

* **By hand, on Linux with an x86-64 processor:** all modes and the app, with
  PipeWire 1.6 and WirePlumber, GNOME and Chrome. `--strong` ran on one AMD
  graphics chip only, and on no real Mac yet.
* **By GitHub's computers, on every change:** Linux, Windows and macOS, on PC and
  ARM processors. They build the program, compare the networks with the originals,
  clean files, use the web server, start and stop the app, and check that the
  packed programs produce the same sound on all systems. On Windows Server 2022 and
  2025 and on macOS 15 and 26 they also play sound through a virtual sound card and
  listen to what live mode makes of it, stop it, and kill it.
* **Not tried by a person yet:** the program, its icon and live mode on a real
  Windows computer or Mac with real speakers, and live mode on Windows 10. If you have one, please
  [tell us how it went](https://github.com/specOper99/mute-music/issues).

ARM computers with few processor cores may be too slow to listen live, even with
the light quality. `mute-music bench` tells you.

## How it works

1. **Voices.** Two small neural networks, "Kim Vocal 2" and "UVR-MDX-NET 2" from
   the Ultimate Vocal Remover community, each pick out the voices. At every
   moment and frequency the quieter of the two answers counts, because they make
   different mistakes. When time is short, only the second one is used. Both were
   slimmed for this program; see [the models](model/README.md).
2. **Other sounds.** What is left without the voices goes to a network trained
   for this program: "UVR-MDX-NET 2", taught to keep every sound but music. With
   `--small` it does both steps by itself. `--voices-only` skips this step.
   `--more-sounds` uses the music branch of
   [TIGER-DnR](https://huggingface.co/JusperLee/TIGER-DnR) instead, which looks
   for the music and takes it out.
3. **Check.** The two parts are added. The network from step 2 has also listened to
   the original, and where it hears less than the sum, the sum is turned down, by
   4 dB at most (16 dB with `--middle`). `--more-sounds` and `--voices-only` skip this step.
4. **Doubts.** Where less than 70 % of a sound is left, what remains is mostly
   music that the networks were not sure about, so it is turned down further.
   Sounds without music are not touched. `--more-sounds` skips this step.
5. The pieces are joined with short crossfades.

The check comes first, because it is often enough: while there is no music, or nothing
else, the other networks would only add mistakes of their own, so they rest. They rest
only if the full answer was the same the last time, and at least every four seconds
all but the largest are asked again. On 60 recordings without music this took about
half of the work, and speech came out 2 dB cleaner. `--more-sounds`, `--voices-only`
and `--strong` do not rest.

Listening live, the networks remember what they found out about the sound they have
already heard, and only work on what is new and what will be played. That is why
short steps, and so a short delay, are affordable. Their inner layers look at frames
of up to 0.7 s, far longer than a step, so they keep one memory for each way the
steps can fall on those frames. So nothing is forgotten: a network that remembers
several seconds needs to hear much less of what follows, and leaves less music.

Every step also gives a first answer about the sound just after it. If the next step is
late, that is played, and the real answer takes over smoothly. So live mode needs
little time in reserve.

The networks run on an engine written for them, without other libraries. Most of
their work is in 3 x 3 filters, which it does with Winograd's method: a quarter
of the multiplications for the same result. The models are stored with 7 to 8
bits per number, which changes the scores for speech by less than 0.1 dB. Tests compare each network with the original.

| Path | Content |
|---|---|
| `src/voice.rs` | the voice networks and the one that keeps every sound but music |
| `src/strong.rs`, `gpu.rs`, `metal.rs`, `shaders/` | the strong voice model and what runs it on a graphics chip: through Vulkan, on Macs through Metal |
| `src/net.rs` | the music network, for `--more-sounds` and `--remove-singing` |
| `src/kernels.rs`, `pool.rs`, `fft.rs` | arithmetic and threads |
| `src/weights.rs` | reading the compressed models |
| `src/stream.rs` | windows, crossfades, stereo |
| `src/singing.rs` | finding singing by its pitch, for `--remove-singing` |
| `src/app.rs`, `once.rs`, `tray/` | the app in the background, only once, and its icon on each system |
| `src/get.rs`, `fetch.rs`, `convert.rs`, `unpack.rs` | getting the strong model, ffmpeg and new versions |
| `src/stats.rs` | the numbers for the window and the icon |
| `src/live/`, `pace.rs` | taking over the sound of each system, and delay control |
| `src/media.rs`, `serve.rs`, `page.html` | files and the web page |
| `site/` | the public web page |
| `tools/` | model conversion, scoring and building the shaders (Python, for developers) |

Tests: `cargo test --release`

## Licence

The program is under the MIT licence. The models have their own terms; see
[model/README.md](model/README.md). **Read it before you redistribute the
program:** the licence of the two voice models, and so of the one made from
them, is not stated clearly.

With thanks to [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui)
by Anjok07 and aufr33, to Kimberley Jensen, to KUIELab, and to the authors of TIGER,
whose work this program stands on.

Leaving music is a ruling of our religion, not a matter of taste. Mute Music is here
to help you live by it.

## بالعربية

<div dir="rtl">

**أبقِ الكلام، ودع الموسيقى.**

كم من علم نافع يأتي ومعه ما لا تريد سماعه. يزيل هذا البرنامج الموسيقى مما تشغّله
ويُبقي كل صوت بشري، ومعه سائر الأصوات كالخطى والمطر والناس، إلا إذا اخترت الأصوات
البشرية وحدها.

* تطبيق بزر واحد، بالعربية والإنجليزية، يبقى في شريط المهام ويعمل بعد إغلاق نافذته.
* على لينكس: ينقّي كل ما يشغّله الحاسوب مباشرة. وعلى ويندوز وماك: الملفات وألسنة
  المتصفح فقط حتى الآن.
* لا حساب ولا إعلانات، ولا حاجة إلى الإنترنت بعد التثبيت، وما تسمعه لا يغادر حاسوبك.
  يسأل البرنامج مرة في اليوم عن إصدار جديد، ويمكنك إيقاف ذلك.

نزّله من [صفحة الإصدارات](https://github.com/specOper99/mute-music/releases/latest)، وفك
الضغط، ثم افتح البرنامج. وما يلزم لتنقية الملفات أو للجودة القوية ينزّله
البرنامج بضغطة واحدة، وكذلك يحدّث نفسه.

ليس البرنامج كاملًا: قد يبقى أثر من آلة عالية تحت الصوت.

ترك الموسيقى حكم شرعي، لا مسألة ذوق، وهذا البرنامج عون لك على الالتزام به.
نسأل الله أن ينفع به.

</div>
