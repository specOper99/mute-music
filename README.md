# mute-music

Removes the music from anything you play and keeps the speech and the other
sounds: footsteps, doors, rain, crowds.

* **Live**, for everything a Linux computer plays, with the picture kept in step
* **Files**: videos and recordings, without touching the picture
* **Web page** you host yourself, to clean files from any phone or computer, or
  to listen to a browser tab without its music

It is one program of about 4 MB with the model inside. It needs no graphics
card, no Python and no internet connection. Nothing you play leaves your
computer.

## Install

You need [Rust](https://rustup.rs) 1.89 or newer to build it, and `ffmpeg` for
cleaning files.

```bash
cargo install --path .
```

## Use

### Everything this computer plays (Linux with PipeWire)

```bash
mute-music live
```

A new output device called **No Music** appears and becomes the default. Press
Ctrl+C to stop; your previous output comes back. Nothing is installed or left
behind.

The sound arrives about one second late, because the model needs to hear a
moment before it can judge it. The device announces this delay, so players that
ask for it (Chrome does) shift the picture to match. If yours does not, set its audio delay by hand.
Calls and games are not a good fit: they cannot wait a second.

| Option | Meaning |
|---|---|
| `--delay 2` | longer delay, much less processor use (see below) |
| `--keep-music 20` | leave 20 % of the music in |
| `--keep-singing` | leave in singing that has no instruments with it |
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

## How well it works

Measured with `tools/evaluate.py` on six one-minute mixes of speech, effects
and music (English test set of Divide and Remaster v3):

| | Result |
|---|---|
| Speech and effects compared with the untouched mix | 7.4 dB cleaner on average (1.3 to 11.7 dB) |
| Music where nothing else plays (four of the six mixes) | 44 dB quieter on average, which is close to silent |
| Sound that has no music in it | nearly unchanged (error 38 dB below the sound) |

These are the settings for files. Live mode looks less far ahead and scores
about 1 dB lower.

What to expect:

* Music under speech mostly disappears. Traces can remain when it is loud, and
  a voice can sound slightly thinner there.
* Musical sound effects, such as ringtones or bells, may go too.
* **Singing** is removed too, but less completely than instruments; see below.

### Singing

The network removes group singing well, but takes a voice without instruments
for speech. A second step therefore follows the pitch: singing holds steady
notes, speech glides. When most of the sound is steady notes, it is silenced.

Measured on six freely licensed recordings, 30 seconds each for files and 12
for live settings. "Barely reduced" is the share of time with less than 10 dB
of reduction:

| | Files: quieter by | barely reduced | Live: quieter by | barely reduced |
|---|---|---|---|---|
| Group | 23 dB | 4 % | 20 dB | 6 % |
| Solo voice, simple tune | 16 dB | 7 % | 6 dB | 20 % |
| Solo voice, ornamented | 8 dB | 17 % | 2 dB | 30 % |
| Folk rock | 14 dB | 13 % | 8 dB | 42 % |
| Blues | 5 dB | 37 % | 6 dB | 23 % |
| Opera | 7 dB | 56 % | 7 dB | 38 % |

* So parts of solo songs still come through, and in live mode at least the
  first two seconds do, because the program must hear a tune to recognise it.
* No plain speech was silenced by this step in about 5.5 minutes of speech in
  English, French, Mandarin and Spanish (ten clips). One threshold was chosen
  on the first 15 seconds of these clips; the rest confirmed it.
* When somebody talks over equally loud solo singing, both are usually kept,
  but some of the speech can be lost.
* Melodic recitation can sound like singing to the program. Use
  `--keep-singing`, or the checkbox on the web page, to keep it.

## Speed

Measured on one fast desktop processor (AMD Ryzen AI Max+ 395):

| | |
|---|---|
| Files | about 10 times faster than real time |
| Live, 1 s delay (default) | 1.6 processor cores |
| Live, 2 s delay | 0.6 processor cores |
| Memory | about 150 MB |

A slower computer automatically gets a lighter setting and, if needed, a longer
delay instead of broken sound. Very small computers may be too slow for live
use; files still work, they just take longer.

`mute-music bench` shows the numbers for your computer. While nothing plays,
the model rests.

## What has been tested

Linux on an x86-64 PC: all modes, in an isolated PipeWire 1.6 session with
WirePlumber, and in Chrome. The code for files, the web page and `pipe` has
nothing Linux-specific and includes paths for ARM processors, but it has not
been built or run on Windows, macOS or ARM.

## How it works

The sound is cut into overlapping 4-second windows, turned into a spectrum, and
given to a small neural network that estimates which part of every frequency is
music. That part is subtracted and the pieces are joined with short crossfades.
A pitch tracker then silences singing that the network left in.

The network is the music branch of [TIGER-DnR](https://huggingface.co/JusperLee/TIGER-DnR).
Its three branches share out the whole sound, so "everything except music"
needs only one of them. It runs on an engine written for it
(`src/kernels.rs`, `src/net.rs`) without other libraries; a test compares it
with the original.

| Path | Content |
|---|---|
| `src/kernels.rs`, `net.rs`, `pool.rs`, `fft.rs` | the network and its arithmetic |
| `src/stream.rs` | windows, crossfades, stereo |
| `src/singing.rs` | finding singing by its pitch |
| `src/live.rs`, `pace.rs` | the PipeWire device and delay control |
| `src/media.rs`, `serve.rs`, `page.html` | files and the web page |
| `tools/` | model conversion and scoring (Python, for developers) |

Tests: `cargo test --release`

## Licence

The program is under the MIT licence. The model weights are under the Apache
License 2.0; see [model/README.md](model/README.md) for credits and changes.
