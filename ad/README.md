# The advertisement

A film of 44 seconds: someone wants to listen, every page brings its music along,
one switch takes it away. The music is only drawn. The sound has none: it is made of
noise (`sound.py`) and a narrator.

There are four versions: wide (1920x1080) and upright for phones (1080x1920), each in
English and Arabic. All are the same film; the upright ones have places of their own
for everything, and in Arabic the picture runs from right to left.

| | Wide | Upright |
|---|---|---|
| English | [`mute-music-ad.mp4`](mute-music-ad.mp4) | [`mute-music-ad-tall.mp4`](mute-music-ad-tall.mp4) |
| Arabic | [`mute-music-ad-ar.mp4`](mute-music-ad-ar.mp4) | [`mute-music-ad-tall-ar.mp4`](mute-music-ad-tall-ar.mp4) |

They are made from these files:

| | |
|---|---|
| `index.html` | the scenes, the words on the screen in both languages (`data-ar`) and the app's window |
| `make.py` | makes the pages of the other three versions from it |
| `ad.js` | all movement, as a function of the time |
| `sound.py` | clicks, air, the night, and the narrator's lines in their places |
| `narration*.txt`, `assets/narration*.mp3` | what the narrator says |

To make it again you need Node.js 22.19 or newer, ffmpeg, and Python with numpy and
scipy. In this folder:

```bash
python3 sound.py && python3 sound.py ar && python3 make.py
DO_NOT_TRACK=1 npx hyperframes@0.10.85 render --quality delivery -o large.mp4
ffmpeg -i large.mp4 -c:v libx264 -preset veryslow -tune animation -crf 28 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart mute-music-ad.mp4
```

This makes the wide English one. For the others, add `-c wide-ar.html`, `-c tall.html` or
`-c tall-ar.html` to the second line.

Not everything here is under the licence of this repository:

* The narrator's voice was made with Higgs Audio by Boson AI, for non-commercial use
  only and with credit, which the last picture gives
* `assets/gsap.min.js` is [GSAP](https://gsap.com/standard-license)
* The fonts, Reem Kufi and IBM Plex Sans Arabic, are under the SIL Open Font License
