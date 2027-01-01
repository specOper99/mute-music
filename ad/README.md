# The advertisement

A film of 44 seconds: someone wants to listen, every page brings its music along,
one switch takes it away. The music is only drawn. The sound has none: it is made of
noise (`sound.py`) and a narrator.

| | |
|---|---|
| `index.html` | the scenes, the words on the screen and the app's window |
| `ad.js` | all movement, as a function of the time |
| `sound.py` | clicks, air, the night, and the narrator's lines in their places |
| `narration.txt`, `assets/narration.mp3` | what the narrator says |

To make it again you need Node.js 22.19 or newer, ffmpeg, and Python with numpy and
scipy. In this folder:

```bash
python3 sound.py
DO_NOT_TRACK=1 npx hyperframes@0.10.85 render --quality delivery -o large.mp4
ffmpeg -i large.mp4 -c:v libx264 -crf 24 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart mute-music-ad.mp4
```

Not everything here is under the licence of this repository:

* The narrator's voice was made with Higgs Audio by Boson AI, for non-commercial use
  only and with credit, which the last picture gives
* `assets/gsap.min.js` is [GSAP](https://gsap.com/standard-license)
* The fonts, Reem Kufi and IBM Plex Sans Arabic, are under the SIL Open Font License
