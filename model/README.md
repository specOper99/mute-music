# The models

## Music

`music.bin` holds the weights of one of the three networks of **TIGER-DnR**
(the one that finds music), by Mohan Xu, Kai Li, Guo Chen and Xiaolin Hu,
Tsinghua University: <https://huggingface.co/JusperLee/TIGER-DnR>,
revision `b7a59560bbca10febbcd46fb01600f868e587f57`.

* Weights: Apache License 2.0, as stated on the model page (`LICENSE`).
  **Changed:** only the music network is kept, numbers are rounded to about 8
  bits and compressed, and the four attention heads are stored together.
* Network design and original code: MIT (`TIGER-CODE-LICENSE`).
* Paper: *TIGER: Time-frequency Interleaved Gain Extraction and Reconstruction
  for Efficient Speech Separation*, arXiv:2410.01469.

To rebuild `music.bin` and the test data (needs PyTorch and safetensors):

    python tools/export_weights.py model.safetensors model/music.bin --fixture tests/data/net.bin

## Voices

| File | Original | Known from |
|---|---|---|
| `voice.bin` | `Kim_Vocal_2.onnx`, by Kimberley Jensen | Ultimate Vocal Remover (UVR) |
| `voice-small.bin` | `UVR_MDXNET_2_9682.onnx` | Ultimate Vocal Remover (UVR) |

Both come from <https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models>.
SHA-256 of the originals:

* `ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b` Kim_Vocal_2.onnx
* `1deb7295acd3206bc9582a5d92f1b0a74bf3f41c7c1fb78a0ac0123cde4372db` UVR_MDXNET_2_9682.onnx

**Changed:** numbers are rounded to about 8 bits and compressed
(`tools/weights.py`), and each normalisation is merged into one scale and one
offset. The largest matrices, which mix all frequencies of the full picture, are
slimmed: many of their hidden units do nearly the same, so only those are kept
that explain the others best, and the numbers after them are fitted again (least
squares, on 40 to 48 pieces of sound at four volumes that are not used for measuring,
and on noise). Units before and after:

| | First block | Last block | Last but one |
|---|---|---|---|
| `voice.bin` | 384, 336 | 384, 144 | |
| `voice-small.bin` | 256, 224 | 256, 112 | |
| `sounds.bin` | 256, 144 | 256, 64 | 128, 96 |

On the 72 mixes of the main README that changed the music left by -0.09 ± 0.06 dB
and the clarity by -0.02 ± 0.08 dB, for 8 % less work.

**Licence: not clearly stated.** The download page names none. The UVR README
asks developers who use "UVR's code or models" to "honor the MIT license by
providing credit to UVR and its developers", but also says that the MIT licence
covers the code only and that each model has its own licence. Ask the authors
before you publish or sell a program that contains these files.

* Credit: Ultimate Vocal Remover by Anjok07 and aufr33
  (<https://github.com/Anjok07/ultimatevocalremovergui>), Kimberley Jensen, and
  KUIELab (Woosung Choi and others) for the network design
  (<https://github.com/kuielab/mdx-net>, MIT).

To make the files as they were before the slimming (needs numpy and onnxruntime):

    python tools/export_voice.py Kim_Vocal_2.onnx model/voice.bin tests/data/voice.bin
    python tools/export_voice.py UVR_MDXNET_2_9682.onnx model/voice-small.bin tests/data/voice-small.bin

## The strong voice model (not included)

`--strong` uses `MelBandRoformer.ckpt` by Kimberley Jensen, from
<https://huggingface.co/KimberleyJSN/melbandroformer>. Everyone who wants it
downloads it from there with `mute-music get strong` or in the app, which turns it
into `strong.bin`: the numbers are stored in half precision, and nothing else changes.
`tools/export_strong.py` makes the same file with PyTorch. SHA-256 of the only file
that is accepted:

* `87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e` MelBandRoformer.ckpt

Terms:

* Weights: MIT, as stated on the model page since April 2026 (revision
  `ac9b0614ab3cd7f77219e18ba494dfd93956c348`; before that it said GPL-3.0). The
  model is left out because of its size.
* Network design: *Mel-Band RoFormer for Music Source Separation*,
  arXiv:2310.01809, by Ju-Chiang Wang, Wei-Tsung Lu and Minz Won. The code here
  was written for this program.

## Every sound but music

`sounds.bin` is `UVR_MDXNET_2_9682.onnx` (see above) trained further for this
program: 28,800 steps on random mixes, to keep speech, singing and other sounds
and drop the music. Because it is made from that file, **the open question about
its licence applies here too.**

The mixes were made from:

* [Divide and Remaster v3](https://zenodo.org/records/12658755), CC BY-SA 4.0:
  speech, other sounds and music. Its "val" part was kept for measuring.
* [VocalSet](https://zenodo.org/records/1193957), CC BY 4.0: singing.
* 1,129 songs of the [Free Music Archive dataset](https://github.com/mdeff/fma),
  only ones marked CC BY, CC BY-SA, CC0 or public domain. A larger model
  (Mel-Band RoFormer by Kimberley Jensen) split them into voices and the rest.

`tests/data/sounds.bin` holds the reference output for the test, computed with
PyTorch.
