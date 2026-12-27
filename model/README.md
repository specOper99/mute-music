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
offset.

**Licence: not clearly stated.** The download page names none. The UVR README
asks developers who use "UVR's code or models" to "honor the MIT license by
providing credit to UVR and its developers", but also says that the MIT licence
covers the code only and that each model has its own licence. Ask the authors
before you publish or sell a program that contains these files.

* Credit: Ultimate Vocal Remover by Anjok07 and aufr33
  (<https://github.com/Anjok07/ultimatevocalremovergui>), Kimberley Jensen, and
  KUIELab (Woosung Choi and others) for the network design
  (<https://github.com/kuielab/mdx-net>, MIT).

To rebuild (needs numpy and onnxruntime):

    python tools/export_voice.py Kim_Vocal_2.onnx model/voice.bin tests/data/voice.bin
    python tools/export_voice.py UVR_MDXNET_2_9682.onnx model/voice-small.bin tests/data/voice-small.bin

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
