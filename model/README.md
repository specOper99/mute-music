# The model

`music.bin` holds the weights of one of the three networks of **TIGER-DnR**
(the one that finds music), by Mohan Xu, Kai Li, Guo Chen and Xiaolin Hu,
Tsinghua University: <https://huggingface.co/JusperLee/TIGER-DnR>,
revision `b7a59560bbca10febbcd46fb01600f868e587f57`.

* Weights: Apache License 2.0, as stated on the model page (`LICENSE`).
  **Changed:** only the music network is kept, numbers are stored in 16 instead
  of 32 bits, and the four attention heads are stored together.
* Network design and original code: MIT (`TIGER-CODE-LICENSE`).
* Paper: *TIGER: Time-frequency Interleaved Gain Extraction and Reconstruction
  for Efficient Speech Separation*, arXiv:2410.01469.

To rebuild `music.bin` and the test data (needs PyTorch and safetensors):

    python tools/export_weights.py model.safetensors model/music.bin --fixture tests/data/net.bin
