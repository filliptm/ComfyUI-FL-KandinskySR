# Third-party notices

`modules/transformer.py` reimplements the Kandinsky ImageSR 2.0 baked transformer from
[kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr) (MIT, Copyright (c) 2026 kandinskylab)
and the Kandinsky 5 transformer layers from [Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0, Copyright 2025 The Kandinsky Team and The HuggingFace Team).
The tiling in `modules/sr.py` follows the upstream pipeline.

The model weights are downloaded from [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (MIT).
The pruned variant is downloaded from [lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) (MIT, Copyright (c) 2026 Lachezar Vladikov, derived from Kandinsky ImageSR 2.0).
The bundled VAE comes from `black-forest-labs/FLUX.1-schnell` (Apache-2.0). None of them is redistributed in this repository.
