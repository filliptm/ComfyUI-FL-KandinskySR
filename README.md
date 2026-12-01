# FL Kandinsky SR

One-step x2 and x4 image super-resolution for ComfyUI, powered by [Kandinsky ImageSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0). A single 4.5B Kandinsky 5 transformer serves both factors; its text tower and cross-attention are pre-baked into small per-timestep tables, so there is no prompt and no text encoder. Each 1024 px output tile is encoded with the FLUX VAE, corrected in one step and decoded.

[![Kandinsky Lab](https://img.shields.io/badge/Kandinsky%20Lab-GitHub-blue?style=for-the-badge&logo=github&logoColor=white)](https://github.com/kandinskylab/kandinsky-image-sr)
[![Weights](https://img.shields.io/badge/ImageSR%202.0-HuggingFace-yellow?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0)
[![Patreon](https://img.shields.io/badge/Patreon-Support%20Me-F96854?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/Machinedelusions)

![Kandinsky SR before and after](assets/kandinsky_sr.gif)

![FL Kandinsky SR node graph](assets/workflow.png)

## Features

- **x2 and x4 upscaling** - Any `IMAGE` in, any size; batches are upscaled image by image
- **Automatic model download** - The loader fetches the pinned checkpoint from Hugging Face on first run
- **Official or pruned model** - The official 4.5B transformer, or a community 2.7B prune that is lighter and faster
- **No extra dependencies** - The transformer is reimplemented on ComfyUI's own torch and attention; Diffusers is not needed
- **ComfyUI memory management** - The model loads and offloads through ComfyUI's model manager
- **Seamless tiling** - 1024 px output tiles blended with boundary-aware Hanning windows, as in the reference pipeline
- **Creativity control** - The model's nine calibrated strengths per factor, three stronger levels past them, and a `boost` for the correction step
- **Optional torch.compile** - About 30% faster transformer after a short one-time compile

## Nodes

| Node | Description |
|------|-------------|
| **FL Kandinsky SR Model Loader** | Downloads (if needed) and loads the transformer and FLUX VAE |
| **FL Kandinsky SR Upscale** | Upscales images x2 or x4 |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/filliptm/ComfyUI-FL-KandinskySR.git
cd ComfyUI-FL-KandinskySR
pip install -r requirements.txt
```

Or search for `ComfyUI-FL-KandinskySR` in ComfyUI Manager.

## Models

On first execution, **FL Kandinsky SR Model Loader** downloads [`kandinskylab/Kandinsky-ImageSR-2.0`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) into `ComfyUI/models/kandinsky_sr/Kandinsky-ImageSR-2.0`:

| Folder | Size |
|------|------|
| `transformer/` (3 shards) | 10.3 GB |
| `vae/` (FLUX.1-schnell VAE) | 168 MB |

Set `variant` to `Kandinsky-ImageSR-2.0-Prune-2.7B` for [lvladikov's pruned model](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B): every block keeps 12 of its 20 attention heads and half its feed-forward, then was distilled back from the official model. It downloads `kandinsky_imagesr_2.0_2.7B.safetensors` (4.3 GB) into `ComfyUI/models/kandinsky_sr/Kandinsky-ImageSR-2.0-Prune-2.7B` and uses the official `vae/` (only those 168 MB are fetched if the official model is missing).

Disable `download_if_missing` to require files you placed there yourself. The folder can also be set with a `kandinsky_sr:` entry in `extra_model_paths.yaml`.

## Quick Start

1. Load the example workflow [`examples/kandinsky_sr_upscale.json`](examples/kandinsky_sr_upscale.json).
2. Pick an image in **Load Image** and choose `upscale_factor` 4 or 2.
3. Queue.

## Settings

- `upscale_factor`: 4 or 2. The model was trained for both.
- `creativity` (0 to 11, default 4): one-step strength. 0 to 8 are the calibrated levels; lower stays closer to the input, higher invents more texture. 9 to 11 go past the calibration. At x2 they use the stronger strengths baked into the checkpoint (up to 0.38) and stay natural. At x4 nothing is baked above 0.38, so they lengthen the step instead and get progressively crunchier.
- `overlap` (default 0.25): tile overlap. More is smoother at the seams and slower.
- `tile_batch_size` (default 1): tiles processed together. The model is compute-bound, so larger batches only add VRAM.
- `boost` (0 to 2, default 1): scales the correction step. Below 1 blends back toward the input; above 1 pushes past the model's own estimate for more detail. Around 1.15 adds crispness, past about 1.3 it turns crunchy, and by 1.5 edges are outlined and embossed.
- `precision`: `bf16` matches the reference; `fp32` doubles memory.
- `attention`: `auto` follows ComfyUI's attention setting; `sdpa` and `sage` force one.
- `torch_compile`: needs Triton (`triton-windows` on Windows).
- `variant`: `Kandinsky-ImageSR-2.0` (official, 4.5B) or `Kandinsky-ImageSR-2.0-Prune-2.7B` (community prune, lighter and faster). See [Models](#models).

The model is deterministic: there is no noise, so there is no seed.

## Performance

Measured on an RTX PRO 6000 Blackwell Max-Q (bf16, `torch_compile` on, model loaded):

| Input | Output | Tiles | Time |
|---|---|---|---|
| 256x256 | x4, 1024x1024 | 1 | 0.6 s |
| 512x512 | x2, 1024x1024 | 1 | 0.7 s |
| 512x512 | x4, 2048x2048 | 9 | 4.6 s |
| 600x400 | x4, 2400x1600 | 6 | 3.4 s |
| 1024x1024 | x2, 2048x2048 | 9 | 4.9 s |
| 1024x1024 | x4, 4096x4096 | 25 | 10 s |
| 2048x2048 | x2, 4096x4096 | 25 | 12 s |

- About 0.2 s of transformer time per tile, plus 0.25 s of VAE encode and decode. Without `torch_compile` the transformer takes about 0.28 s per tile.
- Peak VRAM is about 13 GB at `tile_batch_size` 1 (9.8 GB of weights). Each extra tile in a batch adds about 2.5 GB.
- Prune-2.7B (same GPU, without `torch_compile`): 0.17 s of transformer time per tile instead of 0.27 s, 512x512 x4 in 3.6 s instead of 4.5 s, and 6.5 GB peak VRAM instead of 12 GB (4 GB of weights). Its output stays close to the official model's, a little softer at x4 on our tests.

## Requirements

- NVIDIA GPU with bf16 support (RTX 30 series or newer), 16 GB VRAM recommended
- Python 3.10+

## Credits

- [Kandinsky ImageSR 2.0](https://github.com/kandinskylab/kandinsky-image-sr) by Kandinsky Lab
- [Kandinsky-ImageSR-2.0-Prune-2.7B](https://huggingface.co/lvladikov/Kandinsky-ImageSR-2.0-Prune-2.7B) by Lachezar Vladikov
- The transformer in `modules/transformer.py` is reimplemented from the upstream code and the Diffusers Kandinsky 5 layers; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
- Demo images from the scikit-image sample data (public domain / CC0)

## License

MIT, matching the upstream Kandinsky ImageSR 2.0 code and weights. The bundled VAE is from FLUX.1-schnell (Apache-2.0).
