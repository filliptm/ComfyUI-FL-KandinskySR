import json
import logging
import math
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import comfy.model_management
import comfy.model_patcher
import comfy.sd
import comfy.utils
from comfy.ldm.modules import attention as comfy_attention

from .downloader import TRANSFORMER_SHARDS
from .transformer import KandinskySRTransformer


PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}
ATTENTION_MODES = ("auto", "sdpa", "sage")
# Calibrated one-step timesteps for creativity 0..8 (level 4 = upstream default: x2 0.15, x4 0.244).
# 9..11 go past the calibration: x2 uses the stronger baked timesteps, x4 keeps its 0.034 spacing
# beyond the top baked timestep, which then only lengthens the step (conditioning stays at 0.38).
CREATIVITY_TIMESTEPS = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30, 0.312, 0.346, 0.38),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38, 0.414, 0.448, 0.482),
}
VAE_SCALING = 0.3611  # upstream scales by scaling_factor only (no shift)
TILE = 1024  # baked output tile; 128x128 latents
FP32_KEYS = ("modulation.", "time_embed_table", "xattn_bias_table")
# Activation memory per tile in a batch (4096 tokens, 2560 dim), measured with headroom.
ACTIVATION_BYTES_PER_TILE = 768 * 1024 * 1024


def _attention_fn(mode):
    if mode == "sdpa":
        return comfy_attention.attention_pytorch
    if mode == "sage":
        if not comfy_attention.SAGE_ATTENTION_IS_AVAILABLE:
            logging.warning("Kandinsky SR: sageattention is not installed, using PyTorch SDPA.")
            return comfy_attention.attention_pytorch
        return comfy_attention.attention_sage
    return comfy_attention.optimized_attention


class KandinskySRModel:
    def __init__(self, patcher, vae, dtype):
        self.patcher = patcher
        self.vae = vae
        self.dtype = dtype


def load_kandinsky_sr(model_dir, precision="bf16", attention="auto", torch_compile=False):
    dtype = PRECISIONS[precision]
    config = json.loads((model_dir / "transformer" / "config.json").read_text())
    offload = comfy.model_management.unet_offload_device()

    state_dict = {}
    for shard in TRANSFORMER_SHARDS:
        state_dict.update(load_file(str(model_dir / "transformer" / shard)))
    for key, value in state_dict.items():
        keep_fp32 = any(part in key for part in FP32_KEYS)
        state_dict[key] = value.to(torch.float32 if keep_fp32 else dtype)

    with torch.device("meta"):
        transformer = KandinskySRTransformer(config, attention=_attention_fn(attention), dtype=dtype)
    transformer.load_state_dict(state_dict, strict=True, assign=True)
    transformer = transformer.to(offload).eval().requires_grad_(False)
    del state_dict
    if torch_compile:
        # Compile each block in place (keeps state-dict keys); tiles are a fixed 4096 tokens.
        for block in transformer.visual_transformer_blocks:
            block.compile()

    patcher = comfy.model_patcher.ModelPatcher(
        transformer,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=offload,
    )
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(model_dir / "vae" / "diffusion_pytorch_model.safetensors")))
    return KandinskySRModel(patcher, vae, dtype)


def _tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def _window(size, top, bottom, left, right, device):
    ramp = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(size, device=device) / size)
    wy, wx = ramp.clone(), ramp.clone()
    half = size // 2
    if top:
        wy[:half] = 1.0
    if bottom:
        wy[half:] = 1.0
    if left:
        wx[:half] = 1.0
    if right:
        wx[half:] = 1.0
    return wy[:, None] * wx[None, :]


def _autocast(device, dtype):
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def _sync_time(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def upscale_images(model, images, upscale_factor, creativity, overlap, tile_batch_size, boost):
    factor = int(upscale_factor)
    timestep = CREATIVITY_TIMESTEPS[factor][creativity]
    condition = min(timestep, max(model.patcher.model.baked_timesteps))
    step = timestep * boost
    lq_tile = TILE // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))

    batch, in_h, in_w = images.shape[:3]
    pad_h, pad_w = max(0, lq_tile - in_h), max(0, lq_tile - in_w)
    padded_h, padded_w = in_h + pad_h, in_w + pad_w
    tops = _tile_positions(padded_h, lq_tile, stride)
    lefts = _tile_positions(padded_w, lq_tile, stride)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]

    patcher, vae = model.patcher, model.vae
    device = patcher.load_device
    out = torch.empty(
        (batch, in_h * factor, in_w * factor, 3),
        dtype=comfy.model_management.intermediate_dtype(),
        device=comfy.model_management.intermediate_device(),
    )
    pbar = comfy.utils.ProgressBar(batch * len(cells))
    windows = {}

    for index in range(batch):
        image = images[index : index + 1, ..., :3].to(device=device, dtype=torch.float32).movedim(-1, 1)
        if pad_h or pad_w:
            image = F.pad(image, (0, pad_w, 0, pad_h), mode="replicate")
        acc = torch.zeros(1, 3, padded_h * factor, padded_w * factor, device=device)
        weight = torch.zeros(1, 1, padded_h * factor, padded_w * factor, device=device)

        chunks = [cells[i : i + tile_batch_size] for i in range(0, len(cells), tile_batch_size)]
        # Encode all tiles, then run the transformer, then decode, so small GPUs swap models
        # once per image instead of once per tile.
        timings = [time.perf_counter()]
        latents = []
        for chunk in chunks:
            tiles = torch.cat([
                F.interpolate(
                    image[:, :, tops[r] : tops[r] + lq_tile, lefts[c] : lefts[c] + lq_tile],
                    size=(TILE, TILE), mode="bicubic", align_corners=False,
                )
                for r, c in chunk
            ]).clamp_(0, 1)
            latents.append(vae.encode(tiles.movedim(1, -1)).to(device=device, dtype=torch.float32) * VAE_SCALING)
            comfy.model_management.throw_exception_if_processing_interrupted()

        comfy.model_management.load_models_gpu(
            [patcher], memory_required=ACTIVATION_BYTES_PER_TILE * tile_batch_size
        )
        timings.append(_sync_time(device))
        for i, lq in enumerate(latents):
            with torch.inference_mode(), _autocast(device, model.dtype):
                prediction = patcher.model(lq, condition).float()
            latents[i] = (lq - step * prediction) / VAE_SCALING
            pbar.update(len(chunks[i]))
            comfy.model_management.throw_exception_if_processing_interrupted()

        timings.append(_sync_time(device))
        for chunk, corrected in zip(chunks, latents):
            decoded = vae.decode(corrected).to(device=device, dtype=torch.float32).movedim(-1, 1)
            for i, (r, c) in enumerate(chunk):
                edges = (r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1)
                win = windows.get(edges)
                if win is None:
                    win = windows[edges] = _window(TILE, *edges, device=device)[None, None]
                y, x = tops[r] * factor, lefts[c] * factor
                acc[:, :, y : y + TILE, x : x + TILE] += decoded[i : i + 1] * win
                weight[:, :, y : y + TILE, x : x + TILE] += win
            comfy.model_management.throw_exception_if_processing_interrupted()

        timings.append(_sync_time(device))
        logging.info(
            "Kandinsky SR x%d %dx%d, %d tiles: encode %.2fs, transformer %.2fs, decode %.2fs",
            factor, in_w, in_h, len(cells), *(b - a for a, b in zip(timings, timings[1:])),
        )
        result = (acc / weight.clamp_min(1e-6))[:, :, : in_h * factor, : in_w * factor]
        out[index].copy_(result[0].movedim(0, -1).clamp_(0, 1))
    return out
