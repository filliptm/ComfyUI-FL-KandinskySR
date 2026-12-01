"""Kandinsky ImageSR 2.0 baked transformer (Kandinsky 5 DiT with zero-text conditioning pre-baked).

Reimplemented from kandinskylab/kandinsky-image-sr (MIT) and the Diffusers Kandinsky 5 layers
(Apache-2.0) so the pack runs on ComfyUI's own torch/attention stack without Diffusers.
State-dict keys match the Hugging Face checkpoint.
"""

import math

import torch
import torch.nn as nn

import comfy.ops
from comfy.ldm.modules import attention as comfy_attention


ops = comfy.ops.disable_weight_init


def _freqs(dim, max_period=10000.0, device=None):
    return torch.exp(-math.log(max_period) * torch.arange(0, dim, dtype=torch.float32, device=device) / dim)


class Modulation(nn.Module):
    def __init__(self, time_dim, model_dim, num_params, dtype=None, device=None):
        super().__init__()
        self.activation = nn.SiLU()
        self.out_layer = ops.Linear(time_dim, num_params * model_dim, dtype=dtype, device=device)

    def forward(self, x):
        return self.out_layer(self.activation(x))


class SelfAttention(nn.Module):
    def __init__(self, channels, num_heads, head_dim, attention, dtype=None, device=None):
        super().__init__()
        self.num_heads = num_heads
        self.attention = attention
        inner = num_heads * head_dim
        self.to_query = ops.Linear(channels, inner, bias=True, dtype=dtype, device=device)
        self.to_key = ops.Linear(channels, inner, bias=True, dtype=dtype, device=device)
        self.to_value = ops.Linear(channels, inner, bias=True, dtype=dtype, device=device)
        self.query_norm = nn.RMSNorm(head_dim, dtype=dtype, device=device)
        self.key_norm = nn.RMSNorm(head_dim, dtype=dtype, device=device)
        self.out_layer = ops.Linear(inner, channels, bias=True, dtype=dtype, device=device)

    @staticmethod
    def _rotary(x, rope):
        x_ = x.reshape(*x.shape[:-1], -1, 1, 2).float()
        return (rope * x_).sum(dim=-1).reshape(*x.shape).to(torch.bfloat16).type_as(x)

    def forward(self, x, rope):
        shape = (*x.shape[:-1], self.num_heads, -1)
        q = self.to_query(x).reshape(shape)
        k = self.to_key(x).reshape(shape)
        v = self.to_value(x).reshape(shape)
        q = self.query_norm(q.float()).type_as(q)
        k = self.key_norm(k.float()).type_as(k)
        q = self._rotary(q, rope)
        k = self._rotary(k, rope)
        # [B, L, H, D] -> [B, H, L, D]; returns [B, L, H*D]
        out = self.attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.num_heads, skip_reshape=True
        )
        return self.out_layer(out)


class FeedForward(nn.Module):
    def __init__(self, dim, ff_dim, dtype=None, device=None):
        super().__init__()
        self.in_layer = ops.Linear(dim, ff_dim, bias=False, dtype=dtype, device=device)
        self.activation = nn.GELU()
        self.out_layer = ops.Linear(ff_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return self.out_layer(self.activation(self.in_layer(x)))


class BakedBlock(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, num_heads, head_dim, num_timesteps, baked_modulation, attention, dtype=None, device=None):
        super().__init__()
        # Newer checkpoints store the self-attention and feed-forward modulation per baked timestep.
        self.baked_modulation = baked_modulation
        if baked_modulation:
            self.register_buffer("visual_modulation_table", torch.empty(num_timesteps, 6 * model_dim, dtype=dtype, device=device))
        else:
            self.visual_modulation = Modulation(time_dim, model_dim, 9, dtype=torch.float32, device=device)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = SelfAttention(model_dim, num_heads, head_dim, attention, dtype=dtype, device=device)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = FeedForward(model_dim, ff_dim, dtype=dtype, device=device)
        self.register_buffer("xattn_bias_table", torch.zeros(num_timesteps, model_dim, dtype=torch.float32, device=device))

    def forward(self, x, time_embed, rope, t_index):
        if self.baked_modulation:
            attn_params, ff_params = torch.chunk(self.visual_modulation_table.index_select(0, t_index).unsqueeze(1), 2, dim=-1)
        else:
            attn_params, _, ff_params = torch.chunk(self.visual_modulation(time_embed).unsqueeze(1), 3, dim=-1)

        shift, scale, gate = torch.chunk(attn_params, 3, dim=-1)
        h = (self.self_attention_norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)
        h = self.self_attention(h, rope)
        x = (x.float() + gate.float() * h.float()).type_as(x)

        x = (x.float() + self.xattn_bias_table.index_select(0, t_index).unsqueeze(1)).type_as(x)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        h = (self.feed_forward_norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)
        h = self.feed_forward(h)
        return (x.float() + gate.float() * h.float()).type_as(x)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim, model_dim, patch_size, dtype=None, device=None):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = ops.Linear(math.prod(patch_size) * visual_dim, model_dim, dtype=dtype, device=device)

    def forward(self, x):
        b, d, h, w, c = x.shape
        pt, ph, pw = self.patch_size
        x = x.view(b, d // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
        return self.in_layer(x)


class OutLayer(nn.Module):
    def __init__(self, model_dim, time_dim, visual_dim, patch_size, dtype=None, device=None):
        super().__init__()
        self.patch_size = patch_size
        self.modulation = Modulation(time_dim, model_dim, 2, dtype=torch.float32, device=device)
        self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.out_layer = ops.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True, dtype=dtype, device=device)

    def forward(self, x, time_embed):
        shift, scale = torch.chunk(self.modulation(time_embed).unsqueeze(1), 2, dim=-1)
        x = (self.norm(x.float()) * (scale.float()[:, None, None] + 1.0) + shift.float()[:, None, None]).type_as(x)
        x = self.out_layer(x)
        b, d, h, w, _ = x.shape
        pt, ph, pw = self.patch_size
        return (
            x.view(b, d, h, w, -1, pt, ph, pw)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(1, 2)
            .flatten(2, 3)
            .flatten(3, 4)
        )


class KandinskySRTransformer(nn.Module):
    def __init__(self, config, attention=None, dtype=None, device=None):
        super().__init__()
        self.config = config
        self.dtype = dtype
        self.patch_size = tuple(config["patch_size"])
        self.axes_dims = tuple(config["axes_dims"])
        self.baked_timesteps = tuple(float(t) for t in config["baked_timesteps"])
        self.baked_latent_size = int(config["baked_latent_size"])
        model_dim, time_dim = config["model_dim"], config["time_dim"]
        head_dim = sum(self.axes_dims)
        # Pruned checkpoints keep fewer heads; the official config omits the count.
        num_heads = config.get("attention_heads", model_dim // head_dim)
        baked_modulation = config.get("baked_visual_modulation", False)
        attention = attention or comfy_attention.optimized_attention

        self.visual_embeddings = VisualEmbeddings(config["in_visual_dim"], model_dim, self.patch_size, dtype=dtype, device=device)
        self.visual_transformer_blocks = nn.ModuleList(
            BakedBlock(
                model_dim, time_dim, config["ff_dim"], num_heads, head_dim, len(self.baked_timesteps), baked_modulation, attention,
                dtype=dtype, device=device,
            )
            for _ in range(config["num_visual_blocks"])
        )
        self.out_layer = OutLayer(model_dim, time_dim, config["out_visual_dim"], self.patch_size, dtype=dtype, device=device)
        self.register_buffer("time_embed_table", torch.zeros(len(self.baked_timesteps), time_dim, dtype=torch.float32, device=device))
        self._rope_cache = {}

    def timestep_index(self, timestep):
        for index, value in enumerate(self.baked_timesteps):
            if abs(value - timestep) <= 1e-6:
                return index
        raise ValueError(f"timestep {timestep} is not baked; available: {list(self.baked_timesteps)}")

    def _rope(self, d, h, w, device):
        key = (d, h, w, device)
        rope = self._rope_cache.get(key)
        if rope is None:
            parts = []
            for size, dim, view in ((d, self.axes_dims[0], (d, 1, 1)), (h, self.axes_dims[1], (1, h, 1)), (w, self.axes_dims[2], (1, 1, w))):
                args = torch.outer(torch.arange(size, dtype=torch.float32, device=device), _freqs(dim // 2, device=device))
                parts.append(args.view(*view, -1).expand(d, h, w, -1))
            args = torch.cat(parts, dim=-1)
            cos, sin = torch.cos(args), torch.sin(args)
            rope = torch.stack([cos, -sin, sin, cos], dim=-1).view(*args.shape, 2, 2)
            # [1, L, 1, dims/2, 2, 2] broadcasts over batch and heads
            rope = rope.reshape(1, d * h * w, 1, *rope.shape[-3:])
            self._rope_cache = {key: rope}
        return rope

    def forward(self, latent, timestep):
        """latent: [B, 16, 128, 128] scaled FLUX latents; returns the flow prediction in the same layout."""
        b, _, h, w = latent.shape
        if (h, w) != (self.baked_latent_size, self.baked_latent_size):
            raise ValueError(f"expected {self.baked_latent_size}x{self.baked_latent_size} latents, got {h}x{w}")
        t_index = torch.full((b,), self.timestep_index(timestep), dtype=torch.long, device=latent.device)
        time_embed = self.time_embed_table.index_select(0, t_index)

        x = latent.permute(0, 2, 3, 1).unsqueeze(1).to(self.dtype)  # [B, 1, H, W, C]
        x = self.visual_embeddings(x)
        shape = x.shape[:-1]
        rope = self._rope(shape[1], shape[2], shape[3], x.device)
        x = x.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            x = block(x, time_embed, rope, t_index)
        x = x.reshape(*shape, x.shape[-1])
        out = self.out_layer(x, time_embed)
        return out.squeeze(1).permute(0, 3, 1, 2)
