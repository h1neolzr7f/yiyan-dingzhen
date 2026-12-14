"""Frozen one-step visual features. No VOSR imports on the CPU fixture path."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F

from ..vosr_omnilora import VOSR2OmniEngine

V4_SHA = "1cab7b35e23dd3fd59962dffb1866d27d2f34b87ef412d1cc587a88be7eabb4e"


@dataclass
class State:
    base: Tensor  # [1, C, H, W], normalized latent before the detail adapter
    hidden: Tensor  # [1, D, H/p, W/p], last frozen transformer block
    stats: tuple = ()


def tensor(img: Image.Image, device) -> Tensor:
    x = torch.from_numpy(np.array(img, dtype=np.float32)).to(device)
    return x.permute(2, 0, 1).unsqueeze(0) / 127.5 - 1


def images(x: Tensor) -> list[Image.Image]:
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite decoder output")
    a = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
    return [Image.fromarray(im) for im in a.cpu().numpy()]


class Toy:
    """Invertible stand-in for testing the intervention, not a generative prior."""

    name = "toy"
    channels = hidden = 12
    stride = 2
    device = torch.device("cpu")

    def encode(self, img):
        return F.pixel_unshuffle(tensor(img, self.device), 2)

    def prepare(self, draft, seed):
        z = self.encode(draft.resize((draft.width * 4, draft.height * 4), Image.Resampling.BICUBIC))
        return State(z, F.avg_pool2d(z, 2))

    def decode(self, z, state):
        return F.pixel_shuffle(z, 2)

    def decode_box(self, z, state, box):
        l, t, r, b = box
        return self.decode(z, state)[..., t:b, l:r]


@torch.no_grad()
def one_step(model, lq, noise, patch, starts_y, starts_x, weight, vision):
    """Same noise over the entire canvas. Blend velocities and patch features separately."""
    _, c, h, w = lq.shape
    tile = weight.shape[-1]
    if any(s % patch for s in (h, w, tile, *starts_y, *starts_x)):
        raise ValueError("tile origins and latent dimensions must align with patches")
    if tile == h == w:
        # Match upstream fast path to avoid a needless Gaussian divide.
        weight = torch.ones_like(weight)
    vel = torch.zeros_like(lq, dtype=torch.float32)
    norm = vel[:, :1].clone()
    features = torch.zeros(1, model.hidden_size, h // patch, w // patch, device=lq.device)
    fnorm = features[:, :1].clone()
    weight = weight[:, :1].float()
    fw = F.avg_pool2d(weight, patch)
    last = []
    hook = model.blocks[-1].register_forward_hook(lambda mod, args, output: last.append(output))
    try:
        for y in starts_y:
            for x in starts_x:
                sl = (..., slice(y, y + tile), slice(x, x + tile))
                ctx = (
                    ...,
                    slice(y // patch, (y + tile) // patch),
                    slice(x // patch, (x + tile) // patch),
                )
                inp = torch.cat((lq[sl], noise[sl]), 1)
                t = torch.ones(1, device=lq.device)
                u = model(inp, t, t * 0, vision(y, x, tile))
                if u.shape != (1, c, tile, tile) or len(last) != 1:
                    raise RuntimeError("unexpected VOSR block or velocity shape")
                tokens = (
                    last.pop()
                    .transpose(1, 2)
                    .reshape(1, model.hidden_size, tile // patch, tile // patch)
                )
                features[ctx] += tokens.float() * fw
                fnorm[ctx] += fw
                vel[sl] += u.float() * weight
                norm[sl] += weight
    finally:
        hook.remove()
    if (norm <= 0).any() or (fnorm <= 0).any():
        raise ValueError("incomplete tile coverage")
    return noise.float() - vel / norm, features / fnorm


class FrozenOmni:
    channels, stride = 16, 8

    @classmethod
    def load(cls, name: str, repo: Path, weights: Path | None):
        if name not in ("v4", "raw") or not repo:
            raise ValueError("provide --vosr and select v4 or raw")
        if name == "v4":
            if not weights or not weights.is_file():
                raise FileNotFoundError("pass --v4 with the v0.5.0 OmniV4 release adapter")
            if hashlib.sha256(weights.read_bytes()).hexdigest() != V4_SHA:
                raise ValueError("OmniV4 SHA-256 mismatch")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "VOSR experiment needs a BF16 CUDA GPU. Use --backend toy for CPU tests."
            )
        e = VOSR2OmniEngine(
            repo, omnilora_path=weights, lora_scale=float(name == "v4"), device="cuda"
        )
        e._ensure_loaded()
        return cls(name, e)

    def __init__(self, name, e):
        self.name = name
        self.engine, self.device = e, e.device
        for m in (e.model, e.vae, e.venc):
            m.requires_grad_(False).eval()
        self.hidden = e.model.hidden_size
        if e.args.ae_type != "qwen" or e.args.resolution != 512:
            raise ValueError("need VOSR2 512px Qwen-VAE checkpoint")
        e.args.posterior_mode = True
        e.args.vae_tile_size, e.args.vae_tile_overlap = 512, 128

    @torch.no_grad()
    def _encode(self, img):
        from tiled_vae import encode_dispatch

        e = self.engine
        if min(img.size) < 512 or any(n % 16 for n in img.size):
            raise ValueError("output dimensions must be >=512 and divisible by 16")
        x = tensor(img, self.device)
        z, mean, scale = encode_dispatch(e.vae, x, e.args, self.device)
        return x, z, (mean, scale)

    def encode(self, img):
        return self._encode(img)[1]

    @torch.no_grad()
    def prepare(self, draft, seed):
        from inference_vosr_onestep import get_venc_features
        from tiled_vae import _gaussian_weights, _make_tile_grid

        e = self.engine
        img = draft.resize((draft.width * 4, draft.height * 4), Image.Resampling.BICUBIC)
        x, z, stats = self._encode(img)
        g = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(z.shape, device=self.device, dtype=z.dtype, generator=g)

        def vision(y, col, side):
            crop = x[..., y * 8 : (y + side) * 8, col * 8 : (col + side) * 8]
            return get_venc_features(e.venc, crop, e.args)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            base, hidden = one_step(
                e.model,
                z,
                noise,
                e.args.patch_size,
                _make_tile_grid(z.shape[-2], 64, 16),
                _make_tile_grid(z.shape[-1], 64, 16),
                _gaussian_weights(64, 64, 1, self.device),
                vision,
            )
        return State(base, hidden, stats)

    @torch.no_grad()
    def decode(self, z, state):
        from tiled_vae import decode_dispatch

        e = self.engine
        # One item at a time. Decode memory is independent of the number of prompts.
        return torch.cat(
            [decode_dispatch(e.vae, item, e.args, *state.stats) for item in z.split(1)]
        )

    @torch.no_grad()
    def decode_box(self, z, state, box):
        """Evaluate only VAE tiles contributing to the selected area, with original weights."""
        from tiled_vae import _gaussian_weights, _make_tile_grid, decode_latent

        l, t, r, b = box
        e = self.engine
        tile = e.args.vae_tile_size
        side, overlap = tile // 8, e.args.vae_tile_overlap // 8
        if z.shape[-2:] == (side, side):
            return self.decode(z, state)[..., t:b, l:r]
        weight = _gaussian_weights(tile, tile, 1, self.device)
        out = z.new_zeros((len(z), 3, b - t, r - l))
        norm = torch.zeros_like(out[:, :1])
        for y in _make_tile_grid(z.shape[-2], side, overlap):
            for x in _make_tile_grid(z.shape[-1], side, overlap):
                top, left = max(t, y * 8), max(l, x * 8)
                bottom, right = min(b, y * 8 + tile), min(r, x * 8 + tile)
                if bottom <= top or right <= left:
                    continue
                src = (..., slice(top - y * 8, bottom - y * 8), slice(left - x * 8, right - x * 8))
                dest = (..., slice(top - t, bottom - t), slice(left - l, right - l))
                crop = z[..., y : y + side, x : x + side]
                pixels = decode_latent(e.vae, crop, e.args, *state.stats)
                out[dest] += pixels[src] * weight[src]
                norm[dest] += weight[src]
        if (norm <= 0).any():
            raise ValueError("incomplete VAE coverage")
        return (out / norm).clamp(-1, 1)


def draft_from_text(prompt, model, size, seed):
    """Load the frozen frontend only for drafting. Free it before loading Omni."""
    import gc

    from diffusers import ZImagePipeline

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("text-to-draft requires CUDA with bfloat16 support")
    pipe = ZImagePipeline.from_pretrained(model, torch_dtype=torch.bfloat16).to("cuda")
    result = pipe(
        prompt=prompt,
        height=size,
        width=size,
        num_inference_steps=9,
        guidance_scale=0.0,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    )
    draft = result.images[0].convert("RGB")
    del result, pipe
    gc.collect()
    torch.cuda.empty_cache()
    return draft
