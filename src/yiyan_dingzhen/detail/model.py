"""A localized residual to the frozen one-step velocity with shared-noise supervision."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .backend import State
from .data import Box, check_box

MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


MINILM_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


class Text:
    """Keep the multilingual encoder frozen on CPU. Byte features are for fixtures only."""

    def __init__(self, name: str):
        self.name = name
        self.revision = MINILM_REVISION if name == MINILM else None
        if name == "bytes":
            self.dim = 256
        else:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(name, revision=self.revision)
            self.encoder = (
                AutoModel.from_pretrained(name, revision=self.revision).eval().requires_grad_(False)
            )
            self.dim = self.encoder.config.hidden_size

    @torch.no_grad()
    def __call__(self, prompts, device):
        if not prompts or not all(p.strip() for p in prompts):
            raise ValueError("missing detail instruction")
        if self.name == "bytes":
            raw = [torch.tensor(list(p.encode("utf8"))) for p in prompts]
            valid = (
                torch.arange(max(map(len, raw)))[None, :]
                < torch.tensor(list(map(len, raw)))[:, None]
            )
            features = F.one_hot(nn.utils.rnn.pad_sequence(raw, batch_first=True), 256).float()
        else:
            tokens = self.tokenizer(
                list(prompts), padding=True, return_tensors="pt", truncation=False
            )
            if tokens.input_ids.shape[1] > 128:
                raise ValueError("detail prompt exceeds 128 tokens")
            valid = tokens.attention_mask.bool()
            features = self.encoder(**tokens).last_hidden_state
        if (
            len(prompts) == 2
            and torch.equal(features[0, valid[0]], features[1, valid[1]])
            and prompts[0] != prompts[1]
        ):
            raise ValueError("text encoder collapsed both instructions")
        return features.to(device), valid.to(device)


@dataclass
class Patch:
    # The local tensor includes only cells intersecting the output box.
    y: slice
    x: slice
    base: Tensor
    visual: Tensor
    pos: Tensor
    base_canvas: Tensor | None

    def crop(self, z):
        return z[..., self.y, self.x]

    def insert(self, z):
        if self.base_canvas is None:
            raise RuntimeError("training-only patch")
        result = self.base_canvas.expand(len(z), -1, -1, -1).clone()
        result[..., self.y, self.x] = z
        return result


def region(state: State, box: Box, stride: int) -> Patch:
    z, ctx = state.base, state.hidden
    h, w = z.shape[-2:]
    check_box(box, (w * stride, h * stride))
    l, t, r, b = box

    def axis(start, end):
        indices = torch.arange(start // stride, (end + stride - 1) // stride, device=z.device)
        p = indices.float() * stride
        left = p.clamp_min(start)
        right = (p + stride).clamp_max(end)
        coord = (right + left - 2 * start) / (end - start) - 1
        return indices, coord, (right - left) / stride

    xi, x, wx = axis(l, r)
    yi, y, wy = axis(t, b)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    area = wy[:, None] * wx[None, :]
    pos = torch.stack([xx, yy, xx**2, yy**2, xx * yy, area])[None]
    sx = slice(l // stride, (r + stride - 1) // stride)
    sy = slice(t // stride, (b + stride - 1) // stride)
    visual = ctx[:, :, (yi * ctx.shape[-2] // h)[:, None], (xi * ctx.shape[-1] // w)[None, :]]
    return Patch(sy, sx, z[..., sy, sx], visual, pos, z)


class DetailHead(nn.Module):
    """Learn z = (eps - u_omni) + delta. No backbone parameter is registered here."""

    def __init__(self, channels: int, hidden: int, text_dim: int, width: int = 96):
        super().__init__()
        if width < 8 or width % 4:
            raise ValueError("width must be a multiple of four >=8")
        self.visual = nn.Sequential(nn.GroupNorm(1, hidden), nn.Conv2d(hidden, width, 1))
        self.spatial = nn.Conv2d(channels + 6, width, 3, padding=1)
        self.query = nn.LayerNorm(width)
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0)
        self.out = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, channels, 1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, patch: Patch, features: Tensor, valid: Tensor):
        if not valid.any(1).all():
            raise ValueError("all tokens masked")
        x = self.spatial(torch.cat([patch.base, patch.pos], 1)) + self.visual(patch.visual)
        x = x.expand(len(features), -1, -1, -1)
        q = self.query(x.flatten(2).transpose(1, 2))
        kv = self.text(features)
        attn, _ = self.cross(q, kv, kv, key_padding_mask=~valid, need_weights=False)
        delta = self.out(x + attn.transpose(1, 2).reshape_as(x))
        return patch.base + delta * patch.pos[:, 5:6]


def paired_loss(pred: Tensor, target: Tensor, patch: Patch) -> Tensor:
    """Reconstruct both targets and the signed effect of changing only the text."""
    if target.shape != pred.shape or len(pred) != 2:
        raise ValueError("expected two aligned predictions and targets")

    def mean(error):
        weight = patch.pos[:, 5:6]
        return (error * weight).sum() / (weight.sum() * error.shape[0] * error.shape[1])

    err = F.smooth_l1_loss(pred, target, reduction="none", beta=0.1)
    diff = (pred[:1] - pred[1:]) - (target[:1] - target[1:])
    return mean(err) + 0.5 * mean(diff.abs())
