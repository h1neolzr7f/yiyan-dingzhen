"""Boundary-Aware Hanning Window 4K/8K Seamless Tiling (Exact Partition of Unity).

Inspired by Kandinsky ImageSR 2.0 (MIT) and formally verified in `lean/YiyanDingzhenInvariants.lean`
via the exact trigonometric identity `cos^2(theta) + sin^2(theta) = 1`:
  - Zero seam lines across interior tile overlaps
  - Exact unit weight (`1.0`) along all 4 image borders (no dark border vignetting!)
  - Compatible with ANY PyTorch SR model + optional GeoShield-Pro post-shield
"""
from __future__ import annotations

import math
from typing import Callable, List, Tuple

import torch

from .shield import PresetName, apply_geoshield_pro, exact_lean54_bw_chroma_lock


def _tile_starts(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    stride = tile - overlap
    if stride <= 0:
        raise ValueError(f"tile ({tile}) must be strictly larger than overlap ({overlap})")
    if 2 * overlap > tile:
        raise ValueError(f"2*overlap ({2 * overlap}) must be <= tile ({tile}) to guarantee no triple overlap")
    starts: List[int] = []
    pos = 0
    while pos + tile < length:
        starts.append(pos)
        pos += stride
    last = max(0, length - tile)
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _half_cos2_ramp(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Smooth rising `sin^2` ramp on [0, 1] such that `ramp[i] + ramp[n-1-i] == 1.0` exactly."""
    if n <= 0:
        return torch.empty(0, device=device, dtype=dtype)
    idx = torch.arange(n, device=device, dtype=dtype)
    theta = (idx + 0.5) / float(n) * (0.5 * math.pi)
    return torch.sin(theta).square()


def make_boundary_aware_hanning_1d(
    length: int,
    left_ov: int,
    right_ov: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """1D boundary-aware cos^2/sin^2 window: flat 1.0 on outer image borders, exact unity on overlaps."""
    w = torch.ones(length, device=device, dtype=dtype)
    if left_ov > 0:
        w[:left_ov] = _half_cos2_ramp(left_ov, device, dtype)
    if right_ov > 0:
        w[length - right_ov :] = 1.0 - _half_cos2_ramp(right_ov, device, dtype)
    return w


def make_boundary_aware_hanning_2d(
    tile_h: int,
    tile_w: int,
    top_ov: int,
    bottom_ov: int,
    left_ov: int,
    right_ov: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Separable 2D boundary-aware Hanning window `[1, 1, tile_h, tile_w]`."""
    wy = make_boundary_aware_hanning_1d(tile_h, top_ov, bottom_ov, device, dtype)
    wx = make_boundary_aware_hanning_1d(tile_w, left_ov, right_ov, device, dtype)
    return (wy[:, None] * wx[None, :]).view(1, 1, tile_h, tile_w)


@torch.no_grad()
def upscale_tiled_hanning(
    infer_fn: Callable[[torch.Tensor], torch.Tensor],
    lr_rgb: torch.Tensor,
    *,
    scale: int = 4,
    tile: int = 256,
    overlap: int = 32,
    apply_shield: bool = True,
    shield_preset: PresetName = "auto",
) -> torch.Tensor:
    """Seamlessly upscale arbitrarily large `[B, 3, H, W]` tensors (4K/8K) with low VRAM.

    Guarantees exact partition of unity across all overlapping tiles and zero-chroma invariance
    on B&W manga/documents via Lean Theorem #54.
    """
    if lr_rgb.ndim != 4 or lr_rgb.shape[1] != 3:
        raise ValueError(f"Expected [B, 3, H, W] tensor, got {tuple(lr_rgb.shape)}")
    b, _, h, w = lr_rgb.shape
    out_h, out_w = h * scale, w * scale
    device = lr_rgb.device

    if h <= tile and w <= tile:
        sr = infer_fn(lr_rgb).float().clamp(0.0, 1.0)
        if apply_shield:
            sr = apply_geoshield_pro(sr, lr_rgb, preset=shield_preset)
        return sr.to(lr_rgb.dtype)

    ys = _tile_starts(h, tile, overlap)
    xs = _tile_starts(w, tile, overlap)

    acc = torch.zeros((b, 3, out_h, out_w), device=device, dtype=torch.float32)
    wsum = torch.zeros((1, 1, out_h, out_w), device=device, dtype=torch.float32)

    for yi, y0 in enumerate(ys):
        y1 = min(h, y0 + tile)
        top_ov = (ys[yi - 1] + tile - y0) if yi > 0 else 0
        bot_ov = (y1 - ys[yi + 1]) if yi + 1 < len(ys) else 0
        for xi, x0 in enumerate(xs):
            x1 = min(w, x0 + tile)
            left_ov = (xs[xi - 1] + tile - x0) if xi > 0 else 0
            right_ov = (x1 - xs[xi + 1]) if xi + 1 < len(xs) else 0

            patch = lr_rgb[:, :, y0:y1, x0:x1]
            sr_patch = infer_fn(patch).float().clamp(0.0, 1.0)
            ph, pw = (y1 - y0) * scale, (x1 - x0) * scale
            if sr_patch.shape[-2:] != (ph, pw):
                sr_patch = torch.nn.functional.interpolate(
                    sr_patch, size=(ph, pw), mode="bicubic", align_corners=False
                ).clamp(0.0, 1.0)

            win = make_boundary_aware_hanning_2d(
                ph, pw,
                top_ov * scale, bot_ov * scale,
                left_ov * scale, right_ov * scale,
                device=device,
            )
            acc[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += sr_patch * win
            wsum[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += win

    out = (acc / wsum.clamp(min=1e-8)).clamp(0.0, 1.0)
    if apply_shield:
        out = apply_geoshield_pro(out, lr_rgb, preset=shield_preset)
    else:
        out = exact_lean54_bw_chroma_lock(lr_rgb, out)
    return out.to(lr_rgb.dtype)
