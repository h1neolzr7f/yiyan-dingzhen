"""Region-of-Interest (ROI) local decoding, zero-drift compositing, and pixel-hash split hygiene.

Selectively absorbed and refined from PR #1 (`codex/omni-v4-detail-generation`), keeping the
verified engineering primitives (partial-tile Gaussian-weighted VAE decoding, exact outside-box
zero-drift guard, and SHA-256 pixel split-leakage checker) without the 412K latent regression head.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

Box = Tuple[int, int, int, int]


def check_roi_box(box: Sequence[int], image_size: Tuple[int, int]) -> Box:
    """Validate `(left, top, right, bottom)` ROI coordinates strictly inside `image_size`."""
    if len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("ROI box requires 4 integer pixel coordinates (left, top, right, bottom)")
    left, top, right, bottom = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    width, height = int(image_size[0]), int(image_size[1])
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"ROI box {(left, top, right, bottom)} out of bounds for {image_size}")
    if (right - left) * (bottom - top) == width * height:
        raise ValueError("ROI box must leave outside background pixels; pass full-image decode otherwise")
    return left, top, right, bottom


def protect_outside_box(base: Image.Image, edited: Image.Image, box: Sequence[int]) -> Image.Image:
    """Hard-composite `edited` into `box` over `base` so outside pixels have exact zero drift."""
    if base.size != edited.size:
        raise ValueError(f"Size mismatch between base {base.size} and edited {edited.size}")
    left, top, right, bottom = check_roi_box(box, base.size)
    out = base.convert("RGB").copy()
    ed_rgb = edited.convert("RGB")
    out.paste(ed_rgb.crop((left, top, right, bottom)), (left, top))
    return out


def measure_outside_drift(base: Image.Image, candidate: Image.Image, box: Sequence[int]) -> Dict[str, float]:
    """Measure pixel MAE and max uint8 error strictly outside `box` (`0` after `protect_outside_box`)."""
    if base.size != candidate.size:
        raise ValueError(f"Size mismatch between base {base.size} and candidate {candidate.size}")
    left, top, right, bottom = check_roi_box(box, base.size)
    b_arr = np.asarray(base.convert("RGB"), dtype=np.int16)
    c_arr = np.asarray(candidate.convert("RGB"), dtype=np.int16)
    delta = np.abs(c_arr - b_arr)
    delta[top:bottom, left:right] = 0
    outside_px = base.width * base.height - (right - left) * (bottom - top)
    return {
        "outside_mae_u8": float(delta.sum()) / float(3 * max(1, outside_px)),
        "outside_max_u8": int(delta.max()),
    }


def crop_inpaint_context(image_size: Tuple[int, int], box: Sequence[int], max_side: int = 1024) -> Box:
    """Pick a `<= max_side` 16-aligned square context window centered around `box` for local inpainting."""
    w, h = int(image_size[0]), int(image_size[1])
    left, top, right, bottom = check_roi_box(box, (w, h))
    side = min(int(max_side), w, h)
    if max(right - left, bottom - top) > side or side % 16 != 0:
        raise ValueError(f"ROI {(left, top, right, bottom)} cannot fit inside 16-aligned square side={side}")
    x0 = min(max((left + right - side) // 2, 0), w - side)
    y0 = min(max((top + bottom - side) // 2, 0), h - side)
    return x0, y0, x0 + side, y0 + side


@torch.no_grad()
def decode_vae_roi(
    latents: torch.Tensor,
    box: Sequence[int],
    *,
    tile_px: int,
    overlap_px: int,
    tile_stride: int = 8,
    decode_tile_fn: Callable[[torch.Tensor], torch.Tensor],
    gaussian_weights: torch.Tensor,
    starts_y: Sequence[int],
    starts_x: Sequence[int],
) -> torch.Tensor:
    """Decode only the VAE tiles overlapping `box`, using exact Gaussian blending weights.

    Avoids decoding untouched tiles on 2K/4K canvases during interactive regional edits.
    """
    _, _, lat_h, lat_w = latents.shape
    img_w, img_h = lat_w * tile_stride, lat_h * tile_stride
    left, top, right, bottom = check_roi_box(box, (img_w, img_h))
    lat_side = tile_px // tile_stride

    out = latents.new_zeros((latents.shape[0], 3, bottom - top, right - left), dtype=torch.float32)
    norm = torch.zeros_like(out[:, :1])
    w_map = gaussian_weights.to(device=latents.device, dtype=torch.float32)

    for ly in starts_y:
        for lx in starts_x:
            py, px = ly * tile_stride, lx * tile_stride
            oy0, ox0 = max(top, py), max(left, px)
            oy1, ox1 = min(bottom, py + tile_px), min(right, px + tile_px)
            if oy1 <= oy0 or ox1 <= ox0:
                continue
            src = (slice(None), slice(None), slice(oy0 - py, oy1 - py), slice(ox0 - px, ox1 - px))
            dst = (slice(None), slice(None), slice(oy0 - top, oy1 - top), slice(ox0 - left, ox1 - left))
            tile_lat = latents[:, :, ly : ly + lat_side, lx : lx + lat_side]
            decoded = decode_tile_fn(tile_lat).float()
            out[dst] += decoded[src] * w_map[src]
            norm[dst] += w_map[src]

    if bool((norm <= 0).any().item()):
        raise ValueError(f"Incomplete tile coverage for ROI {(left, top, right, bottom)}")
    return out / norm


def image_pixel_sha256(img: Image.Image) -> str:
    """Content-addressable SHA-256 of decoded RGB pixels + dimensions (independent of file paths)."""
    rgb = img.convert("RGB")
    h = hashlib.sha256(str(rgb.size).encode("utf-8"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def verify_split_pixel_hygiene(records: Iterable[Mapping[str, object]]) -> str:
    """Assert zero cross-split group or decoded-pixel leakage; return combined manifest digest."""
    owners: Dict[str, str] = {}
    manifest_h = hashlib.sha256()
    count = 0
    for rec in records:
        split = str(rec["split"]).strip()
        group = str(rec["group"]).strip()
        if split not in ("train", "val", "test") or not group:
            raise ValueError(f"Invalid split={split!r} or empty group")
        keys = [f"group:{group}"]
        for im in rec.get("images", ()):  # type: ignore[arg-type]
            if not isinstance(im, Image.Image):
                raise TypeError("Expected PIL.Image entries in record['images']")
            keys.append(image_pixel_sha256(im))
        for key in keys:
            prev = owners.setdefault(key, split)
            if prev != split:
                raise ValueError(f"Cross-split leakage detected for {key!r}: {prev} vs {split}")
        manifest_h.update(f"{split}|{group}|{','.join(keys[1:])}\n".encode("utf-8"))
        count += 1
    if count == 0:
        raise ValueError("Empty dataset records")
    return manifest_h.hexdigest()
