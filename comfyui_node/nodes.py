"""ComfyUI Custom Nodes for 义眼盯真 (Yiyan-Dingzhen) — Universal Anti-Halo / Anti-Martian SR Shield.

Drop this folder (or clone the repo) into `ComfyUI/custom_nodes/yiyan-dingzhen` and restart ComfyUI.
Works seamlessly after ANY upscaler node (VOSR 2.0, SeedVR2, RealESRGAN, Anime-6B, RealPLKSR, DAT, HAT).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import torch

# Allow direct ComfyUI custom_nodes drop-in even without pip install
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from yiyan_dingzhen.engines import pil_to_tensor, tensor_to_pil
from yiyan_dingzhen.shield import (
    analyze_image_physics,
    apply_geoshield_pro,
    apply_ifcsr_slider,
    exact_lean54_bw_chroma_lock,
)
from yiyan_dingzhen.soft_ref import detect_text_multiscale_rapidocr, soft_reference_ocr_sharpen


def _comfy_to_bchw(img: torch.Tensor) -> torch.Tensor:
    """Convert ComfyUI IMAGE [B, H, W, C] -> [B, C, H, W]."""
    return img.permute(0, 3, 1, 2).contiguous().float().clamp(0.0, 1.0)


def _bchw_to_comfy(img: torch.Tensor) -> torch.Tensor:
    """Convert [B, C, H, W] -> ComfyUI IMAGE [B, H, W, C]."""
    return img.permute(0, 2, 3, 1).contiguous().float().clamp(0.0, 1.0)


class YiyanGeoShieldProNode:
    """Universal zero-weight mathematical post-shield for ANY ComfyUI upscaler output."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sr_image": ("IMAGE",),
                "lr_image": ("IMAGE",),
                "preset": (["auto", "photo", "anime", "manga", "text"], {"default": "auto"}),
                "chroma_anchor": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05}),
                "stroke_boost": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 0.5, "step": 0.02}),
                "fidelity_alpha": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "preset_used")
    FUNCTION = "apply"
    CATEGORY = "Yiyan-Dingzhen (义眼盯真)"

    def apply(
        self,
        sr_image: torch.Tensor,
        lr_image: torch.Tensor,
        preset: str = "auto",
        chroma_anchor: float = -1.0,
        stroke_boost: float = -1.0,
        fidelity_alpha: float = 1.0,
    ) -> Tuple[torch.Tensor, str]:
        sr = _comfy_to_bchw(sr_image)
        lr = _comfy_to_bchw(lr_image)
        resolved = analyze_image_physics(lr[:1]).recommended_preset if preset == "auto" else preset
        c_str = None if chroma_anchor < 0.0 else float(chroma_anchor)
        s_boost = None if stroke_boost < 0.0 else float(stroke_boost)
        out = apply_geoshield_pro(sr, lr, preset=resolved, chroma_str=c_str, stroke_boost=s_boost)  # type: ignore[arg-type]
        if fidelity_alpha < 0.9999:
            bic = torch.nn.functional.interpolate(lr, size=sr.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            out = apply_ifcsr_slider(bic, out, alpha=fidelity_alpha, lr_rgb=lr)
        return (_bchw_to_comfy(out), str(resolved))


class YiyanSoftRefOCRNode:
    """Lean Theorem 3 Bayesian Gradient-Gated Soft-Reference OCR Sharpening (0% Typo Hallucination)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "lr_image": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "min_conf": ("FLOAT", {"default": 0.50, "min": 0.1, "max": 0.99, "step": 0.05}),
                "prefer_mono": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("image", "applied_boxes")
    FUNCTION = "sharpen"
    CATEGORY = "Yiyan-Dingzhen (义眼盯真)"

    def sharpen(
        self,
        image: torch.Tensor,
        lr_image: torch.Tensor,
        strength: float = 0.55,
        min_conf: float = 0.50,
        prefer_mono: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        sr_b = _comfy_to_bchw(image)
        lr_b = _comfy_to_bchw(lr_image)
        outs = []
        total_applied = 0
        for i in range(sr_b.shape[0]):
            pil_sr = tensor_to_pil(sr_b[i : i + 1])
            dets = detect_text_multiscale_rapidocr(pil_sr)
            if dets:
                pil_sr, st = soft_reference_ocr_sharpen(
                    pil_sr, dets, min_conf=min_conf, strength=strength, prefer_mono=prefer_mono
                )
                total_applied += int(st.get("applied", 0))
            t_out = pil_to_tensor(pil_sr, sr_b.device)
            t_out = exact_lean54_bw_chroma_lock(lr_b[i : i + 1], t_out)
            outs.append(t_out)
        return (_bchw_to_comfy(torch.cat(outs, dim=0)), total_applied)


class YiyanPhysicsRouterNode:
    """<1 ms Physics & Degradation Inspector for Automatic Photo/Anime/Manga/Text Branching."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"lr_image": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN", "FLOAT", "FLOAT")
    RETURN_NAMES = ("recommended_route", "recommended_preset", "is_bw", "noise_sigma", "jpeg_blockiness")
    FUNCTION = "inspect"
    CATEGORY = "Yiyan-Dingzhen (义眼盯真)"

    def inspect(self, lr_image: torch.Tensor):
        rep = analyze_image_physics(_comfy_to_bchw(lr_image[:1]))
        return (
            rep.recommended_route,
            rep.recommended_preset,
            rep.is_bw,
            float(rep.noise_sigma_mad),
            float(rep.jpeg_blockiness),
        )


NODE_CLASS_MAPPINGS = {
    "YiyanGeoShieldPro": YiyanGeoShieldProNode,
    "YiyanSoftRefOCR": YiyanSoftRefOCRNode,
    "YiyanPhysicsRouter": YiyanPhysicsRouterNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YiyanGeoShieldPro": "义眼盯真 · GeoShield-Pro (Anti-Halo & Zero-Chroma)",
    "YiyanSoftRefOCR": "义眼盯真 · SoftRef Bayesian OCR Sharpen",
    "YiyanPhysicsRouter": "义眼盯真 · Physics Domain Router",
}
