"""义眼盯真 (Yiyan-Dingzhen): Formally Verified Multi-Domain 4K Super-Resolution & Anti-Martian Text Shield."""
from __future__ import annotations

from .engines import BACKBONE_REGISTRY, YiyanEngine, pil_to_tensor, shield_image_pair, tensor_to_pil
from .ocr_bench import compute_psnr_halo_chroma, evaluate_true_ocr_readability, generate_benchmark_cases
from .shield import (
    ImagePhysicsReport,
    analyze_image_physics,
    apply_geoshield_pro,
    apply_ifcsr_slider,
    exact_lean54_bw_chroma_lock,
    rgb_to_ycocg,
    ycocg_to_rgb,
)
from .soft_ref import (
    TextDetection,
    detect_text_multiscale_rapidocr,
    detect_text_rapidocr,
    soft_reference_ocr_sharpen,
)
from .tiling import (
    make_boundary_aware_hanning_1d,
    make_boundary_aware_hanning_2d,
    upscale_tiled_hanning,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BACKBONE_REGISTRY",
    "ImagePhysicsReport",
    "TextDetection",
    "YiyanEngine",
    "analyze_image_physics",
    "apply_geoshield_pro",
    "apply_ifcsr_slider",
    "compute_psnr_halo_chroma",
    "detect_text_multiscale_rapidocr",
    "detect_text_rapidocr",
    "evaluate_true_ocr_readability",
    "exact_lean54_bw_chroma_lock",
    "generate_benchmark_cases",
    "make_boundary_aware_hanning_1d",
    "make_boundary_aware_hanning_2d",
    "pil_to_tensor",
    "rgb_to_ycocg",
    "shield_image_pair",
    "soft_reference_ocr_sharpen",
    "tensor_to_pil",
    "upscale_tiled_hanning",
    "ycocg_to_rgb",
]
