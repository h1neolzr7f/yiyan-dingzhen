"""义眼盯真 (Yiyan-Dingzhen): Unified All-Domain 4K Super-Resolution Engine & Anti-Martian Text Shield."""
from __future__ import annotations

from .engines import (
    BACKBONE_REGISTRY,
    YiyanEngine,
    pil_to_tensor,
    refine_image_pair,
    shield_image_pair,
    tensor_to_pil,
)
from .ocr_bench import compute_psnr_halo_chroma, evaluate_true_ocr_readability, generate_benchmark_cases
from .omni_refiner import (
    BSplineUEPFramelet2D,
    YiyanOmniDualSkip,
    default_omni_checkpoint_path,
    graph_laplacian_pnp_prox,
    graph_wavelet_precondition,
    load_yiyan_omni_refiner,
    recursive_frb_shock_step,
)
from .roi import (
    check_roi_box,
    crop_inpaint_context,
    decode_vae_roi,
    image_pixel_sha256,
    measure_outside_drift,
    protect_outside_box,
    verify_split_pixel_hygiene,
)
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
    detect_text_ppocrv5,
    detect_text_rapidocr,
    soft_reference_ocr_sharpen,
)
from .tiling import (
    make_boundary_aware_hanning_1d,
    make_boundary_aware_hanning_2d,
    upscale_tiled_hanning,
)

from .vosr_omnilora import (
    OMNILORA_TARGET_SUFFIXES,
    VOSR2OmniEngine,
    ZeroInitLoRALinear,
    default_omnilora_checkpoint_path,
    inject_vosr2_omnilora,
    load_vosr2_omnilora_weights,
)

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "BACKBONE_REGISTRY",
    "BSplineUEPFramelet2D",
    "ImagePhysicsReport",
    "TextDetection",
    "OMNILORA_TARGET_SUFFIXES",
    "VOSR2OmniEngine",
    "ZeroInitLoRALinear",
    "default_omnilora_checkpoint_path",
    "inject_vosr2_omnilora",
    "load_vosr2_omnilora_weights",
    "YiyanEngine",
    "YiyanOmniDualSkip",
    "analyze_image_physics",
    "apply_geoshield_pro",
    "apply_ifcsr_slider",
    "check_roi_box",
    "compute_psnr_halo_chroma",
    "crop_inpaint_context",
    "decode_vae_roi",
    "default_omni_checkpoint_path",
    "image_pixel_sha256",
    "measure_outside_drift",
    "protect_outside_box",
    "verify_split_pixel_hygiene",
    "detect_text_multiscale_rapidocr",
    "detect_text_ppocrv5",
    "detect_text_rapidocr",
    "evaluate_true_ocr_readability",
    "exact_lean54_bw_chroma_lock",
    "generate_benchmark_cases",
    "graph_laplacian_pnp_prox",
    "graph_wavelet_precondition",
    "load_yiyan_omni_refiner",
    "make_boundary_aware_hanning_1d",
    "make_boundary_aware_hanning_2d",
    "pil_to_tensor",
    "recursive_frb_shock_step",
    "refine_image_pair",
    "rgb_to_ycocg",
    "shield_image_pair",
    "soft_reference_ocr_sharpen",
    "tensor_to_pil",
    "upscale_tiled_hanning",
    "ycocg_to_rgb",
]
