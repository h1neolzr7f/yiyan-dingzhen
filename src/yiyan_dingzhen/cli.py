"""Command-line interface for 义眼盯真 (`yiyan` / `dingzhen`).

Commands:
  - `yiyan refine <sr_img> <lr_img> -o`  : Trained 4.9MB FP16 Yiyan-OmniDualSkip v2.4 all-domain refiner
  - `yiyan shield <sr_img> <lr_img> -o`  : Zero-weight GeoShield-Pro + optional SoftRef on ANY SR output
  - `yiyan upscale <lr_img> -o <out>`    : End-to-end 4x unified all-domain upscaling (`--mode omni`)
  - `yiyan inspect <image>`              : <1 ms physics & degradation diagnosis
  - `yiyan bench --out <dir>`            : Deterministic Anti-Goodhart OCR + Halo + B&W Chroma check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image
import torch

from .engines import YiyanEngine, pil_to_tensor, refine_image_pair, shield_image_pair
from .ocr_bench import compute_psnr_halo_chroma, generate_benchmark_cases
from .shield import analyze_image_physics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="yiyan",
        description="义眼盯真 (Yiyan-Dingzhen): Unified All-Domain 4K Super-Resolution Engine & Anti-Martian Text Shield.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ref = sub.add_parser("refine", help="Apply trained 4.9MB Yiyan-OmniDualSkip v2.4 all-domain refiner to ANY SR output")
    p_ref.add_argument("sr_image", type=str, help="Path to existing upscaled SR image (SeedVR2 / VOSR2 / any SR)")
    p_ref.add_argument("lr_image", type=str, help="Path to original LR image")
    p_ref.add_argument("-o", "--output", type=str, required=True, help="Output image path")
    p_ref.add_argument("--ckpt", type=str, default=None, help="Optional path to custom OmniDualSkip .safetensors")
    p_ref.add_argument("--tile-hr", type=int, default=512, help="HR tile size for low-VRAM Hanning tiling")
    p_ref.add_argument("--overlap-hr", type=int, default=64, help="HR tile overlap pixels")
    p_ref.add_argument("--soft-ref", action="store_true", help="Also enable Bayesian SoftRef OCR sharpening")
    p_ref.add_argument("--alpha", type=float, default=1.0, help="IFCSR fidelity-realism slider in [0, 1]")
    p_ref.add_argument("--device", type=str, default=None)

    p_ins = sub.add_parser("inspect", help="Inspect image physics, noise/JPEG level, and recommended SR route")
    p_ins.add_argument("input", type=str, help="Path to LR input image")

    p_sh = sub.add_parser("shield", help="Apply zero-weight GeoShield-Pro + SoftRef to an existing SR output")
    p_sh.add_argument("sr_image", type=str, help="Path to existing upscaled SR image")
    p_sh.add_argument("lr_image", type=str, help="Path to original LR image")
    p_sh.add_argument("-o", "--output", type=str, required=True, help="Output image path")
    p_sh.add_argument("--preset", choices=["auto", "text", "anime", "photo", "manga"], default="auto")
    p_sh.add_argument("--no-soft-ref", action="store_true", help="Disable Bayesian SoftRef OCR sharpening")
    p_sh.add_argument("--alpha", type=float, default=1.0, help="IFCSR fidelity-realism slider in [0, 1]")
    p_sh.add_argument("--device", type=str, default=None)

    p_up = sub.add_parser("upscale", help="End-to-end 4x unified all-domain upscaling")
    p_up.add_argument("input", type=str, help="Path to LR input image")
    p_up.add_argument("-o", "--output", type=str, required=True, help="Output image path")
    p_up.add_argument("--mode", choices=["omni", "auto", "vosr2", "text", "anime", "photo", "manga", "custom"], default="omni")
    p_up.add_argument("--scale", type=int, default=4)
    p_up.add_argument("--tile", type=int, default=256)
    p_up.add_argument("--overlap", type=int, default=32)
    p_up.add_argument("--model", type=str, default=None, help="Custom .pth/.safetensors path when --mode custom")
    p_up.add_argument("--seedvr2-dir", type=str, default=None, help="Optional local clone of numz/ComfyUI-SeedVR2_VideoUpscaler")
    p_up.add_argument("--vosr-dir", type=str, default=None, help="Local clone of cswry/VOSR (Primary 1.4B Apache-2.0 Flagship)")
    p_up.add_argument("--omnilora", type=str, default=None, help="Optional path to yiyan_vosr2_omnilora_v2_r24_fp16.safetensors")
    p_up.add_argument("--lora-scale", type=float, default=1.0, help="OmniLoRA strength [0.0=base VOSR2, 1.0=full all-domain v2]")
    p_up.add_argument("--omni-ckpt", type=str, default=None, help="Optional custom OmniDualSkip v2.4 checkpoint")
    p_up.add_argument("--soft-ref", action="store_true", help="Enable Bayesian SoftRef OCR sharpening")
    p_up.add_argument("--alpha", type=float, default=1.0, help="IFCSR fidelity-realism slider in [0, 1]")
    p_up.add_argument("--device", type=str, default=None)

    p_bn = sub.add_parser("bench", help="Run deterministic Anti-Goodhart Halo + B&W Chroma sanity bench")
    p_bn.add_argument("--out", type=str, default=None, help="Optional directory to save generated cases & JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "refine":
        sr_im = Image.open(args.sr_image).convert("RGB")
        lr_im = Image.open(args.lr_image).convert("RGB")
        out_im, meta = refine_image_pair(
            sr_im,
            lr_im,
            checkpoint_path=args.ckpt,
            tile_hr=args.tile_hr,
            overlap_hr=args.overlap_hr,
            fidelity_alpha=args.alpha,
            enable_soft_ref=args.soft_ref,
            device=args.device,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_im.save(args.output)
        print(json.dumps({"output": args.output, **meta}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "inspect":
        im = Image.open(args.input).convert("RGB")
        rep = analyze_image_physics(pil_to_tensor(im, torch.device("cpu")))
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "shield":
        sr_im = Image.open(args.sr_image).convert("RGB")
        lr_im = Image.open(args.lr_image).convert("RGB")
        out_im, meta = shield_image_pair(
            sr_im,
            lr_im,
            preset=args.preset,
            enable_soft_ref=not args.no_soft_ref,
            fidelity_alpha=args.alpha,
            device=args.device,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_im.save(args.output)
        print(json.dumps({"output": args.output, **meta}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "upscale":
        lr_im = Image.open(args.input).convert("RGB")
        engine = YiyanEngine(
            device=args.device,
            seedvr2_repo_dir=Path(args.seedvr2_dir) if args.seedvr2_dir else None,
            vosr_repo_dir=Path(args.vosr_dir) if args.vosr_dir else None,
            omnilora_path=Path(args.omnilora) if args.omnilora else None,
            lora_scale=args.lora_scale,
            omni_ckpt_path=Path(args.omni_ckpt) if args.omni_ckpt else None,
        )
        out_im, meta = engine.upscale(
            lr_im,
            mode=args.mode,
            scale=args.scale,
            tile=args.tile,
            overlap=args.overlap,
            custom_model_path=args.model,
            enable_soft_ref=args.soft_ref,
            fidelity_alpha=args.alpha,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_im.save(args.output)
        print(json.dumps({"output": args.output, **meta}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "bench":
        cases = generate_benchmark_cases()
        report = {}
        dev = torch.device("cpu")
        for c in cases:
            cid = str(c["id"])
            bic = c["lr"].resize((512, 512), Image.Resampling.BICUBIC)
            sh_im, _ = shield_image_pair(bic, c["lr"], preset="auto", enable_soft_ref=False, device="cpu")
            psnr_b, halo_b, bw_b = compute_psnr_halo_chroma(pil_to_tensor(bic, dev), pil_to_tensor(c["gt"], dev))
            psnr_s, halo_s, bw_s = compute_psnr_halo_chroma(pil_to_tensor(sh_im, dev), pil_to_tensor(c["gt"], dev))
            report[cid] = {
                "bicubic": {"psnr_y": psnr_b, "halo_pct": halo_b, "bw_chroma_err": round(bw_b, 6)},
                "bicubic_plus_geoshield": {"psnr_y": psnr_s, "halo_pct": halo_s, "bw_chroma_err": round(bw_s, 6)},
            }
            if args.out:
                od = Path(args.out)
                od.mkdir(parents=True, exist_ok=True)
                c["gt"].save(od / f"{cid}_gt.png")
                c["lr"].save(od / f"{cid}_lr.png")
                sh_im.save(od / f"{cid}_shielded.png")
        if args.out:
            (Path(args.out) / "bench_sanity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
