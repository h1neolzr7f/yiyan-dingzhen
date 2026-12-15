"""Lightweight CPU unit & invariant tests for 义眼盯真 (`yiyan-dingzhen`).

Runs cleanly under `python3 -B -O -W error -m pytest` in <3 seconds with ZERO heavyweight downloads.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from yiyan_dingzhen import (
    TextDetection,
    YiyanOmniDualSkip,
    ZeroInitLoRALinear,
    analyze_image_physics,
    apply_geoshield_pro,
    apply_ifcsr_slider,
    compute_psnr_halo_chroma,
    default_omni_checkpoint_path,
    default_omnilora_checkpoint_path,
    detect_text_multiscale_rapidocr,
    exact_lean54_bw_chroma_lock,
    generate_benchmark_cases,
    inject_vosr2_omnilora,
    load_vosr2_omnilora_weights,
    load_yiyan_omni_refiner,
    make_boundary_aware_hanning_1d,
    make_boundary_aware_hanning_2d,
    pil_to_tensor,
    refine_image_pair,
    rgb_to_ycocg,
    shield_image_pair,
    soft_reference_ocr_sharpen,
    tensor_to_pil,
    upscale_tiled_hanning,
    ycocg_to_rgb,
)
from yiyan_dingzhen.cli import main as cli_main
from yiyan_dingzhen.ocr_bench import levenshtein_distance
from comfyui_node.nodes import (
    NODE_CLASS_MAPPINGS,
    YiyanGeoShieldProNode,
    YiyanOmniDualSkipRefinerNode,
    YiyanPhysicsRouterNode,
    YiyanSoftRefOCRNode,
)


def test_ycocg_roundtrip_exact():
    rng = torch.Generator().manual_seed(42)
    x = torch.rand((2, 3, 32, 32), generator=rng)
    y, co, cg = rgb_to_ycocg(x)
    rec = ycocg_to_rgb(y, co, cg)
    assert torch.allclose(x, rec, atol=1e-6)


def test_lean54_exact_zero_chroma_on_bw_manga():
    # Monochrome LR + tinted (pink/yellow) SR output
    g = torch.linspace(0.0, 1.0, 32 * 32).view(1, 1, 32, 32)
    lr_bw = g.repeat(1, 3, 1, 1)
    sr_tinted = torch.nn.functional.interpolate(lr_bw, scale_factor=4, mode="bilinear", align_corners=False)
    sr_tinted[:, 0] = (sr_tinted[:, 0] + 0.12).clamp(0.0, 1.0)  # pink tint
    sr_tinted[:, 2] = (sr_tinted[:, 2] - 0.08).clamp(0.0, 1.0)

    locked = exact_lean54_bw_chroma_lock(lr_bw, sr_tinted)
    bw_err = float((locked.max(dim=1).values - locked.min(dim=1).values).max().item())
    assert bw_err == 0.0

    # Also verify full apply_geoshield_pro preserves exact 0.0 chroma across all presets
    for preset in ("auto", "text", "manga", "anime", "photo"):
        out = apply_geoshield_pro(sr_tinted, lr_bw, preset=preset)  # type: ignore[arg-type]
        err = float((out.max(dim=1).values - out.min(dim=1).values).max().item())
        assert err == 0.0, f"preset={preset} leaked chroma {err}"


def test_physics_router_distinguishes_bw_anime_and_noisy_photo():
    # 1. Pure B&W manga
    bw = torch.full((1, 3, 64, 64), 0.9)
    bw[:, :, 16:48, 20:22] = 0.0
    rep_bw = analyze_image_physics(bw)
    assert rep_bw.is_bw is True
    assert rep_bw.recommended_route == "manga_bw"
    assert rep_bw.recommended_preset == "manga"

    # 2. High-saturation flat cel anime
    anime = torch.zeros((1, 3, 64, 64))
    anime[:, 0, :, :32] = 0.95
    anime[:, 1, :, :32] = 0.20
    anime[:, 2, :, 32:] = 0.90
    anime[:, :, :, 31:33] = 0.0
    rep_ani = analyze_image_physics(anime)
    assert rep_ani.recommended_route == "anime"
    assert rep_ani.recommended_preset == "anime"

    # 3. High-ISO noisy photo -> avoids RealPLKSR B2 noise trap!
    gen = torch.Generator().manual_seed(7)
    noisy = (0.5 + 0.14 * torch.randn((1, 3, 64, 64), generator=gen)).clamp(0.0, 1.0)
    rep_noisy = analyze_image_physics(noisy)
    assert rep_noisy.recommended_route == "photo_heavy_esrgan"

    # 4. Explicit text override
    rep_txt = analyze_image_physics(anime, has_text=True)
    assert rep_txt.recommended_route == "text_vosr"


def test_asymmetric_dmp_suppresses_flat_halo_without_erasing_stroke():
    lr = torch.full((1, 3, 32, 32), 0.80)
    lr[:, :, 14:18, 8:24] = 0.10  # crisp dark bar
    sr = torch.nn.functional.interpolate(lr, scale_factor=4, mode="nearest")
    # Inject bright white halo overshoot (+0.18) in flat background far from bar
    sr[:, :, 4:16, 4:16] = 0.98
    shielded = apply_geoshield_pro(sr, lr, preset="text")
    # Flat halo overshoot must be clamped near 0.80 + 0.015 = 0.815
    assert float(shielded[:, :, 8, 8].mean().item()) <= 0.83
    # Dark bar interior stays dark (not grayed out!)
    assert float(shielded[:, :, 64, 64].mean().item()) <= 0.16


def test_ifcsr_slider_endpoints_and_bw_lock():
    lr_bw = torch.full((1, 3, 16, 16), 0.5)
    fid = torch.full((1, 3, 64, 64), 0.2)
    real = torch.full((1, 3, 64, 64), 0.8)
    real[:, 0] = 0.9  # tinted realism branch
    assert torch.allclose(apply_ifcsr_slider(fid, real, 0.0, lr_rgb=lr_bw), fid, atol=1e-6)
    mid = apply_ifcsr_slider(fid, real, 0.5, lr_rgb=lr_bw)
    assert float((mid.max(dim=1).values - mid.min(dim=1).values).max().item()) == 0.0


def test_hanning_tiling_exact_partition_of_unity():
    # 1D exact unity across overlapping windows
    w_left = make_boundary_aware_hanning_1d(64, left_ov=0, right_ov=16, device=torch.device("cpu"))
    w_right = make_boundary_aware_hanning_1d(64, left_ov=16, right_ov=0, device=torch.device("cpu"))
    assert torch.allclose(w_left[-16:] + w_right[:16], torch.ones(16), atol=1e-6)
    assert float(w_left[0].item()) == 1.0
    assert float(w_right[-1].item()) == 1.0

    # 2D tiled constant-image preservation & B&W zero chroma
    lr = torch.full((1, 3, 72, 80), 0.42)
    out = upscale_tiled_hanning(
        lambda p: torch.nn.functional.interpolate(p, scale_factor=4, mode="nearest"),
        lr,
        scale=4,
        tile=40,
        overlap=8,
        apply_shield=True,
        shield_preset="manga",
    )
    assert tuple(out.shape) == (1, 3, 288, 320)
    assert float((out - 0.42).abs().max().item()) < 1e-5
    assert float((out.max(dim=1).values - out.min(dim=1).values).max().item()) == 0.0


def test_soft_reference_ocr_sharpen_runs_and_preserves_shape(monkeypatch, tmp_path):
    import types
    import yiyan_dingzhen.soft_ref as sr_mod

    im = Image.new("RGB", (256, 96), (250, 250, 250))
    ImageDraw.Draw(im).text((16, 28), "HELLO 4K", fill=(20, 20, 20))
    dets = [TextDetection(box=(8, 16, 200, 72), text="HELLO 4K", confidence=0.95)]
    out_im, stats = soft_reference_ocr_sharpen(im, dets, min_conf=0.5, min_ncc=0.05)
    assert out_im.size == im.size
    assert stats["total_detections"] == 1
    with pytest.raises(ValueError):
        detect_text_multiscale_rapidocr(im, backend="invalid_ocr_backend")

    # Red-Team P0.1 + Live-Runtime Regression Guard:
    # Verify exact direct detector/recognizer swap with `keys_path` & contiguous BGR ndarray input!
    captured = {"init_kwargs": [], "det_cfgs": [], "rec_cfgs": [], "call_shapes": [], "call_is_bgr": []}

    class _FakeDet:
        def __init__(self, cfg=None):
            if cfg is not None:
                captured["det_cfgs"].append(cfg)

    class _FakeRec:
        def __init__(self, cfg=None):
            if cfg is not None:
                captured["rec_cfgs"].append(cfg)
                self.postprocess_op = types.SimpleNamespace(character=["a"] * 18385)
            else:
                self.postprocess_op = types.SimpleNamespace(character=["a"] * 6625)

    class _FakeRapidOCR:
        def __init__(self, **kwargs):
            captured["init_kwargs"].append(kwargs)
            self.text_detector = _FakeDet()
            self.text_recognizer = _FakeRec()

        def __call__(self, inp):
            assert isinstance(inp, np.ndarray) and inp.ndim == 3 and inp.shape[2] == 3
            captured["call_shapes"].append(inp.shape)
            # Check pixel (0,0) RGB=(10,20,30) became BGR=(30,20,10)!
            captured["call_is_bgr"].append(tuple(int(v) for v in inp[0, 0]))
            return [([[0, 0], [50, 0], [50, 20], [0, 20]], "OK", 0.99)], 0.01

    fake_cfg_dir = tmp_path / "fake_rapidocr"
    fake_cfg_dir.mkdir(parents=True, exist_ok=True)
    (fake_cfg_dir / "config.yaml").write_text("Det:\n  thresh: 0.3\nRec:\n  rec_batch_num: 6\n", encoding="utf-8")
    fake_rapid = types.SimpleNamespace(RapidOCR=_FakeRapidOCR, __file__=str(fake_cfg_dir / "__init__.py"))
    fake_hf = types.SimpleNamespace(
        hf_hub_download=lambda repo_id, filename, local_dir: str(Path(local_dir) / filename)
    )
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_rapid)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setattr(sr_mod, "_RAPIDOCR_SINGLETON", None)
    monkeypatch.setattr(sr_mod, "_PPOCRV5_SINGLETON", None)

    im_rgb = Image.new("RGB", (64, 32), (10, 20, 30))
    d_v4 = sr_mod.detect_text_rapidocr(im_rgb)
    d_v5 = sr_mod.detect_text_ppocrv5(im_rgb, cache_dir=str(tmp_path))
    assert len(d_v4) == 1 and len(d_v5) == 1
    assert captured["init_kwargs"] == [{"use_angle_cls": False}, {"use_angle_cls": False}]
    assert captured["det_cfgs"][0]["model_path"].endswith("PP-OCRv5_server_det_infer.onnx")
    assert captured["rec_cfgs"][0]["model_path"].endswith("PP-OCRv5_server_rec_infer.onnx")
    assert captured["rec_cfgs"][0]["keys_path"].endswith("ppocrv5_dict.txt")
    assert captured["call_is_bgr"] == [(30, 20, 10), (30, 20, 10)]


def test_omni_dualskip_v24_checkpoint_forward_tiled_and_bw_lock(tmp_path: Path):
    ckpt = default_omni_checkpoint_path()
    assert ckpt.is_file(), f"Missing bundled trained checkpoint at {ckpt}"
    model = load_yiyan_omni_refiner(ckpt, device="cpu")
    assert isinstance(model, YiyanOmniDualSkip)

    # Color image forward + seamless tiled inference
    gen = torch.Generator().manual_seed(123)
    lr_col = torch.rand((1, 3, 16, 16), generator=gen)
    sr_col = torch.nn.functional.interpolate(lr_col, scale_factor=4, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    out_direct = model(sr_col, lr_col)
    out_tiled = model.refine_tiled(sr_col, lr_col, tile_hr=48, overlap_hr=16)
    assert tuple(out_direct.shape) == (1, 3, 64, 64)
    assert tuple(out_tiled.shape) == (1, 3, 64, 64)
    assert torch.isfinite(out_direct).all() and torch.isfinite(out_tiled).all()

    # Exact Lean #54 B&W Chroma-Lock inside trained neural refiner!
    g = torch.linspace(0.1, 0.9, 16 * 16).view(1, 1, 16, 16)
    lr_bw = g.repeat(1, 3, 1, 1)
    sr_tinted = torch.nn.functional.interpolate(lr_bw, scale_factor=4, mode="bilinear", align_corners=False)
    sr_tinted[:, 0] = (sr_tinted[:, 0] + 0.10).clamp(0.0, 1.0)
    out_bw = model(sr_tinted, lr_bw)
    bw_err = float((out_bw.max(dim=1).values - out_bw.min(dim=1).values).max().item())
    assert bw_err == 0.0

    # High-level refine_image_pair + CLI `yiyan refine`
    lr_pil = tensor_to_pil(lr_bw)
    sr_pil = tensor_to_pil(sr_tinted)
    ref_pil, meta = refine_image_pair(sr_pil, lr_pil, refiner=model, device="cpu")
    assert ref_pil.size == (64, 64)
    assert "OmniDualSkip" in str(meta["refiner"])

    lr_p, sr_p, out_p = tmp_path / "lr_bw.png", tmp_path / "sr_bw.png", tmp_path / "refined.png"
    lr_pil.save(lr_p)
    sr_pil.save(sr_p)
    assert cli_main(["refine", str(sr_p), str(lr_p), "-o", str(out_p), "--device", "cpu"]) == 0
    assert out_p.is_file()


def test_vosr2_omnilora_zero_init_and_real_checkpoint_parity():
    # Lean Theorem 5.2: ZeroInitLoRALinear is exact base identity at init (B == 0)
    base = torch.nn.Linear(16, 24)
    x = torch.randn(2, 16)
    y_base = base(x)
    lora = ZeroInitLoRALinear(base, rank=8, alpha=8.0)
    assert torch.allclose(lora(x), y_base, atol=1e-7)

    # Verify injection + real trained 56MB checkpoint loading on a tiny mock LightningDiT block 0
    class _MockAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(1536, 4608)
            self.proj = torch.nn.Linear(1536, 1536)

    class _MockMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w12 = torch.nn.Linear(1536, 8192)
            self.w3 = torch.nn.Linear(4096, 1536)

    class _MockCross(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_linear = torch.nn.Linear(1536, 1536)
            self.v_linear = torch.nn.Linear(1536, 1536)
            self.proj = torch.nn.Linear(1536, 1536)

    class _MockBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _MockAttn()
            self.mlp = _MockMLP()
            self.cross_attn = _MockCross()

    class _MockDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_MockBlock()])

    mock_dit = _MockDiT()
    replaced = inject_vosr2_omnilora(mock_dit, rank=24, alpha=24.0)
    assert len(replaced) == 7

    ckpt = default_omnilora_checkpoint_path()
    if ckpt.is_file():
        # Must cleanly auto-adapt rank even when pre-injected with a different rank (e.g., 24 -> 32)
        n_loaded = load_vosr2_omnilora_weights(mock_dit, ckpt, lora_scale=1.0)
        assert n_loaded == 7
        # Non-zero trained LoRA B weights after loading!
        assert float(mock_dit.blocks[0].attn.qkv.lora_B.abs().max().item()) > 0.0


def test_comfyui_nodes_end_to_end():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "YiyanOmniDualSkipRefiner",
        "YiyanGeoShieldPro",
        "YiyanSoftRefOCR",
        "YiyanPhysicsRouter",
    }
    lr_comfy = torch.full((1, 16, 16, 3), 0.75)
    sr_comfy = torch.full((1, 64, 64, 3), 0.75)
    sr_comfy[..., 0] = 0.85  # pink tint

    (ref_img,) = YiyanOmniDualSkipRefinerNode().refine(sr_comfy, lr_comfy, tile_hr=64, overlap_hr=16)
    assert tuple(ref_img.shape) == (1, 64, 64, 3)
    assert float((ref_img.max(dim=-1).values - ref_img.min(dim=-1).values).max().item()) == 0.0

    route, preset, is_bw, noise, jpeg = YiyanPhysicsRouterNode().inspect(lr_comfy)
    assert is_bw is True
    assert route == "manga_bw"
    assert preset == "manga"

    out_img, used = YiyanGeoShieldProNode().apply(sr_comfy, lr_comfy, preset="auto")
    assert tuple(out_img.shape) == (1, 64, 64, 3)
    assert used == "manga"
    assert float((out_img.max(dim=-1).values - out_img.min(dim=-1).values).max().item()) == 0.0

    # SoftRef node gracefully handles blank image with 0 boxes
    out_sr, n_app = YiyanSoftRefOCRNode().sharpen(out_img, lr_comfy)
    assert tuple(out_sr.shape) == (1, 64, 64, 3)
    assert n_app >= 0


def test_cli_inspect_shield_and_bench(tmp_path: Path, capsys):
    lr_p = tmp_path / "lr.png"
    sr_p = tmp_path / "sr.png"
    out_p = tmp_path / "shielded.png"
    Image.new("RGB", (32, 32), (180, 180, 180)).save(lr_p)
    Image.new("RGB", (128, 128), (200, 175, 170)).save(sr_p)

    assert cli_main(["inspect", str(lr_p)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["is_bw"] is True

    assert cli_main(["shield", str(sr_p), str(lr_p), "-o", str(out_p), "--no-soft-ref"]) == 0
    assert out_p.is_file()
    arr = np.asarray(Image.open(out_p))
    assert int(arr.max(axis=-1).max() - arr.min(axis=-1).min()) <= 1

    bench_dir = tmp_path / "bench_out"
    assert cli_main(["bench", "--out", str(bench_dir)]) == 0
    bench_json = json.loads((bench_dir / "bench_sanity.json").read_text(encoding="utf-8"))
    assert bench_json["T2_Manga_Bubble_BW"]["bicubic_plus_geoshield"]["bw_chroma_err"] == 0.0
    assert levenshtein_distance("VOSR", "VOSR") == 0
    assert levenshtein_distance("4B", "48") == 1


def test_roi_partial_decode_zero_drift_and_pixel_hygiene():
    from yiyan_dingzhen.roi import (
        crop_inpaint_context,
        decode_vae_roi,
        measure_outside_drift,
        protect_outside_box,
        verify_split_pixel_hygiene,
    )

    # 1. Exact outside-box zero-drift compositing + context crop
    base = Image.new("RGB", (512, 512), (40, 80, 120))
    edited = Image.new("RGB", (512, 512), (200, 30, 30))
    box = (128, 160, 320, 288)
    comp = protect_outside_box(base, edited, box)
    drift = measure_outside_drift(base, comp, box)
    assert drift["outside_max_u8"] == 0
    assert drift["outside_mae_u8"] == 0.0
    ctx = crop_inpaint_context((4096, 4096), (1200, 1400, 1648, 1592), max_side=1024)
    assert ctx[2] - ctx[0] == 1024 and ctx[3] - ctx[1] == 1024

    # 2. Partial-tile ROI VAE decoding produces identical result inside `box` while skipping untouched tiles!
    lat = torch.randn((1, 4, 8, 8))  # 64x64 pixels with stride=8
    w_tile = torch.ones((1, 1, 32, 32))
    called_tiles = []

    def _dec(tile_lat: torch.Tensor) -> torch.Tensor:
        called_tiles.append(tuple(tile_lat.shape))
        return torch.nn.functional.interpolate(tile_lat[:, :3], scale_factor=8, mode="nearest")

    roi_out = decode_vae_roi(
        lat,
        (4, 4, 24, 24),
        tile_px=32,
        overlap_px=8,
        tile_stride=8,
        decode_tile_fn=_dec,
        gaussian_weights=w_tile,
        starts_y=(0, 3, 4),
        starts_x=(0, 3, 4),
    )
    assert roi_out.shape == (1, 3, 20, 20)
    # Only the top-left 32x32 tile covers [4:24, 4:24] -> skipped 8 of 9 tiles!
    assert len(called_tiles) == 1

    # 3. Pixel-SHA256 cross-split leak guard
    im1 = Image.new("RGB", (32, 32), (10, 20, 30))
    im2 = Image.new("RGB", (32, 32), (11, 20, 30))
    digest = verify_split_pixel_hygiene([
        {"split": "train", "group": "g1", "images": [im1]},
        {"split": "test", "group": "g2", "images": [im2]},
    ])
    assert len(digest) == 64
    with pytest.raises(ValueError, match="Cross-split leakage"):
        verify_split_pixel_hygiene([
            {"split": "train", "group": "g1", "images": [im1]},
            {"split": "test", "group": "g2", "images": [im1]},
        ])


def test_round7b_source_group_ids_and_audit_artifacts():
    bench_dir = ROOT / "benchmarks"
    round7b = json.loads((bench_dir / "round7b_6bucket_results.json").read_text(encoding="utf-8"))
    group_ids = json.loads((bench_dir / "round7b_source_group_ids.json").read_text(encoding="utf-8"))

    assert isinstance(group_ids, dict)
    assert len(group_ids) == 44
    unique_sources = set(group_ids.values())
    assert len(unique_sources) == 12

    # Every generation in round7b_6bucket_results.json must match the exact 44 slice -> 12 source mapping
    for gen_name, gen_data in round7b["generations"].items():
        observed = {}
        for bucket, items in gen_data["per_image"].items():
            for obs in items:
                sid = f"{bucket}-{obs['image']}"
                assert sid not in observed, f"duplicate slice {sid} in {gen_name}"
                observed[sid] = obs["image"]
        assert observed == group_ids, f"group_ids mismatch for {gen_name}"

    # Verify source_grouped_audit_v2.json scope boundaries & core counts
    audit = json.loads((bench_dir / "source_grouped_audit_v2.json").read_text(encoding="utf-8"))
    assert audit["verification_scope"] == "local_comparison"
    assert audit["eligible_for_certification"] is False
    fast_lpips = audit["round7b_source_grouped_audit"]["vs_RealESRGAN_x4"][
        "GeoFusion-v16.1-FastExit_vs_RealESRGAN_x4"
    ]["metrics"]["lpips"]
    assert fast_lpips["raw_n44_inflated"]["raw_n"] == 44
    assert fast_lpips["raw_n44_inflated"]["n"] == 44
    assert fast_lpips["source_grouped_n12"]["raw_n"] == 44
    assert fast_lpips["source_grouped_n12"]["n"] == 12

    v4_ocr_claims = audit["supported_project_and_claim_checks"]["claim_checks"][
        "yiyan_omni_v4_results.json"
    ]["ocr"]["Yiyan_OmniV4"]
    assert v4_ocr_claims["summary"]["counts"] == {"better": 3, "equal": 4, "worse": 3, "missing": 0}
    assert v4_ocr_claims["all-improve"]["exit_code"] == 2
    assert v4_ocr_claims["no-regression"]["exit_code"] == 2

    # Verify frozen external judge handoff schema & zero forged live keys
    handoff = json.loads(
        (bench_dir / "judge_handoff" / "plan_external_unseen.json").read_text(encoding="utf-8")
    )
    dev_sources = json.loads(
        (bench_dir / "judge_handoff" / "development_sources.json").read_text(encoding="utf-8")
    )
    assert handoff["verification_scope"] == "local_comparison"
    assert handoff["eligible_for_certification"] is False
    plan = handoff["plan"]
    assert set(plan.keys()) == {
        "campaign",
        "mode",
        "baseline",
        "primary",
        "min_effect",
        "min_groups",
        "metrics",
        "observer_key",
    }
    assert plan["mode"] == "external"
    assert plan["min_groups"] >= 12
    assert any("max_regression" in m for m in plan["metrics"].values())
    assert set(handoff["development_sources"]) == unique_sources
    assert set(dev_sources) == unique_sources
    assert len(dev_sources) == 12
    # Must NOT embed a forged 64-hex live Ed25519 key from the developer host
    obs_ed = plan["observer_key"]["ed25519"]
    assert not (len(obs_ed) == 64 and all(c in "0123456789abcdef" for c in obs_ed))
