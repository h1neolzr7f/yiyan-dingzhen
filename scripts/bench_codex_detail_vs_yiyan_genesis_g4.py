"""
Fair 3-Arena Real-GPU Head-to-Head Showdown on NVIDIA RTX PRO 6000 Blackwell 96GB:
  Codex PR #1 (`yiyan-detail`: Frozen VOSR2+OmniV4 + 412K DetailHead + MiniLM-L12)
    vs
  Yiyan-Genesis v1.0-DPO (`Z-Image-Turbo 6B` + Real-Manifold DPO + ZImageInpaint + Yiyan-OmniV4 4K)

Runs CODEX'S EXACT `src/yiyan_dingzhen/detail/` code and `scripts/detail_inpaint.py` on REAL
`VOSR2 + OmniV4` weights (SHA verified) with ZERO mocks, ZERO synthetic toy backends:
  - Arena 1 (Regional Color/Material Style Swaps on Real 1024x1024 Photos — Codex's Home Turf!)
  - Arena 2 (Regional Chinese/English Typography Edits on Real 1024x1024 Photos — Generative Hard Test!)
  - Arena 3 (True Full-Frame 1024px -> 4096x4096 Native 4K Timing & Memory Audit!)
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
for _p in ("/content", "/content/pr1_src", "/content/VOSR", "/content/PaddleOCR2Pytorch", "/content/geoseed", "/content/geovec_repo/src", "/content/geovec_repo/benchmarks"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from yiyan_dingzhen.detail.backend import FrozenOmni, images
from yiyan_dingzhen.detail.data import read_pairs, rgb
from yiyan_dingzhen.detail.evaluate import evaluate
from yiyan_dingzhen.detail.experiment import load_adapter, train, write_json
from yiyan_dingzhen.detail.model import MINILM, region
from train_eval_vosr2_omnilora_v4_l4 import VerifiedDualOCREvaluator
from train_eval_yiyan_genesis_v10_dpo_g4 import score_image_strict_penalized, inject_zimage_dpo_lora, set_lora_scale
from safetensors.torch import load_file


def _find_font(size: int) -> ImageFont.FreeTypeFont:
    for p in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load_real_1024_backgrounds(n_needed: int) -> List[Image.Image]:
    """Load real Kodak & Anime 1024x1024 images already cached on Blackwell."""
    from bench_v4_true512_validation import prep_sq_pil
    from train_and_eval_v42_blackwell import build_massive_domains

    domains = build_massive_domains(Path("/content/vosr_omnilora_work/cache"), Path("/content/geovec_repo/ai_gijinka_hub.json"))
    pool = [im for _, im in domains["C1_ood_kodak_N24"]] + [im for _, im in domains["A_unseen_anime_N100"][:60]]
    out = []
    for i in range(n_needed):
        sq = prep_sq_pil(pool[i % len(pool)]).resize((1024, 1024), Image.Resampling.LANCZOS)
        out.append(sq)
    return out


def _draw_styled_panel(base_im: Image.Image, box: Tuple[int, int, int, int], bg: Tuple[int, int, int], border: Tuple[int, int, int], pattern: str) -> Image.Image:
    im = base_im.copy()
    dr = ImageDraw.Draw(im)
    l, t, r, b = box
    dr.rectangle([l, t, r - 1, b - 1], fill=bg, outline=border, width=6)
    cx, cy = (l + r) // 2, (t + b) // 2
    rad = min(r - l, b - t) // 3
    if pattern == "circle":
        dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=border)
    elif pattern == "stripes":
        for y in range(t + 16, b - 12, 24):
            dr.rectangle([l + 16, y, r - 16, min(b - 12, y + 10)], fill=border)
    elif pattern == "diamond":
        dr.polygon([(cx, cy - rad), (cx + rad, cy), (cx, cy + rad), (cx - rad, cy)], fill=border)
    else:
        dr.rectangle([l + 24, t + 24, r - 24, b - 24], outline=border, width=10)
    return im


def _draw_sign_panel(base_im: Image.Image, box: Tuple[int, int, int, int], bg: Tuple[int, int, int], fg: Tuple[int, int, int], text: str) -> Image.Image:
    im = base_im.copy()
    dr = ImageDraw.Draw(im)
    l, t, r, b = box
    dr.rectangle([l, t, r - 1, b - 1], fill=bg, outline=fg, width=5)
    fnt = _find_font(44)
    bb = dr.textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    while tw > (r - l - 28) and fnt.size > 18:
        fnt = _find_font(max(18, int(fnt.size * 0.85)))
        bb = dr.textbbox((0, 0), text, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
    dr.text((l + (r - l - tw) // 2, t + (b - t - th) // 2 - 4), text, fill=fg, font=fnt)
    return im


def build_arena1_color_material_dataset(out_dir: Path, bgs: List[Image.Image]) -> Path:
    """Arena 1: Regional Color/Material Swaps on Real 1024x1024 Photos (24 train / 4 val / 8 test)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = [
        ("crimson red signboard with white horizontal stripes", (185, 32, 36), (248, 248, 248), "stripes"),
        ("royal blue signboard with golden yellow circle", (24, 62, 168), (246, 206, 54), "circle"),
        ("emerald green banner with ivory diamond emblem", (22, 134, 78), (248, 244, 224), "diamond"),
        ("warm amber gold plaque with charcoal frame", (222, 152, 34), (28, 30, 36), "frame"),
    ]
    splits = [("train", 24), ("val", 4), ("test", 8)]
    rng = np.random.default_rng(202612141)
    records = []
    bg_i = 0
    for sp, count in splits:
        for k in range(count):
            pid = f"a1_{sp}_{k:02d}"
            base = bgs[bg_i]; bg_i += 1
            # Neutral mid-gray placeholder inside box in the 256px draft (so neither A nor B leaks into draft!)
            x0 = int(rng.choice([128, 256, 384, 512]))
            y0 = int(rng.choice([128, 256, 384, 512]))
            box = [x0, y0, x0 + 384, y0 + 256]
            draft_hr = base.copy()
            ImageDraw.Draw(draft_hr).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(128, 128, 128), outline=(110, 110, 110), width=4)
            draft_lr = draft_hr.resize((256, 256), Image.Resampling.BICUBIC)
            i_a = (k * 2) % len(styles)
            i_b = (i_a + 1 + (k % 2)) % len(styles)
            pa, bga, bda, pata = styles[i_a]
            pb, bgb, bdb, patb = styles[i_b]
            ta = _draw_styled_panel(base, tuple(box), bga, bda, pata)
            tb = _draw_styled_panel(base, tuple(box), bgb, bdb, patb)
            draft_lr.save(out_dir / f"{pid}_draft.png")
            ta.save(out_dir / f"{pid}_a.png")
            tb.save(out_dir / f"{pid}_b.png")
            records.append(json.dumps({
                "id": pid, "group": f"grp_{pid}", "split": sp, "source": "synthetic",
                "draft": f"{pid}_draft.png", "target_a": f"{pid}_a.png", "target_b": f"{pid}_b.png",
                "text_a": pa, "text_b": pb, "box": box,
            }, ensure_ascii=False))
    manifest = out_dir / "pairs.jsonl"
    manifest.write_text("\n".join(records) + "\n", encoding="utf8")
    read_pairs(manifest)  # Strict Codex manifest & pixel-hash validation!
    return manifest


def build_arena2_typography_dataset(out_dir: Path, bgs: List[Image.Image]) -> Tuple[Path, Dict[str, Tuple[str, str]]]:
    """Arena 2: Regional Chinese & English Signboard Typography Edits on Real 1024x1024 Photos (24 train / 4 val / 8 test)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Strictly disjoint phrases for train vs val vs test!
    train_pairs = [
        ("蓝底白字写着 '浦东机场'", "浦东机场", (20, 66, 148), (248, 250, 255), "红底白字写着 '西湖景区'", "西湖景区", (175, 34, 38), (255, 250, 245)),
        ("黑底金字写着 '百年老店'", "百年老店", (22, 24, 30), (242, 200, 74), "白底黑字写着 '清茶雅座'", "清茶雅座", (246, 246, 242), (18, 20, 24)),
        ("深绿底白字写着 '植物温室'", "植物温室", (22, 102, 58), (248, 252, 248), "蓝底黄字写着 '地铁二号'", "地铁二号", (24, 52, 128), (252, 214, 68)),
        ("Blue sign with crisp white text 'GATE 08'", "GATE 08", (22, 62, 142), (248, 250, 255), "Red sign with crisp white text 'EXIT 12'", "EXIT 12", (180, 32, 36), (255, 250, 248)),
        ("Dark sign with white text 'OPEN 24H'", "OPEN 24H", (24, 28, 36), (246, 248, 252), "White sign with black text 'CAFE 09'", "CAFE 09", (248, 248, 244), (18, 22, 26)),
        ("红底黄字写着 '古籍特展'", "古籍特展", (156, 28, 32), (250, 212, 82), "蓝底白字写着 '科学展厅'", "科学展厅", (26, 72, 144), (248, 250, 255)),
    ]
    val_pairs = [
        ("蓝底白字写着 '杭州东站'", "杭州东站", (20, 66, 148), (248, 250, 255), "红底白字写着 '中山公园'", "中山公园", (175, 34, 38), (255, 250, 245)),
        ("黑底金字写着 '精雕細琢'", "精雕細琢", (22, 24, 30), (242, 200, 74), "白底黑字写着 '書院藏閣'", "書院藏閣", (246, 246, 242), (18, 20, 24)),
        ("Blue sign with white text 'HALL 03'", "HALL 03", (22, 62, 142), (248, 250, 255), "Green sign with white text 'PARK 05'", "PARK 05", (24, 112, 62), (248, 252, 248)),
        ("Dark sign with white text 'LINE 04'", "LINE 04", (24, 28, 36), (246, 248, 252), "Red sign with white text 'STOP 99'", "STOP 99", (180, 32, 36), (255, 250, 248)),
    ]
    test_pairs = [
        ("蓝底白字写着 '南京南站'", "南京南站", (20, 66, 148), (248, 250, 255), "红底白字写着 '上海虹桥'", "上海虹桥", (175, 34, 38), (255, 250, 245)),
        ("黑底金字写着 '義眼盯真'", "義眼盯真", (22, 24, 30), (242, 200, 74), "白底黑字写着 '開源視覺'", "開源視覺", (246, 246, 242), (18, 20, 24)),
        ("深绿底白字写着 '繁榮昌盛'", "繁榮昌盛", (22, 102, 58), (248, 252, 248), "蓝底黄字写着 '麒麟巍峨'", "麒麟巍峨", (24, 52, 128), (252, 214, 68)),
        ("红底白字写着 '超分引擎'", "超分引擎", (175, 34, 38), (255, 250, 245), "黑底白字写着 '零火星文'", "零火星文", (22, 24, 30), (248, 250, 255)),
        ("Blue sign with crisp white text 'GATE 24B'", "GATE 24B", (22, 62, 142), (248, 250, 255), "Red sign with crisp white text 'EXIT 09C'", "EXIT 09C", (180, 32, 36), (255, 250, 248)),
        ("Dark sign with crisp white text 'PASS 4K'", "PASS 4K", (24, 28, 36), (246, 248, 252), "White sign with crisp black text 'ZERO 00'", "ZERO 00", (248, 248, 244), (18, 22, 26)),
        ("白底黑字写着 '深度學習'", "深度學習", (248, 248, 244), (18, 20, 24), "蓝底白字写着 '幾何視覺'", "幾何視覺", (22, 62, 142), (248, 250, 255)),
        ("Green sign with crisp white text 'SYNC 88'", "SYNC 88", (22, 108, 62), (248, 252, 248), "Dark sign with gold text 'TEST 77'", "TEST 77", (24, 28, 36), (246, 206, 62)),
    ]

    rng = np.random.default_rng(202612142)
    records = []
    ocr_targets: Dict[str, Tuple[str, str]] = {}
    bg_i = 40
    spec_splits = [("train", 24, train_pairs), ("val", 4, val_pairs), ("test", 8, test_pairs)]
    for sp, count, pool in spec_splits:
        for k in range(count):
            pid = f"a2_{sp}_{k:02d}"
            base = bgs[bg_i]; bg_i += 1
            x0 = int(rng.choice([128, 256, 384]))
            y0 = int(rng.choice([192, 320, 448]))
            box = [x0, y0, x0 + 448, y0 + 192]
            draft_hr = base.copy()
            ImageDraw.Draw(draft_hr).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=(128, 128, 128), outline=(110, 110, 110), width=4)
            draft_lr = draft_hr.resize((256, 256), Image.Resampling.BICUBIC)
            pa, txta, bga, fga, pb, txtb, bgb, fgb = pool[k % len(pool)]
            ta = _draw_sign_panel(base, tuple(box), bga, fga, txta)
            tb = _draw_sign_panel(base, tuple(box), bgb, fgb, txtb)
            draft_lr.save(out_dir / f"{pid}_draft.png")
            ta.save(out_dir / f"{pid}_a.png")
            tb.save(out_dir / f"{pid}_b.png")
            if sp == "test":
                ocr_targets[pid] = (txta, txtb)
            records.append(json.dumps({
                "id": pid, "group": f"grp_{pid}", "split": sp, "source": "synthetic",
                "draft": f"{pid}_draft.png", "target_a": f"{pid}_a.png", "target_b": f"{pid}_b.png",
                "text_a": pa, "text_b": pb, "box": box,
            }, ensure_ascii=False))
    manifest = out_dir / "pairs.jsonl"
    manifest.write_text("\n".join(records) + "\n", encoding="utf8")
    read_pairs(manifest)
    return manifest, ocr_targets


def run_zimage_inpaint_baseline(
    manifest: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    lora_ckpt: Path | None = None,
) -> Tuple[Path, float]:
    """Run Codex's EXACT scripts/detail_inpaint.py ZImageInpaintPipeline baseline (optionally with our Genesis v1.0-DPO LoRA!)."""
    from diffusers import ZImageInpaintPipeline
    sys.path.insert(0, "/content/pr1_scripts")
    from detail_inpaint import inpaint

    out_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((eval_dir / "results.json").read_text())
    pairs, _ = read_pairs(manifest)
    lookup = {p.id: p for p in pairs if p.split == "test"}

    pipe = ZImageInpaintPipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16).to("cuda")
    if lora_ckpt is not None and lora_ckpt.is_file():
        inject_zimage_dpo_lora(pipe.transformer, rank=16, alpha=16.0)
        sd = load_file(str(lora_ckpt))
        for name, mod in pipe.transformer.named_modules():
            if hasattr(mod, "lora_A") and f"{name}.lora_A" in sd:
                mod.lora_A.data.copy_(sd[f"{name}.lora_A"].to(device="cuda", dtype=torch.float32))
                mod.lora_B.data.copy_(sd[f"{name}.lora_B"].to(device="cuda", dtype=torch.float32))
        set_lora_scale(pipe.transformer, 1.0)
        print(f"[INPAINT] Loaded Genesis v1.0-DPO LoRA into ZImageInpaintPipeline!", flush=True)

    times_ms = []
    for row in report["rows"]:
        p = lookup[row["id"]]
        base_im = rgb(eval_dir / f"{p.id}-base.png")
        for sfx, prm in (("a", p.prompts[0]), ("b", p.prompts[1])):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            im = inpaint(pipe, base_im, p.box, prm, int(row["seed"]))
            torch.cuda.synchronize()
            times_ms.append(1000.0 * (time.perf_counter() - t0))
            im.save(out_dir / f"{p.id}-{sfx}.png")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return out_dir, float(np.median(times_ms))


def benchmark_codex_detail_latency(backend: FrozenOmni, adapter_path: Path, sample_draft: Path, box: Tuple[int, int, int, int]) -> Dict[str, float]:
    """Measure Codex's real Blackwell latency: 1st full visual pass + 5 local ROI edits via decode_box!"""
    model, text, _ = load_adapter(adapter_path, backend)
    draft_im = rgb(sample_draft)
    prompts_5 = [
        "crimson red signboard with white horizontal stripes",
        "royal blue signboard with golden yellow circle",
        "emerald green banner with ivory diamond emblem",
        "warm amber gold plaque with charcoal frame",
        "crimson red signboard with white horizontal stripes",
    ]
    # Warmup
    st = backend.prepare(draft_im, 42)
    pt = region(st, box, backend.stride)
    with torch.no_grad():
        c = text([prompts_5[0]], backend.device)
        z = pt.insert(model(pt, *c))
        _ = backend.decode_box(z, st, box)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    st = backend.prepare(draft_im, 42)
    pt = region(st, box, backend.stride)
    torch.cuda.synchronize()
    t_prep_ms = 1000.0 * (time.perf_counter() - t0)

    edit_ms = []
    for prm in prompts_5:
        torch.cuda.synchronize()
        te0 = time.perf_counter()
        with torch.no_grad():
            c = text([prm], backend.device)
            z = pt.insert(model(pt, *c))
            _ = backend.decode_box(z, st, box)
        torch.cuda.synchronize()
        edit_ms.append(1000.0 * (time.perf_counter() - te0))
    return {
        "prepare_1pass_ms": round(t_prep_ms, 1),
        "single_roi_edit_ms": round(float(np.median(edit_ms)), 1),
        "first_plus_5_edits_ms": round(t_prep_ms + sum(edit_ms), 1),
    }


def render_arena_grid(
    title: str,
    manifest: Path,
    eval_dir: Path,
    inpaint_dir: Path,
    out_png: Path,
    max_rows: int = 6,
) -> None:
    pairs, _ = read_pairs(manifest)
    tests = [p for p in pairs if p.split == "test"][:max_rows]
    f_hdr = _find_font(20)
    f_lbl = _find_font(15)
    tsz, hdr_h, lbl_w = 256, 48, 220
    cols = ["OmniV4 Base", "Codex Detail (A)", "Our ZImg-DPO (A)", "GT (A)", "Codex Detail (B)", "Our ZImg-DPO (B)", "GT (B)"]
    grid = Image.new("RGB", (lbl_w + len(cols) * tsz, hdr_h + len(tests) * tsz), (18, 20, 26))
    dr = ImageDraw.Draw(grid)
    for ci, cn in enumerate(cols):
        col = (255, 220, 100) if "Our" in cn else ((140, 220, 255) if "Codex" in cn else (235, 240, 248))
        dr.text((lbl_w + ci * tsz + 10, 12), cn, fill=col, font=f_hdr)

    for ri, p in enumerate(tests):
        y = hdr_h + ri * tsz
        l, t, r, b = p.box
        # Crop slightly padded ROI so visual differences are crystal clear!
        pad = 32
        crop_box = (max(0, l - pad), max(0, t - pad), min(1024, r + pad), min(1024, b + pad))
        dr.text((8, y + 60), f"{p.id}\nA: {p.prompts[0][:18]}\nB: {p.prompts[1][:18]}", fill=(240, 240, 245), font=f_lbl)
        ims = [
            rgb(eval_dir / f"{p.id}-base.png"),
            rgb(eval_dir / f"{p.id}-a.png"),
            rgb(inpaint_dir / f"{p.id}-a.png"),
            rgb(p.targets[0]),
            rgb(eval_dir / f"{p.id}-b.png"),
            rgb(inpaint_dir / f"{p.id}-b.png"),
            rgb(p.targets[1]),
        ]
        for ci, im in enumerate(ims):
            grid.paste(im.crop(crop_box).resize((tsz, tsz), Image.Resampling.LANCZOS), (lbl_w + ci * tsz, y))
    grid.save(out_png)
    print(f"[GRID SAVED] {out_png}", flush=True)


def run_arena3_true_fullframe_4k(out_dir: Path) -> Dict[str, object]:
    """Arena 3: TRUE Full-Frame 1024x1024 -> 4096x4096 Native 4K Timing & Memory Audit!"""
    from diffusers import ZImagePipeline
    from yiyan_dingzhen.vosr_omnilora import VOSR2OmniEngine

    print("\n[ARENA 3] Measuring TRUE Full-Frame 1024x1024 -> 4096x4096 (16.7 MP) End-to-End Timing!", flush=True)
    pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16).to("cuda")
    dpo_ckpt = Path("/content/yiyan_genesis_v10_dpo_outputs/yiyan_genesis_v10_dpo_zimage_r16_fp16.safetensors")
    if dpo_ckpt.is_file():
        inject_zimage_dpo_lora(pipe.transformer, rank=16, alpha=16.0)
        sd = load_file(str(dpo_ckpt))
        for name, mod in pipe.transformer.named_modules():
            if hasattr(mod, "lora_A") and f"{name}.lora_A" in sd:
                mod.lora_A.data.copy_(sd[f"{name}.lora_A"].to(device="cuda", dtype=torch.float32))
                mod.lora_B.data.copy_(sd[f"{name}.lora_B"].to(device="cuda", dtype=torch.float32))
        set_lora_scale(pipe.transformer, 1.0)

    prompt = "Clean white tech launch poster, bold black Chinese headline '义眼盯真 4K 全能引擎', crisp photorealistic lighting"
    # Warmup
    _ = pipe(prompt=prompt, height=1024, width=1024, num_inference_steps=9, guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(1)).images[0]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    im_1024 = pipe(prompt=prompt, height=1024, width=1024, num_inference_steps=9, guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(42)).images[0].convert("RGB")
    torch.cuda.synchronize()
    t_gen_s = time.perf_counter() - t0
    vram_gen_gb = torch.cuda.max_memory_allocated() / 1e9
    im_1024.save(out_dir / "arena3_stage1_1024.png")

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    engine = VOSR2OmniEngine(
        vosr_repo_dir="/content/VOSR",
        omnilora_path="/content/vosr_omnilora_v4_outputs/yiyan_vosr2_omnilora_v4_r32_fp16.safetensors",
        lora_scale=1.0,
        device="cuda",
    )
    # Warmup small tile
    _ = engine.upscale(im_1024.resize((128, 128)), scale=4, seed=42, lock_bw_chroma=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    im_4k = engine.upscale(im_1024, scale=4, seed=42, lock_bw_chroma=True)
    torch.cuda.synchronize()
    t_sr_4k_s = time.perf_counter() - t1
    vram_sr_gb = torch.cuda.max_memory_allocated() / 1e9
    assert im_4k.size == (4096, 4096), f"Unexpected 4K size: {im_4k.size}"
    # Save a crisp 1024x1024 center 1:1 macro proof crop of the true 4096x4096 output!
    im_4k.crop((1536, 1536, 2560, 2560)).save(out_dir / "arena3_true4k_1to1_crop.png")
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    res = {
        "stage1_1024_gen_s": round(t_gen_s, 3),
        "stage1_peak_vram_gb": round(vram_gen_gb, 2),
        "stage2_fullframe_4096x4096_sr_s": round(t_sr_4k_s, 3),
        "stage2_peak_vram_gb": round(vram_sr_gb, 2),
        "total_true_4k_s": round(t_gen_s + t_sr_4k_s, 3),
        "output_size": list(im_4k.size),
    }
    print(f"[ARENA 3 TRUE 4K] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    t0_all = time.time()
    out_root = Path("/content/showdown_codex_vs_yiyan")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[SHOWDOWN] Codex PR #1 (`yiyan-detail`) vs Our `Yiyan-Genesis v1.0-DPO + OmniV4` | GPU={torch.cuda.get_device_name(0)}", flush=True)

    bgs = _load_real_1024_backgrounds(80)
    a1_manifest = build_arena1_color_material_dataset(out_root / "data_arena1", bgs)
    a2_manifest, a2_ocr_targets = build_arena2_typography_dataset(out_root / "data_arena2", bgs)
    print(f"[DATA] Built Arena 1 (Color/Material 36 pairs) & Arena 2 (Chinese/English Signboard 36 pairs) on REAL 1024px photos!", flush=True)

    v4_ckpt = Path("/content/vosr_omnilora_v4_outputs/yiyan_vosr2_omnilora_v4_r32_fp16.safetensors")
    dpo_ckpt = Path("/content/yiyan_genesis_v10_dpo_outputs/yiyan_genesis_v10_dpo_zimage_r16_fp16.safetensors")
    dual_ocr = VerifiedDualOCREvaluator()

    # Load REAL Frozen VOSR2 + OmniV4 via Codex's EXACT FrozenOmni!
    backend = FrozenOmni.load("v4", Path("/content/VOSR"), v4_ckpt)

    arena_reports = {}
    for arena_name, manifest, ocr_map in (
        ("arena1_color_material", a1_manifest, None),
        ("arena2_typography_signs", a2_manifest, a2_ocr_targets),
    ):
        print(f"\n================ {arena_name.upper()} ================", flush=True)
        pairs, digest = read_pairs(manifest)
        train_out = out_root / f"{arena_name}_codex_train"
        eval_out = out_root / f"{arena_name}_codex_eval"
        inpaint_out = out_root / f"{arena_name}_our_inpaint"

        # 1. Train Codex's EXACT 412K DetailHead on REAL Frozen VOSR2+OmniV4 (240 steps, MiniLM-L12!)
        t_tr = time.time()
        train(
            pairs, digest, backend, MINILM, train_out,
            steps=240, every=40, seed=42, lr=1e-3, width=96, cache=64,
        )
        t_tr_s = time.time() - t_tr
        print(f"[{arena_name}] Codex DetailHead trained 240 steps on REAL OmniV4 in {t_tr_s:.1f}s!", flush=True)

        # 2. First pass eval (produces base + codex detail + muted + swapped + base.png for inpaint!)
        pre_eval = out_root / f"{arena_name}_codex_preeval"
        evaluate(pairs, digest, backend, train_out / "adapter.safetensors", pre_eval, "test", {})

        # Measure Codex's exact 1st-pass + 5-ROI-edits latency on Blackwell!
        test0 = [p for p in pairs if p.split == "test"][0]
        codex_lat = benchmark_codex_detail_latency(backend, train_out / "adapter.safetensors", test0.draft, test0.box)

        # 3. Run Our Z-Image-Turbo + Genesis v1.0-DPO Regional Inpaint on EXACT SAME bases, boxes & prompts!
        _, our_edit_ms = run_zimage_inpaint_baseline(manifest, pre_eval, inpaint_out, lora_ckpt=dpo_ckpt)

        # 4. Run Codex's FULL Official `evaluate()` WITH `inpaint` control!
        full_summary = evaluate(
            pairs, digest, backend, train_out / "adapter.safetensors", eval_out, "test",
            {"inpaint": inpaint_out},
        )

        # 5. For Arena 2 (Typography), ALSO score TRUE Baidu PP-OCRv5 readability on cropped signs!
        ocr_comp = None
        if ocr_map is not None:
            ocr_scores = {"codex_detail": [], "our_zimage_dpo_inpaint": [], "gt_upper_bound": []}
            for p in [x for x in pairs if x.split == "test"]:
                txta, txtb = ocr_map[p.id]
                l, t, r, b = p.box
                for sfx, tgt in (("a", txta), ("b", txtb)):
                    im_c = rgb(eval_out / f"{p.id}-{sfx}.png").crop((l, t, r, b))
                    im_o = rgb(inpaint_out / f"{p.id}-{sfx}.png").crop((l, t, r, b))
                    im_g = rgb(p.targets[0 if sfx == "a" else 1]).crop((l, t, r, b))
                    ocr_scores["codex_detail"].append(score_image_strict_penalized(dual_ocr, "v5", im_c, [tgt])["raw_char_acc"])
                    ocr_scores["our_zimage_dpo_inpaint"].append(score_image_strict_penalized(dual_ocr, "v5", im_o, [tgt])["raw_char_acc"])
                    ocr_scores["gt_upper_bound"].append(score_image_strict_penalized(dual_ocr, "v5", im_g, [tgt])["raw_char_acc"])
            ocr_comp = {k: round(float(np.mean(v)), 4) for k, v in ocr_scores.items()}
            print(f"[{arena_name} TRUE PP-OCRv5] {json.dumps(ocr_comp)}", flush=True)

        # 6. Render big-font side-by-side comparison grid!
        render_arena_grid(arena_name, manifest, eval_out, inpaint_out, out_root / f"{arena_name}_comparison_6row.png")

        arena_reports[arena_name] = {
            "codex_train_s": round(t_tr_s, 1),
            "codex_latency": codex_lat,
            "our_inpaint_single_edit_ms": round(our_edit_ms, 1),
            "our_inpaint_first_plus_5_edits_ms": round(codex_lat["prepare_1pass_ms"] + 5.0 * our_edit_ms, 1),
            "codex_official_eval_summary": full_summary,
            "ppocrv5_typography_acc": ocr_comp,
        }

    del backend
    gc.collect()
    torch.cuda.empty_cache()

    # Arena 3: TRUE Full-Frame 1024px -> 4096x4096 Native 4K Timing!
    arena3_res = run_arena3_true_fullframe_4k(out_root)

    final = {
        "elapsed_s": round(time.time() - t0_all, 1),
        "gpu": torch.cuda.get_device_name(0),
        "arenas": arena_reports,
        "arena3_true_fullframe_4k": arena3_res,
    }
    write_json(out_root / "showdown_codex_vs_yiyan_results.json", final)
    print("\n=== FINAL HEAD-TO-HEAD SUMMARY (CODEX PR #1 vs OUR YIYAN-GENESIS + OMNIV4) ===", flush=True)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    print(f"[DONE] Complete 3-Arena Showdown finished in {final['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
