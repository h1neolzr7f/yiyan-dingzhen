"""
Yiyan-Genesis Step-0 Empirical Base-Model Showdown:
`Tongyi-MAI/Z-Image-Turbo` (6B, Apache-2.0) vs `black-forest-labs/FLUX.2-klein-4B` (4B, Apache-2.0)
====================================================================================================
Per Cold-Start Red-Team Audit Step 2.1: NEVER pick a generative base model on hype!
Runs 30 brutal dense typography prompts across 6 hard categories at 1024x1024:
  1. Simplified Chinese Posters & Shop Signs (5)
  2. Complex Traditional Chinese & High-Stroke Idioms (5)
  3. Dense Digits, Prices, Dates, Hex & Telemetry UI (5)
  4. Math Equations & Technical Blackboard Diagrams (5)
  5. Multi-Bubble B&W Manga / Anime Comic Dialogues (5)
  6. Bilingual CJK+English Infographics & Code Terminals (5)

Evaluates BOTH models with **verified TRUE independent Dual OCR** (`RapidOCR PP-OCRv4` <8k vocab
vs `Baidu PP-OCRv5 Server ONNX` >=18k vocab, with mandatory startup vocab assertion & PIL RGB
pass-through!), measures wall-clock latency & peak VRAM, and saves a crystal-clear big-font
side-by-side visual comparison grid.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from huggingface_hub import hf_hub_download

# 30 Strictly Curated Hard Typography Prompts: (id, category, prompt, expected_target_lines)
GENESIS_30_PROMPTS: List[Tuple[str, str, str, List[str]]] = [
    # --- 1. Simplified Chinese Posters & Shop Signs ---
    ("ZH01", "zh_poster", "Minimalist modern Chinese exhibition poster on off-white paper, bold black sans-serif headline reading '义眼盯真 4K 超分引擎', subtitle '零火星文 开源架构', clean graphic design", ["义眼盯真", "4K", "超分引擎", "零火星文", "开源架构"]),
    ("ZH02", "zh_poster", "Street-level photography of a clean Shanghai coffee shop wooden signboard at daytime, crisp white painted Chinese text '山野手冲咖啡馆' and smaller line '营业时间 08:30-21:00'", ["山野手冲咖啡馆", "营业时间", "08:30-21:00"]),
    ("ZH03", "zh_poster", "High-contrast red and cream Chinese railway station platform departure board, clear crisp text 'G1024 次 南京南站', '检票口 12A', '发车 14:35'", ["G1024", "南京南站", "检票口", "12A", "发车", "14:35"]),
    ("ZH04", "zh_poster", "Clean Chinese book cover design on dark navy matte linen, crisp gold foil typography '深度学习与几何视觉', bottom author text '第二版 2026'", ["深度学习与几何视觉", "第二版", "2026"]),
    ("ZH05", "zh_poster", "Supermarket fresh produce price tag card, clean white card with bold black Chinese text '云南高原蓝莓' and bold red price '¥29.80 / 盒'", ["云南高原蓝莓", "29.80"]),
    # --- 2. Traditional Chinese & Complex 16-24 Stroke Hanzi ---
    ("TR01", "trad_hanzi", "Clean studio poster on warm ivory paper, crisp black serif Traditional Chinese calligraphy typography reading '繁榮昌盛 麒麟巍峨', subtitle '精密儀器測試數據'", ["繁榮昌盛", "麒麟巍峨", "精密儀器測試數據"]),
    ("TR02", "trad_hanzi", "Taipei bookstore wooden facade sign in daylight, sharp Traditional Chinese letters '誠品古籍修復室' and smaller text '館藏編目 1989'", ["誠品古籍修復室", "館藏編目", "1989"]),
    ("TR03", "trad_hanzi", "Clean museum artifact plaque on brushed white acrylic, crisp black Traditional Chinese text '青銅饕餮紋鼎' and date '公元前 1046 年'", ["青銅饕餮紋鼎", "公元前", "1046"]),
    ("TR04", "trad_hanzi", "Minimalist tea tin packaging front view, crisp black Traditional Chinese vertical-to-horizontal label '臺灣高山烏龍茶' and '淨重 250 克'", ["臺灣高山烏龍茶", "淨重", "250"]),
    ("TR05", "trad_hanzi", "High-resolution cinema banner mockup, bold sharp Traditional Chinese title '神經網絡與圖像超分辨率', bottom line '開源協議 2026'", ["神經網絡與圖像超分辨率", "開源協議", "2026"]),
    # --- 3. Dense Digits, Prices, Dates, Hex & Telemetry ---
    ("DG01", "digits_hex", "Crisp flat digital receipt on white thermal paper, sharp black monospace text lines: 'ORDER: 2026-8849-0731', 'TOTAL: $194.50', 'CODE: 0123456789'", ["2026-8849-0731", "194.50", "0123456789"]),
    ("DG02", "digits_hex", "Clean dark-mode server telemetry dashboard UI screenshot, sharp white monospace text: 'STATUS: OK | LATENCY: 14.2ms', 'ERROR: 0x0000 | MEM: 8.4GB', 'PORT: 8765'", ["STATUS: OK", "14.2ms", "0x0000", "8.4GB", "8765"]),
    ("DG03", "digits_hex", "Macro studio photo of a precision laboratory digital multimeter LCD screen displaying crisp black digits '27.85 dB', '99.87%', and '0x9080'", ["27.85", "99.87%", "0x9080"]),
    ("DG04", "digits_hex", "Clean shipping box barcode label flat lay, sharp black printed text: 'TRACKING: 9876543210', 'WEIGHT: 3.45 KG', 'GATE: B08'", ["9876543210", "3.45", "B08"]),
    ("DG05", "digits_hex", "Minimalist financial KPI slide on pure white background, sharp dark navy numbers: 'Q4 REVENUE: 4,820.50', 'GROWTH: +38.6%', 'ID: 0049-8090'", ["4,820.50", "38.6%", "0049-8090"]),
    # --- 4. Math Equations & Technical Diagrams ---
    ("EQ01", "equations", "Clean white academic lecture slide, sharp black mathematical typography: 'x^2 + y^2 = R^2', 'E = mc^2', 'PSNR = 27.8 dB'", ["x^2+y^2=R^2", "E=mc^2", "27.8"]),
    ("EQ02", "equations", "Green classroom chalkboard with extremely neat crisp white chalk formulas: 'a^2 + b^2 = c^2', 'sin(x) + cos(y) = 1', 'pi = 3.14159'", ["a^2+b^2=c^2", "sin(x)+cos(y)=1", "3.14159"]),
    ("EQ03", "equations", "Clean technical textbook page diagram, crisp printed black text 'Theorem 5.4: Zero Chroma Lock' and formula 'max(R,G,B) - min(R,G,B) = 0'", ["Theorem 5.4", "Zero Chroma Lock", "max(R,G,B)"]),
    ("EQ04", "equations", "Minimalist physics laboratory poster on white background, crisp dark equations 'F = m * a', 'V = I * R', 'T = 300.15 K'", ["F=m*a", "V=I*R", "300.15"]),
    ("EQ05", "equations", "Clean white engineering chart header with sharp black monospace text 'MSE = 0.0024 | SSIM = 0.9529 | LPIPS = 0.0459'", ["0.0024", "0.9529", "0.0459"]),
    # --- 5. Multi-Bubble B&W Manga / Comic Dialogues ---
    ("MG01", "manga_bubble", "Crisp black and white Japanese manga panel with pure white speech bubbles and clean screentone dots, top bubble bold black text '终于完成了！', bottom bubble '误差 0.00%'", ["终于完成了", "误差", "0.00%"]),
    ("MG02", "manga_bubble", "Clean black and white comic book page panel, sharp black inked outlines, left speech bubble English uppercase 'NO MORE MARTIAN TEXT!', right bubble 'CRISP 4K LINES!'", ["NO MORE MARTIAN TEXT", "CRISP 4K LINES"]),
    ("MG03", "manga_bubble", "Anime style cel-shaded illustration with clean UI subtitle bar at bottom showing crisp white text '第 08 话：终极全能引擎启动'", ["第08话", "终极全能引擎启动"]),
    ("MG04", "manga_bubble", "Black and white monochrome manga close-up with two clean white dialogue boxes: '目标坐标 31.23N' and '确认锁定 100%'", ["目标坐标", "31.23N", "确认锁定", "100%"]),
    ("MG05", "manga_bubble", "Retro comic poster with bold clean speech bubble 'READY FOR 4K!' and small caption box 'EDITION #042'", ["READY FOR 4K", "EDITION", "042"]),
    # --- 6. Bilingual CJK + English Infographics & Code Terminals ---
    ("BI01", "bilingual_ui", "Clean modern software release card on white background, sharp typography: '义眼盯真 Yiyan-Dingzhen v0.5', 'Apache-2.0 Open Source', 'LPIPS 0.137 | OCR 98.5%'", ["义眼盯真", "Yiyan-Dingzhen", "Apache-2.0", "0.137", "98.5%"]),
    ("BI02", "bilingual_ui", "Crisp dark-mode VS Code terminal screenshot, sharp monospace syntax: 'def fuse_framelet(x, y):', 'return clamp(x + y, 0.0, 1.0)', '# 零色偏测试 PASS'", ["def fuse_framelet", "return clamp", "零色偏测试", "PASS"]),
    ("BI03", "bilingual_ui", "Bilingual Tokyo-Beijing airport wayfinding blue sign, crisp white text '国际出发 International Departures', '登机口 Gate 24B'", ["国际出发", "International Departures", "登机口", "Gate 24B"]),
    ("BI04", "bilingual_ui", "Clean white product specification sticker for a graphics card box, crisp black text 'MODEL: RTX-4090 / 24GB VRAM', '显存带宽: 1008 GB/s', 'SN: 2026-A90F'", ["RTX-4090", "24GB", "1008", "2026-A90F"]),
    ("BI05", "bilingual_ui", "Modern Chinese tech conference lanyard badge flat lay, crisp dark text '开源视觉大会 2026', 'SPEAKER PASS #018', 'BEIJING / SHANGHAI'", ["开源视觉大会", "2026", "SPEAKER PASS", "018"]),
]


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


class StrictDualOCR:
    """Verified TRUE independent RapidOCR v4 (<8k vocab) vs Baidu PP-OCRv5 (>=18k vocab) evaluator."""

    def __init__(self, cache_dir: str = "/content/ppocrv5_onnx") -> None:
        import yaml
        import rapidocr_onnxruntime
        from rapidocr_onnxruntime import RapidOCR

        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        det_p = hf_hub_download("bluecopa/paddleocr-v5-onnx", "PP-OCRv5_server_det_infer.onnx", local_dir=cache_dir)
        rec_p = hf_hub_download("bluecopa/paddleocr-v5-onnx", "PP-OCRv5_server_rec_infer.onnx", local_dir=cache_dir)
        dict_p = hf_hub_download("bluecopa/paddleocr-v5-onnx", "ppocrv5_dict.txt", local_dir=cache_dir)

        root = Path(rapidocr_onnxruntime.__file__).resolve().parent
        base_cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
        det_cfg = dict(base_cfg["Det"], model_path=str(det_p))
        rec_cfg = dict(base_cfg["Rec"], model_path=str(rec_p), keys_path=str(dict_p), rec_img_shape=[3, 48, 320])

        self.v4 = RapidOCR(use_angle_cls=False)
        self.v5 = RapidOCR(use_angle_cls=False)
        self.v5.text_detector = type(self.v5.text_detector)(det_cfg)
        self.v5.text_recognizer = type(self.v5.text_recognizer)(rec_cfg)

        n4 = len(getattr(self.v4.text_recognizer.postprocess_op, "character", []))
        n5 = len(getattr(self.v5.text_recognizer.postprocess_op, "character", []))
        print(f"[DUAL-OCR AUDIT] RapidOCR-v4 vocab={n4} | Baidu PP-OCRv5 vocab={n5}", flush=True)
        assert n5 >= 18000 and n4 < 10000 and n4 != n5, f"Dual OCR separation failed: v4={n4}, v5={n5}"

    def score_image(self, which: str, img_pil: Image.Image, targets: Sequence[str]) -> Dict[str, object]:
        eng = self.v5 if which == "v5" else self.v4
        bgr = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
        res, _ = eng(bgr)
        pred_lines = [str(txt).strip() for _, txt, _ in (res or []) if str(txt).strip()]
        pred_joined = "".join("".join(pred_lines).split()).lower()

        total_chars, total_edits, exact_hits = 0, 0, 0
        for t in targets:
            tn = "".join(t.split()).lower()
            if not tn:
                continue
            total_chars += len(tn)
            if tn in pred_joined:
                exact_hits += 1
                continue
            if not pred_lines:
                total_edits += len(tn)
                continue
            # Sliding best match across detected lines and adjacent pairs
            cands = ["".join(pl.split()).lower() for pl in pred_lines]
            for i in range(len(cands) - 1):
                cands.append(cands[i] + cands[i + 1])
            best_d = len(tn)
            for c in cands:
                if tn in c:
                    best_d = 0
                    break
                # Best substring edit distance approximation via whole-cand or sliding window
                if len(c) > len(tn) + 2:
                    for s in range(0, len(c) - len(tn) + 1):
                        d = levenshtein_distance(tn, c[s : s + len(tn)])
                        if d < best_d:
                            best_d = d
                else:
                    d = levenshtein_distance(tn, c)
                    if d < best_d:
                        best_d = d
            total_edits += min(best_d, len(tn))

        char_acc = max(0.0, 1.0 - float(total_edits) / max(1, total_chars))
        return {
            "char_acc": round(float(char_acc), 4),
            "exact_token_recall": round(float(exact_hits / max(1, len(targets))), 4),
            "pred_text": " | ".join(pred_lines[:8]),
        }


def run_model_suite(model_key: str, out_dir: Path, dual_ocr: StrictDualOCR) -> Dict[str, object]:
    from diffusers import DiffusionPipeline

    repo_map = {
        "z_image_turbo": ("Tongyi-MAI/Z-Image-Turbo", 8, 0.0),
        "flux2_klein_4b": ("black-forest-labs/FLUX.2-klein-4B", 4, 1.0),
    }
    repo_id, num_steps, cfg_scale = repo_map[model_key]
    print(f"\n[LOAD] {model_key} -> {repo_id} (steps={num_steps}, cfg={cfg_scale})", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.time()
    pipe = DiffusionPipeline.from_pretrained(repo_id, torch_dtype=torch.bfloat16)
    # Offload cleanly if VRAM < 32GB (e.g. L4 22GB), else keep fully resident on A100/G4!
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 32.0:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    load_s = round(time.time() - t_load0, 1)

    img_dir = out_dir / model_key
    img_dir.mkdir(parents=True, exist_ok=True)
    per_prompt = {}
    latencies = []

    for pid, cat, prompt, targets in GENESIS_30_PROMPTS:
        gen = torch.Generator(device="cuda").manual_seed(20261213)
        t0 = time.time()
        kwargs = dict(prompt=prompt, height=1024, width=1024, num_inference_steps=num_steps, generator=gen)
        if cfg_scale > 0.0:
            kwargs["guidance_scale"] = cfg_scale
        else:
            kwargs["guidance_scale"] = 0.0
        img = pipe(**kwargs).images[0]
        dt = time.time() - t0
        latencies.append(dt)
        img.save(img_dir / f"{pid}.png")

        s_v4 = dual_ocr.score_image("v4", img, targets)
        s_v5 = dual_ocr.score_image("v5", img, targets)
        per_prompt[pid] = {
            "category": cat,
            "latency_s": round(dt, 2),
            "v4_char_acc": s_v4["char_acc"],
            "v5_char_acc": s_v5["char_acc"],
            "v5_exact_recall": s_v5["exact_token_recall"],
            "v5_pred": s_v5["pred_text"][:140],
        }
        print(
            f"  [{model_key}] {pid} ({cat:12s}) | {dt:4.1f}s | v4={s_v4['char_acc']*100:5.1f}% | "
            f"v5={s_v5['char_acc']*100:5.1f}% | pred='{str(s_v5['pred_text'])[:60]}'",
            flush=True,
        )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    cats = sorted({cat for _, cat, _, _ in GENESIS_30_PROMPTS})
    by_cat = {
        c: {
            "v4_acc": round(float(np.mean([r["v4_char_acc"] for r in per_prompt.values() if r["category"] == c])), 4),
            "v5_acc": round(float(np.mean([r["v5_char_acc"] for r in per_prompt.values() if r["category"] == c])), 4),
        }
        for c in cats
    }
    summary = {
        "repo_id": repo_id,
        "load_s": load_s,
        "peak_vram_gb": peak_vram_gb,
        "mean_latency_s": round(float(np.mean(latencies)), 2),
        "overall_v4_acc": round(float(np.mean([r["v4_char_acc"] for r in per_prompt.values()])), 4),
        "overall_v5_acc": round(float(np.mean([r["v5_char_acc"] for r in per_prompt.values()])), 4),
        "by_category": by_cat,
        "per_prompt": per_prompt,
    }
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def build_big_font_comparison_grid(out_dir: Path, results: Dict[str, Dict[str, object]]) -> None:
    sample_ids = ["ZH01", "ZH03", "TR01", "TR05", "DG01", "DG02", "EQ01", "MG01", "BI01", "BI02"]
    font_cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    fp = next((p for p in font_cands if Path(p).is_file()), None)
    f_hdr = ImageFont.truetype(fp, 24) if fp else ImageFont.load_default()
    f_lbl = ImageFont.truetype(fp, 18) if fp else ImageFont.load_default()

    tsz, hdr_h, lbl_w = 512, 56, 220
    grid = Image.new("RGB", (lbl_w + 2 * tsz, hdr_h + len(sample_ids) * tsz), (18, 20, 26))
    dr = ImageDraw.Draw(grid)
    dr.text((lbl_w + 18, 14), "Tongyi-MAI/Z-Image-Turbo (6B, 8-step)", fill=(130, 230, 255), font=f_hdr)
    dr.text((lbl_w + tsz + 18, 14), "BFL/FLUX.2-klein-4B (4B, 4-step)", fill=(255, 215, 110), font=f_hdr)

    for ri, pid in enumerate(sample_ids):
        y = hdr_h + ri * tsz
        cat = next(c for p, c, _, _ in GENESIS_30_PROMPTS if p == pid)
        z_acc = results["z_image_turbo"]["per_prompt"][pid]["v5_char_acc"] * 100
        f_acc = results["flux2_klein_4b"]["per_prompt"][pid]["v5_char_acc"] * 100
        dr.text((12, y + 200), f"{pid}\n{cat}\nZ-Img: {z_acc:.1f}%\nKlein: {f_acc:.1f}%", fill=(240, 240, 245), font=f_lbl)
        im_z = Image.open(out_dir / "z_image_turbo" / f"{pid}.png").resize((tsz, tsz), Image.Resampling.LANCZOS)
        im_f = Image.open(out_dir / "flux2_klein_4b" / f"{pid}.png").resize((tsz, tsz), Image.Resampling.LANCZOS)
        grid.paste(im_z, (lbl_w, y))
        grid.paste(im_f, (lbl_w + tsz, y))

    grid.save(out_dir / "genesis_zeroshot_zimage_vs_flux2klein_10row.png")
    print(f"[SAVED] {out_dir / 'genesis_zeroshot_zimage_vs_flux2klein_10row.png'}", flush=True)


def main() -> None:
    out_dir = Path("/content/genesis_zeroshot_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    dual_ocr = StrictDualOCR()

    results = {}
    for mk in ("z_image_turbo", "flux2_klein_4b"):
        results[mk] = run_model_suite(mk, out_dir, dual_ocr)

    build_big_font_comparison_grid(out_dir, results)
    (out_dir / "genesis_zeroshot_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("\n=== YIYAN-GENESIS ZERO-SHOT BASELINE SHOWDOWN (30 HARD TYPOGRAPHY PROMPTS) ===", flush=True)
    for mk, r in results.items():
        print(
            f"{mk:16s} | PeakVRAM={r['peak_vram_gb']:4.1f}GB | Lat={r['mean_latency_s']:4.2f}s | "
            f"v4_OCR={r['overall_v4_acc']*100:5.1f}% | v5_OCR={r['overall_v5_acc']*100:5.1f}% | "
            f"by_cat={json.dumps(r['by_category'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
