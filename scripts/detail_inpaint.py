"""Build synthetic training pairs OR a local-inpainting baseline from paired-eval bases."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from yiyan_dingzhen.detail.data import check_box, read_pairs, rgb
from yiyan_dingzhen.detail.experiment import write_json


def square(size, box):
    """Retain surrounding context without asking a 1K model to denoise a 4K canvas."""
    w, h = size
    l, t, r, b = box
    side = min(1024, w, h)
    if max(r - l, b - t) > side or side % 16:
        raise ValueError(
            "local control needs a box fitting in a <=1024 square and 16-aligned dimensions"
        )
    x = min(max((l + r - side) // 2, 0), w - side)
    y = min(max((t + b - side) // 2, 0), h - side)
    return x, y, x + side, y + side


def inpaint(pipe, base, box, prompt, seed):
    check_box(box, base.size)
    crop = square(base.size, box)
    mask = Image.new("L", base.size)
    mask.paste(255, tuple(box))
    side = crop[2] - crop[0]
    img = pipe(
        prompt=prompt,
        image=base.crop(crop),
        mask_image=mask.crop(crop),
        height=side,
        width=side,
        strength=1.0,
        guidance_scale=0.0,
        num_inference_steps=9,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]
    merged = base.copy()
    merged.paste(img, crop, mask.crop(crop))
    return merged


def tasks(a):
    if a.recipe:
        for i, line in enumerate(a.recipe.read_text(encoding="utf8").splitlines()):
            rec = json.loads(line)
            if rec["split"] not in ("train", "val") or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_-]*", rec["id"]
            ):
                raise ValueError("use training/validation recipes with safe identifiers")
            base = rgb(a.recipe.parent / rec.pop("base"))
            if min(base.size) < 512 or any(n % 16 for n in base.size):
                raise ValueError("need a 16-aligned HR base with short edge >=512")
            rec.update(source="synthetic", draft=rec["id"] + ".png")
            base.resize((base.width // 4, base.height // 4), Image.Resampling.BICUBIC).save(
                a.out / rec["draft"]
            )
            yield rec, base, a.seed + i
    else:
        report = json.loads((a.eval_dir / "results.json").read_text())
        pairs, digest = read_pairs(a.data)
        if digest != report["spec"]["data_sha256"]:
            raise ValueError("baseline manifest mismatch")
        lookup = {p.id: p for p in pairs if p.split == report["split"]}
        for row in report["rows"]:
            p = lookup[row["id"]]
            yield (
                {"id": p.id, "box": p.box, "text_a": p.prompts[0], "text_b": p.prompts[1]},
                rgb(a.eval_dir / f"{p.id}-base.png"),
                row["seed"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--recipe", type=Path)
    src.add_argument("--eval-dir", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="Tongyi-MAI/Z-Image-Turbo")
    a = parser.parse_args()
    if a.eval_dir and not a.data:
        parser.error("--eval-dir requires --data")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires BF16 CUDA")
    from diffusers import ZImageInpaintPipeline

    a.out.mkdir(parents=True, exist_ok=False)
    pipe = ZImageInpaintPipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
    records = []
    times = []
    for rec, base, seed in tasks(a):
        for suffix in ["a", "b"]:
            torch.cuda.synchronize()
            start = perf_counter()
            im = inpaint(pipe, base, rec["box"], rec["text_" + suffix], seed)
            torch.cuda.synchronize()
            filename = rec["id"] + "-" + suffix + ".png"
            times.append({"image": filename, "seed": seed, "ms": 1000 * (perf_counter() - start)})
            im.save(a.out / filename)
            rec["target_" + suffix] = filename
        records.append(json.dumps(rec, ensure_ascii=False))
    write_json(a.out / "inpaint.json", {"model": a.model, "runs": times})
    if a.recipe:
        manifest = a.out / "pairs.jsonl"
        manifest.write_text("\n".join(records) + "\n", encoding="utf8")
        read_pairs(manifest)


if __name__ == "__main__":
    main()
