"""Paired interventions. A single draft and box are shared by both instructions."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

Box = tuple[int, int, int, int]


def rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def pixels(img: Image.Image) -> str:
    digest = hashlib.sha256(str(img.size).encode())
    digest.update(img.tobytes())
    return digest.hexdigest()


def check_box(box: Box, size: tuple[int, int]) -> None:
    if len(box) != 4 or any(type(x) is not int for x in box):
        raise ValueError("box needs four integer output-pixel coordinates")
    l, t, r, b = box
    w, h = size
    if not (0 <= l < r <= w and 0 <= t < b <= h) or (r - l) * (b - t) == w * h:
        raise ValueError(f"invalid box {box} for output {size}, leave some background")


@dataclass(frozen=True)
class Pair:
    id: str
    group: str
    split: str
    source: str
    draft: Path
    targets: tuple[Path, Path]
    prompts: tuple[str, str]
    box: Box


def read_pairs(manifest: Path) -> tuple[list[Pair], str]:
    """Check split isolation by group AND decoded content, independent of filenames."""
    items, ids = [], set()
    owners: dict[str, str] = {}
    fingerprint = hashlib.sha256()
    for n, line in enumerate(manifest.read_text(encoding="utf8").splitlines(), 1):
        d = json.loads(line)
        name = d["id"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in ids:
            raise ValueError(f"invalid or duplicate id on line {n}")
        ids.add(name)
        split, group, source = d["split"], d["group"].strip(), d["source"]
        if (
            split not in ("train", "val", "test")
            or not group
            or source not in ("real", "synthetic")
        ):
            raise ValueError(f"{name}: invalid split, group or source")
        prompts = (d["text_a"].strip(), d["text_b"].strip())
        if not all(prompts) or prompts[0] == prompts[1]:
            raise ValueError(f"{name}: need two different instructions")
        files = [manifest.parent / d[k] for k in ("draft", "target_a", "target_b")]
        draft, a, b = map(rgb, files)
        if a.size != b.size or a.size != (draft.width * 4, draft.height * 4):
            raise ValueError(f"{name}: expected two aligned 4x targets")
        box = tuple(d["box"])
        check_box(box, a.size)
        x0, y0, x1, y1 = box
        different = np.any(np.asarray(a) != np.asarray(b), axis=-1)
        if not different[y0:y1, x0:x1].any():
            raise ValueError(f"{name}: no target difference in box")
        if np.max(np.abs(np.asarray(a.crop(box), dtype=np.int16) - np.asarray(b.crop(box)))) < 8:
            raise ValueError(f"{name}: change too weak for the 8/255 scoring support")
        different[y0:y1, x0:x1] = False
        if different.any():
            raise ValueError(f"{name}: targets disagree outside the box")
        hashes = [pixels(im) for im in (draft, a, b)]
        for key in ["group:" + group, *hashes]:
            if owners.setdefault(key, split) != split:
                raise ValueError(f"{name}: cross-split group or pixel leakage")
        fingerprint.update(json.dumps([d, hashes], sort_keys=True).encode())
        items.append(Pair(name, group, split, source, files[0], tuple(files[1:]), prompts, box))
    if not items:
        raise ValueError("empty manifest")
    return items, fingerprint.hexdigest()


def fixtures(out: Path, counts: tuple[int, int, int], size: int, seed: int) -> None:
    """Geometry-only positive control. Never eligible as real-world evidence."""
    if size < 64 or size % 16 or min(counts) < 1:
        raise ValueError("choose positive counts and size >=64 divisible by 16")
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    records = []
    for split, count in zip(("train", "val", "test"), counts):
        for index in range(count):
            key = f"{split}-{index:04d}"
            canvas = Image.new("RGB", (size, size), tuple(rng.randrange(65, 155) for _ in range(3)))
            pen = ImageDraw.Draw(canvas)
            for _ in range(8):
                pen.line([rng.randrange(size) for _ in range(4)], fill=(91, 82, 100), width=2)
            s = rng.randrange(size // 4, size // 2)
            x, y = (rng.randrange(2, size - s - 2) for _ in range(2))
            box = [x, y, x + s, y + s]
            pen.rectangle([x, y, x + s - 1, y + s - 1], fill=(110, 110, 110))
            draft = f"{key}.png"
            canvas.resize((size // 4, size // 4), Image.Resampling.BICUBIC).save(out / draft)
            record = {
                "id": key,
                "group": key,
                "source": "synthetic",
                "split": split,
                "draft": draft,
                "box": box,
            }
            labels = [("red disc", (231, 48, 55)), ("blue disc", (45, 65, 229))]
            rng.shuffle(labels)
            for suffix, (word, color) in zip(("a", "b"), labels):
                target = canvas.copy()
                m = max(2, s // 8)
                ImageDraw.Draw(target).ellipse(
                    [x + m, y + m, x + s - m - 1, y + s - m - 1], fill=color
                )
                filename = f"{key}-{suffix}.png"
                target.save(out / filename)
                record["text_" + suffix] = word
                record["target_" + suffix] = filename
            records.append(json.dumps(record))
    (out / "pairs.jsonl").write_text("\n".join(records) + "\n", encoding="utf8")
