"""Held-out evaluation and repeatable A/B controls at the same output resolution."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .backend import images
from .data import rgb
from .experiment import load_adapter, noise_seed, protect, render, write_json
from .metrics import outside, score, summarize


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


@torch.no_grad()
def evaluate(pairs, digest, backend, checkpoint, out: Path, split, controls, blind=False):
    cases = [p for p in pairs if p.split == split]
    if not cases or split not in ("val", "test"):
        raise ValueError("need nonempty val or test set")
    head, text, spec = load_adapter(checkpoint, backend, digest)
    if "raw_control" in controls:
        raw_report = json.loads(
            (controls["raw_control"] / "results.json").read_text(encoding="utf8")
        )
        raw_spec = raw_report["spec"]
        matched = ("format", "seed", "data_sha256", "encoder", "revision", "width")
        if (
            raw_spec["backend"] != "raw"
            or raw_report["split"] != split
            or any(raw_spec[key] != spec[key] for key in matched)
        ):
            raise ValueError("raw ablation must match the experiment and use VOSR2 without V4")
    out.mkdir(parents=True, exist_ok=False)
    if blind:
        (out / "blind").mkdir()
    rows = []
    answers = []
    rng = random.Random(spec["seed"] + 21)
    for p in cases:
        # Targets never enter the conditioning path.
        draft = rgb(p.draft)
        seed = noise_seed(p, spec["seed"])
        if backend.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(backend.device)
        start = clock(backend.device)
        state = backend.prepare(draft, seed)
        ready = clock(backend.device)
        base = images(backend.decode(state.base, state))[0]
        base_done = clock(backend.device)
        raw = render(backend, head, text, state, p.box, p.prompts)
        final = [protect(base, im, p.box) for im in raw]
        end = clock(backend.device)
        peak = (
            torch.cuda.max_memory_allocated(backend.device)
            if backend.device.type == "cuda"
            else None
        )
        muted = render(backend, head, text, state, p.box, [p.prompts[0]], no_text=True)[0]
        del state
        targets = [rgb(path) for path in p.targets]
        candidates = {
            "base": [base, base],
            "detail": final,
            "muted": [muted, muted],
            "swapped": final[::-1],
        }
        for name, path in controls.items():
            candidates[name] = [rgb(path / f"{p.id}-{suffix}.png") for suffix in ("a", "b")]
        metrics = {name: score(v, targets, p.box) for name, v in candidates.items()}
        rows.append(
            {
                "id": p.id,
                "group": p.group,
                "source": p.source,
                "seed": seed,
                "box": p.box,
                "size": base.size,
                "methods": metrics,
                "outside_raw": outside(raw, base, p.box),
                "outside_final": outside(final, base, p.box),
                "prepare_ms": 1000 * (ready - start),
                "base_decode_ms": 1000 * (base_done - ready),
                "two_edits_ms": 1000 * (end - base_done),
                "peak_allocated_bytes": peak,
            }
        )
        base.save(out / f"{p.id}-base.png")
        for im, suffix in zip(final, ("a", "b")):
            im.save(out / f"{p.id}-{suffix}.png")
        if blind:
            for name in ["base", *controls]:
                for i, prompt in enumerate(p.prompts):
                    methods = ["detail", name]
                    rng.shuffle(methods)
                    key = f"{len(answers):06d}"
                    for side, method in zip("LR", methods):
                        candidates[method][i].save(out / "blind" / f"{key}-{side}.png")
                    answers.append(
                        {
                            "key": key,
                            "id": p.id,
                            "prompt": prompt,
                            "box": p.box,
                            "left": methods[0],
                            "right": methods[1],
                        }
                    )
    if blind:
        write_json(out / "private_key.json", answers)
        with (out / "blind" / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "key",
                    "instruction",
                    "box",
                    "detail_L_R_tie",
                    "quality_L_R_tie",
                    "seam_L_R_neither_both",
                ]
            )
            for r in answers:
                instruction = r["prompt"]
                if instruction.startswith(("=", "+", "-", "@")):
                    instruction = "'" + instruction
                writer.writerow([r["key"], instruction, r["box"], "", "", ""])
    summary = summarize(rows, backend.name, split)
    summary["timing_ms"] = {
        k: np.percentile([r[k] for r in rows], [50, 95]).tolist()
        for k in ("prepare_ms", "base_decode_ms", "two_edits_ms")
    }
    write_json(
        out / "results.json", {"split": split, "spec": spec, "summary": summary, "rows": rows}
    )
    return summary
