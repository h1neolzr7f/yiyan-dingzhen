"""Two-stage image generation with independent prompt conditioning in a region."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .backend import FrozenOmni, Toy, draft_from_text, images
from .data import check_box, fixtures, read_pairs, rgb
from .evaluate import clock, evaluate
from .experiment import load_adapter, render, train, write_json
from .model import MINILM


def parser():
    cli = argparse.ArgumentParser(prog="yiyan-detail", description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    fx = actions.add_parser("fixtures", help="create deterministic CPU positive controls")
    fx.add_argument(
        "--counts", type=int, nargs=3, default=[24, 6, 6], metavar=("TRAIN", "VAL", "TEST")
    )
    fx.add_argument("--size", type=int, default=96, help="output square edge")
    check = actions.add_parser(
        "check", help="validate registration, content hashes and group splits"
    )
    fit = actions.add_parser(
        "train", help="fit a new residual adapter and select on validation loss"
    )
    fit.add_argument(
        "--encoder", help="frozen text encoder ID or local directory (default multilingual MiniLM)"
    )
    fit.add_argument("--steps", type=int, default=300)
    fit.add_argument("--every", type=int, default=50, help="steps between validation runs")
    fit.add_argument("--lr", type=float, default=0.0005)
    fit.add_argument(
        "--cache", type=int, default=8, help="LRU entries for training ROIs, 0 disables"
    )
    fit.add_argument("--width", type=int, default=96)
    bench = actions.add_parser("eval", help="score both instructions, null and swap controls")
    bench.add_argument("--split", choices=["val", "test"], default="val")
    bench.add_argument(
        "--raw-control", type=Path, help="same adapter trained over VOSR2 without V4"
    )
    bench.add_argument("--pid", type=Path, help="PiD paired PNG directory")
    bench.add_argument("--inpaint", type=Path, help="inpainting paired PNG directory")
    bench.add_argument(
        "--blind",
        action="store_true",
        help="export anonymous image pairs and a separate answer key",
    )
    gen = actions.add_parser(
        "generate", help="compose from text or load a draft, then generate local detail"
    )
    source = gen.add_mutually_exclusive_group(required=True)
    source.add_argument("--draft", type=Path)
    source.add_argument("--prompt")
    gen.add_argument("--frontend", default="Tongyi-MAI/Z-Image-Turbo")
    gen.add_argument(
        "--size", type=int, choices=[512, 1024], default=512, help="text-to-draft edge"
    )
    gen.add_argument(
        "--box",
        type=int,
        required=True,
        nargs=4,
        metavar=("L", "T", "R", "B"),
        help="half-open output coordinates",
    )
    gen.add_argument(
        "--detail",
        action="append",
        required=True,
        help="repeat for variants on the same frozen draft",
    )
    for cmd in (fit, bench, check):
        cmd.add_argument("--data", type=Path, required=True, help="pairs.jsonl")
    for cmd in (fit, gen, bench):
        cmd.add_argument("--backend", choices=("v4", "raw", "toy"), default="v4")
        cmd.add_argument("--vosr", type=Path, help="local VOSR checkout with preset/ckpts")
        cmd.add_argument("--v4", type=Path, help="v0.5.0 V4 safetensors file")
    for cmd in (gen, bench):
        cmd.add_argument("--adapter", type=Path, required=True)
    for cmd in (fx, fit, gen, bench):
        cmd.add_argument("--out", type=Path, required=True, help="new output directory")
    for cmd in (fx, fit, gen):
        cmd.add_argument("--seed", type=int, default=42)
    return cli


def backbone(a):
    return Toy() if a.backend == "toy" else FrozenOmni.load(a.backend, a.vosr, a.v4)


@torch.no_grad()
def generate(a):
    if not a.adapter.is_file():
        raise FileNotFoundError(a.adapter)
    if a.backend == "toy" and a.prompt is not None:
        raise ValueError("toy only supports --draft")
    if a.backend != "toy" and (not a.vosr or (a.backend == "v4" and not a.v4)):
        raise ValueError("provide --vosr and, for V4, --v4 before generating")
    if a.backend != "toy" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = clock(torch.device("cpu"))
    draft = rgb(a.draft) if a.draft else draft_from_text(a.prompt, a.frontend, a.size, a.seed)
    size = (4 * draft.width, 4 * draft.height)
    check_box(a.box, size)
    drafted = clock(torch.device("cpu"))
    engine = backbone(a)
    head, text, spec = load_adapter(a.adapter, engine)
    ready = clock(engine.device)
    state = engine.prepare(draft, a.seed)
    base = images(engine.decode(state.base, state))[0]
    prepared = clock(engine.device)
    a.out.mkdir(parents=True, exist_ok=False)
    draft.save(a.out / "draft.png")
    base.save(a.out / "base.png")
    edits = []
    for n, detail in enumerate(a.detail):
        t = clock(engine.device)
        patch = render(engine, head, text, state, a.box, [detail], crop_only=True)[0]
        final = base.copy()
        final.paste(patch, tuple(a.box))
        edits.append(1000 * (clock(engine.device) - t))
        final.save(a.out / f"variant-{n:02d}.png")
    report = {
        "spec": spec,
        "size": size,
        "seed": a.seed,
        "box": a.box,
        "details": a.detail,
        "prompt": a.prompt,
        "frontend": a.frontend if a.prompt else "input_draft",
        "frontend_ms": 1000 * (drafted - start),
        "load_ms": 1000 * (ready - drafted),
        "base_ms": 1000 * (prepared - ready),
        "edits_ms": edits,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(engine.device)
        if engine.device.type == "cuda"
        else None,
    }
    write_json(a.out / "generation.json", report)
    return report


def main(argv=None):
    a = parser().parse_args(argv)
    if hasattr(a, "out") and a.out.exists():
        raise FileExistsError(f"use a new output directory: {a.out}")
    if getattr(a, "backend", None) == "toy":
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    if a.action == "fixtures":
        fixtures(a.out, a.counts, a.size, a.seed)
        print(a.out / "pairs.jsonl")
        return
    if a.action == "generate":
        result = generate(a)
    else:
        pairs, digest = read_pairs(a.data)
        if a.action == "check":
            result = {
                "sha256": digest,
                "splits": Counter(p.split for p in pairs),
                "groups": len({p.group for p in pairs}),
            }
        elif a.action == "train":
            encoder = a.encoder or ("bytes" if a.backend == "toy" else MINILM)
            if a.backend != "toy" and encoder == "bytes":
                raise ValueError("byte features are for fixtures only")
            result = train(
                pairs,
                digest,
                backbone(a),
                encoder,
                a.out,
                steps=a.steps,
                every=a.every,
                seed=a.seed,
                lr=a.lr,
                width=a.width,
                cache=a.cache,
            )
        else:
            controls = {
                key: getattr(a, key) for key in ("pid", "inpaint", "raw_control") if getattr(a, key)
            }
            result = evaluate(
                pairs, digest, backbone(a), a.adapter, a.out, a.split, controls, a.blind
            )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
