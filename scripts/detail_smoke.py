"""Download-free by default. Optional multilingual paraphrase/translation probes."""

import argparse
import json
from pathlib import Path

import torch

from yiyan_dingzhen.detail.backend import Toy
from yiyan_dingzhen.detail.data import fixtures, read_pairs, rgb
from yiyan_dingzhen.detail.evaluate import evaluate
from yiyan_dingzhen.detail.experiment import load_adapter, render, train, write_json
from yiyan_dingzhen.detail.metrics import score
from yiyan_dingzhen.detail.model import MINILM


def run(out, use_minilm=False):
    torch.set_num_threads(2)
    engine = Toy()
    out.mkdir(parents=True, exist_ok=False)
    fixtures(out / "fixtures", (24, 6, 6), 96, 42)
    pairs, digest = read_pairs(out / "fixtures" / "pairs.jsonl")
    stats = train(
        pairs,
        digest,
        engine,
        MINILM if use_minilm else "bytes",
        out / "fit",
        steps=100,
        every=20,
        seed=42,
        lr=0.002 if use_minilm else 0.003,
        width=32,
        cache=32,
    )
    checkpoint = out / "fit" / "adapter.safetensors"
    summary = evaluate(pairs, digest, engine, checkpoint, out / "eval", "test", {})
    if summary["gate"] != "hold" or summary["final_outside_max"] or stats["best_step"] == 0:
        raise RuntimeError("invalid positive control")
    if summary["methods"]["detail"]["both"] < 0.8 or summary["methods"]["swapped"]["both"] != 0:
        raise RuntimeError("could not learn the fixture task or failed swap control")
    report = {
        "scope": "CPU synthetic 96px two-color discs only. No VOSR, Z-Image or GPU claims.",
        "torch": str(torch.__version__),
        "data_sha256": digest,
        "text": stats["spec"]["encoder"],
        "revision": stats["spec"]["revision"],
        "parameters": stats["parameters"],
        "best_step": stats["best_step"],
        "history": stats["history"],
        "test_pairs": summary["pairs"],
        "methods": summary["methods"],
        "gate": summary["gate"],
        "raw_outside_mae": summary["raw_outside_mae"],
        "final_outside_max": summary["final_outside_max"],
    }
    if use_minilm:
        head, text, _ = load_adapter(checkpoint, engine, digest)
        report["wording_probes"] = {}
        for words in (
            ("a red circle", "a blue circle"),
            ("红色圆盘", "蓝色圆盘"),
            ("蓝色以外的红色圆形", "红色以外的蓝色圆形"),
        ):
            hits = 0
            for p in pairs:
                if p.split != "test":
                    continue
                state = engine.prepare(rgb(p.draft), 42)
                prompts = [words[int(word == "blue disc")] for word in p.prompts]
                raw = render(engine, head, text, state, p.box, prompts)
                hits += score(raw, list(map(rgb, p.targets)), p.box)["both"]
            report["wording_probes"][" / ".join(words)] = hits
    write_json(out / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minilm", action="store_true")
    args = parser.parse_args()
    run(args.out, args.minilm)
