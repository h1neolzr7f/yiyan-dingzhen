"""Train an adapter without backpropagating through the generator, DiT or VAE."""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .backend import V4_SHA, images
from .data import Pair, rgb
from .model import DetailHead, Text, paired_loss, region


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def noise_seed(pair: Pair, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}:{pair.id}".encode()).hexdigest()[:15], 16)


def signature(backend, text, width, data_hash, seed):
    return {
        "format": "yiyan-detail-1",
        "backend": backend.name,
        "v4_sha256": V4_SHA if backend.name == "v4" else None,
        "channels": backend.channels,
        "hidden": backend.hidden,
        "encoder": text.name,
        "revision": text.revision,
        "text_dim": text.dim,
        "width": width,
        "data_sha256": data_hash,
        "seed": seed,
    }


def head_for(spec, device):
    return DetailHead(spec["channels"], spec["hidden"], spec["text_dim"], spec["width"]).to(device)


def load_adapter(path, backend, data_hash=None):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        spec = json.loads(f.metadata()["spec"])
    if data_hash is not None and data_hash != spec["data_sha256"]:
        raise ValueError("manifest or image content changed since training")
    if spec["backend"] != backend.name or spec["format"] != "yiyan-detail-1":
        raise ValueError("incompatible backend or checkpoint format")
    text = Text(spec["encoder"])
    if signature(backend, text, spec["width"], spec["data_sha256"], spec["seed"]) != spec:
        raise ValueError("adapter does not match the loaded models")
    model = head_for(spec, backend.device)
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.eval(), text, spec


def train(
    pairs,
    digest,
    backend,
    encoder: str,
    out: Path,
    *,
    steps: int,
    every: int,
    seed: int,
    lr: float,
    width: int,
    cache: int,
):
    train_set = [p for p in pairs if p.split == "train"]
    val = [p for p in pairs if p.split == "val"]
    if not train_set or not val:
        raise ValueError("need train and val splits")
    if steps <= 0 or every <= 0 or lr <= 0 or cache < 0:
        raise ValueError("check steps, validation interval, learning rate or cache size")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    text = Text(encoder)
    spec = signature(backend, text, width, digest, seed)
    model = head_for(spec, backend.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    out.mkdir(parents=True, exist_ok=False)
    log = {
        "spec": spec,
        "train_pairs": len(train_set),
        "val_pairs": len(val),
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "lr": lr,
        "every": every,
        "cache": cache,
        "torch": str(torch.__version__),
        "history": [],
    }

    @lru_cache(maxsize=cache)
    @torch.no_grad()
    def example(p: Pair):
        state = backend.prepare(rgb(p.draft), noise_seed(p, seed))
        patch = region(state, p.box, backend.stride)
        targets = torch.cat([patch.crop(backend.encode(rgb(file))).clone() for file in p.targets])
        # Keep only the ROI in the training cache. Inference retains the full canvas.
        patch.base = patch.base.clone()
        patch.base_canvas = None
        return patch, text(p.prompts, backend.device), targets

    def loss_for(pair):
        patch, cond, target = example(pair)
        return paired_loss(model(patch, *cond), target, patch)

    best = float("inf")

    def validate(step, train_loss=None):
        nonlocal best
        model.eval()
        with torch.no_grad():
            score = torch.stack([loss_for(p) for p in val]).mean()
        if not torch.isfinite(score):
            raise FloatingPointError("nonfinite validation loss")
        row = {"step": step, "validation_loss": score.item(), "train_loss": train_loss}
        log["history"].append(row)
        if row["validation_loss"] < best:
            best = row["validation_loss"]
            log["best_step"] = step
            tmp = out / "pending.safetensors"
            save_file(
                model.state_dict(), str(tmp), metadata={"spec": json.dumps(spec), "step": str(step)}
            )
            tmp.replace(out / "adapter.safetensors")
        print(json.dumps(row), flush=True)
        write_json(out / "train.json", log)
        model.train()

    validate(0)
    for i in range(steps):
        if i % len(train_set) == 0:
            rng.shuffle(train_set)
        opt.zero_grad(set_to_none=True)
        loss = loss_for(train_set[i % len(train_set)])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % every == 0 or i + 1 == steps:
            validate(i + 1, loss.item())
    example.cache_clear()
    return log


@torch.no_grad()
def render(backend, head, text, state, box, prompts, *, no_text=False, crop_only=False):
    patch = region(state, box, backend.stride)
    tokens, valid = text(prompts, backend.device)
    if no_text:
        tokens = torch.zeros_like(tokens[:, :1])
        valid = torch.ones_like(valid[:, :1])
    edited = patch.insert(head(patch, tokens, valid))
    if crop_only:
        return images(backend.decode_box(edited, state, box))
    return images(backend.decode(edited, state))


def protect(base, raw, box):
    """Hard guarantee on saved pixels. Evaluate raw drift independently."""
    image = base.copy()
    image.paste(raw.crop(box), box)
    return image
