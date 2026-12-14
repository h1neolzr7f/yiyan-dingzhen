"""No CUDA, remote weights, VOSR checkout or network needed."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from yiyan_dingzhen.detail.__main__ import main
from yiyan_dingzhen.detail.backend import FrozenOmni, Toy, one_step
from yiyan_dingzhen.detail.data import fixtures, read_pairs, rgb
from yiyan_dingzhen.detail.experiment import load_adapter, protect
from yiyan_dingzhen.detail.metrics import outside, score, summarize
from yiyan_dingzhen.detail.model import DetailHead, Text, paired_loss, region


@pytest.fixture
def corpus(tmp_path):
    out = tmp_path / "data"
    fixtures(out, (5, 2, 2), 64, 17)
    return out / "pairs.jsonl"


def test_cross_split_group_and_pixels(corpus):
    rows = list(map(json.loads, corpus.read_text().splitlines()))
    orig = rows[-1].copy()
    for key in ("group", "draft", "id"):
        rows[-1] = dict(orig)
        rows[-1][key] = rows[0][key]
        corpus.write_text("\n".join(map(json.dumps, rows)))
        with pytest.raises(ValueError, match="cross-split|duplicate"):
            read_pairs(corpus)


def test_registration_and_weak_labels(corpus):
    p = read_pairs(corpus)[0][0]
    a = rgb(p.targets[0])
    a.save(p.targets[1])
    with pytest.raises(ValueError, match="no target difference"):
        read_pairs(corpus)
    a.putpixel((0, 0), (0, 0, 0))
    a.putpixel(tuple(p.box[:2]), (0, 0, 0))
    a.save(p.targets[1])
    with pytest.raises(ValueError, match="outside"):
        read_pairs(corpus)
    a.resize((32, 32)).save(p.targets[1])
    with pytest.raises(ValueError, match="4x"):
        read_pairs(corpus)


def test_zero_init_gradients_and_region_isolation():
    torch.manual_seed(2)
    engine = Toy()
    state = engine.prepare(Image.new("RGB", (18, 16)), 3)
    patch = region(state, (5, 7, 25, 26), 2)
    text = Text("bytes")
    tokens, valid = text(["星", "blue pin"], engine.device)
    head = DetailHead(12, 12, 256, 16)
    pred = head(patch, tokens, valid)
    assert torch.equal(patch.insert(pred), state.base.expand(2, -1, -1, -1))
    target = torch.cat((torch.zeros_like(pred[:1]), torch.ones_like(pred[:1])))
    opt = torch.optim.Adam(head.parameters(), lr=0.003)
    paired_loss(pred, target, patch).backward()
    assert head.out[-1].weight.grad.abs().sum() > 0
    assert state.base.grad is None and state.hidden.grad is None
    opt.step()
    new = patch.insert(head(patch, tokens, valid))
    assert not torch.equal(new[0], new[1])
    new[..., patch.y, patch.x] = patch.base
    assert torch.equal(new, state.base.expand_as(new))
    with pytest.raises(ValueError, match="masked"):
        head(patch, tokens, valid & False)
    with pytest.raises(ValueError, match="invalid box"):
        region(state, (10, 0, 73, 1), 2)


def test_overlapping_tiles_share_noise_and_remove_hook():
    class Echo(torch.nn.Module):
        hidden_size = 3

        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, z, t, r, visual):
            assert t.item() == 1 and r.item() == 0 and visual == 42
            self.blocks[0](z[:, :3, ::2, ::2].flatten(2).transpose(1, 2))
            return 0.1 * z[:, :3] - 0.2 * z[:, 3:]

    model = Echo()
    z = torch.randn(1, 3, 8, 10)
    eps = torch.randn_like(z)
    config = (model, z, eps, 2, [0, 2], [0, 4], torch.ones(1, 1, 6, 6))
    base, hidden = one_step(*config, lambda *_: 42)
    torch.testing.assert_close(base, eps - (0.1 * z - 0.2 * eps))
    torch.testing.assert_close(hidden, z[:, :, ::2, ::2])
    with pytest.raises(ZeroDivisionError):
        one_step(*config, lambda *_: 1 / 0)
    assert not model.blocks[-1]._forward_hooks
    with pytest.raises(ValueError, match="coverage"):
        one_step(model, z, eps, 2, [0], [0], torch.ones(1, 1, 6, 6), lambda *_: 42)


def test_no_silent_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrozenOmni.load("v4", tmp_path, None)
    weights = tmp_path / "wrong.safetensors"
    weights.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        FrozenOmni.load("v4", tmp_path, weights)


def test_correct_both_and_outside(corpus):
    p = read_pairs(corpus)[0][0]
    a, b = map(rgb, p.targets)
    assert score([a, b], [a, b], p.box)["both"] == 1
    assert score([a, a], [a, b], p.box)["both"] == 0
    assert score([b, a], [a, b], p.box)["hits"] == 0
    raw = Image.new("RGB", a.size)
    assert outside([raw], a, p.box)["mae"] > 0
    assert outside([protect(a, raw, p.box)], a, p.box)["maximum"] == 0
    with pytest.raises(ValueError, match="same-sized"):
        score([a, b.resize((1, 1))], [a, b], p.box)


def test_gate_counts_groups_not_rows_and_rejects_parity():
    def row(i):
        return {
            "group": str(i),
            "source": "real",
            "size": [2048, 2048],
            "methods": {
                k: {"both": int(k == "detail"), "hits": int(k == "detail"), "roi_mae": 1.0}
                for k in ("detail", "base", "pid", "inpaint", "raw_control", "muted", "swapped")
            },
            "outside_raw": {"mae": 0.1},
            "outside_final": {"maximum": 0},
        }

    rows = [row(i) for i in range(100)]
    assert summarize(rows, "v4", "test")["gate"] == "needs_blind_and_cost_review"
    for bad in (rows[:2] * 50, rows[:99]):
        assert summarize(bad, "v4", "test")["gate"] == "hold"
    for r in rows:
        r["methods"]["inpaint"]["both"] = 1
    assert summarize(rows, "v4", "test")["gate"] == "hold"


def test_cli_train_eval_and_generate(corpus, tmp_path):
    def run(*args):
        main(list(map(str, args)))

    out = tmp_path / "model"
    run("check", "--data", corpus)
    run(
        "train",
        "--backend",
        "toy",
        "--data",
        corpus,
        "--steps",
        20,
        "--every",
        10,
        "--lr",
        0.003,
        "--width",
        16,
        "--cache",
        8,
        "--out",
        out,
    )
    ckpt = out / "adapter.safetensors"
    common = ("--adapter", ckpt, "--backend", "toy")
    log = json.loads((out / "train.json").read_text())
    assert log["best_step"] > 0 and log["train_pairs"] == 5 and log["val_pairs"] == 2
    with pytest.raises(ValueError, match="content changed"):
        load_adapter(ckpt, Toy(), "stale")
    results = tmp_path / "eval"
    run("eval", *common, "--data", corpus, "--split", "test", "--out", results, "--blind")
    report = json.loads((results / "results.json").read_text())
    assert report["summary"]["pairs"] == 2
    assert report["summary"]["gate"] == "hold"
    assert report["summary"]["final_outside_max"] == 0
    assert report["summary"]["methods"]["swapped"]["both"] == 0
    assert len(list((results / "blind").glob("*.png"))) == 8
    assert not (results / "blind" / "private_key.json").exists()
    generation = tmp_path / "gen"
    pair = read_pairs(corpus)[0][-1]
    run(
        "generate",
        *common,
        "--draft",
        pair.draft,
        "--box",
        *pair.box,
        "--detail",
        "red disc",
        "--detail",
        "blue disc",
        "--out",
        generation,
    )
    variants = [rgb(file) for file in sorted(generation.glob("variant*.png"))]
    assert len(variants) == 2 and not np.array_equal(*variants)
    assert outside(variants, rgb(generation / "base.png"), pair.box)["maximum"] == 0
    with pytest.raises(FileExistsError):
        run("fixtures", "--out", generation)


def test_control_crop_and_paste(monkeypatch):
    from types import SimpleNamespace

    from scripts.detail_inpaint import inpaint, square

    base = Image.new("RGB", (2048, 1536), (85, 98, 123))
    box = (2000, 1400, 2048, 1536)
    assert square(base.size, box) == (1024, 512, 2048, 1536)
    with pytest.raises(ValueError, match="fitting"):
        square(base.size, (10, 10, 1040, 123))
    generator = torch.Generator()
    monkeypatch.setattr(torch, "Generator", lambda **kw: generator)

    def pipe(**kwargs):
        assert kwargs["image"].size == (1024, 1024)
        assert kwargs["mask_image"].getbbox() == (976, 888, 1024, 1024)
        return SimpleNamespace(images=[Image.new("RGB", (1024, 1024), "blue")])

    result = inpaint(pipe, base, box, "blue", 42)
    assert result.getpixel((2001, 1401)) == (0, 0, 255)
    assert result.getpixel((1999, 1401)) == (85, 98, 123)


def test_eval_compares_external_images_and_rejects_missing(corpus, tmp_path):
    from yiyan_dingzhen.detail.evaluate import evaluate
    from yiyan_dingzhen.detail.experiment import train

    pairs, digest = read_pairs(corpus)
    train(
        pairs,
        digest,
        Toy(),
        "bytes",
        tmp_path / "fit",
        steps=2,
        every=2,
        seed=0,
        lr=0.003,
        width=16,
        cache=0,
    )
    args = (pairs, digest, Toy(), tmp_path / "fit" / "adapter.safetensors")
    with pytest.raises(FileNotFoundError):
        evaluate(*args, tmp_path / "missing", "test", {"pid": tmp_path})
    result = evaluate(*args, tmp_path / "external", "test", {"inpaint": corpus.parent})
    with pytest.raises(ValueError, match="raw ablation"):
        evaluate(*args, tmp_path / "same", "test", {"raw_control": tmp_path / "external"})
    assert result["methods"]["inpaint"]["both"] == 1
    assert result["gate"] == "hold"
