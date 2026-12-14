"""Paired counterfactual test. Pixel alignment is required for this diagnostic."""

from __future__ import annotations

import numpy as np

from .data import check_box


def score(outputs, targets, box):
    if (
        len(outputs) != 2
        or len(targets) != 2
        or any(im.size != targets[0].size for im in (*outputs, *targets))
    ):
        raise ValueError("need two same-sized predictions and references")
    check_box(box, targets[0].size)
    a, b = (np.asarray(im.crop(box), dtype=np.float32) for im in targets)
    support = np.max(np.abs(a - b), axis=-1) >= 8
    if not support.any():
        raise ValueError("reference difference is below 8/255 everywhere")
    gap = float(np.abs(a - b)[support].mean())
    hits = []
    errors = []
    for im, right, wrong in zip(outputs, (a, b), (b, a)):
        pred = np.asarray(im.crop(box), dtype=np.float32)
        error = np.abs(pred - right)
        correct = float(error[support].mean())
        other = float(np.abs(pred - wrong)[support].mean())
        hits.append(correct <= 0.5 * gap and other - correct >= 0.1 * gap)
        errors.append(float(error.mean()))
    return {
        "both": int(all(hits)),
        "hits": sum(hits) / 2,
        "roi_mae": float(np.mean(errors)),
        "support_pixels": int(support.sum()),
    }


def outside(outputs, base, box):
    """Report pre-composite drift separately from the enforced output guarantee."""
    l, t, r, b = box
    check_box(box, base.size)
    before = np.asarray(base)
    values = []
    for image in outputs:
        delta = np.abs(np.asarray(image).astype(np.int16) - before)
        delta[t:b, l:r] = 0
        n = base.width * base.height - (r - l) * (b - t)
        values.append((float(delta.sum() / (3 * n)), int(delta.max())))
    return {"mae": float(np.mean([v[0] for v in values])), "maximum": max(v[1] for v in values)}


def paired_ci(differences):
    """Percentile interval over independent source groups, not images or seeds."""
    delta = np.array(differences, dtype=float)
    rng = np.random.default_rng(50)
    samples = [rng.choice(delta, size=(100, len(delta))).mean(1) for _ in range(20)]
    return (np.quantile(np.concatenate(samples), [0.025, 0.975]) * 100).tolist()


def summarize(rows, backend, split):
    if not rows:
        raise ValueError("empty evaluation split")
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    methods = {}
    scores = {}
    for method in rows[0]["methods"]:
        metrics = {}
        for metric in ("both", "hits", "roi_mae"):
            values = np.array(
                [
                    np.mean([r["methods"][method][metric] for r in group])
                    for group in groups.values()
                ]
            )
            metrics[metric] = float(values.mean())
            if metric == "both":
                scores[method] = values
        methods[method] = metrics
    deltas = {}
    for method, values in scores.items():
        if method == "detail":
            continue
        delta = scores["detail"] - values
        deltas[method] = {"gain_pp": float(delta.mean() * 100), "ci95_pp": paired_ci(delta)}
    reasons = []
    if backend != "v4" or split != "test" or any(r["source"] != "real" for r in rows):
        reasons.append("requires V4 on real held-out test data")
    if len(groups) < 100:
        reasons.append("fewer than 100 independent groups")
    if any(min(r["size"]) < 2048 for r in rows):
        reasons.append("not all images reach 2K on the short edge")
    if not {"pid", "inpaint"}.issubset(methods):
        reasons.append("missing external PiD or inpainting control")
    if "raw_control" not in methods:
        reasons.append("missing separately trained raw VOSR2 ablation")
    if any(d["gain_pp"] < 20 or d["ci95_pp"][0] <= 0 for d in deltas.values()):
        reasons.append("pair gain below 20 pp or interval includes zero against a control")
    if methods["detail"]["roi_mae"] > min(m["roi_mae"] for m in methods.values()):
        reasons.append("ROI error regressed against a control")
    drift = max(r["outside_final"]["maximum"] for r in rows)
    if drift:
        reasons.append("saved output changed pixels outside box")
    return {
        "pairs": len(rows),
        "groups": len(groups),
        "methods": methods,
        "vs": deltas,
        "raw_outside_mae": float(np.mean([r["outside_raw"]["mae"] for r in rows])),
        "final_outside_max": drift,
        "gate": "hold" if reasons else "needs_blind_and_cost_review",
        "reasons": reasons,
    }
