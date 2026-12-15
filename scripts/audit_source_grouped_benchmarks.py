#!/usr/bin/env python3
"""Reproducible local-comparison audit for Yiyan-Dingzhen benchmarks under AGENTS.md.

Generates:
  1. benchmarks/round7b_source_group_ids.json
  2. benchmarks/source_grouped_audit_v2.json
  3. benchmarks/judge_handoff/plan_external_unseen.json
  4. benchmarks/judge_handoff/development_sources.json
  5. benchmarks/judge_handoff/README.md

Zero neural network inference on mini-host CPU.
Zero forged `--live` judge/observer keys (disposable demo-only schema checks in tempdir only).
All outputs explicitly carry verification_scope="local_comparison" and
eligible_for_certification=false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import fmean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
HANDOFF_DIR = BENCH_DIR / "judge_handoff"

ROUND7B_PATH = BENCH_DIR / "round7b_6bucket_results.json"
GROUP_IDS_PATH = BENCH_DIR / "round7b_source_group_ids.json"
AUDIT_OUT_PATH = BENCH_DIR / "source_grouped_audit_v2.json"
PLAN_OUT_PATH = HANDOFF_DIR / "plan_external_unseen.json"
DEV_SOURCES_OUT_PATH = HANDOFF_DIR / "development_sources.json"
HANDOFF_README_PATH = HANDOFF_DIR / "README.md"

PIPELINE_BIN_DIR = Path(
    "/home/ding/.gemini/antigravity-cli/scratch/autonomous-research-pipeline/bin"
)


def _resolve_tool(name: str) -> str:
    candidate = PIPELINE_BIN_DIR / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / name
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    raise FileNotFoundError(f"Required CLI tool not found: {name}")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_json_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, Any, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    parsed: Any = None
    if proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError:
            parsed = {"raw_stdout": proc.stdout.strip()}
    return proc.returncode, parsed, proc.stderr.strip()


def extract_round7b_group_ids(round7b: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Extract deterministic 44 slice_id -> 12 source_id mapping and verify parity across all methods."""
    generations = round7b["generations"]
    reference_mapping: dict[str, str] | None = None
    for gen_name, gen_data in generations.items():
        mapping: dict[str, str] = {}
        for bucket in sorted(gen_data["per_image"].keys()):
            for obs in gen_data["per_image"][bucket]:
                src = obs["image"]
                slice_id = f"{bucket}-{src}"
                if slice_id in mapping:
                    raise ValueError(f"Duplicate slice_id {slice_id} in {gen_name}")
                mapping[slice_id] = src
        if reference_mapping is None:
            reference_mapping = mapping
        elif mapping != reference_mapping:
            raise ValueError(f"Slice/source mismatch in generation {gen_name}")
    assert reference_mapping is not None
    ordered = dict(sorted(reference_mapping.items()))
    unique_sources = sorted(set(ordered.values()))
    if len(ordered) != 44 or len(unique_sources) != 12:
        raise ValueError(
            f"Expected 44 slices -> 12 unique sources, got {len(ordered)} -> {len(unique_sources)}"
        )
    return ordered, unique_sources


def _extract_round7b_metric_map(
    round7b: dict[str, Any], generation: str, metric: str
) -> dict[str, float]:
    out: dict[str, float] = {}
    per_image = round7b["generations"][generation]["per_image"]
    for bucket in sorted(per_image.keys()):
        for obs in per_image[bucket]:
            slice_id = f"{bucket}-{obs['image']}"
            out[slice_id] = float(obs[metric])
    return dict(sorted(out.items()))


def _run_grade_pair(
    harness_bin: str,
    base_map: dict[str, float],
    cand_map: dict[str, float],
    *,
    lower_is_better: bool,
    primary_metric: str,
    baseline_id: str,
    candidate_id: str,
    group_ids_path: Path | None,
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        base_file = tmp_dir / "base.json"
        cand_file = tmp_dir / "cand.json"
        base_file.write_text(json.dumps(base_map, sort_keys=True), encoding="utf-8")
        cand_file.write_text(json.dumps(cand_map, sort_keys=True), encoding="utf-8")
        cmd = [
            harness_bin,
            "grade",
            "--baseline-samples",
            str(base_file),
            "--candidate-samples",
            str(cand_file),
            "--primary-metric",
            primary_metric,
            "--baseline-id",
            baseline_id,
            "--candidate-id",
            candidate_id,
            "--resamples",
            str(resamples),
            "--seed",
            str(seed),
            "--json",
        ]
        if lower_is_better:
            cmd.append("--lower-is-better")
        if group_ids_path is not None:
            cmd.extend(["--group-ids", str(group_ids_path)])
        rc, payload, stderr = _run_json_cmd(cmd)
        if not isinstance(payload, dict) or "bootstrap" not in payload:
            raise RuntimeError(
                f"research-harness grade failed (rc={rc}): stderr={stderr}, payload={payload}"
            )
        boot = payload["bootstrap"]
        ci_width = (
            round(float(boot["ci_high"]) - float(boot["ci_low"]), 6)
            if boot.get("ci_low") is not None and boot.get("ci_high") is not None
            else None
        )
        return {
            "exit_code": rc,
            "verdict": payload["verdict"],
            "analysis_unit": payload["analysis_unit"],
            "verification_scope": payload["verification_scope"],
            "n": boot["n"],
            "raw_n": boot["raw_n"],
            "unique_n": boot["unique_n"],
            "baseline_mean": round(float(boot["baseline_mean"]), 6),
            "candidate_mean": round(float(boot["candidate_mean"]), 6),
            "raw_delta": round(float(boot["raw_delta"]), 6),
            "mean_improvement": round(float(boot["mean_improvement"]), 6),
            "ci95_low": round(float(boot["ci_low"]), 6) if boot["ci_low"] is not None else None,
            "ci95_high": round(float(boot["ci_high"]), 6) if boot["ci_high"] is not None else None,
            "ci95_width": ci_width,
            "p_value": round(float(boot["p_value"]), 6) if boot["p_value"] is not None else None,
            "classification": boot["classification"],
            "significant_improvement": boot["classification"] == "SIGNIFICANT_WIN",
            "significant_regression": boot["classification"] == "SIGNIFICANT_REGRESSION",
        }


def audit_round7b_grade_comparison(
    harness_bin: str,
    round7b: dict[str, Any],
    group_ids: dict[str, str],
    group_ids_path: Path,
) -> dict[str, Any]:
    """Run REAL research-harness grade on raw_n=44 vs source-grouped n=12 across metrics & candidates."""
    baseline = "RealESRGAN_x4"
    candidates = [g for g in round7b["generations"].keys() if g != baseline]
    metrics_spec = [
        ("lpips", True, "distance"),
        ("psnr_y", False, "dB"),
        ("ssim_y", False, "index"),
        ("halo_pct", True, "%"),
        ("ocr_stroke_iou", False, "IoU"),
        ("chroma_drift", True, "index"),
    ]

    comparisons: dict[str, Any] = {}
    for cand in candidates:
        cand_entry: dict[str, Any] = {
            "median_ms_512_baseline": round(float(round7b["generations"][baseline]["median_ms_512"]), 2),
            "median_ms_512_candidate": round(float(round7b["generations"][cand]["median_ms_512"]), 2),
            "latency_ratio_vs_baseline": round(
                float(round7b["generations"][cand]["median_ms_512"])
                / float(round7b["generations"][baseline]["median_ms_512"]),
                3,
            ),
            "metrics": {},
        }
        for metric, lower_is_better, unit in metrics_spec:
            base_map = _extract_round7b_metric_map(round7b, baseline, metric)
            cand_map = _extract_round7b_metric_map(round7b, cand, metric)
            raw_res = _run_grade_pair(
                harness_bin,
                base_map,
                cand_map,
                lower_is_better=lower_is_better,
                primary_metric=metric,
                baseline_id=baseline,
                candidate_id=cand,
                group_ids_path=None,
            )
            grp_res = _run_grade_pair(
                harness_bin,
                base_map,
                cand_map,
                lower_is_better=lower_is_better,
                primary_metric=metric,
                baseline_id=baseline,
                candidate_id=cand,
                group_ids_path=group_ids_path,
            )

            # Exact slice-level & source-level win/tie/loss counts
            sign = -1.0 if lower_is_better else 1.0
            slice_deltas = [(cand_map[k] - base_map[k]) * sign for k in base_map]
            by_src_base: dict[str, list[float]] = {}
            by_src_cand: dict[str, list[float]] = {}
            for sid, src in group_ids.items():
                by_src_base.setdefault(src, []).append(base_map[sid])
                by_src_cand.setdefault(src, []).append(cand_map[sid])
            src_deltas = [
                (fmean(by_src_cand[src]) - fmean(by_src_base[src])) * sign
                for src in sorted(by_src_base)
            ]
            width_ratio = (
                round(grp_res["ci95_width"] / raw_res["ci95_width"], 3)
                if raw_res["ci95_width"] and grp_res["ci95_width"] is not None
                else None
            )
            cand_entry["metrics"][metric] = {
                "unit": unit,
                "goal": "min" if lower_is_better else "max",
                "raw_n44_inflated": raw_res,
                "source_grouped_n12": grp_res,
                "ci_width_ratio_grouped_over_raw": width_ratio,
                "verdict_changed": raw_res["verdict"] != grp_res["verdict"],
                "slice_counts_44": {
                    "improved": sum(d > 0 for d in slice_deltas),
                    "tied": sum(d == 0 for d in slice_deltas),
                    "regressed": sum(d < 0 for d in slice_deltas),
                },
                "source_counts_12": {
                    "improved": sum(d > 0 for d in src_deltas),
                    "tied": sum(d == 0 for d in src_deltas),
                    "regressed": sum(d < 0 for d in src_deltas),
                },
            }
        comparisons[f"{cand}_vs_{baseline}"] = cand_entry

    # Also compare GeoFusion-v16.1-FastExit vs GeoFusion-v15-OracleRouter & RealPLKSR on LPIPS
    extra_pairs = [
        ("GeoFusion-v16.1-FastExit", "GeoFusion-v15-OracleRouter"),
        ("GeoFusion-v16.1-FastExit", "4xNomosWebPhoto_RealPLKSR"),
        ("GeoFusion-v16.1-XiXing", "GeoFusion-v15-OracleRouter"),
    ]
    extra_lpips: dict[str, Any] = {}
    for cand, ref in extra_pairs:
        base_map = _extract_round7b_metric_map(round7b, ref, "lpips")
        cand_map = _extract_round7b_metric_map(round7b, cand, "lpips")
        raw_res = _run_grade_pair(
            harness_bin,
            base_map,
            cand_map,
            lower_is_better=True,
            primary_metric="lpips",
            baseline_id=ref,
            candidate_id=cand,
            group_ids_path=None,
        )
        grp_res = _run_grade_pair(
            harness_bin,
            base_map,
            cand_map,
            lower_is_better=True,
            primary_metric="lpips",
            baseline_id=ref,
            candidate_id=cand,
            group_ids_path=group_ids_path,
        )
        extra_lpips[f"{cand}_vs_{ref}"] = {
            "raw_n44_inflated": raw_res,
            "source_grouped_n12": grp_res,
            "ci_width_ratio_grouped_over_raw": round(
                grp_res["ci95_width"] / raw_res["ci95_width"], 3
            )
            if raw_res["ci95_width"]
            else None,
            "verdict_changed": raw_res["verdict"] != grp_res["verdict"],
        }

    # Sub-population decomposition: DIV2K natural photos (B0..B4, n=8 sources, 40 slices) vs B5 UI/Manga (n=4 sources, 4 slices)
    div2k_buckets = ["B0_clean_4x", "B1_double_jpeg", "B2_high_iso", "B3_motion_blur", "B4_row4_triple_hell"]
    subpop: dict[str, Any] = {"div2k_B0_to_B4_n8_sources_40_slices": {}, "B5_ui_text_manga_n4_sources_4_slices": {}, "per_bucket_lpips_vs_RealESRGAN_x4": {}}
    for cand in candidates:
        # DIV2K n=8 sources
        div2k_group_ids = {
            sid: src for sid, src in group_ids.items() if sid.split("-", 1)[0] in div2k_buckets
        }
        with tempfile.TemporaryDirectory() as tmp:
            gpath = Path(tmp) / "div2k_groups.json"
            gpath.write_text(json.dumps(div2k_group_ids, sort_keys=True), encoding="utf-8")
            b_full = _extract_round7b_metric_map(round7b, baseline, "lpips")
            c_full = _extract_round7b_metric_map(round7b, cand, "lpips")
            b_div = {k: b_full[k] for k in div2k_group_ids}
            c_div = {k: c_full[k] for k in div2k_group_ids}
            subpop["div2k_B0_to_B4_n8_sources_40_slices"][cand] = _run_grade_pair(
                harness_bin,
                b_div,
                c_div,
                lower_is_better=True,
                primary_metric="lpips",
                baseline_id=baseline,
                candidate_id=cand,
                group_ids_path=gpath,
            )
        # B5 n=4 sources (too small for bootstrap CI since n < 5; report exact per-source point values!)
        b5_base = [obs["lpips"] for obs in round7b["generations"][baseline]["per_image"]["B5_ui_text_manga"]]
        b5_cand = [obs["lpips"] for obs in round7b["generations"][cand]["per_image"]["B5_ui_text_manga"]]
        subpop["B5_ui_text_manga_n4_sources_4_slices"][cand] = {
            "n_sources": 4,
            "note": "n=4 < 5: no bootstrap CI reported per EVIDENCE.md; raw mean only",
            "baseline_mean_lpips": round(fmean(b5_base), 6),
            "candidate_mean_lpips": round(fmean(b5_cand), 6),
            "delta_lpips_cand_minus_base": round(fmean(b5_cand) - fmean(b5_base), 6),
            "improved_sources": sum(c < b for b, c in zip(b5_base, b5_cand)),
            "regressed_sources": sum(c > b for b, c in zip(b5_base, b5_cand)),
        }
        per_bucket = {}
        for bucket in sorted(round7b["generations"][baseline]["buckets"].keys()):
            b_val = float(round7b["generations"][baseline]["buckets"][bucket]["lpips"])
            c_val = float(round7b["generations"][cand]["buckets"][bucket]["lpips"])
            per_bucket[bucket] = {
                "baseline_lpips": round(b_val, 4),
                "candidate_lpips": round(c_val, 4),
                "improvement_lpips": round(b_val - c_val, 4),
                "outcome": "better" if c_val < b_val else ("worse" if c_val > b_val else "equal"),
            }
        subpop["per_bucket_lpips_vs_RealESRGAN_x4"][cand] = per_bucket

    return {
        "baseline": baseline,
        "raw_slices": 44,
        "independent_sources": 12,
        "source_composition": "8 DIV2K photos x 5 degradation buckets (B0..B4 = 40 slices) + 4 UI/Manga images x 1 bucket (B5 = 4 slices)",
        "vs_RealESRGAN_x4": comparisons,
        "extra_lpips_pairs": extra_lpips,
        "subpopulation_decomposition": subpop,
    }


def _compute_worst_case(cases: dict[str, Any]) -> dict[str, Any] | None:
    scored = [
        (name, row)
        for name, row in cases.items()
        if isinstance(row, dict) and "improvement" in row
    ]
    if not scored:
        return None
    worst_name, worst_row = min(scored, key=lambda kv: kv[1]["improvement"])
    return {
        "scenario": worst_name,
        "outcome": worst_row["outcome"],
        "baseline": worst_row["baseline"],
        "candidate": worst_row["candidate"],
        "improvement": round(float(worst_row["improvement"]), 6),
        "regressions": {k: round(float(v), 6) for k, v in worst_row.get("regressions", {}).items()},
    }


def audit_supported_projects_and_claims(harness_bin: str) -> dict[str, Any]:
    """Run research-harness project & claim-check (summary, all-improve, no-regression) on all supported JSONs."""
    supported_files = [
        "round7b_6bucket_results.json",
        "yiyan_omni_v4_results.json",
        "yiyan_omni_v3_results.json",
    ]
    project_reports: dict[str, Any] = {}
    claim_checks: dict[str, Any] = {}

    for fname in supported_files:
        fpath = BENCH_DIR / fname
        rc, proj, stderr = _run_json_cmd([harness_bin, "project", "--input", str(fpath), "--json"])
        if rc != 0 or not isinstance(proj, dict):
            raise RuntimeError(f"project failed on {fname}: rc={rc}, stderr={stderr}")
        project_reports[fname] = {
            "exit_code": rc,
            "source_sha256": proj.get("source_sha256"),
            "status": proj.get("status"),
            "evidence_scope": proj.get("evidence_scope"),
            "eligible_for_certification": proj.get("eligible_for_certification"),
            "studies": [
                {
                    "id": s["id"],
                    "baseline": s["baseline"],
                    "primary": s["primary"],
                    "unit": s["unit"],
                    "control": s["control"],
                    "num_cases": len(s["cases"]),
                    "cases_frontier": {k: v["frontier"] for k, v in s["cases"].items()},
                }
                for s in proj["studies"]
            ],
        }

        file_claims: dict[str, Any] = {}
        for study in proj["studies"]:
            sid = study["id"]
            baseline = study["baseline"]
            cands = sorted(
                {
                    cname
                    for case in study["cases"].values()
                    for cname in case["candidates"].keys()
                    if cname != baseline
                }
            )
            study_claims: dict[str, Any] = {}
            for cand in cands:
                cand_claims: dict[str, Any] = {}
                for claim_name in ("summary", "all-improve", "no-regression"):
                    crc, cdata, cstderr = _run_json_cmd(
                        [
                            harness_bin,
                            "claim-check",
                            "--input",
                            str(fpath),
                            "--study",
                            sid,
                            "--candidate",
                            cand,
                            "--claim",
                            claim_name,
                            "--json",
                        ]
                    )
                    if not isinstance(cdata, dict) or "counts" not in cdata:
                        raise RuntimeError(
                            f"claim-check failed on {fname} {sid}/{cand}/{claim_name}: rc={crc}, stderr={cstderr}"
                        )
                    entry: dict[str, Any] = {
                        "exit_code": crc,
                        "supported_in_input": cdata["supported_in_input"],
                        "baseline": cdata["baseline"],
                        "primary": cdata["primary"],
                        "counts": cdata["counts"],
                        "regressions": cdata["regressions"],
                        "blocked_cases": cdata["blocked_cases"],
                        "worst_case": _compute_worst_case(cdata["cases"]),
                    }
                    if claim_name == "summary":
                        entry["cases"] = {
                            k: {
                                "outcome": v.get("outcome"),
                                "baseline": v.get("baseline"),
                                "candidate": v.get("candidate"),
                                "improvement": round(float(v["improvement"]), 6)
                                if "improvement" in v
                                else None,
                                "regressions": list(v.get("regressions", {}).keys()),
                            }
                            for k, v in cdata["cases"].items()
                        }
                    cand_claims[claim_name] = entry
                study_claims[cand] = cand_claims
            file_claims[sid] = study_claims
        claim_checks[fname] = file_claims

    return {
        "supported_archives": supported_files,
        "project_reports": project_reports,
        "claim_checks": claim_checks,
    }


def audit_v4_character_height_and_realstrip_stratification() -> dict[str, Any]:
    """Stratify yiyan_omni_v4_results.json OCR scenarios by character-height & RealStrip regime."""
    v4 = json.loads((BENCH_DIR / "yiyan_omni_v4_results.json").read_text(encoding="utf-8"))
    strata = {
        "realstrip_2.5px_hard": ["T8_D4_RealStrip"],
        "tiny_ui_3.5px": ["R7_TinyUI_3.5px"],
        "complex_hanzi_5px": ["T6_Complex_Hanzi"],
        "ood_multifont": ["T9_OOD_MultiFont"],
        "hard_digits_eq": ["T7_Hard_Digits_Eq"],
        "standard_ui_doc_manga_14_to_18px": [
            "T1_CodeUI_18px",
            "T2_Manga_Bubble_BW",
            "T3_Signboard_JPEG",
            "T4_Mixed_CJK_Doc",
            "T5_DarkMode_UI",
        ],
    }
    models = ["VOSR2_Raw", "Yiyan_OmniV3", "Yiyan_OmniV4", "Yiyan_OmniV4_Anti2"]
    out: dict[str, Any] = {}
    for stratum, scens in strata.items():
        per_model = {}
        for m in models:
            v5_vals = [float(v4["ocr_per_scenario"][s][m]["ppocr_v5_acc"]) for s in scens]
            v4_vals = [float(v4["ocr_per_scenario"][s][m]["rapidocr_v4_acc"]) for s in scens]
            halo_vals = [float(v4["ocr_per_scenario"][s][m]["halo_pct"]) for s in scens]
            psnr_vals = [float(v4["ocr_per_scenario"][s][m]["psnr"]) for s in scens]
            per_model[m] = {
                "ppocr_v5_acc_mean": round(fmean(v5_vals), 4),
                "rapidocr_v4_acc_mean": round(fmean(v4_vals), 4),
                "halo_pct_mean": round(fmean(halo_vals), 2),
                "psnr_mean": round(fmean(psnr_vals), 2),
            }
        v4_vs_v3_v5 = round(
            per_model["Yiyan_OmniV4"]["ppocr_v5_acc_mean"]
            - per_model["Yiyan_OmniV3"]["ppocr_v5_acc_mean"],
            4,
        )
        v4_vs_v3_v4 = round(
            per_model["Yiyan_OmniV4"]["rapidocr_v4_acc_mean"]
            - per_model["Yiyan_OmniV3"]["rapidocr_v4_acc_mean"],
            4,
        )
        out[stratum] = {
            "scenarios": scens,
            "count": len(scens),
            "per_model": per_model,
            "delta_V4_minus_V3_ppocr_v5": v4_vs_v3_v5,
            "delta_V4_minus_V3_rapidocr_v4": v4_vs_v3_v4,
        }
    return out


def audit_legacy_unsupported_archives() -> dict[str, Any]:
    """Per-scenario raw values & missing counts for benchmark JSONs without native project adapters."""
    out: dict[str, Any] = {}

    # 1. yiyan_omni_v24_results.json (SeedVR2_Yiyan_v24 vs SeedVR2_lab, VOSR2_Yiyan_v24 vs VOSR2_Raw)
    v24 = json.loads((BENCH_DIR / "yiyan_omni_v24_results.json").read_text(encoding="utf-8"))
    v24_7dom = {}
    for dom, models in v24["per_domain_7dom"].items():
        v24_7dom[dom] = {
            "SeedVR2_lab_lpips": round(float(models["SeedVR2_lab"]["lpips"]), 4),
            "SeedVR2_Yiyan_v24_lpips": round(float(models["SeedVR2_Yiyan_v24"]["lpips"]), 4),
            "SeedVR2_delta_lpips": round(
                float(models["SeedVR2_Yiyan_v24"]["lpips"]) - float(models["SeedVR2_lab"]["lpips"]), 4
            ),
            "VOSR2_Raw_lpips": round(float(models["VOSR2_Raw"]["lpips"]), 4),
            "VOSR2_Yiyan_v24_lpips": round(float(models["VOSR2_Yiyan_v24"]["lpips"]), 4),
            "VOSR2_delta_lpips": round(
                float(models["VOSR2_Yiyan_v24"]["lpips"]) - float(models["VOSR2_Raw"]["lpips"]), 4
            ),
        }
    v24_ocr = {}
    for sc, models in v24["ocr_per_scenario"].items():
        v24_ocr[sc] = {
            "SeedVR2_lab_char_acc": round(float(models["SeedVR2_lab"]["char_acc"]), 4),
            "SeedVR2_Yiyan_v24_char_acc": round(float(models["SeedVR2_Yiyan_v24"]["char_acc"]), 4),
            "VOSR2_Raw_char_acc": round(float(models["VOSR2_Raw"]["char_acc"]), 4),
            "VOSR2_Yiyan_v24_char_acc": round(float(models["VOSR2_Yiyan_v24"]["char_acc"]), 4),
        }
    out["yiyan_omni_v24_results.json"] = {
        "adapter_status": "legacy_single_ocr_no_ppocr_v5",
        "missing_cases": 0,
        "per_domain_7dom": v24_7dom,
        "ocr_per_scenario_6": v24_ocr,
        "seedvr2_v24_vs_lab_ocr_counts": {
            "better": sum(r["SeedVR2_Yiyan_v24_char_acc"] > r["SeedVR2_lab_char_acc"] for r in v24_ocr.values()),
            "equal": sum(r["SeedVR2_Yiyan_v24_char_acc"] == r["SeedVR2_lab_char_acc"] for r in v24_ocr.values()),
            "worse": sum(r["SeedVR2_Yiyan_v24_char_acc"] < r["SeedVR2_lab_char_acc"] for r in v24_ocr.values()),
        },
        "vosr2_v24_vs_raw_7dom_lpips_counts": {
            "better": sum(r["VOSR2_delta_lpips"] < 0 for r in v24_7dom.values()),
            "equal": sum(r["VOSR2_delta_lpips"] == 0 for r in v24_7dom.values()),
            "worse": sum(r["VOSR2_delta_lpips"] > 0 for r in v24_7dom.values()),
        },
    }

    # 2. omni_8domain_showdown_results.json
    o8 = json.loads((BENCH_DIR / "omni_8domain_showdown_results.json").read_text(encoding="utf-8"))
    out["omni_8domain_showdown_results.json"] = {
        "adapter_status": "legacy_single_ocr_no_ppocr_v5",
        "missing_cases": 0,
        "models": list(o8["overall_7dom"].keys()),
        "domains": list(o8["per_domain_7dom"].keys()),
        "ocr_scenarios": list(o8["ocr_per_scenario"].keys()),
        "overall_7dom_lpips": {
            m: round(float(v["lpips"]), 4) for m, v in o8["overall_7dom"].items()
        },
        "ocr_summary_mean_6_char_acc": {
            m: round(float(v["mean_6_char_acc"]), 4) for m, v in o8["ocr_summary"].items()
        },
    }

    # 3. text_showdown_results.json
    ts = json.loads((BENCH_DIR / "text_showdown_results.json").read_text(encoding="utf-8"))
    ts_cases = {}
    for sc, models in ts["per_case"].items():
        ts_cases[sc] = {
            m: {
                "char_acc": round(float(v["char_acc"]), 4),
                "halo_pct": round(float(v["halo_pct"]), 2),
                "lpips": round(float(v["lpips"]), 4),
            }
            for m, v in models.items()
            if m in ("VOSR2_Raw", "OmniGeoSR_TextV1", "OmniGeoSR_SoftRef", "RealESRGAN_x4")
        }
    out["text_showdown_results.json"] = {
        "adapter_status": "legacy_5case_text_showdown",
        "missing_cases": 0,
        "per_case": ts_cases,
    }

    # 4. yiyan_omni_v5_clean_results.json (discrepancy check vs yiyan_omni_v4_results.json)
    v5c = json.loads((BENCH_DIR / "yiyan_omni_v5_clean_results.json").read_text(encoding="utf-8"))
    v5_ocr_counts = {"better": 0, "equal": 0, "worse": 0, "missing": 0}
    v5_cases = {}
    for sc, row in v5c["ocr_by_case"].items():
        v4_acc = float(row["Yiyan_OmniV4"]["ocr_v5"])
        v5_acc = float(row["Yiyan_OmniV5_Clean"]["ocr_v5"])
        raw_acc = float(row["VOSR2_Raw"]["ocr_v5"])
        outcome = "better" if v5_acc > v4_acc else ("worse" if v5_acc < v4_acc else "equal")
        v5_ocr_counts[outcome] += 1
        v5_cases[sc] = {
            "VOSR2_Raw_v5": round(raw_acc, 4),
            "Yiyan_OmniV4_v5": round(v4_acc, 4),
            "Yiyan_OmniV5_Clean_v5": round(v5_acc, 4),
            "v5_clean_vs_v4_outcome": outcome,
        }
    out["yiyan_omni_v5_clean_results.json"] = {
        "adapter_status": "custom_clean_control_schema",
        "missing_cases": 0,
        "overall_7domain": v5c["overall_7domain"],
        "ocr_overall": v5c["ocr_overall"],
        "v5_clean_vs_v4_ocr_v5_counts": v5_ocr_counts,
        "ocr_by_case_v5": v5_cases,
        "note": "Explains why README Table 2 quoted All10=87.8% / T8=54.4% (from v5_clean rerun) while yiyan_omni_v4_results.json has All10=88.20% / T8=56.71%.",
    }

    # 5. yiyan_genesis_v10_dpo_results.json & showdown_codex_vs_yiyan_results.json
    g10 = json.loads((BENCH_DIR / "yiyan_genesis_v10_dpo_results.json").read_text(encoding="utf-8"))
    out["yiyan_genesis_v10_dpo_results.json"] = {
        "adapter_status": "t2i_dpo_30prompt_benchmark",
        "missing_cases": 0,
        "base_overall": g10["base_overall"],
        "dpo_overall": g10["dpo_overall"],
        "verdict_note": "All 4 OCR metrics INCONCLUSIVE (95% paired bootstrap CI crosses 0).",
    }
    return out


def build_external_judge_handoff(
    unique_sources: list[str], judge_bin: str
) -> dict[str, Any]:
    """Export frozen external-mode judge handoff plan + development_sources and run disposable demo test."""
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)

    # Exact research-judge external-mode plan schema (observer_key to be substituted by independent observer host).
    # We NEVER generate or embed a `--live` key on the developer account!
    plan_template = {
        "campaign": "yiyan-sr-external-unseen-v1",
        "mode": "external",
        "baseline": "RealESRGAN_x4",
        "primary": "lpips",
        "min_effect": 0.01,
        "min_groups": 16,
        "metrics": {
            "lpips": {"unit": "distance", "goal": "min"},
            "halo_pct": {"unit": "%", "goal": "min", "max_regression": 1.0},
            "ocr_stroke_iou": {"unit": "IoU", "goal": "max", "max_regression": 0.02},
            "chroma_drift": {"unit": "index", "goal": "min", "max_regression": 0.25},
            "median_ms_512": {"unit": "ms", "goal": "min", "max_regression": 120.0},
        },
        "observer_key": {
            "role": "observer",
            "scope": "live",
            "ed25519": "REPLACE_WITH_INDEPENDENT_OBSERVER_HOST_ED25519_PUBLIC_KEY_64HEX",
        },
    }

    handoff_doc = {
        "schema": "research-judge/external-handoff/v1",
        "verification_scope": "local_comparison",
        "eligible_for_certification": False,
        "source_archive": "benchmarks/round7b_6bucket_results.json",
        "source_archive_sha256": _sha256_file(ROUND7B_PATH),
        "observer_key_policy": (
            "NEVER generate or embed a --live key on the developer account. "
            "On a separate observer host/account, run `research-judge init --role observer --vault <dir> --live > observer-key.json`, "
            "deliver observer-key.json to the separate judge host, and substitute `plan.observer_key` before running `research-judge seal`."
        ),
        "plan": plan_template,
        "development_sources": unique_sources,
        "companion_seen_file": "benchmarks/judge_handoff/development_sources.json",
        "required_unseen_protocol": {
            "min_independent_source_images": 16,
            "disjoint_from_development_sources": True,
            "per_bucket_latency_required": True,
            "human_blind_transcription_required_for_ocr_claims": True,
            "character_height_stratification_required": [
                "<=3.5px_tiny_ui_and_realstrip",
                "4_to_8px_complex_hanzi_and_digits",
                ">=12px_standard_ui_and_manga",
            ],
        },
    }

    PLAN_OUT_PATH.write_text(
        json.dumps(handoff_doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    DEV_SOURCES_OUT_PATH.write_text(
        json.dumps(unique_sources, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    handoff_readme = """# Frozen External Judge Handoff (`research-judge` External Mode)

- **`verification_scope`**: `local_comparison` (no `--live` keys generated on this developer host).
- **`plan_external_unseen.json`**: Frozen `research-judge` `external` mode protocol (`plan` object) + `development_sources` (the 12 source image IDs already seen in `benchmarks/round7b_6bucket_results.json`).
- **`development_sources.json`**: Standalone 12-element JSON array for `research-judge seal --seen`.

## Separate-Host Execution Protocol (per `JUDGE.md`)

1. **Observer Host** (isolated non-developer account):
   ```bash
   research-judge init --role observer --vault /var/lib/observer-vault --live > observer-key.json
   ```
2. **Judge Host** (isolated custodian account, holding hidden unseen source images & baseline measurements):
   - Substitute `plan_external_unseen.json["plan"]["observer_key"]` with the real `observer-key.json` and save the inner `plan` object as `plan.json`.
   - Seal the unseen holdout (guaranteed disjoint from all 12 IDs in `development_sources.json`):
     ```bash
     research-judge init --vault /var/lib/judge-vault --live > judge-key.json
     research-judge seal --vault /var/lib/judge-vault --plan plan.json \\
       --rows hidden_unseen_rows.json --seen development_sources.json > challenge.json
     ```
3. **Register -> Observe -> Score -> Verify**:
   - Judge registers frozen candidate artifact -> `ticket.json`.
   - Observer measures candidate on unseen rows and signs `private/observation.json` via `research-judge observe`.
   - Judge runs `research-judge score` -> `receipt.json`.
   - Publisher verifies with pinned `judge-key.json` + `challenge.json` via `research-judge verify`.
"""
    HANDOFF_README_PATH.write_text(handoff_readme, encoding="utf-8")

    # Disposable demo-only end-to-end schema & overlap verification in /tmp (cleaned automatically).
    demo_verification = _verify_handoff_with_disposable_demo(
        judge_bin, plan_template, unique_sources
    )
    return demo_verification


def _verify_handoff_with_disposable_demo(
    judge_bin: str,
    plan_template: dict[str, Any],
    development_sources: list[str],
) -> dict[str, Any]:
    """Run disposable demo-only `research-judge` CLI test in a temporary directory and clean up."""
    with tempfile.TemporaryDirectory(prefix="yiyan_judge_demo_") as tmp:
        root = Path(tmp)
        os.chmod(root, 0o700)
        judge_vault = root / "judge_vault"
        obs_vault = root / "obs_vault"
        priv_out_dir = root / "obs_private"
        priv_out_dir.mkdir(mode=0o700)

        # 1. Disposable demo keys ONLY (NEVER `--live`!)
        rc_jk, judge_key, err_jk = _run_json_cmd([judge_bin, "init", "--vault", str(judge_vault)])
        assert rc_jk == 0 and judge_key["scope"] == "demo", f"judge init failed: {err_jk}"

        rc_ok, obs_key, err_ok = _run_json_cmd(
            [judge_bin, "init", "--role", "observer", "--vault", str(obs_vault)]
        )
        assert rc_ok == 0 and obs_key["scope"] == "demo", f"observer init failed: {err_ok}"

        judge_key_path = root / "judge_key.json"
        judge_key_path.write_text(json.dumps(judge_key), encoding="utf-8")

        demo_plan = dict(plan_template)
        demo_plan["observer_key"] = obs_key
        plan_path = root / "plan_demo.json"
        plan_path.write_text(json.dumps(demo_plan), encoding="utf-8")

        seen_path = root / "seen.json"
        seen_path.write_text(json.dumps(development_sources), encoding="utf-8")

        # 2. Negative overlap test: include `div2k_0801` from development_sources -> MUST be rejected!
        overlap_rows = {}
        for i in range(demo_plan["min_groups"]):
            src = development_sources[0] if i == 0 else f"unseen_src_{i:03d}"
            overlap_rows[f"B0_clean_4x-{src}"] = {
                "group": src,
                "features": {},
                "measurements": {
                    demo_plan["baseline"]: {
                        "lpips": 0.30,
                        "halo_pct": 10.0,
                        "ocr_stroke_iou": 0.85,
                        "chroma_drift": 1.2,
                        "median_ms_512": 52.0,
                    }
                },
            }
        overlap_rows_path = root / "overlap_rows.json"
        overlap_rows_path.write_text(json.dumps(overlap_rows), encoding="utf-8")
        rc_ov, out_ov, err_ov = _run_json_cmd(
            [
                judge_bin,
                "seal",
                "--vault",
                str(judge_vault),
                "--plan",
                str(plan_path),
                "--rows",
                str(overlap_rows_path),
                "--seen",
                str(seen_path),
            ]
        )
        overlap_rejected = rc_ov != 0
        if not overlap_rejected:
            raise RuntimeError("Expected research-judge seal to reject overlapping development source!")

        # 3. Positive schema test: 16 strictly disjoint synthetic unseen sources across 2 buckets
        unseen_rows = {}
        observed_measurements = {}
        for i in range(demo_plan["min_groups"]):
            src = f"unseen_src_{i:03d}"
            for b_idx, bucket in enumerate(("B0_clean_4x", "B5_ui_text_manga")):
                sid = f"{bucket}-{src}"
                base_lpips = 0.28 + 0.005 * (i % 4) + 0.04 * b_idx
                unseen_rows[sid] = {
                    "group": src,
                    "features": {},
                    "measurements": {
                        demo_plan["baseline"]: {
                            "lpips": round(base_lpips, 4),
                            "halo_pct": 10.0,
                            "ocr_stroke_iou": 0.84,
                            "chroma_drift": 1.2,
                            "median_ms_512": 52.0,
                        }
                    },
                }
                observed_measurements[sid] = {
                    "lpips": round(base_lpips - 0.04, 4),
                    "halo_pct": 9.5,
                    "ocr_stroke_iou": 0.86,
                    "chroma_drift": 1.1,
                    "median_ms_512": 90.0,
                }
        unseen_rows_path = root / "unseen_rows.json"
        unseen_rows_path.write_text(json.dumps(unseen_rows), encoding="utf-8")
        measured_path = root / "measured.json"
        measured_path.write_text(json.dumps(observed_measurements), encoding="utf-8")

        rc_seal, challenge, err_seal = _run_json_cmd(
            [
                judge_bin,
                "seal",
                "--vault",
                str(judge_vault),
                "--plan",
                str(plan_path),
                "--rows",
                str(unseen_rows_path),
                "--seen",
                str(seen_path),
            ]
        )
        assert rc_seal == 0, f"seal failed: {err_seal} {challenge}"
        challenge_path = root / "challenge.json"
        challenge_path.write_text(json.dumps(challenge), encoding="utf-8")

        cand_artifact = root / "candidate_manifest.bin"
        cand_artifact.write_bytes(b"demo-only-frozen-candidate-artifact-for-schema-check\n")

        rc_reg, ticket, err_reg = _run_json_cmd(
            [
                judge_bin,
                "register",
                "--vault",
                str(judge_vault),
                "--challenge",
                str(challenge_path),
                "--candidate",
                str(cand_artifact),
            ]
        )
        assert rc_reg == 0, f"register failed: {err_reg}"
        ticket_path = root / "ticket.json"
        ticket_path.write_text(json.dumps(ticket), encoding="utf-8")

        obs_out_path = priv_out_dir / "observation.json"
        rc_obs, _, err_obs = _run_json_cmd(
            [
                judge_bin,
                "observe",
                "--vault",
                str(obs_vault),
                "--key",
                str(judge_key_path),
                "--challenge",
                str(challenge_path),
                "--ticket",
                str(ticket_path),
                "--candidate",
                str(cand_artifact),
                "--measurements",
                str(measured_path),
                "--private-out",
                str(obs_out_path),
            ]
        )
        assert rc_obs == 0 and obs_out_path.is_file(), f"observe failed: {err_obs}"

        rc_score, receipt, err_score = _run_json_cmd(
            [
                judge_bin,
                "score",
                "--vault",
                str(judge_vault),
                "--challenge",
                str(challenge_path),
                "--candidate",
                str(cand_artifact),
                "--observation",
                str(obs_out_path),
            ]
        )
        assert rc_score == 0, f"score failed: {err_score}"
        receipt_path = root / "receipt.json"
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

        rc_ver, ver_report, err_ver = _run_json_cmd(
            [
                judge_bin,
                "verify",
                "--key",
                str(judge_key_path),
                "--challenge",
                str(challenge_path),
                "--candidate",
                str(cand_artifact),
                "--receipt",
                str(receipt_path),
            ]
        )
        # Per JUDGE.md: demo-verified returns rc=2, verdict=SIMULATION_ONLY, eligible_for_certification=False
        assert rc_ver == 2 and isinstance(ver_report, dict), f"verify unexpected rc={rc_ver}: {err_ver}"
        assert ver_report["authenticated"] is True
        assert ver_report["verdict"] == "SIMULATION_ONLY"
        assert ver_report["eligible_for_certification"] is False

        return {
            "scope": "disposable_demo_only_cleaned_after_run",
            "live_keys_created": False,
            "temp_vaults_deleted": True,
            "overlap_rejection_check": {
                "injected_seen_source": development_sources[0],
                "seal_exit_code": rc_ov,
                "rejected": overlap_rejected,
                "error_excerpt": (err_ov or str(out_ov))[:200],
            },
            "external_mode_schema_check": {
                "seal_exit_code": rc_seal,
                "register_exit_code": rc_reg,
                "observe_exit_code": rc_obs,
                "score_exit_code": rc_score,
                "verify_exit_code": rc_ver,
                "authenticated": ver_report["authenticated"],
                "verdict": ver_report["verdict"],
                "comparison_on_synthetic_fixture": ver_report["comparison"],
                "eligible_for_certification": ver_report["eligible_for_certification"],
                "bootstrap_n_groups": ver_report["bootstrap"]["n"],
                "bootstrap_raw_rows": ver_report["bootstrap"]["raw_n"],
            },
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print summary without writing files")
    args = parser.parse_args()

    harness_bin = _resolve_tool("research-harness")
    judge_bin = _resolve_tool("research-judge")

    round7b = json.loads(ROUND7B_PATH.read_text(encoding="utf-8"))
    group_ids, unique_sources = extract_round7b_group_ids(round7b)

    if not args.dry_run:
        GROUP_IDS_PATH.write_text(
            json.dumps(group_ids, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    with tempfile.TemporaryDirectory() as tmp:
        gpath = GROUP_IDS_PATH if not args.dry_run else (Path(tmp) / "groups.json")
        if args.dry_run:
            gpath.write_text(json.dumps(group_ids, sort_keys=True), encoding="utf-8")

        round7b_grade = audit_round7b_grade_comparison(harness_bin, round7b, group_ids, gpath)
        projects_and_claims = audit_supported_projects_and_claims(harness_bin)
        v4_strat = audit_v4_character_height_and_realstrip_stratification()
        legacy_summary = audit_legacy_unsupported_archives()

    demo_handoff = (
        build_external_judge_handoff(unique_sources, judge_bin)
        if not args.dry_run
        else {"skipped_in_dry_run": True}
    )

    audit_report = {
        "schema": "yiyan-dingzhen/source-grouped-audit/v2",
        "verification_scope": "local_comparison",
        "eligible_for_certification": False,
        "audit_standard": [
            "AGENTS.md",
            "EVIDENCE.md",
            "PROJECT_REPLAY.md",
            "JUDGE.md",
        ],
        "tools_used": {
            "research_harness": harness_bin,
            "research_judge": judge_bin,
        },
        "inputs_sha256": {
            "round7b_6bucket_results.json": _sha256_file(ROUND7B_PATH),
            "yiyan_omni_v4_results.json": _sha256_file(BENCH_DIR / "yiyan_omni_v4_results.json"),
            "yiyan_omni_v3_results.json": _sha256_file(BENCH_DIR / "yiyan_omni_v3_results.json"),
            "yiyan_omni_v24_results.json": _sha256_file(BENCH_DIR / "yiyan_omni_v24_results.json"),
            "omni_8domain_showdown_results.json": _sha256_file(BENCH_DIR / "omni_8domain_showdown_results.json"),
            "text_showdown_results.json": _sha256_file(BENCH_DIR / "text_showdown_results.json"),
            "yiyan_omni_v5_clean_results.json": _sha256_file(BENCH_DIR / "yiyan_omni_v5_clean_results.json"),
        },
        "round7b_source_group_ids_path": "benchmarks/round7b_source_group_ids.json",
        "round7b_source_grouped_audit": round7b_grade,
        "supported_project_and_claim_checks": projects_and_claims,
        "yiyan_omni_v4_char_height_and_realstrip_stratification": v4_strat,
        "legacy_archives_honest_summary": legacy_summary,
        "external_judge_handoff": {
            "plan_path": "benchmarks/judge_handoff/plan_external_unseen.json",
            "development_sources_path": "benchmarks/judge_handoff/development_sources.json",
            "development_sources_count": len(unique_sources),
            "disposable_demo_schema_verification": demo_handoff,
        },
        "next_falsifying_experiments": [
            {
                "id": "unseen_whole_source_holdout",
                "description": (
                    "Evaluate on >=16 completely unseen whole source images (strictly disjoint from the 12 "
                    "development_sources in benchmarks/judge_handoff/development_sources.json) under "
                    "separate-host research-judge external mode, stratified across natural photo degradations "
                    "(B0..B4) and UI/manga (B5) so B5 gains cannot mask B1/B2/B4 photo regressions."
                ),
            },
            {
                "id": "per_bucket_end_to_end_latency",
                "description": (
                    "Measure per-bucket wall-clock latency (ms/image and peak VRAM) instead of reusing a single "
                    "round-level median_ms_512, verifying whether FastExit actually saves compute on clean/low-risk buckets."
                ),
            },
            {
                "id": "char_height_stratified_ocr_and_human_blind_transcription",
                "description": (
                    "Run character-height stratified ablations (<=3.5px RealStrip/TinyUI vs 5px Complex Hanzi vs >=14px UI) "
                    "plus blind human transcription on unseen real document/signboard crops to verify whether PP-OCRv5 "
                    "and human readability move in the same direction (and diagnose why V4 regresses vs V3 on T8_D4_RealStrip "
                    "and R7_TinyUI_3.5px)."
                ),
            },
        ],
    }

    if not args.dry_run:
        AUDIT_OUT_PATH.write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "status": "OK",
                "verification_scope": audit_report["verification_scope"],
                "eligible_for_certification": audit_report["eligible_for_certification"],
                "group_ids_count": len(group_ids),
                "unique_sources_count": len(unique_sources),
                "written": [
                    str(GROUP_IDS_PATH),
                    str(AUDIT_OUT_PATH),
                    str(PLAN_OUT_PATH),
                    str(DEV_SOURCES_OUT_PATH),
                    str(HANDOFF_README_PATH),
                ]
                if not args.dry_run
                else [],
                "demo_overlap_rejected": demo_handoff.get("overlap_rejection_check", {}).get("rejected"),
                "demo_verify_verdict": demo_handoff.get("external_mode_schema_check", {}).get("verdict"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
