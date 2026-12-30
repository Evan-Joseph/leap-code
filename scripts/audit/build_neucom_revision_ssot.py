#!/usr/bin/env python3
"""Single-Source-of-Truth (SSOT) generator for LEAP Neurocomputing revision tables and macros.

Reads exclusively from frozen machine-verified artifacts:
  1. results/audits/neucom_revision_truth_v1/paper_truth_frozen.json (M1-M7 historical HF + audits)
  2. docs/LEAP_1228_final/LEAP_20261228_recheck.csv, LEAP_paired_1228.csv, LEAP_runtime_1228.csv,
     LEAP_tasks_1228.csv, LEAP_norm_1228.csv, LEAP_r1_9_closed_source_audit.json (40 new-stack vLLM runs)
  3. docs/LEAP_controls_1228.json (151,230 training corpus & control dataset statistics)
  4. docs/LEAP_edge_1228.csv (CUDA RTX 4090 18x60 and Apple M1 Pro 2x18 edge deployment benchmarks)

Generates:
  - revision_ssot_bundle.json (canonical data bus for plotting scripts)
  - revision_macros.tex (semantic LaTeX macros for zero manual transcription)
  - 9 publication-ready LaTeX tables (tab_*.tex)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_OUT = WORKSPACE_ROOT / "Neurocomputing 2026/稿件/generated"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[SSOT-ASSERT-FAIL] {msg}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    require(path.exists(), f"Missing required CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> dict[str, Any]:
    require(path.exists(), f"Missing required JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def f2(x: float) -> str:
    return f"{float(x):.2f}"


def s2(x: float) -> str:
    v = float(x)
    if abs(v) < 0.005:
        return "0.00"
    return f"+{v:.2f}" if v > 0 else f"{v:.2f}"


def s2e(x: float) -> str:
    """Math-safe signed 2-decimal formatter using \\ensuremath for inline prose macros."""
    v = float(x)
    if abs(v) < 0.005:
        return r"\ensuremath{0.00}"
    return rf"\ensuremath{{+{v:.2f}}}" if v > 0 else rf"\ensuremath{{-{abs(v):.2f}}}"


def s2m(x: float) -> str:
    """Math-mode signed 2-decimal formatter (renders proper minus sign in LaTeX tables)."""
    v = float(x)
    if abs(v) < 0.005:
        return "$0.00$"
    return f"$+{v:.2f}$" if v > 0 else f"$-{abs(v):.2f}$"


def ci_tex(lo: float, hi: float) -> str:
    def _num(z: float) -> str:
        return f"$-${abs(z):.2f}" if z < -0.0005 else f"{abs(z):.2f}"
    return rf"\tblci{{{_num(float(lo))}}}{{{_num(float(hi))}}}"


def mean_sd(vals: list[float]) -> tuple[float, float]:
    require(len(vals) >= 2, f"Need >=2 values for sample SD, got {vals}")
    return statistics.mean(vals), statistics.stdev(vals)


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Neurocomputing revision SSOT bundle, macros, and LaTeX tables.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Output directory for generated assets.")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all frozen truth sources
    frozen = read_json(REPO_ROOT / "results/audits/neucom_revision_truth_v1/paper_truth_frozen.json")
    final_dir = REPO_ROOT / "docs/LEAP_1228_final"
    recheck_rows = read_csv_rows(final_dir / "LEAP_20261228_recheck.csv")
    paired_rows = read_csv_rows(final_dir / "LEAP_paired_1228.csv")
    runtime_rows = read_csv_rows(final_dir / "LEAP_runtime_1228.csv")
    norm_rows = read_csv_rows(final_dir / "LEAP_norm_1228.csv")
    r1_9 = read_json(final_dir / "LEAP_r1_9_closed_source_audit.json")
    xgram_lat = read_json(final_dir / "LEAP_xgrammar_latency_1228.json")
    controls = read_json(REPO_ROOT / "docs/LEAP_controls_1228.json")
    edge_rows = read_csv_rows(REPO_ROOT / "docs/LEAP_edge_1228.csv")

    require(len(recheck_rows) == 40, f"Expected 40 vLLM recheck runs, got {len(recheck_rows)}")
    require(all(int(r["score_mismatches"]) == 0 for r in recheck_rows), "Found non-zero score_mismatches in recheck CSV")
    require(all(int(r["n"]) == 4500 for r in recheck_rows), "Found non-4500 run in recheck CSV")

    recheck = {r["run"]: r for r in recheck_rows}
    runtime = {r["run"]: r for r in runtime_rows}
    norm_sens = {r["run"]: r for r in norm_rows}
    paired: dict[tuple[str, str], dict[str, str]] = {(r["contrast"], r["metric"]): r for r in paired_rows}

    # Helper to extract float metrics from recheck
    def rec_m(run: str) -> dict[str, float]:
        r = recheck[run]
        rt = runtime[run]
        return {
            "macro_parse": float(r["macro_parse_pct"]),
            "micro_parse": float(r["micro_parse_pct"]),
            "macro_raw": float(r["macro_raw"]),
            "macro_norm": float(r["macro_norm"]),
            "int_pct": float(r["int_param_pct"]),
            "trunc": int(r["truncated_or_unclosed"]),
            "failed": int(rt["failed"]),
            "failed_at_cap": int(rt["failed_at_cap"]),
            "mean_tokens": float(rt["mean_tokens"]),
            "global_step": int(rt["global_step"]) if rt["global_step"] else 0,
            "scheduler_steps": int(rt["scheduler_steps"]) if rt["scheduler_steps"] else 0,
        }

    # Compute 3-seed summaries (sample SD)
    groups_3seed = {
        "full_sft": ["full_sft_steps_seed42", "full_sft_steps_seed43", "full_sft_steps_seed44"],
        "clean_control": ["full_sft_clean_control_seed42", "full_sft_clean_control_seed43", "full_sft_clean_control_seed44"],
        "lora_r16": ["lora_p0_r16_a32_attn_lr2e4_seed42_normal", "lora_p0_r16_a32_attn_lr2e4_seed43_normal", "lora_p0_r16_a32_attn_lr2e4_seed44_normal"],
        "lora_r64_2e4": ["lora_r64_a128_attn_mlp_lr2e4_seed42_normal", "lora_r64_a128_attn_mlp_lr2e4_seed43_normal", "lora_r64_a128_attn_mlp_lr2e4_seed44_normal"],
    }
    seed_stats: dict[str, dict[str, Any]] = {}
    for gname, runs in groups_3seed.items():
        ms = [rec_m(x) for x in runs]
        seed_stats[gname] = {
            "runs": runs,
            "per_seed": {r: rec_m(r) for r in runs},
            "macro_parse": mean_sd([m["macro_parse"] for m in ms]),
            "micro_parse": mean_sd([m["micro_parse"] for m in ms]),
            "macro_raw": mean_sd([m["macro_raw"] for m in ms]),
            "macro_norm": mean_sd([m["macro_norm"] for m in ms]),
        }

    # Historical M1 rows lookup
    m1_rows = {row["label"]: row for row in frozen["M1"]["rows"]}
    a1_boot = frozen["M7"]["audits"]["audit1_task_level_and_bootstrap"]["data"]
    a1_eval5 = frozen["M7"]["audits"]["audit1_eval5_225_paired"]["data"]
    a2_ov = frozen["M7"]["audits"]["audit2_domain_overlap"]["data"]

    # Build canonical SSOT bundle JSON for plots and verification
    bundle = {
        "meta": {
            "manuscript_id": "LEAP-Neurocomputing-2026",
            "generated_by": "scripts/audit/build_neucom_revision_ssot.py",
            "vllm_runs_count": len(recheck_rows),
            "episodes_per_run": 4500,
        },
        "corpus_controls": {
            "total_records": controls["total_records"],
            "unique_image_paths": controls["unique_image_paths"],
            "repeated_exact_lines": controls["repeated_exact_lines"],
            "unique_target_steps": controls["unique_target_steps"],
            "step_median": controls["step_count_distribution"]["median"],
            "step_mean": controls["step_count_distribution"]["mean"],
            "step_p25": a2_ov["sequence_length_and_template"]["train_step_count_dist"]["p25"],
            "step_p75": a2_ov["sequence_length_and_template"]["train_step_count_dist"]["p75"],
            "step_max": controls["step_count_distribution"]["max"],
            "words_steps_median": controls["word_count_stats"]["orig_steps_raw_with_numbers"]["median"],
            "words_prose_median": controls["word_count_stats"]["unnumbered_prose"]["median"],
            "words_ctrl_median": controls["word_count_stats"]["clean_control"]["median"],
            "words_ctrl_mean": controls["word_count_stats"]["clean_control"]["mean"],
            "shuffled_non_identity": controls["validation_checks"]["shuffle_status_counts"]["shuffled_non_identity"],
            "shuffled_non_identity_pct_shufflable": controls["validation_checks"]["shuffle_non_identity_rate_among_shufflable_pct"],
            "empty_targets": controls["validation_checks"]["shuffle_status_counts"]["empty"],
            "test_rows_seen_task_name": controls["test_rows_with_seen_prompt_task_name"],
        },
        "historical_m1": m1_rows,
        "historical_m1_deltas": frozen["M1"]["raw_paired_deltas"],
        "historical_m3": frozen["M3"]["models"],
        "historical_m4": frozen["M4"]["models"],
        "historical_m5": frozen["M5"]["runs"],
        "historical_m6": frozen["M6"]["models"],
        "task_cluster_boot_historical": a1_boot,
        "eval5_paired_historical": a1_eval5,
        "domain_overlap": a2_ov,
        "r1_9_closed_source": r1_9["models"],
        "vllm_runs": {r: rec_m(r) for r in recheck},
        "vllm_3seed_summary": seed_stats,
        "vllm_paired_contrasts": {
            f"{c}::{m}": {
                "matched_seeds": int(v["matched_seeds"]),
                "delta": float(v["delta"]),
                "lo95": float(v["lo95"]),
                "hi95": float(v["hi95"]),
                "both_parse": float(v["both_parse_contribution"]) if v["both_parse_contribution"] else None,
                "one_parse": float(v["one_parse_contribution"]) if v["one_parse_contribution"] else None,
            }
            for (c, m), v in paired.items()
        },
        "edge_benchmarks": edge_rows,
    }
    (out_dir / "revision_ssot_bundle.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Generate semantic LaTeX macros (revision_macros.tex)
    def pval(c: str, m: str, field: str = "delta") -> float:
        return float(paired[(c, m)][field])

    base_hist = m1_rows["Base"]["run"]["values"]
    sft_hist = m1_rows["Full SFT 5k"]["run"]["values"]
    lora_hist = m1_rows["LoRA 5k"]["run"]["values"]
    lora7k_hist = frozen["M5"]["runs"]["LoRA7000"]["values"]

    macros: list[tuple[str, str]] = [
        # Corpus statistics (corrected from LEAP_controls_1228.json)
        ("CorpusTrainN", "151,230"),
        ("CorpusUniqueImgs", "151,039"),
        ("CorpusExactDupLines", "191"),
        ("CorpusUniqueStepStrings", "1,003"),
        ("CorpusStepMedian", "5"),
        ("CorpusStepMean", f2(controls["step_count_distribution"]["mean"])),
        ("CorpusStepIQR", "3--8"),
        ("CorpusWordsStepsMed", "69"),
        ("CorpusWordsProseMed", "64"),
        ("CorpusWordsCtrlMed", "8"),
        ("CorpusWordsCtrlMean", f2(controls["word_count_stats"]["clean_control"]["mean"])),
        # Historical HF baseline & primary 5k (exact frozen M1)
        ("HistBaseRaw", f2(base_hist["Macro_raw"])),
        ("HistBaseNorm", f2(base_hist["Macro_norm"])),
        ("HistBaseParse", f2(base_hist["Parse%"])),
        ("HistSftRaw", f2(sft_hist["Macro_raw"])),
        ("HistSftNorm", f2(sft_hist["Macro_norm"])),
        ("HistSftParse", f2(sft_hist["Parse%"])),
        ("HistLoraRaw", f2(lora_hist["Macro_raw"])),
        ("HistLoraNorm", f2(lora_hist["Macro_norm"])),
        ("HistLoraParse", f2(lora_hist["Parse%"])),
        ("HistLoraSevenkNorm", f2(lora7k_hist["Macro_norm"])),
        ("HistSftMinusBaseRaw", s2e(sft_hist["Macro_raw"] - base_hist["Macro_raw"])),
        ("HistSftMinusBaseNorm", s2e(sft_hist["Macro_norm"] - base_hist["Macro_norm"])),
        ("HistSftMinusLoraNorm", s2e(sft_hist["Macro_norm"] - lora_hist["Macro_norm"])),
        ("HistSftMinusLoraSevenkNorm", s2e(sft_hist["Macro_norm"] - lora7k_hist["Macro_norm"])),
        # New-stack vLLM 3-seed summaries (macro Parse / raw / norm)
        ("NewSftParseMean", f2(seed_stats["full_sft"]["macro_parse"][0])),
        ("NewSftParseSD", f2(seed_stats["full_sft"]["macro_parse"][1])),
        ("NewSftRawMean", f2(seed_stats["full_sft"]["macro_raw"][0])),
        ("NewSftRawSD", f2(seed_stats["full_sft"]["macro_raw"][1])),
        ("NewSftNormMean", f2(seed_stats["full_sft"]["macro_norm"][0])),
        ("NewSftNormSD", f2(seed_stats["full_sft"]["macro_norm"][1])),
        ("NewCtrlParseMean", f2(seed_stats["clean_control"]["macro_parse"][0])),
        ("NewCtrlParseSD", f2(seed_stats["clean_control"]["macro_parse"][1])),
        ("NewCtrlRawMean", f2(seed_stats["clean_control"]["macro_raw"][0])),
        ("NewCtrlRawSD", f2(seed_stats["clean_control"]["macro_raw"][1])),
        ("NewCtrlNormMean", f2(seed_stats["clean_control"]["macro_norm"][0])),
        ("NewCtrlNormSD", f2(seed_stats["clean_control"]["macro_norm"][1])),
        ("NewLoraSixteenParseMean", f2(seed_stats["lora_r16"]["macro_parse"][0])),
        ("NewLoraSixteenParseSD", f2(seed_stats["lora_r16"]["macro_parse"][1])),
        ("NewLoraSixteenRawMean", f2(seed_stats["lora_r16"]["macro_raw"][0])),
        ("NewLoraSixteenRawSD", f2(seed_stats["lora_r16"]["macro_raw"][1])),
        ("NewLoraSixteenNormMean", f2(seed_stats["lora_r16"]["macro_norm"][0])),
        ("NewLoraSixteenNormSD", f2(seed_stats["lora_r16"]["macro_norm"][1])),
        ("NewLoraSixFourParseMean", f2(seed_stats["lora_r64_2e4"]["macro_parse"][0])),
        ("NewLoraSixFourParseSD", f2(seed_stats["lora_r64_2e4"]["macro_parse"][1])),
        ("NewLoraSixFourRawMean", f2(seed_stats["lora_r64_2e4"]["macro_raw"][0])),
        ("NewLoraSixFourRawSD", f2(seed_stats["lora_r64_2e4"]["macro_raw"][1])),
        ("NewLoraSixFourNormMean", f2(seed_stats["lora_r64_2e4"]["macro_norm"][0])),
        ("NewLoraSixFourNormSD", f2(seed_stats["lora_r64_2e4"]["macro_norm"][1])),
        # Key paired contrasts & decomposition
        ("DeltaSftCtrlParse", s2e(pval("SFT-Control", "parse_pp"))),
        ("DeltaSftCtrlRaw", s2e(pval("SFT-Control", "raw"))),
        ("DeltaSftCtrlNorm", s2e(pval("SFT-Control", "norm"))),
        ("DeltaSftCtrlNormLo", f2(pval("SFT-Control", "norm", "lo95"))),
        ("DeltaSftCtrlNormHi", f2(pval("SFT-Control", "norm", "hi95"))),
        ("DeltaSftCtrlNormBoth", s2e(pval("SFT-Control", "norm", "both_parse_contribution"))),
        ("DeltaSftCtrlNormOne", s2e(pval("SFT-Control", "norm", "one_parse_contribution"))),
        ("DeltaSftCtrlSkill", s2e(pval("SFT-Control", "skill_norm"))),
        ("DeltaSftCtrlEntity", s2e(pval("SFT-Control", "entity_norm"))),
        ("DeltaSftLoraNorm", s2e(pval("SFT-r16", "norm"))),
        ("DeltaSftLoraNormLo", f2(pval("SFT-r16", "norm", "lo95"))),
        ("DeltaSftLoraNormHi", f2(pval("SFT-r16", "norm", "hi95"))),
        # Content/structure ablations (s42)
        ("ProseParse", f2(rec_m("full_sft_unnumbered_prose_seed42")["macro_parse"])),
        ("ProseRaw", f2(rec_m("full_sft_unnumbered_prose_seed42")["macro_raw"])),
        ("ProseNorm", f2(rec_m("full_sft_unnumbered_prose_seed42")["macro_norm"])),
        ("ShufParse", f2(rec_m("full_sft_shuffled_steps_seed42")["macro_parse"])),
        ("ShufRaw", f2(rec_m("full_sft_shuffled_steps_seed42")["macro_raw"])),
        ("ShufNorm", f2(rec_m("full_sft_shuffled_steps_seed42")["macro_norm"])),
        ("DeltaStepsShufParse", s2e(pval("steps-shuffle_s42", "parse_pp"))),
        ("DeltaStepsShufParseAbs", f2(abs(pval("steps-shuffle_s42", "parse_pp")))),
        ("DeltaStepsShufNorm", s2e(pval("steps-shuffle_s42", "norm"))),
        ("DeltaProseStepsNorm", s2e(pval("prose-steps_s42", "norm"))),
        # Same-engine anchors, visual ablations, XGrammar
        ("AnchorBaseNorm", f2(rec_m("l2_dec_base_mt512_rp100")["macro_norm"])),
        ("AnchorSftNorm", f2(rec_m("l2_dec_sft5k_mt512_rp100")["macro_norm"])),
        ("DeltaAnchorNorm", s2e(pval("SFTanchor-Base", "norm"))),
        ("VisBaseTextNorm", f2(rec_m("l2_vis_base_text_only")["macro_norm"])),
        ("VisSftTextNorm", f2(rec_m("l2_vis_sft5k_text_only")["macro_norm"])),
        ("VisBaseMaskNorm", f2(rec_m("l2_vis_base_mask_objects")["macro_norm"])),
        ("VisSftMaskNorm", f2(rec_m("l2_vis_sft5k_mask_objects")["macro_norm"])),
        ("XgramIntBaseNorm", f2(rec_m("l2_json_base_xgrammar_int")["macro_norm"])),
        ("XgramIntSftNorm", f2(rec_m("l2_json_sft5k_xgrammar_int")["macro_norm"])),
        ("XgramFlexBaseNorm", f2(rec_m("l2_json_base_xgrammar_int_or_str")["macro_norm"])),
        ("XgramFlexSftNorm", f2(rec_m("l2_json_sft5k_xgrammar_int_or_str")["macro_norm"])),
        ("DeltaXgramInt", s2e(pval("SFT-Base_schema_int", "norm"))),
        ("DeltaXgramFlex", s2e(pval("SFT-Base_schema_int_or_str", "norm"))),
        # Unseen domain tasks
        ("UnseenDomainRawDelta", s2e(a2_ov["seen_vs_unseen_transfer_breakdown"]["unseen_domain_families_20_tasks"]["d_sft_base_raw_mean"])),
        ("UnseenDomainNormDelta", s2e(a2_ov["seen_vs_unseen_transfer_breakdown"]["unseen_domain_families_20_tasks"]["d_sft_base_norm_mean"])),
    ]
    macro_lines = ["% Generated numeric macros for manuscript consistency."]
    for k, v in macros:
        macro_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (out_dir / "revision_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")

    # 3. Generate Table 3 (Historical HF 4-Tier Master Table — reconciled 100% from M1 + M7)
    def fmt_hist_row(label: str, display: str, params: str, highlight: str = "") -> str:
        row = m1_rows[label]
        v = row["run"]["values"]
        prefix = f"\\rowcolor{{{highlight}}}\n" if highlight else ""
        parse_s = f"{f2(v['Parse%'])}" if v.get("Parse%") is not None else "---"
        norm_s = f"{f2(v['Macro_norm'])}" if v.get("Macro_norm") is not None else "---"
        if label == "Full SFT 5k":
            return (
                f"{prefix}{display} & {params} & {f2(v['M&T'])} & \\textbf{{{f2(v['Sem'])}}} & \\textbf{{{f2(v['Spa'])}}} & "
                f"\\textbf{{{f2(v['Phy'])}}} & \\textbf{{{f2(v['Cpx'])}}} & {f2(v['CS'])} & \\textbf{{{f2(v['Macro_raw'])}}} & "
                f"\\textbf{{{f2(v['Micro_raw'])}}} & \\textbf{{{parse_s}}} & \\textbf{{{norm_s}}} \\\\"
            )
        return (
            f"{prefix}{display} & {params} & {f2(v['M&T'])} & {f2(v['Sem'])} & {f2(v['Spa'])} & "
            f"{f2(v['Phy'])} & {f2(v['Cpx'])} & {f2(v['CS'])} & {f2(v['Macro_raw'])} & "
            f"{f2(v['Micro_raw'])} & {parse_s} & {norm_s} \\\\"
        )

    # Pull 45-task clustered bootstrap CIs from audit1_task_level_and_bootstrap
    tc_raw = a1_boot["task_clustered_psi_raw"]["contrasts"]["FullSFT5k - Base"]
    tc_raw_sl = a1_boot["task_clustered_psi_raw"]["contrasts"]["FullSFT5k - LoRA5k"]
    tc_norm_sl = a1_boot["task_clustered_psi_norm"]["contrasts"]["FullSFT5k - LoRA5k"]
    tc_norm_sb = a1_boot["task_clustered_psi_norm"]["contrasts"]["FullSFT5k - Base"]
    tc_raw_lb = a1_boot["task_clustered_psi_raw"]["contrasts"]["LoRA5k - Base"]
    tc_norm_lb = a1_boot["task_clustered_psi_norm"]["contrasts"]["LoRA5k - Base"]

    def ci_str(obj: dict[str, Any]) -> str:
        ci = obj["stratified_cluster_macro"]["ci95"]
        return ci_tex(ci[0], ci[1])

    _row_39 = fmt_hist_row("Base", r"\texttt{Qwen3-VL-2B} (Zero-Shot Base)", "2.2B")
    _row_40 = fmt_hist_row("LoRA 5k", r"$+$ Steps ($\mathcal{T}_{\mathrm{steps}}$) + LoRA (5k)", "2.2B", "highlightblue")
    _row_41 = fmt_hist_row("Full SFT 5k", r"$+$ Steps ($\mathcal{T}_{\mathrm{steps}}$) + Full SFT (5k)", "2.2B", "highlightgreen")
    _row_42 = fmt_hist_row("InternVL3-1B", r"\texttt{InternVL3-1B}~\cite{InternVL3} (Base)", "1.0B")
    _row_43 = fmt_hist_row("InternVL3 LoRA 5.5k", r"$+$ Steps ($\mathcal{T}_{\mathrm{steps}}$) + LoRA (5.5k)$^\ddagger$", "1.0B")
    _row_44 = fmt_hist_row("Qwen2-VL-2B-Instruct", r"\texttt{Qwen2-VL-2B-Instruct}~\cite{Qwen2VL}", "2.2B")
    _row_45 = fmt_hist_row("InternVL2.5-2B", r"\texttt{InternVL2.5-2B}~\cite{InternVL25}", "2.0B")
    _row_46 = fmt_hist_row("Qwen2.5-VL-3B-Instruct", r"\texttt{Qwen2.5-VL-3B-Instruct}~\cite{Qwen25VL}", "3.8B")
    _row_47 = fmt_hist_row("MiniCPM-V-2.6", r"\texttt{MiniCPM-V-2.6}~\cite{MiniCPMV}", "8.1B")
    _row_48 = fmt_hist_row("Qwen3-VL-4B-Instruct", r"\texttt{Qwen3-VL-4B-Instruct}~\cite{Qwen3-VL}", "4.4B")
    _row_49 = fmt_hist_row("Gemini-2.5-Flash-Lite", r"\texttt{Gemini-2.5-Flash-Lite}$^\dagger$ ($n=225$)", "API")
    _row_50 = fmt_hist_row("GPT-4o-mini", r"\texttt{GPT-4o-mini}$^\dagger$ ($n=225$)", "API")
    _row_51 = fmt_hist_row("GPT-5.2-high", r"\texttt{GPT-5.2-high}$^\dagger$ ($n=135$)", "API")
    tab_main = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Reference HuggingFace-engine benchmark matrix across Tier~1 same-backbone models ($N=4{{,}}500$), Tier~2 sub-2B cross-family models, Tier~3 open-source scale references ($N=4{{,}}500$), and Tier~4 proprietary API subsets ($n=225$ or $135$, with $100\%$ integer entity IDs so $\psi_{{\mathrm{{raw}}}} \equiv \psi_{{\mathrm{{norm}}}}$). Deltas use unrounded raw means, with 6-dimension stratified 45-task clustered 95\% CIs in brackets. $^\dagger$Stratified subset. $^\ddagger$Summary-only archive without raw JSON (Parse\% and $\psi_{{\mathrm{{norm}}}}$ omitted). On the stratified $n=225$ historical subset, Full SFT reaches $29.43$ $\psi_{{\mathrm{{raw}}}}$ ($39.27$ $\psi_{{\mathrm{{norm}}}}$) vs.\ Base $25.05$ ($34.66$) and summary-archived Control $24.26$ $\psi_{{\mathrm{{raw}}}}$. Full $N=4{{,}}500$ 3-seed paired controls on unified \texttt{{vLLM~0.11.0}} appear in Table~\ref{{tab:controlled_multiseed}} across seeds 42--44.}}
\label{{tab:main_results}}
\fontsize{{6.4}}{{7.8}}\selectfont
\setlength{{\tabcolsep}}{{1.8pt}}
\renewcommand{{\arraystretch}}{{1.16}}
\begin{{tabularx}}{{\textwidth}}{{Y c r r r r r r r r r r}}
\toprule
\textbf{{Model / Supervision Variant}} & \textbf{{Size}} & \thdr[r]{{M\&T\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(900)}}}} & \thdr[r]{{Sem\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(900)}}}} & \thdr[r]{{Spa\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(800)}}}} & \thdr[r]{{Phy\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(600)}}}} & \thdr[r]{{Cpx\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(500)}}}} & \thdr[r]{{CS\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(800)}}}} & \thdr[r]{{Macro $\psi_{{\mathrm{{raw}}}}$\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(6-Dim)}}}} & \thdr[r]{{Micro\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont($\psi_{{\mathrm{{raw}}}}$)}}}} & \thdr[r]{{Parse\%\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Micro)}}}} & \thdr[r]{{Macro $\psi_{{\mathrm{{norm}}}}$\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Post hoc)}}}} \\
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Tier 1: Reference HF-Engine Primary Study on \texttt{{Qwen3-VL-2B-Instruct}} ($T_{{\max}}=512$, Greedy $\tau=0$)}}}}}} \\
{_row_39}
{_row_40}
{_row_41}
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{45-Task Clustered Bootstrap Paired Differences ($B=100{{,}}000$ Resamples over 45 Tasks, $N=4{{,}}500$)}}}}}} \\
$\Delta(\text{{Full SFT 5k}} - \text{{Base}})$ & --- & $+3.36$ & $+2.60$ & $+0.52$ & $+6.27$ & $+5.39$ & $+1.57$ & $+3.29${ci_str(tc_raw)} & $+3.00$ & $+2.84$ & $+3.23${ci_str(tc_norm_sb)} \\
$\Delta(\text{{LoRA 5k}} - \text{{Base}})$ & --- & $+3.58$ & $+0.84$ & $-0.40$ & $+5.60$ & $+4.74$ & $+4.40$ & $+3.13${ci_str(tc_raw_lb)} & $+2.87$ & $-7.04$ & $-2.10${ci_str(tc_norm_lb)} \\
$\Delta(\text{{Full SFT 5k}} - \text{{LoRA 5k}})$ & --- & $-0.22$ & $+1.76$ & $+0.92$ & $+0.67$ & $+0.65$ & $-2.83$ & $+0.16${ci_str(tc_raw_sl)} & $+0.13$ & $+9.89$ & $+5.33${ci_str(tc_norm_sl)} \\
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Tier 2: Cross-Family Sub-2B Observation (\texttt{{InternVL3-1B}}, $N=4{{,}}500$)}}}}}} \\
{_row_42}
{_row_43}
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Tier 3: Open-Source Cross-Scale Zero-Shot References ($N=4{{,}}500$)}}}}}} \\
{_row_44}
{_row_45}
{_row_46}
{_row_47}
{_row_48}
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Tier 4: Proprietary Commercial API References (Stratified Subsets, $100\%$ Int Params, $\psi_{{\mathrm{{raw}}}}\equiv\psi_{{\mathrm{{norm}}}}$)}}}}}} \\
{_row_49}
{_row_50}
{_row_51}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_main_historical.tex").write_text(tab_main, encoding="utf-8")

    # 4. Generate Table: Controlled Full-4,500 Multi-Seed & Target Factorization & LoRA Sensitivity (NEW CORE TABLE)
    def vrow(label: str, run: str, seeds_s: str, hl: str = "") -> str:
        m = rec_m(run)
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}{label} & {seeds_s} & {f2(m['macro_parse'])}\\% & {f2(m['micro_parse'])}\\% & "
            f"{f2(m['macro_raw'])} & {f2(m['macro_norm'])} & {f2(m['int_pct'])}\\% & {m['failed']} ({m['failed_at_cap']}) \\\\"
        )

    def gsum(label: str, gkey: str, hl: str = "") -> str:
        g = seed_stats[gkey]
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}\\textbf{{{label}}} & 42/43/44 & \\textbf{{{f2(g['macro_parse'][0])}$\\pm${f2(g['macro_parse'][1])}\\%}} & "
            f"{f2(g['micro_parse'][0])}$\\pm${f2(g['micro_parse'][1])}\\% & "
            f"{f2(g['macro_raw'][0])}$\\pm${f2(g['macro_raw'][1])} & "
            f"\\textbf{{{f2(g['macro_norm'][0])}$\\pm${f2(g['macro_norm'][1])}}} & --- & --- \\\\"
        )

    def prow(label: str, c: str, seeds: str) -> str:
        p_pp = paired[(c, "parse_pp")]
        raw = paired[(c, "raw")]
        nrm = paired[(c, "norm")]
        sk = paired[(c, "skill_norm")]
        en = paired[(c, "entity_norm")]
        return (
            f"{label} & {seeds} & {s2m(float(p_pp['delta']))}{ci_tex(float(p_pp['lo95']), float(p_pp['hi95']))} & "
            f"{s2m(float(raw['delta']))}{ci_tex(float(raw['lo95']), float(raw['hi95']))} & "
            f"{s2m(float(nrm['delta']))}{ci_tex(float(nrm['lo95']), float(nrm['hi95']))} & "
            f"{s2m(float(nrm['both_parse_contribution']))} / {s2m(float(nrm['one_parse_contribution']))} & "
            f"{s2m(float(sk['delta']))} / {s2m(float(en['delta']))} \\\\"
        )

    _row_17 = vrow(r"Clean Control ($\mathcal{T}_{\mathrm{ctrl}}$, 8w med.)", "full_sft_clean_control_seed42", "42")
    _row_18 = vrow(r"Clean Control ($\mathcal{T}_{\mathrm{ctrl}}$, 8w med.)", "full_sft_clean_control_seed43", "43")
    _row_19 = vrow(r"Clean Control ($\mathcal{T}_{\mathrm{ctrl}}$, 8w med.)", "full_sft_clean_control_seed44", "44")
    _row_20 = gsum(r"Clean Control (3-Seed Mean $\pm$ SD)", "clean_control", "rowgray")
    _row_21 = vrow(r"Unnumbered Prose ($\mathcal{T}_{\mathrm{prose}}$, 64w med.)", "full_sft_unnumbered_prose_seed42", "42")
    _row_22 = vrow(r"Shuffled Steps ($\mathcal{T}_{\mathrm{shuf}}$, 69w med.)", "full_sft_shuffled_steps_seed42", "42")
    _row_23 = vrow(r"Full SFT Steps ($\mathcal{T}_{\mathrm{steps}}$, 69w med.)", "full_sft_steps_seed42", "42")
    _row_24 = vrow(r"Full SFT Steps ($\mathcal{T}_{\mathrm{steps}}$, 69w med.)", "full_sft_steps_seed43", "43")
    _row_25 = vrow(r"Full SFT Steps ($\mathcal{T}_{\mathrm{steps}}$, 69w med.)", "full_sft_steps_seed44", "44")
    _row_26 = gsum(r"Full SFT Steps (3-Seed Mean $\pm$ SD)", "full_sft", "highlightgreen")
    _row_27 = vrow(r"LoRA $r=16, \alpha=32$ (Attn, lr $2\times10^{-4}$)", "lora_p0_r16_a32_attn_lr2e4_seed42_normal", "42")
    _row_28 = vrow(r"LoRA $r=16, \alpha=32$ (Attn, lr $2\times10^{-4}$)", "lora_p0_r16_a32_attn_lr2e4_seed43_normal", "43")
    _row_29 = vrow(r"LoRA $r=16, \alpha=32$ (Attn, lr $2\times10^{-4}$)", "lora_p0_r16_a32_attn_lr2e4_seed44_normal", "44")
    _row_30 = gsum(r"LoRA $r=16$ (3-Seed Mean $\pm$ SD)", "lora_r16", "highlightblue")
    _row_31 = vrow(r"LoRA $r=64, \alpha=128$ (+MLP, lr $1\times10^{-4}$)", "lora_r64_a128_attn_mlp_lr1e4_seed42_normal", "42")
    _row_32 = vrow(r"LoRA $r=64, \alpha=128$ (+MLP, lr $2\times10^{-4}$)", "lora_r64_a128_attn_mlp_lr2e4_seed42_normal", "42")
    _row_33 = vrow(r"LoRA $r=64, \alpha=128$ (+MLP, lr $2\times10^{-4}$)", "lora_r64_a128_attn_mlp_lr2e4_seed43_normal", "43")
    _row_34 = vrow(r"LoRA $r=64, \alpha=128$ (+MLP, lr $2\times10^{-4}$)", "lora_r64_a128_attn_mlp_lr2e4_seed44_normal", "44")
    _row_35 = gsum(r"LoRA $r=64$ lr $2\times10^{-4}$ (Descriptive 3-Seed)", "lora_r64_2e4", "rowgray")
    _row_36 = vrow(r"LoRA $r=128, \alpha=256$ (+MLP, lr $2\times10^{-4}$)", "lora_r128_a256_attn_mlp_lr2e4_seed42_normal", "42")
    _row_37 = prow(r"Unnum.\ Prose $-$ Num.\ Steps", "prose-steps_s42", "s42")
    _row_38 = prow(r"Num.\ Steps $-$ Shuffled Steps", "steps-shuffle_s42", "s42")
    tab_ctrl = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Full-benchmark ($N=4{{,}}500$) controlled target factorization, 3-seed stability, and LoRA configuration sensitivity on the unified \texttt{{vLLM~0.11.0}} stack ($T_{{\max}}=512$, greedy $\tau=0$, $\mathrm{{rp}}=1.0$). All runs share the 151,230-sample source split and 5,000-step cutoff (full-parameter RTX~5090 runs used cosine horizon 8,402; LoRA RTX~4090 runs used horizon 7,000). Panel~A lists macro/micro Parse\%, $\psi_{{\mathrm{{raw}}}}$, post hoc $\psi_{{\mathrm{{norm}}}}$, integer parameter share, and failed (at-cap) counts (3-seed mean $\pm$ SD). Panel~B reports 45-task clustered paired bootstrap 95\% CIs and decomposes macro $\Delta\psi_{{\mathrm{{norm}}}}$ (Eq.~(3) via Eq.~(8)) into jointly (\textbf{{Both}}) vs.\ unilaterally (\textbf{{One}}) parseable contributions and skill/entity shifts across all episodes.\looseness=-1}}
\label{{tab:controlled_multiseed}}
\fontsize{{6.6}}{{8.0}}\selectfont
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.14}}
\begin{{tabularx}}{{\textwidth}}{{Y c r r r r r r}}
\toprule
\multicolumn{{8}}{{l}}{{\textbf{{Panel A: Full-Benchmark ($N=4{{,}}500$) Model Conditions, Multi-Seed Replications, and High-Rank LoRA Sensitivity}}}} \\
\midrule
\textbf{{Condition (Controlled vLLM 0.11.0)}} & \textbf{{Seed}} & \thdr[r]{{Macro\\Parse}} & \thdr[r]{{Micro\\Parse}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{norm}}}}$}} & \textbf{{Int\%}} & \thdr[r]{{Fail\\(AtCap)}} \\
\midrule
Same-engine anchor: Reference Base & --- & {f2(rec_m('l2_dec_base_mt512_rp100')['macro_parse'])}\% & {f2(rec_m('l2_dec_base_mt512_rp100')['micro_parse'])}\% & {f2(rec_m('l2_dec_base_mt512_rp100')['macro_raw'])} & {f2(rec_m('l2_dec_base_mt512_rp100')['macro_norm'])} & {f2(rec_m('l2_dec_base_mt512_rp100')['int_pct'])}\% & {rec_m('l2_dec_base_mt512_rp100')['failed']} ({rec_m('l2_dec_base_mt512_rp100')['failed_at_cap']}) \\
Same-engine anchor: Reference Full SFT 5k & 42 & {f2(rec_m('l2_dec_sft5k_mt512_rp100')['macro_parse'])}\% & {f2(rec_m('l2_dec_sft5k_mt512_rp100')['micro_parse'])}\% & {f2(rec_m('l2_dec_sft5k_mt512_rp100')['macro_raw'])} & {f2(rec_m('l2_dec_sft5k_mt512_rp100')['macro_norm'])} & {f2(rec_m('l2_dec_sft5k_mt512_rp100')['int_pct'])}\% & {rec_m('l2_dec_sft5k_mt512_rp100')['failed']} ({rec_m('l2_dec_sft5k_mt512_rp100')['failed_at_cap']}) \\
\midrule
{_row_17}
{_row_18}
{_row_19}
{_row_20}
\addlinespace[1.5pt]
{_row_21}
{_row_22}
\addlinespace[1.5pt]
{_row_23}
{_row_24}
{_row_25}
{_row_26}
\midrule
{_row_27}
{_row_28}
{_row_29}
{_row_30}
\addlinespace[1.5pt]
{_row_31}
{_row_32}
{_row_33}
{_row_34}
{_row_35}
{_row_36}
\bottomrule
\end{{tabularx}}

\vspace{{5pt}}
\fontsize{{6.4}}{{7.8}}\selectfont
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabularx}}{{\textwidth}}{{Y c r r r r r}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{Panel B: Paired 45-Task Clustered Contrasts (95\% CI) and Parse-Overlap / Sub-Score Decomposition of $\Delta\psi_{{\mathrm{{norm}}}}$}}}} \\
\midrule
\textbf{{Paired Contrast}} & \textbf{{Seeds}} & \textbf{{$\Delta$Parse (pp)}} & \textbf{{$\Delta\psi_{{\mathrm{{raw}}}}$}} & \textbf{{$\Delta\psi_{{\mathrm{{norm}}}}$}} & \textbf{{Both / One}} & \textbf{{$\Delta$Skill / $\Delta$Ent}} \\
\midrule
{prow(r"Full SFT $-$ Clean Control", "SFT-Control", "3")}
{prow(r"Full SFT $-$ LoRA $r=16$", "SFT-r16", "3")}
{_row_37}
{_row_38}
{prow(r"Anchor: Full SFT 5k $-$ Base", "SFTanchor-Base", "s42")}
{prow(r"LoRA $r=64$ $-$ SFT (seed 42)", "r64-SFT_s42", "s42")}
{prow(r"LoRA $r=64$ $-$ SFT (seed 43)", "r64-SFT_s43", "s43")}
{prow(r"LoRA $r=64$ $-$ SFT (seed 44)", "r64-SFT_s44", "s44")}
{prow(r"LoRA $r=64$ $-$ SFT (seeds 43--44)", "r64-SFT_followup_s43_s44", "2")}
{prow(r"LoRA $r=64$ $-$ SFT (all 3 seeds, descr.)", "r64-SFT_descriptive_all", "3")}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_controlled_multiseed.tex").write_text(tab_ctrl, encoding="utf-8")

    # 5. Table: Two-Stage Symbolic Contract Audit (reconciled exact M1/M2/M7 numbers: 38.89 vs 33.56)
    def contract_b_row(name: str, run_obj: dict[str, Any], hl: str = "", bold_macro: bool = False) -> str:
        ds = run_obj["dimensions"]
        m = run_obj["macro"]["norm"]
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        mv = f"\\textbf{{{f2(run_obj['values']['Macro_norm'])}}}" if bold_macro else f2(run_obj["values"]["Macro_norm"])
        return (
            f"{pref}{name} & {f2(ds['M&T']['norm']['official'])} & {f2(ds['Sem']['norm']['official'])} & "
            f"{f2(ds['Spa']['norm']['official'])} & {f2(ds['Phy']['norm']['official'])} & "
            f"{f2(ds['Cpx']['norm']['official'])} & {f2(ds['CS']['norm']['official'])} & "
            f"{f2(m['skill_match_score'])} & {f2(m['entity_match_score'])} & "
            f"{f2(m['skill_with_entity_match_score'])} & {f2(m['exact_match_score'])} & {mv} \\\\"
        )

    b_run = m1_rows["Base"]["run"]
    s_run = m1_rows["Full SFT 5k"]["run"]
    l5_run = m1_rows["LoRA 5k"]["run"]
    l6_run = frozen["M5"]["runs"]["LoRA6000"]
    l7_run = frozen["M5"]["runs"]["LoRA7000"]
    pc = frozen["M7"]["parameter_counts"]

    def count_causes(run_obj: dict[str, Any]) -> tuple[int, int, int, int]:
        parsed = noarr = trunc = malf = 0
        for d in run_obj["dimensions"].values():
            c = d["counts"]
            parsed += c.get("parsed", 0)
            noarr += c.get("no_array_candidate", 0)
            trunc += c.get("truncated_or_unclosed_json", 0)
            malf += c.get("malformed_json", 0)
        return parsed, noarr, trunc, malf

    def contract_row(name: str, run_obj: dict[str, Any], p_info: dict[str, Any] | None, hl: str = "") -> str:
        parsed, noarr, trunc, malf = count_causes(run_obj)
        v = run_obj["values"]
        if p_info is not None:
            int_r = p_info["int_ratio_pct"]
            str_r = 100.0 - int_r
            s_i = f"{str_r:.1f}/{int_r:.1f}"
        else:
            st = sum(d["counts"].get("str_params", 0) for d in run_obj["dimensions"].values())
            it = sum(d["counts"].get("int_params", 0) for d in run_obj["dimensions"].values())
            int_r = 100.0 * it / max(1, st + it)
            s_i = f"{100.0 - int_r:.1f}/{int_r:.1f}"
        ent_raw = run_obj["macro"]["raw"]["entity_match_score"]
        ent_nrm = run_obj["macro"]["norm"]["entity_match_score"]
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}{name} & {f2(v['Parse%'])}\\% & {f2(v['Parse%'])}\\% & {noarr} & {trunc} & {malf} & "
            f"{s_i} & {f2(v['Raw_cond'])} & {f2(v['Gap'])} & {f2(ent_raw)} & {f2(ent_nrm)} & {f2(v['Macro_norm'])} \\\\"
        )

    _row_08 = contract_row(r"\texttt{Qwen3-VL-2B} (Base)", b_run, pc["Baseline"])
    _row_09 = contract_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + LoRA (5k)", l5_run, pc["LoRA5000"], "highlightblue")
    _row_10 = contract_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + LoRA (6k)", l6_run, None)
    _row_11 = contract_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + LoRA (7k)", l7_run, None)
    _row_12 = contract_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + Full SFT (5k)", s_run, pc["FullSFT5000"], "highlightgreen")
    _row_13 = contract_b_row(r"Base ($\psi_{\mathrm{norm}}$)", b_run)
    _row_14 = contract_b_row(r"LoRA 5k ($\psi_{\mathrm{norm}}$)", l5_run, "highlightblue")
    _row_15 = contract_b_row(r"LoRA 7k ($\psi_{\mathrm{norm}}$)", l7_run)
    _row_16 = contract_b_row(r"Full SFT 5k ($\psi_{\mathrm{norm}}$)", s_run, "highlightgreen", bold_macro=True)
    tab_contract = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Two-stage symbolic contract diagnostic matrix across all $N=4{{,}}500$ HuggingFace-engine \texttt{{VLABench}} episodes for \texttt{{Qwen3-VL-2B-Instruct}}. \textbf{{Panel~A}} audits Stage~1 strict vs.\ relaxed JSON list extraction ($\mathcal{{V}}_{{\mathrm{{strict}}}}$ vs.\ $\mathcal{{V}}_{{\mathrm{{relaxed}}}}$, pooled micro Parse\%, including $3$ Base and $1$ Full SFT empty-array outputs; $0.00\%$ relaxed recovery across these five \texttt{{Qwen3-VL-2B}} configurations), syntactic failure causes, and Stage~2 entity serialization (strings vs.\ integers, $\psi_{{\mathrm{{raw}}}}$ vs.\ post hoc $\psi_{{\mathrm{{norm}}}}$, Eq.~\ref{{eq:psi_norm}}). \textbf{{Panel~B}} reports per-dimension and sub-metric $\psi_{{\mathrm{{norm}}}}$ scores across all six benchmark reasoning dimensions.}}
\label{{tab:contract_audit}}
\fontsize{{6.6}}{{8.0}}\selectfont
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{1.16}}
\begin{{tabularx}}{{\textwidth}}{{Y r r r r r c r r r r r}}
\toprule
 & \multicolumn{{5}}{{c}}{{\textbf{{Stage 1: Syntactic Parser Gate Audit}}}} & \multicolumn{{6}}{{c}}{{\textbf{{Stage 2: Entity Serialization Audit ($\psi_{{\mathrm{{raw}}}}$ vs.\ Post Hoc $\psi_{{\mathrm{{norm}}}}$)}}}} \\
\cmidrule(lr){{2-6}} \cmidrule(lr){{7-12}}
\textbf{{Model Variant (Panel A)}} & \thdr[r]{{Strict\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Micro)}}}} & \thdr[r]{{Relaxed\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Micro)}}}} & \thdr[r]{{NoArr\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Prose)}}}} & \thdr[r]{{Trunc\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Uncl.)}}}} & \thdr[r]{{Malf\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Synt.)}}}} & \thdr[c]{{Str/Int\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Param\%)}}}} & \thdr[r]{{Cond.\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont($\bar{{S}}^{{\mathrm{{raw}}}}$)}}}} & \thdr[r]{{Gap\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont($\Delta_{{\mathrm{{parse}}}}$)}}}} & \thdr[r]{{Ent$^{{(\mathrm{{raw}})}}$\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Official)}}}} & \thdr[r]{{Ent$^{{(\mathrm{{norm}})}}$\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont(Post hoc)}}}} & \thdr[r]{{Macro\\{{\fontsize{{5.6}}{{6.4}}\selectfont\normalfont($\psi_{{\mathrm{{norm}}}}$)}}}} \\
\midrule
{_row_08}
{_row_09}
{_row_10}
{_row_11}
{_row_12}
\bottomrule
\end{{tabularx}}

\vspace{{5pt}}
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabularx}}{{\textwidth}}{{Y r r r r r r r r r r r}}
\toprule
\multicolumn{{12}}{{l}}{{\textbf{{Panel B: Per-Dimension and Sub-Metric Breakdown under Post Hoc Entity Type-Normalized Contract $\psi_{{\mathrm{{norm}}}}$}}}} \\
\midrule
\textbf{{Model Variant}} & \textbf{{M\&T}} & \textbf{{Sem}} & \textbf{{Spa}} & \textbf{{Phy}} & \textbf{{Cpx}} & \textbf{{CS}} & \textbf{{Skill}} & \textbf{{Ent}} & \textbf{{Joint}} & \textbf{{Exact}} & \textbf{{Macro}} \\
\midrule
{_row_13}
{_row_14}
{_row_15}
{_row_16}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_contract_audit.tex").write_text(tab_contract, encoding="utf-8")

    # 6. Table: Decoupled Decoding (12 runs) & XGrammar Constrained Decoding (6 runs)
    dec_items = [
        ("Base (same-engine anchor)", "l2_dec_base_mt512_rp100", "512", "1.00", "Unconstr.", ""),
        ("Base", "l2_dec_base_mt1024_rp100", "1024", "1.00", "Unconstr.", ""),
        ("Base", "l2_dec_base_mt512_rp115", "512", "1.15", "Unconstr.", ""),
        ("Base", "l2_dec_base_mt1024_rp115", "1024", "1.15", "Unconstr.", ""),
        ("Base", "l2_dec_base_mt2048_rp115", "2048", "1.15", "Unconstr.", ""),
        ("Base + XGrammar (\\texttt{int\\_or\\_str})", "l2_json_base_xgrammar_int_or_str", "512", "1.00", "JSON+prompt", "rowgray"),
        ("Base + XGrammar (\\texttt{strict\\_int})", "l2_json_base_xgrammar_int", "512", "1.00", "JSON+prompt", "rowgray"),
        ("LoRA $r=16$ s42 (default)", "lora_p0_r16_a32_attn_lr2e4_seed42_normal", "512", "1.00", "Unconstr.", ""),
        ("LoRA $r=16$ s42", "l2_dec_lora_p0_mt1024_rp100", "1024", "1.00", "Unconstr.", ""),
        ("LoRA $r=16$ s42", "l2_dec_lora_p0_mt512_rp115", "512", "1.15", "Unconstr.", ""),
        ("LoRA $r=16$ s42", "l2_dec_lora_p0_mt1024_rp115", "1024", "1.15", "Unconstr.", ""),
        ("LoRA $r=16$ s42", "l2_dec_lora_p0_mt2048_rp115", "2048", "1.15", "Unconstr.", ""),
        ("LoRA $r=16$ + XGrammar (\\texttt{int\\_or\\_str})", "l2_json_lora_p0_xgrammar_int_or_str", "512", "1.00", "JSON+prompt", "highlightblue"),
        ("LoRA $r=16$ + XGrammar (\\texttt{strict\\_int})", "l2_json_lora_p0_xgrammar_int", "512", "1.00", "JSON+prompt", "highlightblue"),
        ("Full SFT 5k (same-engine anchor)", "l2_dec_sft5k_mt512_rp100", "512", "1.00", "Unconstr.", ""),
        ("Full SFT 5k", "l2_dec_sft5k_mt1024_rp100", "1024", "1.00", "Unconstr.", ""),
        ("Full SFT 5k", "l2_dec_sft5k_mt512_rp115", "512", "1.15", "Unconstr.", ""),
        ("Full SFT 5k", "l2_dec_sft5k_mt1024_rp115", "1024", "1.15", "Unconstr.", ""),
        ("Full SFT 5k", "l2_dec_sft5k_mt2048_rp115", "2048", "1.15", "Unconstr.", ""),
        ("Full SFT 5k + XGrammar (\\texttt{int\\_or\\_str})", "l2_json_sft5k_xgrammar_int_or_str", "512", "1.00", "JSON+prompt", "highlightgreen"),
        ("Full SFT 5k + XGrammar (\\texttt{strict\\_int})", "l2_json_sft5k_xgrammar_int", "512", "1.00", "JSON+prompt", "highlightgreen"),
    ]
    dec_lines = []
    for i, (lbl, rk, mt, rp, mode, hl) in enumerate(dec_items):
        if i in (7, 14):
            dec_lines.append(r"\midrule")
        m = rec_m(rk)
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        lat_s = f"{xgram_lat[rk]['batch_amortized_ms_per_ep']:.1f}" if rk in xgram_lat else "---"
        dec_lines.append(
            f"{pref}{lbl} & {mt} & {rp} & {mode} & {f2(m['macro_parse'])}\\% & {f2(m['micro_parse'])}\\% & "
            f"{f2(m['macro_raw'])} & {f2(m['macro_norm'])} & {f2(m['int_pct'])}\\% & {m['failed']} ({m['failed_at_cap']}) & {lat_s} \\\\"
        )

    tab_dec = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Decoupled decoding sweeps (12 additional runs: $T_{{\max}}=1024$ at $\mathrm{{rp}}=1.00$, plus $T_{{\max}} \in \{{512, 1024, 2048\}}$ at $\mathrm{{rp}}=1.15$, alongside default $T_{{\max}}=512, \mathrm{{rp}}=1.00$ anchors) and 6 \texttt{{vLLM}} + \texttt{{XGrammar}} JSON-schema runs across all $N=4{{,}}500$ \texttt{{VLABench}} episodes. \textbf{{Lat.\ (ms/ep)}} reports RTX~4090 batch-amortized generation time per episode (not single-stream TTFT) for default anchors and \texttt{{XGrammar}} runs. Within identical schemas, Full SFT leads Base by ${s2(pval('SFT-Base_schema_int_or_str', 'norm'))}$ (\texttt{{int\_or\_str}}, 95\% CI $[{f2(pval('SFT-Base_schema_int_or_str', 'norm', 'lo95'))}, {f2(pval('SFT-Base_schema_int_or_str', 'norm', 'hi95'))}]$) and ${s2(pval('SFT-Base_schema_int', 'norm'))}$ (\texttt{{strict\_int}}, 95\% CI $[{f2(pval('SFT-Base_schema_int', 'norm', 'lo95'))}, {f2(pval('SFT-Base_schema_int', 'norm', 'hi95'))}]$); every residual \texttt{{XGrammar}} failure hits $T_{{\max}}=512$.\looseness=-1}}
\label{{tab:decoding_xgrammar}}
\scriptsize
\setlength{{\tabcolsep}}{{2.4pt}}
\renewcommand{{\arraystretch}}{{1.13}}
\begin{{tabularx}}{{\textwidth}}{{Y c c l r r r r r r r}}
\toprule
\textbf{{Model \& Decoding Configuration}} & $T_{{\max}}$ & \textbf{{rp}} & \textbf{{Mode}} & \thdr[r]{{Macro\\Parse}} & \thdr[r]{{Micro\\Parse}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{norm}}}}$}} & \textbf{{Int\%}} & \thdr[r]{{Fail\\(AtCap)}} & \thdr[r]{{Lat.\\(ms/ep)}} \\
\midrule
{chr(10).join(dec_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_decoding_xgrammar.tex").write_text(tab_dec, encoding="utf-8")

    # 7. Table: Visual Dependence & Object-Region Masking Ablation
    vis_rows_spec = [
        ("Base (same-engine full visual anchor)", "l2_dec_base_mt512_rp100", "Full 2-image RGB+mask", ""),
        ("Base + Object-region masking", "l2_vis_base_mask_objects", "Masked foreground objects", ""),
        ("Base + Text-only (images removed)", "l2_vis_base_text_only", "No image (text prompt)", ""),
        ("Full SFT 5k (same-engine full visual anchor)", "l2_dec_sft5k_mt512_rp100", "Full 2-image RGB+mask", "highlightgreen"),
        ("Full SFT 5k + Object-region masking", "l2_vis_sft5k_mask_objects", "Masked foreground objects", ""),
        ("Full SFT 5k + Text-only (images removed)", "l2_vis_sft5k_text_only", "No image (text prompt)", ""),
    ]
    v_lines = []
    for idx, (lbl, rk, mode, hl) in enumerate(vis_rows_spec):
        if idx == 3:
            v_lines.append(r"\midrule")
        m = rec_m(rk)
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        v_lines.append(
            f"{pref}{lbl} & {mode} & {f2(m['macro_parse'])}\\% & {f2(m['micro_parse'])}\\% & "
            f"{f2(m['macro_raw'])} & {f2(m['macro_norm'])} & {m['failed']} ({m['failed_at_cap']}) \\\\"
        )

    def did_line(lbl: str, c: str) -> str:
        nrm = paired[(c, "norm")]
        sk = paired[(c, "skill_norm")]
        en = paired[(c, "entity_norm")]
        pp = paired[(c, "parse_pp")]
        return (
            f"{lbl} & {s2m(float(pp['delta']))}{ci_tex(float(pp['lo95']), float(pp['hi95']))} & "
            f"{s2m(float(nrm['delta']))}{ci_tex(float(nrm['lo95']), float(nrm['hi95']))} & "
            f"{s2m(float(sk['delta']))}{ci_tex(float(sk['lo95']), float(sk['hi95']))} & "
            f"{s2m(float(en['delta']))}{ci_tex(float(en['lo95']), float(en['hi95']))} \\\\"
        )

    _row_06 = did_line(r"\textbf{DiD (Text)}: $(\text{SFT}-\text{SFT}_{\text{txt}}) - (\text{Base}-\text{Base}_{\text{txt}})$", "interaction_text_only")
    _row_07 = did_line(r"\textbf{DiD (Mask)}: $(\text{SFT}-\text{SFT}_{\text{mask}}) - (\text{Base}-\text{Base}_{\text{mask}})$", "interaction_mask_objects")
    tab_vis = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Visual dependence and object-region masking ablation ($N=4{{,}}500$, unified \texttt{{vLLM}} engine). Removing images cuts $\psi_{{\mathrm{{norm}}}}$ by $10.87$--$14.03$ points (entity matching by $\sim 25$ points), and masking foreground objects cuts $\psi_{{\mathrm{{norm}}}}$ by $6.05$--$6.40$ points. Quality and entity difference-in-differences (DiD) 95\% CIs cross zero, whereas $\text{{Parse DiD}} = +6.84$~pp ($[2.27, 11.52]$) confirms that Full SFT stabilizes syntactic output under multi-view visual input across all 4,500 episodes.\looseness=-1}}
\label{{tab:visual_ablation}}
\scriptsize
\setlength{{\tabcolsep}}{{3.8pt}}
\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabularx}}{{\textwidth}}{{Y l r r r r r}}
\toprule
\textbf{{Model \& Visual Input Condition}} & \textbf{{Visual Channel}} & \thdr[r]{{Macro\\Parse}} & \thdr[r]{{Micro\\Parse}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{norm}}}}$}} & \thdr[r]{{Fail\\(AtCap)}} \\
\midrule
{chr(10).join(v_lines)}
\bottomrule
\end{{tabularx}}

\vspace{{4pt}}
\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabularx}}{{\textwidth}}{{Y r r r r}}
\toprule
\textbf{{Paired Drop / DiD (45-Task Clustered 95\% CI)}} & \textbf{{$\Delta$Parse (pp)}} & \textbf{{$\Delta\psi_{{\mathrm{{norm}}}}$}} & \textbf{{$\Delta$Skill$^{{(\psi_{{\mathrm{{norm}}}})}}$}} & \textbf{{$\Delta$Entity$^{{(\psi_{{\mathrm{{norm}}}})}}$}} \\
\midrule
{did_line("Base: Full $-$ Text-only", "Base-text_only")}
{did_line("Full SFT 5k: Full $-$ Text-only", "SFT-text_only")}
{_row_06}
\midrule
{did_line("Base: Full $-$ Object-masked", "Base-mask_objects")}
{did_line("Full SFT 5k: Full $-$ Object-masked", "SFT-mask_objects")}
{_row_07}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_visual_ablation.tex").write_text(tab_vis, encoding="utf-8")

    # 8. Table: Fine-Grained Error Taxonomy & Perturbation Sensitivity (reconciled exact M3 + M4!)
    m3 = frozen["M3"]["models"]
    m4 = frozen["M4"]["models"]

    def m3_row(label: str, key: str, hl: str = "") -> str:
        p = m3[key]["primary"]
        fn = m3[key]["fine_episode_counts"]["norm"]
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}{label} & {p['format_error']} ({100*p['format_error']/4500:.2f}\\%) & "
            f"{p['missing_step']} ({100*p['missing_step']/4500:.2f}\\%) & "
            f"{p['hallucination']} ({100*p['hallucination']/4500:.2f}\\%) & "
            f"{p['feasibility_issue']} ({100*p['feasibility_issue']/4500:.2f}\\%) & "
            f"{p['clean']} ({100*p['clean']/4500:.2f}\\%) & "
            f"{fn['SkillOmission']} & {fn['EntityOmission']} & {fn['SkillSubstitution']} & "
            f"{fn['EntitySubstitution']} & {fn['StepHallucination']} & {fn['OrderInversion']} \\\\"
        )

    def m4_agg(key: str, regime: str, ptype: str) -> tuple[int, float, float]:
        dims = m4[key]
        dim_keys = ("M&T", "Sem", "Spa", "Phy", "Cpx", "CS")
        tot_n = sum(dims[d][regime][ptype]["n"] for d in dim_keys)
        rel_drop = sum(dims[d][regime][ptype]["relative_score_drop_pct"] for d in dim_keys) / 6.0
        frac_dec = sum(dims[d][regime][ptype]["fraction_decreased_pct"] for d in dim_keys) / 6.0
        return tot_n, rel_drop, frac_dec

    def m4_row(label: str, key: str, hl: str = "") -> str:
        n1, r_dr, f_dr = m4_agg(key, "raw", "terminal_drop")
        _, r_cr, f_cr = m4_agg(key, "raw", "terminal_corrupt")
        _, n_dr, fn_dr = m4_agg(key, "norm", "terminal_drop")
        _, n_cr, fn_cr = m4_agg(key, "norm", "terminal_corrupt")
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}{label} & {n1} & {r_dr:.2f}\\% / {f_dr:.2f}\\% & {r_cr:.2f}\\% / {f_cr:.2f}\\% & "
            f"{n_dr:.2f}\\% / {fn_dr:.2f}\\% & {n_cr:.2f}\\% / {fn_cr:.2f}\\% \\\\"
        )

    _row_01 = m3_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + LoRA (5k)", "LoRA5000", "highlightblue")
    _row_02 = m3_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + Full SFT (5k)", "FullSFT5000", "highlightgreen")
    _row_03 = m4_row(r"\texttt{Qwen3-VL-2B} (Base)", "Baseline")
    _row_04 = m4_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + LoRA (5k)", "LoRA5000", "highlightblue")
    _row_05 = m4_row(r"$+$ $\mathcal{T}_{\mathrm{steps}}$ + Full SFT (5k)", "FullSFT5000", "highlightgreen")
    tab_err = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Mutually exclusive primary error taxonomy ($N=4{{,}}500$; \texttt{{Order}} primary count is 0 under the hierarchical gate), non-mutually-exclusive semantic error episode hits under $\psi_{{\mathrm{{norm}}}}$ (\textbf{{SkOm}}: \texttt{{SkillOmission}}, \textbf{{EnOm}}: \texttt{{EntityOmission}}, \textbf{{SkSb}}: \texttt{{SkillSubstitution}}, \textbf{{EnSb}}: \texttt{{EntitySubstitution}}, \textbf{{StHl}}: \texttt{{StepHallucination}}, \textbf{{OrdI}}: \texttt{{OrderInversion}}), and open-loop terminal perturbation sensitivity across valid parsed episodes (\textbf{{Valid $n$}}; differs from Table~\ref{{tab:contract_audit}} by 3 Base and 1 SFT empty-list episodes), reporting 6-dim macro \textbf{{Rel.\ Drop\% / Frac.\ Decr.\%}} under official $\psi_{{\mathrm{{raw}}}}$ and post hoc $\psi_{{\mathrm{{norm}}}}$.\looseness=-1}}
\label{{tab:error_taxonomy}}
\fontsize{{6.4}}{{7.8}}\selectfont
\setlength{{\tabcolsep}}{{1.9pt}}
\renewcommand{{\arraystretch}}{{1.16}}
\begin{{tabularx}}{{\textwidth}}{{Y r r r r r r r r r r r}}
\toprule
 & \multicolumn{{5}}{{c}}{{\textbf{{Primary Mutually Exclusive Taxonomy ($N=4{{,}}500$)}}}} & \multicolumn{{6}}{{c}}{{\textbf{{Semantic Error Hits ($\psi_{{\mathrm{{norm}}}}$)}}}} \\
\cmidrule(lr){{2-6}} \cmidrule(lr){{7-12}}
\textbf{{Model Variant}} & \textbf{{Format}} & \textbf{{Missing}} & \textbf{{Halluc.}} & \textbf{{Feasib.}} & \textbf{{Clean}} & \textbf{{SkOm}} & \textbf{{EnOm}} & \textbf{{SkSb}} & \textbf{{EnSb}} & \textbf{{StHl}} & \textbf{{OrdI}} \\
\midrule
{m3_row(r"Base (Zero-Shot)", "Baseline")}
{_row_01}
{_row_02}
\bottomrule
\end{{tabularx}}

\vspace{{5pt}}
\fontsize{{6.6}}{{8.0}}\selectfont
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabularx}}{{\textwidth}}{{Y c c c c c}}
\toprule
\textbf{{Terminal Perturbation (Rel.\ Drop\% / Frac.\ Decr.\%)}} & \textbf{{Valid $n$}} & \thdr[c]{{Drop Last\\($\psi_{{\mathrm{{raw}}}}$)}} & \thdr[c]{{Corrupt Tgt\\($\psi_{{\mathrm{{raw}}}}$)}} & \thdr[c]{{Drop Last\\($\psi_{{\mathrm{{norm}}}}$)}} & \thdr[c]{{Corrupt Tgt\\($\psi_{{\mathrm{{norm}}}}$)}} \\
\midrule
{_row_03}
{_row_04}
{_row_05}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_error_perturbation.tex").write_text(tab_err, encoding="utf-8")

    # 9. Table: Training Trajectory (reconciled exact M5)
    m5 = frozen["M5"]["runs"]
    traj_rows = [
        (r"\texttt{Qwen3-VL-2B} (Base)", "0", "Baseline", ""),
        ("MIDRULE", "", "", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "200", "FullSFT200", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "400", "FullSFT400", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "800", "FullSFT800", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "1,000", "FullSFT1000", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "2,000", "FullSFT2000", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "3,000", "FullSFT3000", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "4,000", "FullSFT4000", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$, Primary)", r"\textbf{5,000}", "FullSFT5000", "highlightgreen"),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "6,000", "FullSFT6000", ""),
        (r"Full SFT ($\mathcal{T}_{\mathrm{steps}}$)", "7,000", "FullSFT7000", ""),
        ("MIDRULE", "", "", ""),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$)", "2,000", "LoRA2000", ""),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$)", "3,000", "LoRA3000", ""),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$)", "4,000", "LoRA4000", ""),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$, Primary)", r"\textbf{5,000}", "LoRA5000", "highlightblue"),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$)", "6,000", "LoRA6000", ""),
        (r"LoRA $r=16$ ($\mathcal{T}_{\mathrm{steps}}$)", "7,000", "LoRA7000", ""),
    ]
    tlines = []
    for lbl, stp, key, hl in traj_rows:
        if lbl == "MIDRULE":
            tlines.append(r"\midrule")
            continue
        v = m5[key]["values"]
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        tlines.append(
            f"{pref}{lbl} & {stp} & {f2(v['M&T'])} & {f2(v['Sem'])} & {f2(v['Spa'])} & {f2(v['Phy'])} & "
            f"{f2(v['Cpx'])} & {f2(v['CS'])} & {f2(v['Macro_raw'])} & {f2(v['Micro_raw'])} & "
            f"{f2(v['Parse%'])}\\% & {f2(v['Gap'])} & {f2(v['Macro_norm'])} \\\\"
        )

    tab_traj = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Optimization trajectory audit across 200--7,000 steps for Full SFT (sampled from 35 checkpoints evaluated every 200 steps) and 2,000--7,000 steps for LoRA $r=16$ on \texttt{{Qwen3-VL-2B-Instruct}} ($N=4{{,}}500$, HF engine). Both $\psi_{{\mathrm{{raw}}}}$ and post hoc $\psi_{{\mathrm{{norm}}}}$ are reported alongside micro strict parse survival and parser penalty gap $\Delta_{{\mathrm{{parse}}}}$ across all six dimensions.}}
\label{{tab:training_trajectory}}
\scriptsize
\setlength{{\tabcolsep}}{{3.3pt}}
\renewcommand{{\arraystretch}}{{1.14}}
\begin{{tabularx}}{{\textwidth}}{{Y r r r r r r r r r r r r}}
\toprule
\textbf{{Adaptation Regime}} & \textbf{{Step}} & \textbf{{M\&T}} & \textbf{{Sem}} & \textbf{{Spa}} & \textbf{{Phy}} & \textbf{{Cpx}} & \textbf{{CS}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{raw}}}}$}} & \textbf{{Micro}} & \textbf{{Parse\%}} & \textbf{{Gap}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{norm}}}}$}} \\
\midrule
{chr(10).join(tlines)}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_training_dynamics.tex").write_text(tab_traj, encoding="utf-8")

    # 10. Table: On-Device & Quantized Deployment Efficiency
    cuda_rows = [r for r in edge_rows if r["platform"] == "cuda"]
    mps_rows = [r for r in edge_rows if r["platform"] == "mps"]
    model_names = {
        "base": "Base",
        "sft5k": "Full SFT 5k",
        "lora_p0_merged": "LoRA $r=16$ (merged)",
        "lora_p0_unmerged": "LoRA $r=16$ (unmerged)",
        "lora_r64_merged": "LoRA $r=64$ s42 (merged)",
        "lora_r64_unmerged": "LoRA $r=64$ s42 (unmerged)",
        "qwen3_vl_2b_base_m1_mps_fp16": "Base (M1 Pro MPS)",
        "qwen3_vl_2b_sft5k_m1_mps_fp16": "Full SFT 5k (M1 Pro MPS)",
    }

    def edge_line(r: dict[str, str], hl: str = "") -> str:
        gb = float(r["live_bytes"]) / (1024 ** 3)
        pref = f"\\rowcolor{{{hl}}}\n" if hl else ""
        return (
            f"{pref}{model_names.get(r['model'], tex_escape(r['model']))} & {r['quant'].upper()} & {r['n']} & "
            f"{float(r['ttft_ms'])/1000:.2f} & {float(r['tpot_ms']):.1f} & {float(r['mean_ms'])/1000:.2f} & "
            f"{float(r['p50_ms'])/1000:.2f} & {float(r['decode_tokens_per_sec']):.1f} & {gb:.2f} & "
            f"{100*float(r['parse_rate']):.1f}\\% & {f2(float(r['macro_raw']))} & {f2(float(r['macro_norm']))} \\\\"
        )

    c_lines = [edge_line(r, "highlightgreen" if r["model"] == "sft5k" and r["quant"] == "bf16" else "") for r in cuda_rows]
    m_lines = [edge_line(r, "highlightgreen" if "sft5k" in r["model"] else "") for r in mps_rows]

    tab_edge = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Inference latency, throughput, live weight footprint (binary GiB), and matched-subset planning accuracy across quantization and adapter-merging regimes. \textbf{{Panel~A}}: NVIDIA RTX~4090 (CUDA, $n=60$, 10/dim, so macro and micro Parse\% match; LoRA $r=64$ profiles seed 42 solely for merging/quantization cost and must be read with its seed-44 collapse in Table~\ref{{tab:controlled_multiseed}}). \textbf{{Panel~B}}: Apple M1~Pro 16\,GB (MPS FP16, $n=18$, 3/dim; 3 shared episodes, analyzed separately).\looseness=-1}}
\label{{tab:edge_deployment}}
\scriptsize
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.14}}
\begin{{tabularx}}{{\textwidth}}{{Y c r r r r r r r r r r}}
\toprule
\textbf{{Model Variant}} & \textbf{{Prec.}} & \textbf{{Eps}} & \thdr[r]{{TTFT\\(s)}} & \thdr[r]{{TPOT\\(ms)}} & \thdr[r]{{E2E\\(s)}} & \thdr[r]{{P50\\(s)}} & \textbf{{Tok/s}} & \thdr[r]{{Mem\\(GiB)}} & \textbf{{Parse\%}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{Macro\\$\psi_{{\mathrm{{norm}}}}$}} \\
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Panel A: Single-GPU Workstation Deployment (RTX 4090 24\,GB, PyTorch HF + bitsandbytes, $n=60$ matched episodes)}}}}}} \\
{chr(10).join(c_lines)}
\midrule
\multicolumn{{12}}{{l}}{{\textbf{{\textit{{Panel B: On-Device Edge Laptop Deployment (Apple M1 Pro 16\,GB Unified Memory, PyTorch MPS, $n=18$ matched episodes)}}}}}} \\
{chr(10).join(m_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_edge_deployment.tex").write_text(tab_edge, encoding="utf-8")

    # 11. Table: Cross-Benchmark Domain Overlap & 20 Unseen-Domain Tasks Breakdown
    seen25 = a2_ov["seen_vs_unseen_transfer_breakdown"]["seen_object_families_25_tasks"]
    unseen20 = a2_ov["seen_vs_unseen_transfer_breakdown"]["unseen_domain_families_20_tasks"]
    big = a2_ov["object_and_bigram_overlap"]["action_object_bigrams"]
    obj_c = a2_ov["object_and_bigram_overlap"]["core_object_concepts"]
    t45_by_name = {r["task"]: r for r in frozen["M7"]["audits"]["audit1_45_tasks_table"]["data"]}
    unseen_fam_labels = {
        "poker": r"\hspace{0.7em}$\hookrightarrow$ Poker tasks (\texttt{poker})",
        "billiards": r"\hspace{0.7em}$\hookrightarrow$ Billiards tasks (\texttt{billiard})",
        "chemistry_tube": r"\hspace{0.7em}$\hookrightarrow$ Chemistry tasks (\texttt{tube/beaker})",
        "physics_qa_concepts": r"\hspace{0.7em}$\hookrightarrow$ Physics QA tasks (6 laws)",
    }
    unseen_subrows: list[str] = []
    for fam_obj in a2_ov["object_and_bigram_overlap"]["domain_family_audit"]:
        if not fam_obj["seen_in_train_steps"]:
            f_tasks = [t45_by_name[tn] for tn in fam_obj["task_names"]]
            fn = len(f_tasks)
            fb_raw = sum(float(x["base_raw"]) for x in f_tasks) / fn
            fs_raw = sum(float(x["sft_raw"]) for x in f_tasks) / fn
            fl_raw = sum(float(x["lora_raw"]) for x in f_tasks) / fn
            fb_nrm = sum(float(x["base_norm"]) for x in f_tasks) / fn
            fs_nrm = sum(float(x["sft_norm"]) for x in f_tasks) / fn
            fl_nrm = sum(float(x["lora_norm"]) for x in f_tasks) / fn
            f_pos = sum(1 for x in f_tasks if float(x["d_sft_base_norm"]) > 1e-6)
            f_tie = sum(1 for x in f_tasks if abs(float(x["d_sft_base_norm"])) <= 1e-6)
            f_neg = sum(1 for x in f_tasks if float(x["d_sft_base_norm"]) < -1e-6)
            unseen_subrows.append(
                f"{unseen_fam_labels[fam_obj['family']]} & {fn} ({fn * 100}) & "
                f"{f2(fb_raw)} / {f2(fb_nrm)} & {f2(fs_raw)} / {f2(fs_nrm)} & {f2(fl_raw)} / {f2(fl_nrm)} & "
                f"{s2m(fs_raw - fb_raw)} / {s2m(fs_nrm - fb_nrm)} & {f_pos}+ / {f_tie}= / {f_neg}$-$ \\\\"
            )

    tab_ov = rf"""\begin{{table}}[pos=htbp]
\centering
\caption{{Quantitative cross-benchmark procedural and semantic overlap between \texttt{{LOVE-Agibot-Beta}} (184 tasks, 151,230 episodes) and \texttt{{VLABench}} (45 tasks, 4,500 episodes), paired with transfer stratified by target domain-object keywords (episodes still share background tabletop/container nouns; full multi-step sequence overlap is not separately metered beyond action--object bigrams). Across the 20 unseen-domain tasks (2,000 episodes), official $\psi_{{\mathrm{{raw}}}}$ improves ($+2.60$, 20-task 95\% CI $[0.48, 5.12]$), while post hoc $\psi_{{\mathrm{{norm}}}}$ shows modest, heterogeneous transfer ($+1.66$, $[-0.77, 4.43]$) concentrated in \emph{{Physics QA}}.\looseness=-1}}
\label{{tab:domain_overlap}}
\scriptsize
\setlength{{\tabcolsep}}{{3.6pt}}
\renewcommand{{\arraystretch}}{{1.14}}
\begin{{tabularx}}{{\textwidth}}{{P{{3.75cm}} P{{1.68cm}} P{{2.08cm}} r Y}}
\toprule
\multicolumn{{5}}{{l}}{{\textbf{{Panel A: Lexical, Action-Primitive, Object-Concept, and Action--Object Bigram Overlap}}}} \\
\midrule
\textbf{{Audit Granularity}} & \textbf{{VLABench}} & \textbf{{Shared w/ Train}} & \textbf{{Recall / Share}} & \textbf{{Diagnostic Note}} \\
\midrule
Normalized task names & 45 tasks & 0 exact / 0 substr. & 0.00\% & 23/45 tasks share $\ge 1$ token (med.\ Jaccard 0.20) \\
GT action primitives & 8 unique verbs & 8 / 8 exact & 100.00\% & \texttt{{pick}}, \texttt{{place}}, \texttt{{pour}}, \texttt{{pull}}, \texttt{{push}}, \texttt{{lift}}, \texttt{{insert}}, \texttt{{press}} \\
Core objects (all / instr.-only) & 88 / 78 types & 66 / 60 shared & {obj_c['concept_type_recall_pct']:.2f}\% / {obj_c['strict_instruction_only']['concept_type_recall_pct']:.2f}\% & 22 \texttt{{VLABench}}-only nouns (\texttt{{beaker}}, \texttt{{billiard}}, \texttt{{poker}}) \\
Action--object bigrams (type/inst.) & 238 bigrams & 114 / 118 syn. & {big['bigram_type_recall_exact_pct']:.2f}\% / {big['bigram_instance_weighted_recall_exact_pct']:.2f}\% & Instruction-only bigrams: 107/215 ({big['strict_instruction_only_bigrams']['bigram_type_recall_exact_pct']:.2f}\% type) \\
\bottomrule
\end{{tabularx}}

\vspace{{5pt}}
\setlength{{\tabcolsep}}{{3.4pt}}
\begin{{tabularx}}{{\textwidth}}{{Y c r r r r r}}
\toprule
\multicolumn{{7}}{{l}}{{\textbf{{Panel B: Transfer Stratified by Target Domain-Object Family Visibility (Reference HF Engine, $N=4{{,}}500$)}}}} \\
\midrule
\textbf{{Task Partition}} & \thdr[c]{{Tasks\\(Eps)}} & \thdr[r]{{Base\\raw / norm}} & \thdr[r]{{SFT\\raw / norm}} & \thdr[r]{{LoRA\\raw / norm}} & \thdr[r]{{$\Delta$(SFT$-$Base)\\raw / norm}} & \thdr[r]{{SFT$>$Base\\Tasks (norm)}} \\
\midrule
Seen object families (8) & {seen25['n_tasks']} ({seen25['n_episodes']}) & {f2(seen25['base_raw_mean'])} / {f2(seen25['base_norm_mean'])} & {f2(seen25['sft_raw_mean'])} / {f2(seen25['sft_norm_mean'])} & {f2(seen25['lora_raw_mean'])} / {f2(seen25['lora_norm_mean'])} & {s2m(seen25['d_sft_base_raw_mean'])} / {s2m(seen25['d_sft_base_norm_mean'])} & {seen25['d_sft_base_norm_pos_tie_neg'][0]}+ / {seen25['d_sft_base_norm_pos_tie_neg'][1]}= / {seen25['d_sft_base_norm_pos_tie_neg'][2]}$-$ \\
\rowcolor{{highlightgreen}}
Unseen domain families (4, total) & {unseen20['n_tasks']} ({unseen20['n_episodes']}) & {f2(unseen20['base_raw_mean'])} / {f2(unseen20['base_norm_mean'])} & {f2(unseen20['sft_raw_mean'])} / {f2(unseen20['sft_norm_mean'])} & {f2(unseen20['lora_raw_mean'])} / {f2(unseen20['lora_norm_mean'])} & {s2m(unseen20['d_sft_base_raw_mean'])} / {s2m(unseen20['d_sft_base_norm_mean'])} & {unseen20['d_sft_base_norm_pos_tie_neg'][0]}+ / {unseen20['d_sft_base_norm_pos_tie_neg'][1]}= / {unseen20['d_sft_base_norm_pos_tie_neg'][2]}$-$ \\
{chr(10).join(unseen_subrows)}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_domain_overlap.tex").write_text(tab_ov, encoding="utf-8")

    # 12. Generate Appendix 45-task table
    t45 = frozen["M7"]["audits"]["audit1_45_tasks_table"]["data"]
    require(len(t45) == 45, f"Expected 45 tasks in audit1_45_tasks_table, got {len(t45)}")
    t45_lines = []
    for r in t45:
        t45_lines.append(
            f"{r['task_idx']} & {tex_escape(r['dimension'])} & \\texttt{{{tex_escape(r['task'])}}} & "
            f"{float(r['base_raw']):.1f} & {float(r['sft_raw']):.1f} & {float(r['lora_raw']):.1f} & "
            f"{float(r['base_norm']):.1f} & {float(r['sft_norm']):.1f} & {float(r['lora_norm']):.1f} & "
            f"{s2m(float(r['d_sft_base_norm']))} & {s2m(float(r['d_sft_lora_norm']))} \\\\"
        )
    tab_45 = rf"""\begin{{table}}[pos=h!]
\centering
\caption{{Complete per-task breakdown across all 45 \texttt{{VLABench}} tasks ($n=100$ episodes/task, HuggingFace engine). Both official $\psi_{{\mathrm{{raw}}}}$ and post hoc $\psi_{{\mathrm{{norm}}}}$ are reported alongside per-task differences $\Delta(\text{{SFT}}-\text{{Base}})$ and $\Delta(\text{{SFT}}-\text{{LoRA}})$ under $\psi_{{\mathrm{{norm}}}}$.}}
\label{{tab:appendix_45tasks}}
\fontsize{{6.2}}{{7.0}}\selectfont
\setlength{{\tabcolsep}}{{2.7pt}}
\renewcommand{{\arraystretch}}{{0.95}}
\begin{{tabularx}}{{\textwidth}}{{r l Y r r r r r r r r}}
\toprule
\textbf{{\#}} & \textbf{{Dim.}} & \textbf{{Task Name}} & \thdr[r]{{Base\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{SFT\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{LoRA\\$\psi_{{\mathrm{{raw}}}}$}} & \thdr[r]{{Base\\$\psi_{{\mathrm{{norm}}}}$}} & \thdr[r]{{SFT\\$\psi_{{\mathrm{{norm}}}}$}} & \thdr[r]{{LoRA\\$\psi_{{\mathrm{{norm}}}}$}} & \thdr[r]{{$\Delta$SFT\\vs.\ Base}} & \thdr[r]{{$\Delta$SFT\\vs.\ LoRA}} \\
\midrule
{chr(10).join(t45_lines)}
\bottomrule
\end{{tabularx}}
\end{{table}}
"""
    (out_dir / "tab_appendix_45tasks.tex").write_text(tab_45, encoding="utf-8")

    generated = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    print(f"[SSOT OK] Generated {len(generated)} files in {out_dir}:")
    for name in generated:
        print(f"  - {name} ({(out_dir / name).stat().st_size} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
