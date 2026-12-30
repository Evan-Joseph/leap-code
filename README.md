# LEAP: Structured Supervision Targets for Compact VLM Task Planning

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/Evan-Joseph/leap-code/actions/workflows/ci.yml"><img src="https://github.com/Evan-Joseph/leap-code/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta"><img src="https://img.shields.io/badge/Dataset-LOVE--Agibot--Beta-teal" alt="Source Keyframes"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/leap-agibot-processed"><img src="https://img.shields.io/badge/Dataset-Processed%20Splits-green" alt="Processed Dataset"></a>
  <a href="https://huggingface.co/EvanSirius/leap-ckpts"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-blue" alt="Checkpoints"></a>
  <a href="https://github.com/OpenMOSS/VLABench/issues/95"><img src="https://img.shields.io/badge/Upstream%20Audit-VLABench%2395-orange" alt="VLABench #95"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-gray" alt="MIT License"></a>
</p>

Official training, factorized control-target construction, LoRA configuration sweep, `vLLM` / `XGrammar` evaluation, visual-masking ablation, hardware deployment profiling, and two-stage symbolic contract audit code for:

> **Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models**  
> Shenzhou Gao, Peijian Zhang\* (*College of Computer Science and Technology, Qingdao University*)  
> *Neurocomputing* (under revision)

<p align="center">
  <img src="assets/leap_framework.png" width="98%" alt="LEAP Procedural Interface and Two-Stage Symbolic Contract Overview">
</p>

We fine-tune `Qwen3-VL-2B-Instruct` on `151,230` single-frame manipulation trajectories (`184` tasks from `LOVE-Agibot-Beta`, median `5` steps / `69` words) and evaluate zero-shot open-loop symbolic planning across all `4,500` episodes (`45` tasks, `6` reasoning dimensions) of `VLABench` (vendored official evaluator `OpenMOSS/VLABench` commit [`f8b6300`](https://github.com/OpenMOSS/VLABench/commit/f8b63000bf919b86500b0fad7e69b33e46825602)).

---

## Verified Key Findings (Dual-Stack Separated, Zero Cross-Engine Subtraction)

All quantitative evaluations report official unnormalized scores (`psi_raw`, theoretical max `80.0` in `VLABench/evaluation/utils.py`) side by side with **post hoc** entity type-normalized scores (`psi_norm`, string-vs-integer mismatch reported upstream at [`OpenMOSS/VLABench#95`](https://github.com/OpenMOSS/VLABench/issues/95)) and Parse%.

### 1. Controlled `vLLM 0.11.0` Suite (40 Full Runs × 4,500 Episodes = 180,000 Predictions)

Frozen machine-verified tables live in [`docs/LEAP_1228_final/`](docs/LEAP_1228_final/) (including all `40` run summaries, `30` paired contrasts, `1,350` unrounded 45-task breakdowns, normalization sensitivity, and `XGrammar` batch latency).

<p align="center">
  <img src="assets/controlled_results.png" width="95%" alt="Controlled Target Factorization, 3-Seed Stability, and LoRA Sensitivity">
</p>

| Condition (`Qwen3-VL-2B`, 5k cutoff) | Seeds | Macro Parse% | Macro `psi_raw` | Macro `psi_norm` (post hoc) | Key Diagnostic Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full SFT Steps** ($\mathcal{T}_{\mathrm{steps}}$, 69w) | 42/43/44 | `96.32 ± 0.57%` | `28.69 ± 0.40` | **`38.11 ± 0.95`** | Beats Clean Control on all 3 seeds: `+9.95 pp` Parse, `+4.70` raw, `+3.54 [0.83, 6.32]` norm |
| **Clean Control** ($\mathcal{T}_{\mathrm{ctrl}}$, 8w) | 42/43/44 | `86.37 ± 0.18%` | `23.99 ± 0.12` | `34.57 ± 0.18` | Decomposition of `+3.54` norm: unilateral parse `+3.82`, jointly parsed `-0.28`; order-agnostic skill recall `+9.06`, entity `-0.21` |
| **Unnumbered Prose** ($\mathcal{T}_{\mathrm{prose}}$, 64w) | 42 | `95.50%` | `31.51` | `39.63` | Slightly exceeds numbered steps (`37.84`, s42; `+1.79 [0.50, 3.11]`), showing explicit numbering is unnecessary |
| **Shuffled Steps** ($\mathcal{T}_{\mathrm{shuf}}$, 69w) | 42 | `83.77%` | `27.47` | `36.44` | Cuts Parse by `-12.49 pp [7.76, 17.13]` vs. ordered steps; norm delta `+1.41 [-2.48, 5.08]` crosses zero |
| **LoRA `r=16` Attn (`lr=2e-4`)** | 42/43/44 | `85.46 ± 3.79%` | `27.06 ± 5.66` | `32.49 ± 4.14` | `4.4×` higher seed SD than Full SFT; Full SFT − LoRA `r=16` = `+5.62 [2.75, 8.43]` |
| **LoRA `r=64` Attn+MLP (`lr=2e-4`)** | 42/43/44 | `75.45 ± 35.31%` | `25.50 ± 15.48` | `28.24 ± 16.26` | **High 3-seed variance**: s42 `39.87`, s43 `35.20`, s44 `9.67` (`2,927/4,500` unparseable, `55` at cap) |
| **LoRA `r=128` Attn+MLP (`lr=2e-4`)** | 42 | `2.44%` | `0.53` | `0.53` | Pre-cap format failure (`4,385` failures, only `12` at cap; consistent with source-format prose override) |
| **XGrammar (`int_or_str` / `strict_int`)** | 42 | `96.99% / 97.36%` | `29.30 / 40.39` | **`39.96 / 40.39`** | Under matched schemas, Full SFT leads Base by `+3.46` / `+3.17` while constrained runs cut SFT batch latency (`352.9 -> 322.9 / 308.0 ms/ep`) |
| **Visual Ablations (`mask_objects` / `text_only`)** | 42 | `92.84% / 92.69%` | `26.63 / 24.23` | `31.95 / 24.33` | Strong visual reliance (`-6.40` / `-14.03` vs. `38.35` anchor); quality/entity DiD CIs cross zero, **`Parse DiD = +6.84 pp [2.27, 11.52]`** |

### 2. Reference HuggingFace Engine Audit (`N = 4,500`) & Hardware Profiling

<p align="center">
  <img src="assets/decoding_visual_edge.png" width="95%" alt="Decoding Controls, Visual Dependence, and Edge Profiling">
</p>

- **Stage 1 & Stage 2 Contract Audit**: Across the five reference HF `Qwen3-VL-2B` configurations, relaxed parsing recovers **`0/2,173` failures (`0.00%`)**. Full SFT 5k (`96.00%` micro Parse, `28.38` raw, **`38.89`** post hoc norm) leads Base (`93.16%`, `25.10` raw, `35.66` norm) and LoRA 5k (`86.11%`, `28.22` raw, `33.56` norm, `51.2%` integer schema drift) across 45-task clustered bootstrap tests (`B = 100,000`).
- **On-Device & Quantized Profiling ([`docs/LEAP_edge_1228.csv`](docs/LEAP_edge_1228.csv))**:
  - **NVIDIA RTX 4090 (`n=60`, 18 configs)**: Full SFT 5k BF16 matches Base live weights (`3.96 GiB`) and latency (`4.21 s` vs. `4.22 s`) while unmerged PEFT LoRA incurs **`59.1%–84.5%` BF16 latency overhead**.
  - **Apple M1 Pro 16 GB (MPS FP16, `n=18`, Base vs. Full SFT 5k)**: Full SFT 5k cuts mean E2E latency by `18.8%` (`46.19 s -> 37.53 s`) and lifts Parse `83.3% -> 100.0%`.

---

## Repository Structure

```text
leap-code/
├── .github/workflows/ci.yml           # Hygiene, frozen-data & Python syntax CI
├── assets/                            # Paper overview, results & qualitative case PNGs
├── configs/config.py                  # Shared training and evaluation configuration
├── docs/
│   ├── LEAP_1228_final/               # Frozen 40-run vLLM, 45-task, norm, runtime, XGrammar & API audit artifacts
│   ├── LEAP_controls_1228.json        # Deterministic control-channel statistics & SHA-256 digests
│   └── LEAP_edge_1228.csv             # RTX 4090 (n=60) and Apple M1 Pro (n=18) profiling logs
├── envs/ & qwen-ft-env.yml            # Conda / PyTorch environment specifications
├── scripts/
│   ├── data/                          # Factorized control dataset builder (Steps / Control / Prose / Shuffled)
│   ├── training/                      # Full SFT training pipeline & common Qwen3-VL utilities
│   ├── ablation/                      # LoRA attention / attention+MLP training & evaluation scripts
│   ├── evaluation/                    # HF, vLLM/XGrammar, visual-ablation, error-taxonomy & edge profiling
│   ├── audit/                         # Evaluator SHA-256 & R3-3 minimal examples, contract audits & SSOT tables
│   ├── internvl3/                     # Cross-family 1B training & evaluation scripts
│   └── utils/                         # LOVE-Agibot-Beta preparation & dataset verification utilities
├── VLABench/                          # Official OpenMOSS/VLABench submodule pinned at commit f8b6300
├── CITATION.cff                       # Machine-readable citation metadata
├── LICENSE                            # MIT License
└── Makefile                           # Single-command verification and SSOT entry points
```

---

## Quick Verification & Reproducibility Commands

```bash
# Clone with pinned VLABench submodule (commit f8b6300)
git clone --recursive https://github.com/Evan-Joseph/leap-code.git
cd leap-code
```

| Verification Target | Command | Runtime & Hardware |
| :--- | :--- | :--- |
| **Repository Hygiene Check** (zero hardcoded paths / `except: pass`) | `make hygiene-check` | ~1s, CPU |
| **Verify Frozen 40-Run, 45-Task, Edge & XGrammar Tables** | `make verify-frozen-data` | ~1s, CPU |
| **Verify 4 Vendored VLABench SHA-256s & Minimal `psi_raw -> psi_norm` Examples** | `make verify-r3-3` | ~1s, CPU *(requires `VLABench` submodule)* |
| **Verify Control-Channel Dataset Construction (`--dry-run`)** | `python3 scripts/data/build_neucom_control_datasets.py --dry-run` | ~10s, CPU *(requires local split)* |
| **Independent 40-Run Local Rescoring & 45-Task Paired Bootstrap** | `python3 scripts/audit/leap_paired_1228.py --final` | ~90s, CPU *(requires raw prediction archives)* |
| **Training & Controlled Evaluation Pipelines** | `scripts/training/run-training.sh`, `scripts/ablation/run-lora-training.sh`, `scripts/evaluation/run_vlm_evaluation_vllm.py` | GPU (RTX 4090 / 5090) |

---

## Scope Boundaries & Honest Limitations

- **Open-Loop Symbolic Grading Only**: All scores measure open-loop symbolic plan agreement under `VLABench`'s parser and multiset recall scorer (`utils.py`), not closed-loop physical robot execution success.
- **Cross-Benchmark Transfer vs. Zero-Overlap Generalization**: While normalized task names share `0/45` exact matches and `20` target-keyword unseen tasks (`2,000` episodes) show positive `psi_raw` (`+2.60 [0.48, 5.12]`) and modest heterogeneous `psi_norm` (`+1.66 [-0.77, 4.43]`, led by *Physics QA*), episodes still share `8/8` action primitives and `75.0%` active object concepts (`76.9%` instruction-only) with `LOVE-Agibot-Beta`.
- **Single-Seed & Scale Scope**: Unnumbered prose, shuffled steps, LoRA `r=64 (lr=1e-4)`, and `r=128` use seed 42; negative transfer on `InternVL3-1B + LoRA` (`12.52 -> 6.03` raw) is reported strictly as a cross-family empirical observation rather than a universal 2B capacity threshold.

---

## Citation & License

If you find this code, frozen evaluation tables, or contract audit scripts useful, please cite via the GitHub **Cite this repository** button ([`CITATION.cff`](CITATION.cff)) or:

```bibtex
@article{gao2026leap,
  title   = {Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models},
  author  = {Gao, Shenzhou and Zhang, Peijian},
  journal = {Neurocomputing},
  year    = {2026},
  note    = {Under revision}
}
```

Released under the [MIT License](LICENSE). Third-party files in `VLABench/` remain under their upstream license.
