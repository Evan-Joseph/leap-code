# LEAP：面向紧凑视觉语言模型任务规划的结构化监督目标

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://github.com/Evan-Joseph/leap-code/actions/workflows/ci.yml"><img src="https://github.com/Evan-Joseph/leap-code/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta"><img src="https://img.shields.io/badge/Dataset-LOVE--Agibot--Beta-teal" alt="Source Keyframes"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/leap-agibot-processed"><img src="https://img.shields.io/badge/Dataset-Processed%20Splits-green" alt="Processed Dataset"></a>
  <a href="https://huggingface.co/EvanSirius/leap-ckpts"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-blue" alt="Checkpoints"></a>
  <a href="https://github.com/OpenMOSS/VLABench/issues/95"><img src="https://img.shields.io/badge/Upstream%20Audit-VLABench%2395-orange" alt="VLABench #95"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-gray" alt="MIT License"></a>
</p>

论文 **Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models**（*Neurocomputing* 审稿返修中；青岛大学计算机科学技术学院 高神舟、张培俭\*）官方训练、因子化对照数据构建、LoRA 配置扫描、`vLLM`/`XGrammar` 评测、视觉遮挡消融、端侧硬件基准与两阶段符号契约审计代码库。

<p align="center">
  <img src="assets/leap_framework.png" width="98%" alt="LEAP 程序接口与两阶段符号执行契约总览">
</p>

本仓库在 `LOVE-Agibot-Beta` 的 `151,230` 条单帧操作样本（`184` 个任务，中位数 `5` 步 / `69` 词）上微调 `Qwen3-VL-2B-Instruct`，并在 `VLABench` 全量 `4,500` 条实例（`45` 个任务、`6` 个推理维度；官方评测器 `OpenMOSS/VLABench` commit [`f8b6300`](https://github.com/OpenMOSS/VLABench/commit/f8b63000bf919b86500b0fad7e69b33e46825602)）上开展零样本开环符号规划评测。

---

## 核心实测结论（严格分栈隔离，严禁跨引擎直减）

全部评测均并列汇报官方未归一化分数（`psi_raw`，`utils.py` 实际满分 `80.0`）、**事后**实体类型归一化分数（`psi_norm`，字符串与整型错配已上报 [`OpenMOSS/VLABench#95`](https://github.com/OpenMOSS/VLABench/issues/95)）及解析存活率（`Parse%`）。

### 1. 统一 `vLLM 0.11.0` 受控实验（40 组全量 × 4,500 例 = 180,000 条预测）

冻结可核查表位于 [`docs/LEAP_1228_final/`](docs/LEAP_1228_final/)（包含 40 组全量汇总、30 组配对对比、1,350 行未舍入 45 任务明细、归一化敏感性与 `XGrammar` 延迟日志）：

<p align="center">
  <img src="assets/controlled_results.png" width="95%" alt="受控目标拆因、三种子稳定性与高秩 LoRA 方差">
</p>

- **Full SFT 步骤监督（3 种子 42/43/44）**：宏 `Parse 96.32±0.57%`、`psi_raw 28.69±0.40`、`psi_norm 38.11±0.95`，全部三个种子均稳胜同栈全量 4,500 例 **Clean Control**（`86.37±0.18%` / `23.99±0.12` / `34.57±0.18`），45 任务聚类配对差 `Parse +9.95 pp`、`psi_raw +4.70`、`psi_norm +3.54 [0.83, 6.32]`。
- **解析重叠与子指标拆解**：SFT 相对 Control 的 `+3.54` 净增益中，单边可解析贡献 `+3.82`、双通可解析贡献 `-0.28`；无序多重集技能召回提升 `+9.06 [4.50, 13.61]`、实体匹配变化 `-0.21 [-3.51, 3.42]`，表明多随机种子收益主要由解析门禁存活与无序技能召回驱动，未检出显著实体接地增益。
- **内容/编号/顺序拆因（s42）**：无编号有序散文（`95.50% / 31.51 / 39.63`）略高于编号步骤（`37.84`，差值 `+1.79 [0.50, 3.11]`），打乱步骤使解析率骤降 `-12.49 pp [7.76, 17.13]` 至 `83.77%`（`norm 36.44`，与有序步骤差区间 `[-2.48, 5.08]` 跨零），说明显式编号并非必需，而相对 8 词重述对照仍保留内容与长度耦合。
- **LoRA 配置敏感性与跨种子高方差**：`r=16` 三种子 `32.49±4.14`；扩至 `r=64 attn+MLP (lr=2e-4)` 在 `s42` 达 `39.87`，但 `s43` 降至 `35.20`、`s44` 崩塌至 `9.67`（`2,927/4,500` 未解析，仅 `55` 例触顶；三种子 `28.24±16.26`）；单种子 `r=128` 跌至 `2.44%` Parse / `0.53`（`4,385` 例失败中仅 `12` 例触顶，与源格式散文覆写一致）。
- **解耦解码、XGrammar 与视觉消融**：扩大 `T_max` 至 `1,024` 无法挽救 LoRA `r=16`（`-0.01`），`rp=1.15` 在三模型上均损伤实体匹配；相同 `XGrammar` 约束下，Full SFT 仍领先 Base `+3.46`（`int_or_str`）与 `+3.17`（`strict_int`），受约束管线同时降低 Full SFT 批摊生成延迟（`352.9 -> 322.9 / 308.0 ms/ep`）。撤图与前景遮挡证实强视觉依赖（降幅 `10.87–14.03` 与 `6.05–6.40`），质量与实体 DiD 区间跨零，而 **`Parse DiD = +6.84 pp [2.27, 11.52]`** 体现多视角输入下的句法韧性。

### 2. 参考 HF 引擎主审计（`N = 4,500`）与端侧基准

- **两阶段契约审计**：在 5 组参考 HF `Qwen3-VL-2B` 配置上，宽松解析恢复 **`0/2,173` 失败例（`0.00%`）**；Full SFT 5k（`96.00%` 微 Parse / `28.38` raw / **`38.89`** post hoc norm）显著领先 Base（`35.66`）与 LoRA 5k（`33.56`，`51.2%` 整数漂移）。
- **硬件部署基准（[`docs/LEAP_edge_1228.csv`](docs/LEAP_edge_1228.csv)）**：RTX 4090（18 组 × 60 例，BF16/INT8/INT4，未合并 LoRA 引入 **`59.1%–84.5%` BF16 延迟开销**）与 Apple M1 Pro 16 GB（MPS FP16 × 18 例，Full SFT 5k 降延迟 `18.8%`：`46.19s -> 37.53s`，解析率 `83.3% -> 100.0%`）。

---

## 一键核验与复现命令

```bash
git clone --recursive https://github.com/Evan-Joseph/leap-code.git
cd leap-code
```

| 核验目标 | 单条命令 | 预期产出与环境 |
| :--- | :--- | :--- |
| **代码仓卫生门禁**（零硬编码路径 / 零静默 `except: pass`） | `make hygiene-check` | 退出 `0`（~1 秒，CPU） |
| **冻结 40 组、45 任务、端侧与 XGrammar 数据一致性校验** | `make verify-frozen-data` | 校验 40 运行 / 30 对比 / 1,350 任务行 / 20 端侧配置（~1 秒，CPU） |
| **评测器 4 核心文件 SHA-256 与最小 `psi_raw -> psi_norm` 实例验真** | `make verify-r3-3` | 验真 commit `f8b6300` 哈希与 3 条实例（~1 秒，CPU，需 `VLABench` 子模块） |
| **对照数据集构建确定性校验（`--dry-run`）** | `python3 scripts/data/build_neucom_control_datasets.py --dry-run` | 校验 4 通道统计与 SHA-256（~10 秒，CPU，需本地训练切分） |
| **40 组全量本地复算与 45 任务聚类 Bootstrap** | `python3 scripts/audit/leap_paired_1228.py --final` | 容差 `<1e-6` 复算 180,000 例（~90 秒，CPU，需原始预测归档） |

## 适用边界与许可

全部指标衡量 `VLABench` 上的**开环符号计划生成**，不可折算为闭环物理机器人执行成功率；跨基准虽有 `0/45` 精确任务名重合，仍共享 `8/8` 动作原语与 `75.0%` 活跃物体概念；跨家族 `InternVL3-1B + LoRA` 负迁移（`12.52 -> 6.03`）仅作为所测模型实证观察，不外推为通用 2B 参数阈值。本项目采用 [MIT License](LICENSE)，引用元数据见 [`CITATION.cff`](CITATION.cff)。
