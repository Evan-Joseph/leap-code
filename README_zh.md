# LEAP：面向紧凑型视觉语言模型任务规划的结构化监督目标

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center">
  <a href="https://huggingface.co/EvanSirius/leap-ckpts"><img src="https://img.shields.io/badge/HuggingFace-Checkpoints-blue" alt="Checkpoints"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/leap-agibot-processed"><img src="https://img.shields.io/badge/Dataset-Processed%20Splits-green" alt="Processed Dataset"></a>
  <a href="https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta"><img src="https://img.shields.io/badge/Dataset-LOVE--Agibot--Beta-teal" alt="Source Keyframes"></a>
  <a href="https://github.com/OpenMOSS/VLABench"><img src="https://img.shields.io/badge/Benchmark-VLABench-orange" alt="VLABench"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-gray" alt="MIT License"></a>
</p>

本仓库为论文 **Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models** 的 PyTorch 训练、LoRA 秩消融、VLABench 评测与两阶段符号契约审计代码。

实验基于 `Qwen3-VL-2B-Instruct`，在来自 AgiBot-Beta 的 `151,230` 条首帧操作样本（`184` 项任务）上微调，并在未见过的 `VLABench` 六大推理维度共 `4,500` 个评测实例（`45` 项任务）上进行零样本评测。

<p align="center">
  <img src="assets/leap_framework.png" width="96%" alt="LEAP 监督对比设置与两阶段符号契约审计流程" />
</p>

## 主要实验发现

- **监督目标结构决定跨域迁移效果**：保持首帧头部相机输入（`head_color`）、提示词、仅响应区间损失掩码与 5,000 步优化配置不变，有序步骤监督将 VLABench 六维宏平均分从基座模型的 `25.10` 提升至 `28.38`（Full SFT，`+3.29`，10,000 次配对 Bootstrap 95% CI `[2.88, 3.68]`，`p < 0.0001`）与 `28.22`（LoRA `r=16`，`+3.13`，95% CI `[2.50, 3.76]`，`p < 0.0001`）。采用相同图像与指令对训练的同域任务重述对照组，在 `n=225` 分层评测子集上宏平均为 `24.26`（较基座 `-0.84`；微平均 `25.15`，低于基座 `25.98`）。
- **Stage 1 语法门禁审计**：在全部 `4,500` 个实例上放宽 Markdown 代码围栏与括号提取，额外恢复数为 `0 / 4,500`。Full SFT（5k）严格 JSON 解析存活率达到 `96.00%`，自然语言拒答由 `102` 例降至 `9` 例（下降 `91.2%`）；基座模型为 `93.16%`，LoRA（5k）降至 `86.11%`，主要失败源于 `625` 例达到 512 token 上限的重复循环截断。
- **Stage 2 实体类型归一化审计**：VLABench 提示词要求输出带引号的字符串实体编号（如 `"2"`），评测真值存储的则是无引号整型（`2`），严格类型比对会误伤按提示词格式输出的模型。统一实体编号类型后，Full SFT（5k）宏平均分由 `28.38` 升至 `38.90`（`+10.52`，技能序列匹配率 `70.68%`），在六个维度上均高于基座模型（`35.66`）与 LoRA 5k（`33.58`）。

## 运行环境与显存参考

- **软件栈**：Linux、Python 3.10、PyTorch 2.6.0（CUDA 12.1）、`transformers==4.57.0`、`peft==0.13.0`（完整依赖见 [`qwen-ft-env.yml`](qwen-ft-env.yml)）。
- **显存需求（NVIDIA GPU，BF16 + SDPA）**：
  - 推理与 VLABench 评测（`Qwen3-VL-2B`）：约 8 GB 显存。
  - LoRA 消融（`r=8..64`）：约 16-24 GB 显存。
  - 全参微调（`per_device_batch_size=6`、梯度累积 `6`、有效批大小 `36`）：单卡约 40-48 GB 显存（显存更小时可调低单卡批大小并增大累积步数）。

## 快速推理

直接从 HuggingFace 加载 `checkpoint-5000` 全参微调权重：

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "EvanSirius/leap-ckpts"
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    subfolder="checkpoint-5000",
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()

image = Image.open("scene_initial_frame.png").convert("RGB")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "Task: Clean the microwave and range hood. List the ordered manipulation steps."},
        ],
    }
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
with torch.no_grad():
    out_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0])
```

## 安装与目录结构

### 1. 克隆仓库并安装环境

```bash
git clone --recursive https://github.com/Evan-Joseph/leap-code.git
cd leap-code

# 若克隆时未带 --recursive：
git submodule update --init --recursive

conda env create -f qwen-ft-env.yml
conda activate qwen-ft-env
```

### 2. 下载基座模型、训练数据与评测集

```bash
# 基座模型：Qwen3-VL-2B-Instruct -> models/Qwen3-VL-2B-Instruct/
bash scripts/download/download_model.sh

# 预处理监督划分（151,230 训练集 / 16,812 测试集）-> data/
hf download EvanSirius/leap-agibot-processed --repo-type dataset --local-dir data/
cat data/images.tar.gz.part* | tar -xzvf - -C data/

# VLABench 评测数据 -> dataset/vlm_evaluation_v1.0/
python scripts/download/download_vlabench_with_retry.py
python scripts/utils/verify_dataset.py
```

### 3. 目录说明

默认路径定义位于 [`configs/config.py`](configs/config.py)：

```text
leap-code/
├── assets/                   # README 引用图件
├── configs/config.py         # 公共路径与评测配置
├── data/                     # train_151230.jsonl、test_16812.jsonl 与解压图像
├── dataset/vlm_evaluation_v1.0/  # VLABench 六维度评测场景
├── models/Qwen3-VL-2B-Instruct/  # 基座模型权重
├── output/                   # 全参微调检查点（checkpoint-200 .. checkpoint-7000）
├── results/                  # 评测输出与审计结果
├── scripts/
│   ├── download/             # 模型与 VLABench 下载脚本
│   ├── training/             # 全参微调入口脚本
│   ├── ablation/             # LoRA 秩消融脚本与说明
│   ├── evaluation/           # VLABench 评测、裁判打分与绘图脚本
│   ├── audit/                # Stage 1 语法与 Stage 2 类型归一化审计脚本
│   ├── shell/                # 多模型批量评测启动脚本
│   └── utils/                # 数据清洗与完整性校验
├── VLABench/                 # 官方 VLABench 子模块
├── eval.sh                   # scripts/shell/ 统一入口
└── qwen-ft-env.yml           # Conda 环境文件
```

## 训练、评测与契约审计

### 全参微调（Full SFT）

```bash
bash scripts/training/run-training.sh
# 若直接按论文 5,000 步预算停止：
bash scripts/training/run-training.sh --max-steps 5000
```

默认读取 `data/train_151230.jsonl` 与 `models/Qwen3-VL-2B-Instruct`，训练 `2` 轮，使用 BF16 与 SDPA 注意力、余弦学习率调度（峰值 `1.5e-5`、`800` 步预热）及有效批大小 `36`（`6x6` 梯度累积），每 200 步保存一次权重至 `output/`。

### LoRA 秩消融

```bash
# 默认 standard 预设（r=16, alpha=32）
bash scripts/ablation/run-lora-training.sh

# 可选预设：light (r=8)、standard (r=16)、full (r=32)、aggressive (r=64)
bash scripts/ablation/run-lora-training.sh --preset full

# 批量运行 light / standard / full 预设消融
bash scripts/ablation/run-ablation-experiments.sh
```

更多参数与 LoRA 评测命令见 [`scripts/ablation/README.md`](scripts/ablation/README.md)。

### VLABench 评测与两阶段契约审计

```bash
# 可选：直接下载已发布的 checkpoint-5000 复现评测
hf download EvanSirius/leap-ckpts --include "checkpoint-5000/*" --local-dir output/

# 1. 六维度贪婪解码零样本评测
python scripts/evaluation/run_vlm_evaluation.py \
    --checkpoint output/checkpoint-5000 \
    --dimension all

# 2. Stage 1 语法门禁审计（读取 results/ 下已保存评测输出）
python scripts/audit/audit_parser_sensitivity.py

# 3. Stage 2 实体类型归一化审计（读取 results/ 下已保存评测输出）
python scripts/audit/audit_stage2_entity_contract.py
```

## VLABench 主要结果

### 官方严格解析评分（10,000 次配对 Bootstrap 95% 置信区间）

| 训练配置 | M&T | Semantic | Spatial | PhysicalLaw | Complex | CommonSense | 宏平均 | 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-2B`（基座） | 29.60 | 25.89 | 31.10 | 24.00 | 14.28 | 25.70 | 25.10 | `[24.71, 25.48]` |
| 同域任务重述对照（`n=225`） | 28.89 | 24.89 | 30.00 | 26.67 | 11.13 | 24.00 | 24.26 | —（微平均 25.15） |
| 有序步骤 + LoRA（`r=16`, 5k） | **33.18** | 26.73 | 30.70 | 29.60 | 19.02 | **30.10** | 28.22 | `[27.67, 28.77]` |
| **有序步骤 + Full SFT（5k）** | 32.96 | **28.49** | **31.62** | **30.27** | **19.67** | 27.27 | **28.38** | **`[28.01, 28.75]`** |

### 两阶段符号契约审计（`N = 4,500`）

| 模型变体 | 解析存活率 | 官方宏平均 | 归一化宏平均 | 变化量 | M&T | Sem. | Spa. | Phy. | Cpx. | CS | 技能匹配 | 实体匹配 | 联合步匹配 | 精确匹配 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-VL-2B`（基座） | 93.16% | 25.10 | 35.66 | **+10.56** | 45.33 | 40.13 | 39.92 | 24.00 | 24.62 | 39.92 | 62.52% | **26.62%** | 18.13% | 4.33% |
| 有序步骤 + LoRA（5k） | 86.11% | 28.22 | 33.58 | +5.36 | 42.18 | 32.60 | 36.85 | 29.60 | 23.47 | 36.65 | 60.12% | 23.78% | 18.31% | 2.41% |
| 有序步骤 + LoRA（7k） | 88.80% | **29.16** | 34.80 | +5.64 | 42.16 | 33.89 | 36.77 | **31.40** | 26.27 | 38.30 | 62.24% | 24.75% | 18.91% | 2.49% |
| 有序步骤 + Full SFT（7k） | **96.42%** | 28.37 | 38.84 | +10.47 | 46.91 | 40.84 | 40.90 | 30.80 | **32.89** | 40.67 | 70.58% | 26.49% | **22.35%** | **6.71%** |
| **有序步骤 + Full SFT（5k）** | 96.00% | 28.38 | **38.90** | +10.52 | **47.09** | **41.51** | **40.95** | 30.33 | 32.49 | **41.02** | **70.68%** | 26.54% | 22.05% | 6.60% |

<p align="center">
  <img src="assets/visual_execution.png" width="94%" alt="Base、LoRA 5k 与 Full SFT 5k 在 VLABench 上的定性轨迹对比" />
</p>

## 开源资源

| 资源 | 链接 | 内容 |
| :--- | :--- | :--- |
| Full SFT 权重 | [EvanSirius/leap-ckpts](https://huggingface.co/EvanSirius/leap-ckpts) | 35 个 Qwen3-VL-2B 检查点（`checkpoint-200` 至 `checkpoint-7000`） |
| 预处理监督数据 | [EvanSirius/leap-agibot-processed](https://huggingface.co/datasets/EvanSirius/leap-agibot-processed) | `train_151230.jsonl`、`test_16812.jsonl`、`all_168042.jsonl` 与首帧分卷 |
| 原始关键帧语料 | [EvanSirius/LOVE-Agibot-Beta](https://huggingface.co/datasets/EvanSirius/LOVE-Agibot-Beta) | 434 个按任务分卷的 AgiBot-Beta 关键帧压缩包 |
| 评测基准 | [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) | 六维度具身规划评测框架（Git Submodule） |
| 基座模型 | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 2B 视觉语言基座权重 |

## 引用

```bibtex
@article{gao2026structured,
  title={Structured Supervision Targets as a Procedural Interface for Reliable Parser-Gated Plan Generation in Compact Vision-Language Models},
  author={Shenzhou Gao and Peijian Zhang},
  year={2026}
}
```

如在实验中使用 VLABench 或 Qwen3-VL，请同时引用 [VLABench (arXiv:2412.18194)](https://arxiv.org/abs/2412.18194) 与 [Qwen3-VL (arXiv:2511.21631)](https://arxiv.org/abs/2511.21631)。

## 开源协议

本仓库代码基于 [MIT License](LICENSE) 开源；权重与数据集协议以对应 HuggingFace 页面说明为准。
