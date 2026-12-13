# 灵波2026 初赛代码材料

本目录为初赛评测结果对应的实现代码，主办方可据此复现训练与评测流程。
基准框架：**LingBot-VLA 2.0**（`lingbot-vla-v2`）+ **RoboTwin 2.0 Aloha-AgileX 50 任务**。

> **状态说明**：本目录为可独立复现的提交材料；`train.sh` / `eval.sh` 调用本目录内的
> `run_train.sh` / `run_eval.sh`（自包含，路径自动探测），参数与提交的 checkpoint、
> 评测结果一致。**训练为两阶段**：阶段 1 官方 clean 后训练 16000 步（baseline），
> 阶段 2 低 lr 续训 8000 步（最终模型，见 `../04_复现与调优说明/reproduction_report.md` §2）。
> 评测结果已完整填入 `../01_评测结果/results.json`（clean / randomized 各 50 任务 ×
> 100 trial，checkpoint `global_step_8000`）：**clean 平均 77.96%**，**randomized 平均 46.10%**。

## 目录结构

```text
团队名称_初赛提交材料/          # 提交 zip 内顶层（本目录为其一部分）
├── 01_评测结果/
│   └── results.json               # clean + randomized 各 50 任务×100 trial 结果
├── 02_代码材料/                   # ← 本目录
│   ├── README.md          # 本说明（依赖、运行方式、目录结构、代码改动）
│   ├── train.sh           # 一键训练入口（调用 run_train.sh，默认 50 任务 clean）
│   ├── run_train.sh       # 训练启动（路径自动探测、图像增强、蒸馏权重、16000 步）
│   ├── eval.sh            # 一键评测入口（clean / randomized 双 setting）
│   ├── run_eval.sh        # 评测启动（多 GPU/多槽并行、bf16+compile、100 trials）
│   ├── configs/           # 训练 / 评测 / robot 配置文件
│   │   ├── robotwin.yaml   # LingBot-VLA 2.0 RoboTwin 训练配置（蒸馏权重 / 图像增强 / bf16）
│   │   └── robot_configs_robotwin.yaml   # 14 维 absolute 动作拆解（12 臂关节 + 2 夹爪）
│   └── src/               # 对官方代码的修改补丁（unified diff，可 git apply）
├── 03_模型权重/
│   └── checkpoint/        # 提交的 8k 纯权重（hf_ckpt 格式，12GB，3 个 safetensors
│                          #   分片 + tokenizer / config），与评测结果对应
└── 04_复现与调优说明/
    └── reproduction_report.md   # 训练/评测复现、代码改动、调优思路
```

---

## 依赖安装

复现需两个 conda 环境（LingBot-VLA 推理/训练侧 + RoboTwin 仿真侧）：

```bash
# 1) LingBot-VLA 训练/推理环境
conda create -n lingbotvla python=3.10 -y
conda activate lingbotvla
pip install -r lingbot-vla-v2/requirements.txt

# 2) RoboTwin 仿真评测环境（见 RoboTwin 官方安装指南）
conda create -n RoboTwin python=3.10 -y
# 安装 RoboTwin 依赖 + curobo（详情见 RoboTwin README）
```

依赖的核心离线资源（手动放置）：
- 主模型权重：`LingBot-VLA-2.0-6B`（含 `depth/model.pt`、`dino_video/*` teacher）
- `MoGe` 单目深度骨干权重（`moge-2-vitb-normal`）
- `Qwen3-VL-4B-Instruct` tokenizer / 视觉
- RoboTwin 训练数据（50 任务 clean LeRobot 格式）

### 目录布局约定

`train.sh` / `eval.sh`（以及 `run_train.sh` / `run_eval.sh`）**自包含**：会自动探测
以下相对路径（也可用环境变量覆盖），无需改动脚本即可在原工作区/本工作区直接运行：

```text
<工作区父级>/
├── lingbot2026/          # 提交材料包（01 评测结果 / 02 代码材料=本目录 /
│                          #   03 模型权重 / 04 复现与调优说明）
├── lingbot-vla-v2/       # LingBot-VLA 2.0 代码（官方 + src 补丁）
├── RoboTwin/             # RoboTwin 仿真评测（官方，含 src 补丁）
├── data/RoboTwin_lerobot_v21/   # 50 任务 clean LeRobot 数据（meta/info.json）
└── models/               # 主模型 lingbot-vla-v2-6b / Qwen3-VL-4B / MoGe / dino_video（可选）
```

- 模型权重也可通过环境变量指定：`MODELS_DIR`（模型根）、`MODEL_ROOT`（主模型）、
  `QWEN3VL_DIR`（Qwen3-VL）、`MOGE_PT`（MoGe）、`DATA_DIR`（数据集）；安装环境则用
  `CONDA_SH`。未指定则按官方惯例探测 `/data/datasets/models-hf` 等。

---

## 训练复现（两阶段）

### 阶段 1：官方 clean 后训练（baseline，16000 步）

```bash
# 一键训练（调用本目录 run_train.sh；路径自动探测，见"目录布局约定"）
# 训练数据：RoboTwin 2.0 Aloha-AgileX 50 任务 clean 数据（禁用 randomized 训练）
# 关键参数：micro_batch=32, global_batch=128, bf16, gradient checkpointing
#           lr 1e-4 → 5e-5（cosine, warmup 0）
#           image_augment=True（亮度/对比度/饱和度增强）
#           depth_loss_weight=0.01, future_video_loss_weight=0.01
#           （future_depth_loss_weight 保持官方默认 0.004）
bash train.sh
```

- 训练配置：`configs/robotwin.yaml`
- robot config：`configs/robot_configs_robotwin.yaml`
- 输出 checkpoint：`output/<run>/checkpoints/global_step_{4000,8000,12000,16000}`（4000 步存一次）

### 阶段 2：低 lr 续训（最终提交模型，8000 步）

```bash
# 从阶段 1 的 global_step_16000 权重续训（只载权重，scheduler 重开）
# 唯一差异：lr 再压低一档 5e-5 → 2e-5；数据/增强/蒸馏权重与阶段 1 完全一致
MAX_STEPS=8000 SAVE_STEPS=2000 OUTDIR=output/finetune_8k \
LOAD_CKPT=<阶段1 global_step_16000 目录> ONLY_LOAD_WEIGHTS=True \
LR=5e-5 LR_MIN=2e-5 \
bash train.sh
```

- 输出 checkpoint：`output/finetune_8k/checkpoints/global_step_{2000,4000,6000,8000}`
- **提交 checkpoint：`global_step_8000`**（clean 50×100 均值 77.96%）

### 已做的训练侧改动（详见 `../04_复现与调优说明/reproduction_report.md`）
1. **修复 Muon 优化器 bf16 数值不稳定** —— `lingbotvla/optim/muon.py` 中
   `Newton-Schulz` 迭代的 `compute_dtype` 由 bf16 改为 fp32，避免训练中途
   `CUDA error: unspecified launch failure` 崩溃（此前两次崩溃根因）。
2. **启用官方图像增强** —— 通过 `configs/robotwin.yaml` 的 `data.image_augment: true`
   （官方已内置 `image_augment`，开启后对每样本做亮度/对比度/饱和度扰动，同一
   样本所有相机复用同一组参数）。用于对抗 randomized 光照/色彩域差。
3. **蒸馏分支权重调整** —— `depth_loss_weight` / `future_video_loss_weight` 由 0.004
   提升到 **0.01**（`future_depth_loss_weight` 保持 0.004）；见 `configs/robotwin.yaml`。
4. **checkpoint 只存权重不存 optimizer** —— `tasks/vla/train_lingbotvla.py` 与
   `lingbotvla/checkpoint/checkpointer.py`：保存时跳过自 optimizer 状态，节省磁盘
   （`global_step_XXXX/hf_ckpt` 仅含模型权重，供评测加载）。

---

## 评测复现

```bash
# 加载指定 checkpoint，分别跑 clean / randomized 两个 setting（各 50 任务 × 100 次）
bash eval.sh --checkpoint <ckpt_dir> --set clean
bash eval.sh --checkpoint <ckpt_dir> --set randomized
```
- 评测口径（默认，与提交结果一致）：**bf16 + torch.compile**（`run_eval.sh` 默认
  `USE_FP32=False USE_BF16=True USE_COMPILE=True`）；如需复现官方 fp32 release
  口径：`USE_FP32=True USE_BF16=False bash eval.sh ...`
- **trial 口径**：每任务跑满 **100 trial**（非"集满 100 成功"）。此口径由评测
  client 一处停止条件改动实现，详见 `../04_复现与调优说明/reproduction_report.md` §3——JSON 的
  `attempts=100` 即实际试验数。
- 结果输出到 `eval_output/`，含 `stats.txt` 汇总与逐任务 `Success rate`

---

## 对官方代码的修改

所有定制修改以 **unified diff 补丁**形式提供在 `src/`（可 `git apply` 复现），
对应关系如下：

| 补丁文件 | 文件（相对本仓库） | 改动内容 |
|---|---|---|
| `src/001-muon-bf16-fp32.patch` | `lingbotvla/optim/muon.py` | Newton-Schul `compute_dtype` bf16→fp32，修训练崩溃 |
| `src/002-checkpointer-optimizer-None.patch` | `lingbotvla/checkpoint/checkpointer.py` | checkpoint 保存时跳过 `optimizer=None` 的空状态，避免出错 |
| `src/003-train-skip-optimizer.patch` | `tasks/vla/train_lingbotvla.py` | 保存 checkpoint 时 optimizer 置 None 只存权重；加载时 `only_load_weights=True` 跳过 scheduler/dataloader/rng（阶段 2 续训） |
| `src/004-only-load-weights.patch` | `lingbotvla/utils/arguments.py` | 新增 `train.only_load_weights` 开关：只载权重、scheduler/dataloader/rng 全部重开（阶段 2 续训用） |
| `src/full-lingbotvla-diff.patch` | 上述全部 4 个文件的**全量 unified diff** | `git apply` 一次应用全部改动（与分类 patch 内容一致，供一键复现） |

> `data.image_augment` 为官方已内置能力，无需改码，仅通过 `configs/robotwin.yaml` 开启。

**推荐提交/复现方式**：直接 `git apply src/full-lingbotvla-diff.patch`（一次应用全部
改动）；分类 patch（001-004）便于逐项阅读，内容与全量 patch 一致。

> 补丁仅覆盖**训练侧**改动。评测侧唯一必要改动是 client 的 **trial 停止条件**
> （官方"集满 100 成功才停"→ 本提交"跑满 100 trial 即停"，决定 JSON 的
> `attempts=100` 口径），该改动不随 patch 提供，**改动细节与复现方式见
> `../04_复现与调优说明/reproduction_report.md` §3**。

详细逐条说明见 `../04_复现与调优说明/reproduction_report.md`。