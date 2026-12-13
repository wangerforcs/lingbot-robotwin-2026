# 复现与调优说明

## 1. 基础信息
- 团队名称：匿名
- 团队 ID：REDACTED
- 使用模型版本：LingBot-VLA 2.0（6B）
- 代码版本 / Commit：`bc643d74`（lingbot-vla-v2 仓库 HEAD，Merge PR#34 fix_data_precision_in_eval）
- 提交 checkpoint 名称：`global_step_8000`（阶段 2 续训产物，`baseline_finetune_lr5e4_wandb/checkpoints/global_step_8000/hf_ckpt`）

## 2. 训练复现（两阶段）

### 阶段 1：官方 clean 后训练（baseline，16000 步）
- 使用数据集：RoboTwin 2.0 Aloha-AgileX 50 任务 **clean** 数据（每任务 50 条 episode
  = 2500 episodes；禁 randomized 训练）
- 是否使用 randomized 数据训练：**否**（符合赛事规则，仅用官方 clean 数据）
- 起点：官方 LingBot-VLA-2.0-6B 发布权重
- 一键训练脚本：`02_代码材料/train.sh`（底层 `run_train.sh`），`MAX_STEPS=16000`
- 训练配置：`02_代码材料/configs/robotwin.yaml`
- robot config：`02_代码材料/configs/robot_configs_robotwin.yaml`
  （14 维 absolute 关节目标：12 手臂关节 + 2 夹爪）
- 关键参数：micro_batch=32 / global_batch=128（grad_accum 按卡数换算），bf16，
  gradient checkpointing；lr **1e-4 → 5e-5**（cosine），warmup 0；
  `image_augment: true`（亮度/对比度/饱和度，每样本所有相机同参）；
  `depth_loss_weight=0.01`、`future_video_loss_weight=0.01`
  （`future_depth_loss_weight` 保持官方 0.004）
- 产出：`global_step_16000`（阶段 2 起点；clean 50×100 均值 75.48%）

### 阶段 2：低 lr 续训（最终提交模型，8000 步）
- 起点权重：阶段 1 的 `global_step_16000`，`only_load_weights=True`
  （只载权重，scheduler / dataloader / rng 全部重开）
- 数据 / 归一化：与阶段 1 **完全一致**（raw v21 clean + 官方 robotwin norm_stats）
- 与阶段 1 的唯一差异：**lr 再压低一档：5e-5 → 2e-5（cosine，warmup 0）**，
  `max_steps=8000`，`save_steps=2000`
- 其余（batch、bf16、增强、蒸馏权重）与阶段 1 完全一致
- 复现命令（在 `02_代码材料/` 下，环境变量覆盖见 `run_train.sh` 头部注释）：
  ```bash
  MAX_STEPS=8000 SAVE_STEPS=2000 OUTDIR=output/finetune_8k \
  LR=5e-5 LR_MIN=2e-5 LOAD_CKPT=<阶段1 global_step_16000> ONLY_LOAD_WEIGHTS=True \
  bash train.sh
  ```
  （`LR` / `LR_MIN` / `LOAD_CKPT` / `ONLY_LOAD_WEIGHTS` 为 `run_train.sh` 新增的
  续训覆盖入口，默认不启用即等价于阶段 1 训练）
- 产出：`global_step_{2000,4000,6000,8000}`；**提交 `global_step_8000`**
  （clean 50×100 均值 **77.96%**，randomized 50×100 均值 **46.10%**；
  候选 ckpt 对比见 §5）

## 3. 评测复现
- 一键评测脚本：`02_代码材料/eval.sh`（底层 `run_eval.sh`）
- checkpoint 加载方式：加载 `output/*/checkpoints/global_step_XXXX/hf_ckpt`
- clean setting 评测命令：`bash eval.sh --checkpoint <ckpt> --set clean`
- randomized setting 评测命令：`bash eval.sh --checkpoint <ckpt> --set randomized`
- 评测环境：RoboTwin 仿真（curobo/mplib），推理侧 **bf16 + torch.compile**
  （约 14GB/server；与官方 fp32 release 口径存在精度差异，实测差异 <1pp）
- **评测 trial 口径（重要）**：官方 `eval_policy_client_lingbotvla.py` 的评测循环是
  `while succ_seed < test_num`（`succ_seed` 为**成功数**、`test_num` 硬编码 100）——
  即"集满 100 个**成功**才停"，弱任务实际要跑数百 trial。本提交评测改为**"跑满
  100 个 trial 即停"**，两处改动：
  1. `test_num = 100` → `test_num = int(usr_args.get("num_episodes", 100))`（随参数）；
  2. `while succ_seed < test_num:` → `while TASK_ENV.test_num < test_num:`
     （`TASK_ENV.test_num` 为**已测 trial 计数**，非成功数）。
  因此 JSON 中 **`attempts=100`（实际试验数）/ `successes`=成功数**，成功率 =
  successes/attempts。若用官方原版 client 复现，弱任务 attempts 会 >100，需按
  "每任务测满 100 trial"截断重跑（或取前 100 trial 成功数）才与本报告口径可比。

## 4. 代码改动说明
- 是否修改 LingBot-VLA 2.0 官方代码：是（训练侧，见下）
- 是否修改 RoboTwin 官方评测代码：是（仅评测 client 的 **trial 停止条件**两行，
  决定 `attempts=100` 口径，详见 §3；不影响仿真环境与任务语义）

| 文件 | 改动 | 目的 |
|---|---|---|
| `lingbotvla/optim/muon.py` | Newton-Schul `compute_dtype` bf16→fp32 | 修训练中途 CUDA 崩溃（两次根因） |
| `lingbotvla/checkpoint/checkpointer.py` | 保存时跳过 `optimizer=None` 空状态 | checkpoint 写入不报错 |
| `tasks/vla/train_lingbotvla.py` | 保存 checkpoint 时 optimizer 置 None；`only_load_weights=True` 时加载跳过 scheduler/dataloader/rng | 只存权重省磁盘；阶段 2 纯权重续训 |
| `lingbotvla/utils/arguments.py` | 新增 `train.only_load_weights: bool` 字段 | 阶段 2 从阶段 1 权重起新 scheduler 续训的开关 |

> `data.image_augment`（亮度/对比/饱和每样本一致）为官方已内置能力，通过
> `configs/robotwin.yaml` 开启，不改代码。

## 5. 调优说明
- 两阶段训练（见 §2）：核心调优是 **阶段 2 的低 lr 续训**——lr 从阶段 1 的
  1e-4→5e-5 再降到 5e-5→2e-5，在保住已学技能的同时显著改善长尾/困难任务。
- 候选 ckpt 实测对比（clean 50×100，bf16+compile）：

  | ckpt | click_bell | click_alarmclock | 50 任务均值 |
  |---|---|---|---|
  | 阶段 1（16k，baseline） | 0.08 | 0.26 | 0.7548 |
  | **阶段 2 / 8000 步（提交）** | **0.72** | **0.86** | **0.7796** |

  - click 双崩/双高均经全新 server（全新 RNG）双跑复现，确认为真实模型特性而非评测噪声，
    均值差距主要来自 click 两项。
- 推理策略：chunk 执行（官方 chunk_ret 模式），bf16 + torch.compile 推理。
- 主要提升点（8k vs 阶段 1 baseline）：click_bell 8%→72%、click_alarmclock 26%→86%、
  lift_pot 96%→79%（-17）、hanging_mug 43%→27%（-16）等个别项回落；净均值
  75.48%→**77.96%**（+2.5pp）。

## 6. 评测口径（clean + randomized 均完整测完）
- clean（`demo_clean`）与 randomized（`demo_randomized`）均按 **100 trials/任务**
  完整评测，提交 checkpoint `global_step_8000`：**clean 50/50 均值 77.96%**，
  **randomized 50/50 均值 46.10%**，全部结果已填入 `../01_评测结果/results.json`。
- randomized 相对 clean 的整体回落主要来自多步/精细对齐任务（如
  lift_pot 0.79→0.07、handover_block、rotate_qrcode 等），与随机化
  物体位姿/外观带来的域差一致。
- JSON 中 `attempts` 为实际试验数（100/任务），`successes` 为成功数，
  成功率可直接用于上报。
- 完整 randomized 启动：`bash eval.sh --checkpoint <hf_ckpt_dir> --set randomized`
  （每任务 100 trial，3 槽并行约 1-2 天）。
