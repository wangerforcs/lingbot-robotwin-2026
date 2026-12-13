# 问题与调研笔记（内部）

## click 类任务成功率差（click_bell 8% / click_alarmclock 26%）

> **2026-10-08 更新**：续训 ckpt 选型与 click 双稳态验证结论已出——**提交 8k**
> （click 0.72/0.86，双跑稳定复现；6k 在 click 上稳定弱）。详见
> `logs/click稳定性验证与ckpt选型_20261008.md`。以下保留原始调研记录。

### 现象（clean 评测，global_step_16000，100 trials/task 定格）
| 任务 | 成功率 |
|---|---|
| click_bell | 8% |
| click_alarmclock | 26% |

### 失败模式（解析 click_bell.log，100 episodes）
- 成功 = 8，全部在 attempt 1 且较早 step 达成（未走到 400 直接 `Success!`）。
- 失败 = 92，**全部跑满 400/400 步 → `Fail!`（超时）**，没有"差一点"或"慢到达"的中间态。
- **无 attempt 2/3 重试**：`[attempt 1/3]` 全日志仅出现 1 次（开头），从未触发重置重试 → 每个 episode 实际只有 1 次机会。
- 结论：模型对 click 呈**两极分化**（一两次就点响，否则就点不响直到超时），非"精度差一点"而是"未能产出有效接触动作"。

### 官方资料调研
- **RoboTwin Issue #265「Pi0 performance mismatch on Click Bell」**：
  - 官方 paper 基线 click_bell = Easy(clean) **44%** / Hard(random) **3%**。
  - 复现者用 Pi0 + 官方 seed 也只 23~25%，**远低于 paper 44%**，且**强 seed 敏感**。
  - 结论：该任务本身难 + seed 敏感，非我们独有故障。
- **RoboTwin PR #140「Update click tasks' check_success」**（已并入 main，2025-07-28）：
  - 在 `envs/click_bell.py`、`envs/click_alarmclock.py` 的 `check_success` 增加一行严格判定：
    `if not self.check_arm_function(): return False`（所用侧夹爪必须闭合才算成功）。
  - **确认本地 `RoboTwin/envs/click_bell.py:74`、`click_alarmclock.py:83` 已含此判定** → 评测口径与官方一致，不是宽松误判。

### 结论
- 判定侧无须也不可动手（评测用官方 check_success）。
- 问题在**策略对点击类动作的建模**：夹爪闭合时机 + 接触到位 + 单臂选择。等 ppile 方案改进。

### 后续待办/可选方向
- [ ] 分析是否"接触到位问题"还是"夹爪没闭合"（核对状态变化 / 距离）。
- [ ] 优化 数据 里点击类任务的帧是否偏少（click 数据 50 条可能不够）。
- [ ] 用去停顿后的新清洗数据重训时，单独关注 click 类。

---

## 评测记录（clean 50 任务，global_step_16000，100 trials/task）

> 评测目录：`eval_output/robotwin_aug10k_16k_demo_clean_20260926_144437/`
> 数据来源：同本次去停顿清洗，但训练仍用原始 v21（当前 16k 未用清洗数据）。

### 汇总
- **50 任务全部 100/100 出最终值，平均 75.5%**（按任务等权平均）。
- 满分(100%)：adjust_bottle / grab_roller / place_container_plate
- 垫底：click_bell 8% / move_stapler_pad 20% / click_alarmclock 26% / put_object_cabinet 40% / stamp_seal 42% / hanging_mug 43%

### 分任务成功率（从高到低）
| 任务 | % |
|---|---|
| adjust_bottle, grab_roller, place_container_plate | 100 |
| handover_mic, move_playingcard_away, shake_bottle, shake_bottle_horizontally | 99 |
| beat_block_hammer, dump_bin_bigbin | 98 |
| stack_blocks_two | 97 |
| lift_pot, place_burger_fries, place_empty_cup | 96 |
| place_object_stand | 93 |
| press_stapler, stack_bowls_two | 92 |
| blocks_ranking_rgb, place_shoe | 90 |
| open_laptop | 88 |
| pick_dual_bottles | 87 |
| move_pillbottle_pad | 86 |
| place_bread_basket, place_bread_skillet | 84 |
| place_dual_shoes, place_object_scale | 83 |
| place_cans_plasticbox | 82 |
| rotate_qrcode | 81 |
| stack_blocks_three | 80 |
| place_object_basket | 79 |
| place_can_basket | 78 |
| stack_bowls_three | 77 |
| handover_block, place_phone_stand | 75 |
| pick_diverse_bottles | 70 |
| open_microwave | 65 |
| scan_object | 61 |
| move_can_pot | 60 |
| place_a2b_left, place_a2b_right, place_fan | 59 |
| turn_switch | 56 |
| put_bottles_dustbin | 54 |
| blocks_ranking_size, place_mouse_pad | 48 |
| hanging_mug | 43 |
| stamp_seal | 42 |
| put_object_cabinet | 40 |
| click_alarmclock | 26 |
| move_stapler_pad | 20 |
| click_bell | 8 |

### @10 vs @50 波动分析（可对齐的 38 任务）
- 平均 @10ep=74.5% | @50ep=74.1% | @final=77.0%（@10 与 @50 平均
  绝对差 ~8pp）。
- 结论：10 种排序看强弱排序靠谱（click 类 10 个就垫底），但单个任务
  成功率差波动大（~5pp）；要稳需 50+ 或参考本文 100 个。
- 波动大者：hanging_mug @10=70→@50=42；click_alarmclock @10=0→@final=34；
  open_laptop @10=100→@50=85.

---

## randomized 评测（快速筛选）

> **方式**：4 槽并行（GPU1 单卡 4 槽，避免 GPU0 vLLM），`--num_episodes 10`，
> 50 任务。run 目录 `eval_output/robotwin_aug10k_16k_demo_randomized_ <ts>/`。
> 目的：10-episode 快速筛 randomized 上的强弱，用于推断最终（100 次）成绩区间。
> 启动命令（4 槽）：
> ```
> cd lingbot-vla-v2
> export CUDA_VISIBLE_DEVICES=1
> bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
>   --model_path <16k hf_ckpt> --task_config demo_randomized \
>   --num_tasks 50 --num_gpus 1 --num_per_gpu 4 --num_episodes 10
> ```
> 与 clean 相比的胜负差异待填入 JSON `results.randomized`。

---

## 评测语义修复（critical，影响所有评测）

**问题**：`RoboTwin/script/eval_policy_client_lingbotvla.py` 里
`while succ_seed < test_num:` 把 `--num_episodes=N` 当作"**要达到 N 个成功才停**"，
而不是"测 N 个 episode"。导致：
- randomized 成功率低 → 单任务要跑几十上百 episode 才凑 N 成功，极慢
  （lift_pot 跑到 38+ 仍在等）。
- `--num_episodes` 从未生效：`test_num=100` 硬编码（line 170），
  config 传入的 `num_episodes` 被忽略。

**修复**（已应用并导出，`eval_policy_client_lingbotvla.py`）：
- line 170：`test_num = int(usr_args.get("num_episodes", 100))`（真正读取参数）
- line 234：`while TASK_ENV.test_num < test_num:`（按**已测 episode 数**停止——
  `TASK_ENV.test_num` 每 episode +1，从 0 起，测满 N 次即停）

**口径影响（重要）**：
- 此修改后 "attempts"= 实际 trials，Success rate = 成功/试验数。
- **之前 clean 评测（50 任务"100/100"）实为"成功数=100"而非"100 次试验"**：
  高成功任务近似 100 trials，弱任务（click_bell 8%）竞 100 成功需 ~1250 试验，
  与赛制"100 trials"不符 → **clean 也应重跑校准"100 trials"口径**。
- 本次 randomized 快速评测已用修复版启动（4 槽 / demo_randomized / N=10）。

---

## 下次训练用清洗数据（决定）

- **训练数据**：`data/RoboTwin_lerobot_v21_nopause/`（官方 clean 经
  `scripts/process_pause_remove_lila.py` 去停顿 + 归一化去离群处理）。
- 生成已验证：2500 集，源 7501 帧 → 目标 4878 帧，去停顿删 7381 帧；
  `norm_stats.json` 含 action.arm/eff + state.arm/eff，符合房东模板。
- 当前提交（初赛）仍用官方 16k checkpoint + 官方 v21 数据；清洗数据留作重训升级模型。

### 未来训练统一开 wandb（约定）
- 训练代码已内置 wandb（`tasks/vla/train_lingbotvla.py:13/564-568/665`，log loss/grad_norm/lr）。
- 历史 run（aug10k/robotwin）当时 `use_wandb=false`，只有 tfevents（58M)，无 wandb run，无法追溯。
- 未来每次训练启动必须设：`use_wandb: true` + `wandb_project` + `wandb_name`（需 `wandb login`）。
- 避免重蹈"只有 tb events、以后想可视化曲线看不了"的情况。

### wandb + 训练数据已落地（config 已改）
- `configs/vla/robotwin/robotwin.yaml` 已改：
  - `use_wandb: true`（第57行）+ `wandb_project: lingbot2026`（第58行）
  - `data_name: robotwin`（第11、单数据集）、`train_path` → 清洗数据
    `/home/user/lingbot_competition/data/RoboTwin_lerobot_v21_nopause`（第12）
  - `norm_stats_file` → `.../RoboTwin_lerobot_v21_nopause/norm_stats.json`（第13）
- **下次训练**：直接用 `bash train.sh tasks/vla/train_lingbotvla.py configs/vla/robotwin/robotwin.yaml` 即可（默认即用清洗数据 + 开 wandb）。
  注意：勿再传 `--data.train_path`/`--data.data_name multi`/`--data.norm_stats_file` 覆盖。
- 训练必须用 **`lingbotvla` conda env**（`/home/user/miniconda3/envs/lingbotvla`，含 wandb 0.21 + netrc 登录）。
- 评测 env 是 `RoboTwin`（与训练 env 不同，评测无需 wandb）。
---

## LiLa-WAM 两阶段 LR（调研，暂未实现）
- **来源**：github.com/teee000/LiLa-WAM README §"Two-Stage Learning Rate Schedule"。
- **做法**：Stage1 lr=2e-4 粗训 ~11-12ep；Stage2 改 lr=4e-5 再微调 3-4ep。
- **关键**：Stage2 必须 `--init_from`（只载 model 权重、重建 optimizer/scheduler），不能用 `--resume`（会恢复旧 schedule）。
- **对比我们**：lingbot 单阶段 global cosine（lr=1e-4→5e-5，30k step）。加载统一走 load_checkpoint_path/enable_resume，会恢复 lr_scheduler+global_step（train_lingbotvla.py:661-663），新 config 的 lr 不生效；无 init_from 等价物。
- **要落地需**：加"只载 weight + 重建 sched/step=0"的 flag（新增 patch）+ 重训验证。本次不实现，已与用户约定"先不用做"。

## 下次重训 LR：2e-4 → 2e-5 cosine（决定）
- dev config（`lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml`）已改 `lr=2.0e-4`、`lr_min=2.0e-5`、`lr_decay_style=cosine`。
- 理由：呼应 LiLa-WAM 两阶段（stage1 2e-4）思路，直接以更高的起始 lr + 更低终点微调收敛；比旧 `1e-4→5e-5` 更强的初步训练范围 + 更细腻的精细收敛。
- **提交材料**（lingbot2026/configs/robotwin.yaml）保持 `1e-4/5e-5`，与已提交 16k 一致可复现。不要重新生成 007/full patch（会带入 dev 的 2e-4，破坏提交复现）。

---

## post-train（nopause, 2e-4→2e-5）评测配置记录（2026-09-30）

> 训练：从官方 16k checkpoint 续训，nopause 清洗数据，micro32/grad_ckpt/compile，
> lr=2e-4→2e-5 cosine + 5% warmup，max 24000 步，输出 `/data/local/lingbot`（PID 1690424 起）。
> 本轮目的是筛选最佳 checkpoint：loss 一致降到 0.013(24k)，但看 loss≠评测。

### 已跑评测（clean，50 任务）
| 模型 | 精度 | episode/任务 | 结果 | run 目录 |
|------|------|------|------|----------|
| **global_step_24000** | bf16 | 10 | **58.8%**（294/500） | `eval_output/lingbot_24k_demo_clean_20260930_175155` |
| global_step_20000 | bf16 | 10 | 被停未跑满（测到早期丢失） | lingbot_20k_demo_clean_20260930_194237（弃）|
| global_step_20000 | fp32 | 10 | 被停未完（hang_mug偏弱） | lingbot_20k_demo_clean_20260930_195929（弃）|
| **global_step_16000**（本次训练） | bf16 | **100** | 待测 | lingbot_16k_demo_clean_20260930_204128 |

### 基准参考（均为「我自己之前跑的」robotwin_aug10k 16k checkpoint 结果，非官方基线）
- **robotaug10k 16k @100 clean = 75.5%**（3774/5000，从 eval_logs 重算）：robotwin_aug10k_16k_demo_clean_20260726_144447（该 run 无 stats.txt）
- **同一 checkpoint @10 clean = 76.4%**（同 run 前 10 行）
- **同一 checkpoint randomized @10 bf16 = 44.2%**（stats.txt: success 221/500）：robotwin_aug10k_16k_demo_randomized_20260727_101937
> 注意：这些是我自己评测的结果，不是官方基线，切勿当作"官方数字"引用。

### 精度口径（官方）
- lingbot-vla-v2/README.md + experiment/robotwin/README.md：`Release validation uses FP32`。
- 比赛赛题（赛题与数据.md）：按**官方评测标准**，50 任务 × 100 次（clean+randomized）。
- 提交材料复现说明：randomized @10 用 bf16（快筛）；最终提交 @100 应对齐官方 fp32。

### 统一启动命令（单卡 4 槽，bf16 示例）
```
cd lingbot-vla-v2
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct
bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path <hf_ckpt> --task_config demo_clean \
  --num_tasks 50 --num_gpus 1 --num_per_gpu 4 --num_episodes N \
  --use_bf16 True --use_fp32 False --use_compile True [--start_port PORT] \
  --output_base /home/user/lingbot_competition/eval_output \
  --conda_sh /home/user/miniconda3/etc/profile.d/conda.sh \
  --inference_env lingbotvla --sim_env RoboTwin \
  --eval_workdir /home/user/lingbot_competition/RoboTwin
```
- fp32 版本：`--use_bf16 False --use_fp32 True`（4 server ~127GB，143GB 卡可跑）。
- 端口冲突：多评测并行须 `--start_port` 各不相同（默认 9330）。
- 必须设 `--eval_workdir`,否则脚本报错。
- `--model_path` 必须指向 hf_ckpt（非 model 根）。
