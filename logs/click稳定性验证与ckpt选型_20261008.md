# click 双稳态验证 + ckpt 选型结论（2026-10-08）

> 实验细节见 `eval_output/click_rerun_{6k,8k}_demo_clean_*`、评测脚本
> `scripts/rerun_click_{6k,8k}.sh`（独立 server/新 RNG/独立端口 9360-9361/独立输出目录）。

## 1. ckpt 对比总表（clean，100 trials/task，bf16+compile）

| step | click_bell | click_alarmclick | 50 任务均值（全量 50/50） | 备注 |
|---|---|---|---|---|
| 基线 aug10k 16k | 0.08 | 0.26 | **0.7548** | 官方 clean 续训基线（`robotwin_aug10k_16k_demo_clean_20260926_144437`） |
| lr5e4 续训 4k | 0.59 | 0.76 | **0.7790** | 全量 50/50（2026-10-09 11:55 跑完，run `..._4k_demo_clean_20261008_023208`，数据 /tmp/clean_4k.json）；略低于 8k，click 系列更弱（click_bell 0.59 vs 8k 0.72），不改变 8k 选型 |
| lr5e4 续训 6k | 0.18 / **0.13** | 0.59 / **0.58** | **0.7606** | 两次独立 server 复现；全量 run `..._6k_demo_clean_20261007_212934` |
| **lr5e4 续训 8k** | **0.72 / ~0.77*** | **0.86 / ~0.89*** | **0.7796** | 两次独立 server 确认；全量 run `..._8k_demo_clean_20261007_043140` |

（此前表内 6k=0.765 / 8k=0.780 为 49 共同项口径；补上 put_bottles_dustbin
（6k=0.56、8k=0.60、基线=0.54）后全量 50 项即 0.7606 / 0.7796。）

\* 8k 重跑因主动 kill 未跑满：click_bell 66 ep=77.3%，click_alarmclock 74 ep=89.2%。
重跑 run 未生成 `_result.txt`，该数字以 `click_rerun_8k_*/eval_logs/*.log` 的
`Success rate` 行为准（首跑 `_result.txt` 才是正式数字 0.72/0.86）。

## 2. 核心结论

1. **click 双稳态、非噪声**：flow-matching 推理噪声（`modeling_pi0.py`
   `torch.randn`，server 启动时 `set_seed_everywhere(42)` 播一次种、episode 间
   不重置）确实跨 run 不对齐，但用**全新 server（全新 RNG）重跑**：
   - 6k: 0.18→0.13、0.59→0.58 —— 弱是稳定复现
   - 8k: 0.72→0.77、0.86→0.89 —— 强是稳定复现
   结论：click 成绩差异是**真实模型特性**，不是评测串扰或噪声抽签。

2. **click 收益非单调（4k 0.59 → 6k 0.13 → 8k 0.72）**：训练曲线 3k-8.5k 区间
   grad_norm（0.42~0.60）与 vla_loss（0.013→0.009）完全平滑，无 spike/NaN。
   机制解释：click 是"接触瞬间夹爪闭合"的弹道式任务，50 条 demo 支撑的决策
   边界在权重空间里是悬崖；lr=5e-5 下每 2000 步的漂移足以让策略在两个吸引子间
   翻转，且该维度在总 loss 里不可见。**无法从 loss 或相邻 ckpt 外推，只能实测**。

3. **6k vs 8k 全量对比**：共同 49 项 6k=0.765 vs 8k=0.783。
   - **剔除 click 两项后 0.781 vs 0.783，完全打平**——差距 100% 来自 click。
   - 两者相对基线各有恶化项（8k 14 项，如 lift_pot 0.96→0.79、stack_bowls_three
     0.77→0.59、hanging_mug 0.43→0.27；6k 17 项，但单跌幅普遍更小）。
   - 6k 在 lift_pot(0.94)/scan(0.67)/stack_bowls_three(0.70)/hanging_mug(0.32)
     等"8k 恶化项"上更接近基线，是 6k 的相对优势，但被 click 双崩抵消。

4. **选型决定：提交 8k（global_step_8000）**。均值最高 + click 双高且稳定复现。
    clean 均值 0.78 预计 leaderboard 前六。

## 2a. 4k clean 全量明细（2026-10-09 11:55 跑完，50/50，均值 0.7790）

- run：`eval_output/baseline_finetune_lr5e4_wandb_4k_demo_clean_20261008_023208`
- 口径：100 trials/task，bf16+compile，2 slot（9350-9351）
- JSON 数据源：`/tmp/clean_4k.json`（attempts=100，successes=rate×100）
- 结论：全量 0.7790 略低于 8k 的 0.7796，且 click 系列明显更弱
  （click_bell 0.59 vs 8k 0.72、click_alarmclock 0.76 vs 8k 0.86），
  之前 30/50 部分均值 0.8007 被后段低分任务拉回。**不改变 8k 选型**。

| 任务 | 4k |
|---|---|
| move_stapler_pad | 0.26 |
| hanging_mug | 0.33 |
| stamp_seal | 0.39 |
| turn_switch | 0.44 |
| put_object_cabinet | 0.52 |
| blocks_ranking_size | 0.53 |
| place_fan | 0.54 |
| scan_object | 0.56 |
| place_a2b_right | 0.57 |
| place_mouse_pad | 0.57 |
| click_bell | 0.59 |
| pick_diverse_bottles | 0.61 |
| place_a2b_left | 0.61 |
| pick_dual_bottles | 0.64 |
| put_bottles_dustbin | 0.64 |
| handover_block | 0.65 |
| place_phone_stand | 0.67 |
| move_can_pot | 0.73 |
| click_alarmclock | 0.76 |
| stack_bowls_three | 0.77 |
| place_can_basket | 0.78 |
| open_microwave | 0.80 |
| place_bread_skillet | 0.82 |
| place_object_basket | 0.83 |
| rotate_qrcode | 0.84 |
| blocks_ranking_rgb | 0.85 |
| place_dual_shoes | 0.86 |
| place_shoe | 0.87 |
| stack_blocks_three | 0.87 |
| dump_bin_bigbin | 0.88 |
| place_object_scale | 0.88 |
| place_bread_basket | 0.90 |
| open_laptop | 0.92 |
| beat_block_hammer | 0.94 |
| handover_mic | 0.94 |
| move_pillbottle_pad | 0.94 |
| place_burger_fries | 0.94 |
| lift_pot | 0.95 |
| place_object_stand | 0.95 |
| press_stapler | 0.96 |
| place_cans_plasticbox | 0.97 |
| place_empty_cup | 0.97 |
| stack_blocks_two | 0.97 |
| place_container_plate | 0.98 |
| stack_bowls_two | 0.98 |
| move_playingcard_away | 0.99 |
| shake_bottle | 0.99 |
| adjust_bottle | 1.00 |
| grab_roller | 1.00 |
| shake_bottle_horizontally | 1.00 |

## 3. 评测可靠性排查存档（为什么信"权重问题"）

- 三个 run 的 server 日志确认各 slot 只加载自己的 `global_step_*` ckpt
- 场景 seed 完全对齐（`st_seed=100000`，逐集 +1，三组一致）
- client 端口映射核对无串线（9330-9333=8k、9334-9337=6k、9350-9351=4k、9360+=重跑）
- 权重文件校验：4k/6k/8k 张量互不相同（相邻步平均绝对差 3e-5 量级，正常）
- 逐 seed 对比（click_bell 前 100 seed）：6k 与 8k 在 66/100 场景结果不同且
  6k 系统性更差（4k&8k 成而 6k 败 = 37 个场景）→ 系统性行为差异，非随机串扰
- 旧 6k 污染 run（端口冲突连错 server）中 click 0.80/0.92 为假数据，勿引用

## 4. 可复用的重跑模式（已验证脚本模板）

`scripts/rerun_click_6k.sh` / `scripts/rerun_click_8k.sh`：
- 前置检查：GPU1 空闲显存 ≥50GB、9360/9361 空闲
- 直接 `python -m deploy.lingbot_vla_v2_policy` 起 server（bf16+compile，
  与官方排队脚本同参）+ 直接 `eval_policy_client_lingbotvla.py` 起 client
- 输出到独立目录 `click_rerun_*_<ts>/`，不污染主评测
- 可改造：任意 ckpt × 任意任务子集 × 新 RNG 复测（官方排队脚本不支持任务子集）

## 5. 下一步

- [x] 停 8k click 重跑（结论已获得）
- [x] 8k randomized 评测跑满（2026-10-09 23:40 前全部完成）：
      `eval_output/baseline_finetune_lr5e4_wandb_8k_demo_randomized_20261008_154955`
      （3 slot / 端口 9360-9362 / bf16+compile / 50×100）。
      **50/50 完成，均值 0.4610**；断崖项：lift_pot 0.07、rotate_qrcode 0.08、
      handover_block 0.14、move_can_pot 0.12、hanging_mug 0.13（较 clean 大幅下跌，
      randomized 口径真实难度，非评测故障）；put_bottles_dustbin randomized 0.56
      （clean 0.64）。已回填 `lingbot2026/01_评测结果/results.json` randomized 段
      （attempts=100，successes=rate×100）。
- [x] 提交包就绪（2026-10-09 深夜）：`lingbot2026/` 官方 01-04 结构，
      clean 0.7796 + randomized 0.4610 均填入 results.json，README/复现说明
      占位文字已清理，checkpoint 8k 12G 验证完整。打包（顶层套团队名）即可交。
- [x] 4k clean 跑完全量（2026-10-09 11:55，50/50 均值 0.7790，仅参考）
- [ ] 4k randomized 参考评测（`..._4k_demo_randomized_20261009_123957`，3 slot，
      预计 10-11 前后跑完）；跑完记录参考数据
- [ ] 可选：相对动作重训（`subtract_state: True` + 重算 norm_stats）+ clean/randomized
      复测，若更优再替换提交

---

## 9. 平滑动作（EMA）验证（2026-10-10）

背景：动作平滑（EMA 滤波 + chunk 边界融合，deploy 内置 `ROBOTWIN_SMOOTH_ALPHA/HORIZON`）在初赛
10-25 前被确认合规可用。验证对困难任务有无副作用/收益（seed 序列与 8k randomized 基线完全一致，
同 seed 严格可比）。

配置：α=0.5，H=1（边界融合权重[1.0]，实际只有 EMA 生效），8k ckpt，randomized，各 100 trial。

| 任务 | 无平滑 | 平滑 | Δ |
|---|---|---|---|
| lift_pot | 0.07 | 0.09 | +0.02 |
| rotate_qrcode | 0.08 | 0.14 | +0.06 |
| place_can_basket | 0.11 | 0.13 | +0.02 |
| move_can_pot | 0.12 | 0.11 | -0.01 |
| hanging_mug | 0.13 | 0.17 | +0.04 |
| handover_block | 0.14 | 0.18 | +0.04 |

结果：5 升 1 平（-0.01 为 1-trial 噪声），困难任务均值 0.108→0.137（+0.03，接近噪声量级）。
结论：安全（无副作用）、方向一致略正。单任务差异不显著，若要确认收益需 50 任务全量复测
（4 slot 约 6h）。
结果目录：eval_output/smoke8k_ema0.5_demo_randomized_20261010_150317（r1）、
eval_output/smoke8k_ema0.5_round2_20261010_222843（r2）。

注意：当前提交包（12G zip）为**无平滑**配置；若决定启用平滑，只需在 RoboTwin deploy 评测
脚本中加两个环境变量（策略代码零修改，官方 deploy 内置），需全量验证后再决定是否重新打包。
