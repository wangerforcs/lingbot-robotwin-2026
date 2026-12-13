# 训练记录：outlier_control（不去停顿·只去离群·24k）

> 单次训练独立记录。非 ISSUES_NOTE。
> 目的：隔离“去停顿”变量——与最新 post-train（nopause）唯一差异是数据是否做停顿删除。

## 1. 概览
| 项 | 值 |
|----|----|
| 用途 | 干净对照：验证“去停顿”是否为 lift_pot 96%→14% 崩盘根因 |
| 状态 | 训练运行中 |
| 模型 | LingBot-VLA-2.0-6B（from pretrain, post_training） |
| GPU | 1 |

## 2. 数据集
| 项 | 值 |
|----|----|
| 路径 | `/data/local/RoboTwin_lerobot_v21_outlier` |
| 构建脚本 | `scripts/clone_outlier_only.py`（快速克隆，不改视频字节） |
| 来源 | 原始 `data/RoboTwin_lerobot_v21` |
| 帧数 | 548893 → **544233**（删 25 个离群 episode，未删任意帧） |
| 集数 | 2500 → **2475** |
| 去停顿 | ❌（保留完整帧，time/frame_index 每集内连续） |
| 去离群 | ✅ 剔除 25 集关节角 >±pi 的 episode: [228,244,505,506,518,534,539,1385,1386,1387,1526,1813,1814,2130,2221,2232,2234,2242,2245,2249,2330,2364,2385,2392,2397] |
| norm | `norm_stats.json`（基于 544233 保留帧重算，mean/std/q01/q02/q98/q99） |
| 校验 | LeRobotDataset 加载 OK（珠帧视频/action/state 正常），episode_index 连续 0..2472 |

## 3. 训练配置（与最新 post-training 除数据/norm/输出名外完全一致）
| 项 | 值 |
|----|----|
| config | `lingbot-vla-v2/scripts/conf/outlier_control_base.yaml` |
| 启动脚本 | `lingbot-vla-v2/scripts/run_posttrain_outlier_control.sh` |
| 数据 | train_path/norm_stats → 上面数据集 |
| 步数 | max_steps=**24000**，save_steps=**4000** |
| lr | 2e-4 → 2e-5（cosine），warmup_ratio **0.05** |
| 优化器 | muon；global=128，micro=32，grad_accum=4 |
| mse_loss_weight | **1.0** |
| cosine_loss_weight | **0.2** |
| cls_loss_weight | 0.2（use_cls_loss=false） |
| sequence_wise_loss_coeff | **1e-3** |
| router_z_loss_coeff | **1e-4** |
| image_augment | true |
| align_params | 完整保留（depth/video/llm 全部同源） |

## 4. Loss 权重（用户记忆核对：0.01/0.005/0.01）
| loss | 权重 | 用户记得 |
|------|------|---------|
| `depth_loss_weight` | **0.01** | 0.01 ✓ |
| `future_depth_loss_weight` | **0.005** | 0.005 ✓ |
| `future_video_loss_weight` | **0.01** | 0.01 ✓ |

（以上三项与 nause 完全一致，生成时未改动。）

## 5. 启动与状态
- 启动：`bash scripts/run_posttrain_outlier_control.sh`（b h=运行中，/tmp/train_outlier_control.log）
- 输出目录：`/data/local/lingbot/outlier_control_lr2e4_wandb`
- wandb：`lingbot2026 / outlier_control_lr2e4`
- 早期：Step 1-5，VLA_Loss ~0.33，StepTime 预热后 ~10.9s/step，GPU1 ~118GB
- 日志：`/tmp/train_outlier_control.log`
- 待续：训练完 save_4000 的 ckpt，之后按官方标准评测 lift_pot / hanging_mug / 整体

## 相关
- 数据构建脚本：`scripts/clone_outlier_only.py`（决定版），`scripts/process_outlier_only.py`（重编码版，备用）
- 对照组对比：最新 post-training（nause）lift_pot=14%，baseline robotwin_aug10k=96%

---

## 6. 最终结果（2026-10-03，判定：✗ 失败/垃圾）
**对照训练判定：废（DITCH）**。此路不通，不再继续。

### 训练
- 跑至 Step ~17565/24000 后被手动终止（非收敛到达），总 loss 已降至 0.0178，LR 低位，训练本身健康（无 NaN/OOM）。
- ckpt 已存：4000/8000/12000/16000（各带 hf_ckpt）。

### 评测（12000 ckpt，lift_pot，demo_clean，30 episodes 目标）
- 与训练同卡并行跑（训练+评测抢 GPU1）。
- 评测健康：无 target_pose error、无 retry、无异常，每集跑满 400 步，infer_ms ~450ms。
- 中途由用户终止，跑到 11 集：**1/11 = 9.1%**（seed 从 100000 起）。前 7 级全 0%。
- run 目录：`eval_output/outlier_control_lr2e4_wandb_12k_demo_clean_20261003_051810`

### 对比参考
| 模型 | 数据 | lift_pot |
|------|------|---------|
| baseline aug10k(16k, robotwin.json norm) | 原始 v21 + 增强 | 96% (复测 30 集 ~77-86%) |
| 去停顿 nause | v21 去停顿 | 14% |
| **本对照(12k, 不去停顿只去离群)** | v21_outlier | **~9.1%** |

### 教训 / 结论
- "不去停顿、只去离群、同 24k/lr/loss"的模型在 12k 步仍是 7% 量级 → **去停顿不是 lift_pot 崩盘的唯一/主要原因**，数据"干净化"本身也没救回来。
- 判定本次对照线失败，**放弃离群版/干净版训练线**。下一步：**不再修改训练原数据**，回到原始数据源，开启数据增强 + 后续 lr 等优化重新训练。