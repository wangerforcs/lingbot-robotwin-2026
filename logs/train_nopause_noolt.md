# 训练记录：nopause_noolt（去停顿·不剔离群·24k）

> 单次训练独立记录。非 ISSUES_NOTE。
> 目的：**清除"去停顿"变量** —— 生成"只去停顿、不剔除离群值（norm 含全部 episode）"的数据集，
> 并以此训练，判断"去停顿"是否为 lift_pot 96%→14% 崩盘的根因（对比 base16k 96%）。

## 1. 概览
| 项 | 值 |
|----|----|
| 用途 | 隔离"去停顿"变量（回应：能否区分"去停顿" vs "去离群"） |
| 状态 | 等待数据构建完成（构建中，尚未开始训练） |
| 模型 | LingBot-VLA-2.0-6B（from pretrain, post_training） |
| GPU | 1 |

## 2. 数据集（本训练专用）
| 项 | 值 |
|----|----|
| 路径 | `/data/local/RoboTwin_lerobot_v21_nopause_noolt` |
| 构建脚本 | `scripts/process_pause_remove_noolt_lila.py` |
| 来源 | 原始 `data/RoboTwin_lerobot_v21`（2500 集 / 548893 帧 / 15fps / 3 路摄像头） |
| 去停顿 | ✅（SVT-AV1 重编码，缺失帧对齐） |
| 去离群 | ❌（**不剔除**，关节角 >±π 的集也保留并计入 norm） |
| norm | `norm_stats.json`（**含全部 episode，不剔离群**） |
| 视频 | 重编码（av1） |

## 3. 训练配置
| 项 | 值 |
|----|----|
| config | `lingbot-vla-v2/scripts/conf/nopause_noolt_lr2e4.yaml` |
| 启动脚本 | `lingbot-vla-v2/scripts/run_posttrain_nospose_noot.sh` |
| train_path / norm_stats | → 上面数据集 |
| 步数 | max_steps=**24000**，save_steps=**4000** |
| lr | 2e-4 → 2e-5（cosine），lr_warmup_ratio **0.05** |
| 优化器 | muon；global=128，micro=32，grad_accum=4 |
| 关键 loss 权重 | depth 0.01 / future_depth 0.005 / future_video 0.01 |
| 其它 | image_augment=true，align_params 全保留 |
| 输出 / wandb | `/data/local/lingbot/nopause_noolt_lr2e4_wandb` / `lingbot2026:nopause_noolt_lr2e4` |

## 4. 状态记录（按时间填充）
- 2026-10-04：数据集后台构建中（进度待补）。
- 待：构建完成后启动训练，逐步记录 step/loss/ckpt/评测。

## 相关对比
| 模型 | 数据 | lift_pot |
|------|------|---------|
| base16k | raw v21 + robotwin norm + 增强 | **96%** |
| nause 24k | v21_nause（去停顿）+ nause norm | **14%** |
| outlier 12k | v21_outlier（去离群） | ~9%（已弃） |
| **本训练 nause_noolt 24k** | **v21 去停顿但不剔离群** | **待测** |

---