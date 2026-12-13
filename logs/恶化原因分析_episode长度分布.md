# 8k vs baseline 任务"有的变好有的变差"根因分析

日期：2026-10-07
作者：匿名（与模型对话复盘）
相关训练：`baseline_finetune_lr5e4_wandb`（小 lr 5e-5→2e-5 从 baseline 续训）
模型：step_8000 (8k) vs step_6000 (6k) vs baseline

## 背景问题

同一套数据集 `data/RoboTwin_lerobot_v21`（original RoboTwin 数据），用小 lr 从 96% 的 baseline ckpt 续训，
结果**有的任务大幅提升、有的任务大幅恶化**，而不是全部变好。为什么？

## 数据集基本事实（关键）

- `meta/info.json`: total_episodes=2500，**total_tasks=2413**，splits=train: 0:2500（全部用于训练）
- **2413 个任务中 2342 个只有 1 个 episode**（单集），仅 71 个任务有多集
- 每任务基本只有 1 条轨迹可学，数据极度稀疏
- episode 帧长分布：median=166，min=74，max=894（长短差距 12 倍）

## 针对性统计（bug提升 vs 恶化任务在数据集里的数据）

| 任务 | 8k vs base | 数据匹配数 | per-task episode数 | episode帧长(median) |
|---|---|---|---|---|
| hanging_mug | **-16%** (43→27) | ~37 | 全 1 集 | **335（长）** |
| stack_bowls_three | **-18%** (77→59) | ~60 | 全 1 集 | **451（超长）** |
| lift_pot（pot类） | **-17%** (96→79) | ~105 | 1~2 集 | 143（中）|
| click_bell（提升） | +64% (8→72) | ~17 | 1~2 集 | **78（很短）** |
| click_alarmclock（提升） | +60% (26→86) | ~12 | 1 集 | **82（很短）** |
| 整体数据集 | - | 2413 | 极多 1 集 | 166 |

## 结论（观察到的规律）

1. **数据每任务仅 1 集且长短极不均**。
2. **短任务（click：~80帧）微调拟合容易 → 大幅提升**（+60 以上）。
3. **长任务（hang/stack：335-451帧，长程多阶段）微调后泛化边界偏移 → 大幅恶化（-16~-18）**。
4. **超高分任务（lift_pot 96%）即使帧不长，一旦权重偏移就从峰值掉**（96→79）。

→ 不是模型容量不足，而是"1集/任务 + episode 长短悬殊"造成的此消彼长。

## 开放问题 / 尚未排除的其他原因
见对话分析：是否帧长为唯一原因仍有疑点（lift_pot 帧长正常的任务也掉 96→79），
可能与数据采样偏置、1集轨迹尾部置信度、成功率硬切割方差、以及微调 optimizer/收敛点有关。
结论需谨慎，帧长是强相关但未必是唯一因果。

## 附：数据字典
- `meta/tasks.parquet`: index=任务描述文本, task_index=int
- `data/chunk-000/*.parquet`: 帧级数据，含 episode_index/task_index/frame_index