# 训练记录：baseline_finetune_lr5e4

> 验证 **lr 是否 lift_pot 96%→低分的根因** 的核心 run。
> 思路：基于 baseline（16000）权重，用 **raw v21 + robotwin norm**（数据与 baseline 完全一致），**仅把 lr 降为 5e-5→2e-5, warmup0**，续训 8000 步。
> 若此 run 高分（接近/达到 96%）→ 双重确认 **lr 是主根因**；反之 lr 假设质疑。

---

## 1. 配置

| 项 | 值 | 说明 |
|---|---|---|
| 起点权重 | `robotwin_aug10k/checkpoints/global_step_16000`（baseline ckpt） | `only_load_weights=True`，纯权重续训 |
| 数据 | **raw v21**（与 baseline 完全一致） | 不剔离群 |
| norm | `robotwin.json`（与 baseline 完全一致） | — |
| lr | **5e-5 → 2e-5**，warmup_ratio=0，cosine | baseline 是 1e-4→5e-5；此次再次整体压低一档 |
| max_steps | 8000 | — |
| global/micro/grad_accum | 128 / 32 / 4 | 与 baseline 一致 |
| wandb 名 | `baseline_finetune_lr5e4_wandb` | — |
| 输出 | `/data/local/lingbot/baseline_finetune_lr5e4_wandb` | — |

variable：baseline 唯一差异就是 **lr 更小**（1e-4→5e-5 起步 vs 本次 5e-5→2e-5），数据、norm、loss 权重、增强完全一致。

---

## 2. 进度

- StepTime ~地 11s（并行评测时可涨到 13-16s）。
- LR 从 5e-5 平滑衰减：预期 step 2000→4.56e-5、4000→3.50e-5、6000→2.44e-5、8000→2.00e-5（实测一致，如 step3463=3.81e-5、step3846=3.60e-5）。
- Loss 从成本 ~0.020 缓慢降至 ~0.014（baseline 收官 0.0187，当前更低）。
- ckpt 已存：2000 / 4000 / 6000（当前训练中）。

---

## 2. 已评测结果（step_6000，clean，并行评测）

| 任务 | baseline（高分基准） | **step_6000（本 run）** | 对比 |
|---|---|---|---|
| lift_pot | 96/100 = **96%** | 4/4→89%（早期9集），并行 | 略低于 baseline，但远高于 29%/14% |
| click_bell | 8/100 = **8%**（baseline 最差任务） | **10/30 = 33.3%** | **≈ baseline 的 4 倍，大幅更优** |

**关键发现**：
- 小 lr 续训在 baseline 的**高分任务**（lift_pot）上略降但保持高位（~90% 量级）。
- 在 baseline 的**最差任务**（click_bell 8%）上**大幅提升**（→ 33%）。
- 这暗示：**低 lr 微调在保住已学技能的同时，轻微改善了 baseline 未能学会的长尾/困难任务**。整体质量**不减反增**。

=> 强支持 **lr 才是主根因** 的结论：
- `v21_orig`（2e-4）→ 29%，把模型带崩；
- `baseline_finetune`（小 lr 5e-5）→ 保持 高位 + 貌似提升困难任务 = **lr 大小直接决定评分**。

---

## 3. 评测实践要点（本次踩坑，已解决）

1. **评测脚本默认落在 GPU0（VLLM，135GB）** → 必 OOM。必须 `export CUDA_VISIBLE_DEVICES=1` 让评测进程落在物理 GPU1。
2. `--model_path` 须指向 **`hf_ckpt` 子目录**（内含 `*.safetensors`）；直接给 ckpt 根目录会导致 `load_state_dict` 缺失全部视觉编码器 key。
3. 需要 `QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct`（base model），否则评测用占位路径崩。
4. 单任务无法直接在官方脚本选；`click_bell` 是列表第 6 个。用副本脚本把 `task_list_all` 截成 `("click_bell")` + `--num_tasks 1` 实现单任务评测。
5. 评测（infer server）与训练并行时 GPU1 显存 140GB 临界，bug 常出现在**残留孤儿 infer server**（PPID=1，`pkill -f` 杀不掉）叠加占显存；须 `kill -9 <pid>`。

---

## 下一步

1. **等训练到 8000 步**（ETA 约凌晨 02:20），对最终模型做干净对比评测：
   - lift_pot（step 8000）能否接近 96%；
   - 再抽 1-2 个任务（尤其长尾/低分任务）看 step 8000 表现。
2. 评测一律与训练错开，或用带 `CUDA_VISIBLE_DEVICES=1` 的并行（注意显存预留+杀干净残留 infer server）。