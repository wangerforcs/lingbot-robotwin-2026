#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# ============================================================
# 相对动作 · 单次训练覆盖 baseline(16k)+8k 两阶段
#
# 与已提交两阶段（baseline 16k + 8k 续训）的唯一区别：
#   1. 相对动作：robot config 用 robotwin_rel.yaml（arm.position
#      subtract_state=True，effector 绝对），norm stats 重算为
#      assets/norm_stats/robotwin_rel.json（相对 action 空间）。
#   2. 单次训练用 two_stage_cosine 调度把两阶段压进一条 run：
#        step 0        : lr = 1e-4
#        step 15000   : lr = 5e-5   (= baseline 阶段终点)
#        step 21000   : lr = 2e-5   (= 低lr阶段终点)
#     每 3000 步存一次 ckpt（3000/6000/.../15000/18000/21000）。
#
# 起点：官方 LingBot-VLA-2.0-6B 发布权重（pretrain）。
# 产物：/data/local/lingbot/robotwin_rel_2stage/checkpoints/global_step_{3000..21000}
#       （15000 对应 baseline 位、21000 对应低lr段终点，分别可评测）
#
# 用法：
#   bash scripts/train_robotwin_rel_2stage.sh
#   GPU=1 bash scripts/train_robotwin_rel_2stage.sh          # 指定卡
#   SKIP_NORM=1 bash scripts/train_robotwin_rel_2stage.sh    # norm 已算过，跳过
#
# 评测（相对动作需用 rel robot config）：
#   bash run_eval.sh --checkpoint <ckpt>/hf_ckpt --set clean --robo_name robotwin_rel
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1

CONFIG="${CONFIG:-scripts/conf/robotwin_rel_2stage.yaml}"
OUTDIR="${OUTDIR:-/data/local/lingbot/robotwin_rel_2stage}"
NORM_JSON="assets/norm_stats/robotwin_rel.json"

# ---- 校验 ----
[ -d /data/datasets/models-hf/lingbot-vla-v2-6b ] || { echo "缺官方权重 lingbot-vla-v2-6b"; exit 1; }
[ -d /data/datasets/models-hf/Qwen3-VL-4B-Instruct ] || { echo "缺 Qwen3-VL-4B-Instruct"; exit 1; }
[ -f ${LINGBOT_ROOT}/data/RoboTwin_lerobot_v21/meta/info.json ] || { echo "缺数据集 RoboTwin_lerobot_v21"; exit 1; }
[ -f "configs/robot_configs/robotwin_rel.yaml" ] || { echo "缺 configs/robot_configs/robotwin_rel.yaml"; exit 1; }

# ---- 相对 norm stats（若缺失则先算）----
if [ "${SKIP_NORM:-0}" = "1" ] || [ -f "$NORM_JSON" ]; then
  echo "[train_rel] 已存在相对 norm stats: $NORM_JSON（SKIP_NORM=1，跳过重算）"
else
  echo "[train_rel] 未找到 $NORM_JSON，先重算相对 norm stats ..."
  bash scripts/compute_rel_norm.sh
fi

echo "============================================================"
echo "本次训练配置（记录用）"
echo "  config : ${CONFIG}"
echo "  robot  : robotwin_rel（arm 相对 / effector 绝对）"
echo "  norm   : ${NORM_JSON}"
echo "  model  : LingBot-VLA-2.0-6B from pretrain"
echo "  output : ${OUTDIR}"
echo "  GPU    : ${CUDA_VISIBLE_DEVICES}"
echo "  LR     : two_stage_cosine  warmup 1000步 -> 1e-4 -> 5e-5(15k) -> 2e-5(21k)"
echo "  max/save: 21000 / 3000   (15k=baseline 位, 21k=低lr段终点)"
echo "============================================================"

bash train.sh tasks/vla/train_lingbotvla.py \
  "$CONFIG" \
  --train.output_dir "$OUTDIR" \
  --train.max_steps 21000 \
  --train.save_steps 3000 \
  --train.lr 1e-4 \
  --train.lr_min 2e-5 \
  --train.lr_decay_style two_stage_cosine \
  --train.lr_decay_ratio 0.7142857142857143 \
  --train.lr_decay_stage1_lr 5e-5 \
  --train.lr_warmup_ratio 0.047619047619047616 \
  --train.global_batch_size 128 \
  --train.micro_batch_size 32 \
  --train.gradient_accumulation_steps 4 \
  --train.enable_gradient_checkpointing true \
  --train.use_compile True \
  --train.enable_resume False \
  --train.use_wandb False
