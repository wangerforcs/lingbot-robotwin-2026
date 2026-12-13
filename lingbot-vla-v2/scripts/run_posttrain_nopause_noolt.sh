#!/usr/bin/env bash
# ============================================================
# 灵波2026 下一步训练启动脚本（单卡 GPU1 · from pretrain）
#
# 基准：基于仓库官方 robotwin 后训练配置（含完整 align_params）
#       + 经单卡实测验证的参数：
#   - grad_ckpt : True（实测关闭会 OOM >140GB，必须开）
#   - micro32(77GB) / micro64(121GB) / micro128(爆显存)
#   - 选定 micro=64, grad_accum=2（吞吐优先、peak 121GB，安全余量 ~19GB）
# 数据：原始 RoboTwin_lerobot_v21 + robotwin.json norm（复现 baseline 增强 96%）
# 训练：lr=2e-4 -> 2e-5 cosine，5% warmup；max=20000 步，每 5000 存
# 基准来源：lingbot-vla-v2/configs/vla/robotwin/robotwin.yaml（官方 + align_params）
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
cd "$(dirname "$0")/.."                     # lingbot-vla-v2
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES=1               # 单卡 GPU1（GPU0 被 vLLM 占满，勿动）
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1

# ---------- 可覆盖参数 ----------
CONFIG="${CONFIG:-scripts/conf/nopause_noolt_lr2e4.yaml}"
OUTDIR="${OUTDIR:-/data/local/lingbot/nopause_noolt_lr2e4_wandb}"
MAX_STEPS="${MAX_STEPS:-24000}"
SAVE_STEPS="${SAVE_STEPS:-4000}"
LR="${LR:-2e-4}"
LR_MIN="${LR_MIN:-2e-5}"
LR_WARMUP_RATIO="${LR_WARMUP_RATIO:-0.05}"
MICRO="${MICRO:-32}"
GLOBAL="${GLOBAL:-128}"
GCK="${GCK:-true}"
USE_COMPILE="${USE_COMPILE:-True}"
WANDB_PROJECT="${WANDB_PROJECT:-lingbot2026}"
WANDB_NAME="${WANDB_NAME:-nopause_noolt_lr2e4}"

ACCUM=$(( GLOBAL / MICRO ))
if [ $((GLOBAL % MICRO)) -ne 0 ]; then echo "GLOBAL($GLOBAL) 必须能被 MICRO($MICRO) 整除"; exit 1; fi

# ---------- 打印将要启动的配置（记录用） ----------
echo "============================================"
echo "本次训练配置（记录用）"
echo "  config : ${CONFIG}（含完整 align_params + 真 teacher 路径）"
echo "  model  : LingBot-VLA-2.0-6B from pretrain"
echo "  output : ${OUTDIR}"
echo "  global/micro/grad : ${GLOBAL} / ${MICRO} / ${ACCUM}"
echo "  lr/lr_min          : ${LR} / ${LR_MIN} (cosine)"
echo "  warmup            : ${LR_WARMUP_RATIO} (steps ratio)"
echo "  grad_ckpt / compile : ${GCK} / ${USE_COMPILE}"
echo "  max/save          : ${MAX_STEPS} / ${SAVE_STEPS}"
echo "  wandb             : ${WANDB_PROJECT} / ${WANDB_NAME}"
echo "============================================"

# ---------- 启动 ----------
bash train.sh tasks/vla/train_lingbotvla.py \
  "$CONFIG" \
  --train.output_dir "$OUTDIR" \
  --train.max_steps "$MAX_STEPS" \
  --train.save_steps "$SAVE_STEPS" \
  --train.lr "$LR" \
  --train.lr_min "$LR_MIN" \
  --train.lr_warmup_ratio "$LR_WARMUP_RATIO" \
  --train.global_batch_size "$GLOBAL" \
  --train.micro_batch_size "$MICRO" \
  --train.gradient_accumulation_steps "$ACCUM" \
  --train.enable_gradient_checkpointing "$GCK" \
  --train.use_compile "$USE_COMPILE" \
  --train.use_wandb True \
  --train.wandb_project "$WANDB_PROJECT" \
  --train.wandb_name "$WANDB_NAME"