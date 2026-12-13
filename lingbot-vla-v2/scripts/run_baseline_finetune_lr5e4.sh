#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -euo pipefail
cd "$(dirname "$0")/.."
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CONFIG="scripts/conf/baseline_finetune_lr5e4_2e5.yaml"
OUTDIR="/data/local/lingbot/baseline_finetune_lr5e4_wandb"
bash train.sh tasks/vla/train_lingbotvla.py \
  "$CONFIG" \
  --train.output_dir "$OUTDIR" \
  --train.max_steps 8000 \
  --train.save_steps 2000 \
  --train.lr 5e-5 \
  --train.lr_min 2e-5 \
  --train.lr_warmup_ratio 0 \
  --train.global_batch_size 128 \
  --train.micro_batch_size 32 \
  --train.gradient_accumulation_steps 4 \
  --train.enable_gradient_checkpointing true \
  --train.use_compile True \
  --train.enable_resume False \
  --train.load_checkpoint_path ${LINGBOT_ROOT}/lingbot-vla-v2/output/robotwin_aug10k/checkpoints/global_step_16000 \
  --train.only_load_weights True \
  --train.use_wandb True \
  --train.wandb_project lingbot2026 \
  --train.wandb_name baseline_finetune_lr5e4_wandb
