#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -euo pipefail
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
EVAL_OUT_BASE="${LINGBOT_ROOT}/eval_output"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CPK="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_6000/hf_ckpt"
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct
NUM_GPUS=1; NUM_PER_GPU=4; NUM_TASKS=50; NUM_EPISODES=100
START_PORT=9334
LOG_FILE="${EVAL_OUT_BASE}/eval_6000_re_$(date +%Y%m%d_%H%M%S).log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"; }
[ -d "$CPK" ] || { log "ERR no ckpt $CPK"; exit 1; }
log "启动6k(端口${START_PORT}起,4slot): 50任务×100,clean"
cd "$REPO_DIR"
nohup bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path "$CPK" --task_config demo_clean --num_tasks "$NUM_TASKS" \
  --num_gpus "$NUM_GPUS" --num_per_gpu "$NUM_PER_GPU" --num_episodes "$NUM_EPISODES" \
  --start_port "$START_PORT" \
  --use_bf16 True --use_fp32 False --use_compile True \
  --output_base "$EVAL_OUT_BASE" --conda_sh "$CONDA_SH" \
  --inference_env lingbotvla --sim_env RoboTwin \
  --eval_workdir "$ROBOTWIN_DIR" >> "$LOG_FILE" 2>&1 &
echo "6k re-launched pid=$! ; log=$LOG_FILE"
