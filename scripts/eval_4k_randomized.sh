#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -euo pipefail
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
EVAL_OUT_BASE="${LINGBOT_ROOT}/eval_output"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CPK="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_4000/hf_ckpt"
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct
NUM_GPUS=1; NUM_PER_GPU="${NUM_PER_GPU:-3}"; NUM_TASKS=50; NUM_EPISODES=100
START_PORT=9370
LOG_FILE="$EVAL_OUT_BASE/eval_4k_randomized_$(date +%Y%m%d_%H%M%S).log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"; }

[ -d "$CPK" ] || { log "missing $CPK"; exit 1; }

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
log "GPU1 free: ${free_mib} MiB (need >=42000 for 3 slots on top of 8k run)"
[ "$free_mib" -ge 42000 ] || { log "not enough VRAM, abort"; exit 1; }

for p in 9370 9371 9372; do
  if ss -tln | grep -qE ":$p\b"; then log "port $p busy - cross-wire risk, abort"; exit 1; fi
done

log "启动 4k randomized: 50任务×100, 3 slot, 端口${START_PORT}-9372, bf16+compile"
cd "$REPO_DIR"
nohup bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path "$CPK" --task_config demo_randomized --num_tasks "$NUM_TASKS" \
  --num_gpus "$NUM_GPUS" --num_per_gpu "$NUM_PER_GPU" --num_episodes "$NUM_EPISODES" \
  --start_port "$START_PORT" \
  --use_bf16 True --use_fp32 False --use_compile True \
  --output_base "$EVAL_OUT_BASE" --conda_sh "$CONDA_SH" \
  --inference_env lingbotvla --sim_env RoboTwin \
  --eval_workdir "$ROBOTWIN_DIR" >> "$LOG_FILE" 2>&1 &
log "4k randomized 后台启动 PID=$! log=$LOG_FILE"
