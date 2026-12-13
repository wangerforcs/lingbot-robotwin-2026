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
NUM_GPUS=1; NUM_PER_GPU="${NUM_PER_GPU:-2}"; NUM_TASKS=50; NUM_EPISODES=100
MIN_FREE_MIB="${MIN_FREE_MIB:-56000}"
START_PORT=9350
DELAY_HOURS="${DELAY_HOURS:-3}"
LOG_FILE="$EVAL_OUT_BASE/eval_4000_re_$(date +%Y%m%d_%H%M%S).log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"; }
if [ ! -d "$CPK" ]; then log "missing $CPK"; exit 1; fi
log "等待 ${DELAY_HOURS}h 后启动4k(端口${START_PORT}起,${NUM_PER_GPU}slot): 50任务×100,clean"
sleep "$(python3 -c "print(int(float('${DELAY_HOURS}')*3600))")"
log "延迟结束，启动4k评测"
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
log "GPU1 空闲显存: ${free_mib} MiB (门槛 ${MIN_FREE_MIB} MiB)"
if [ "$free_mib" -lt "$MIN_FREE_MIB" ]; then
  log "错误: GPU1 空闲显存不足 ${MIN_FREE_MIB}MiB，中止（避免与6k并行时OOM）"
  exit 1
fi
if ss -tln 2>/dev/null | grep -qE ':935[0-2]\b'; then
  log "错误: 4k 将使用的端口 9350~9352 已被占用，会串线，中止"
  ss -tln | grep -E ':935[0-2]\b' | tee -a "$LOG_FILE"
  exit 1
fi
cd "$REPO_DIR"
nohup bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path "$CPK" --task_config demo_clean --num_tasks "$NUM_TASKS" \
  --num_gpus "$NUM_GPUS" --num_per_gpu "$NUM_PER_GPU" --num_episodes "$NUM_EPISODES" \
  --start_port "$START_PORT" \
  --use_bf16 True --use_fp32 False --use_compile True \
  --output_base "$EVAL_OUT_BASE" --conda_sh "$CONDA_SH" \
  --inference_env lingbotvla --sim_env RoboTwin \
  --eval_workdir "$ROBOTWIN_DIR" >> "$LOG_FILE" 2>&1 &
echo "4k relaunched PID $! ; log=$LOG_FILE"
