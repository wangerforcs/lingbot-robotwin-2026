#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# =============================================================
# 对 step_4000 (4k) 启动 50 任务 clean 评测（官方要求每任务 100 次）。
# GPU1 当前已有 6k、8k 两个评测在跑，本脚本只负责启动 4k 评测，
# 不做任何 kill（避免误杀正在跑的 6k/8k）。
#
# 用法：
#   nohup bash scripts/eval_4000.sh > /tmp/eval_4000_nohup.log 2>&1 &
# =============================================================
set -euo pipefail

REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
EVAL_OUT_BASE="${LINGBOT_ROOT}/eval_output"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"

CPK4000="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_4000/hf_ckpt"

# 评测侧必须的环境（防止落到 GPU0/VLLM）
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct

# 并发：GPU1 已有 6k/8k 各 4 slot，为稳妥用 2 slot（避免叠加过多）
NUM_GPUS=1
NUM_PER_GPU=2
NUM_TASKS=50
NUM_EPISODES=100

LOG_FILE="${EVAL_OUT_BASE}/eval_4000_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"; }

if [ ! -d "${CPK4000}" ]; then
    log "ERROR: 未找到 step_4000 hf ckpt: ${CPK4000}"
    exit 1
fi
log "step_4000 ckpt 存在: ${CPK4000}"

log "启动 4k 评测: ${NUM_TASKS} 任务, ${NUM_GPUS} GPU x ${NUM_PER_GPU} slot, ${NUM_EPISODES} 次/任务, clean"

cd "${REPO_DIR}"
nohup bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
    --model_path "${CPK4000}" \
    --task_config demo_clean \
    --num_tasks "${NUM_TASKS}" \
    --num_gpus "${NUM_GPUS}" \
    --num_per_gpu "${NUM_PER_GPU}" \
    --num_episodes "${NUM_EPISODES}" \
    --use_bf16 True \
    --use_fp32 False \
    --use_compile True \
    --output_base "${EVAL_OUT_BASE}" \
    --conda_sh "${CONDA_SH}" \
    --inference_env lingbotvla \
    --sim_env RoboTwin \
    --eval_workdir "${ROBOTWIN_DIR}" >> "${LOG_FILE}" 2>&1 &

EVAL_PID=$!
log "4k 评测后台启动完成，PID=${EVAL_PID}。"
log "评测日志: ${LOG_FILE}"
log "done."