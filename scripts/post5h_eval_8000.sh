#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# =============================================================
# 延后任务脚本（5 小时后）：
#   1) 清理 GPU1 上的训练任务（此时应已训完 8000 步）
#   2) 用 GPU1 对 step_8000 做 50 任务 clean 并发评测（4 slot）
#      每任务 100 次（官方要求）
#
# 受控运行：建议单独开一个终端用 `nohup bash <此脚本> &` 启动，
# 或者用 `at` 调度。本脚本自身使用 sleep 300 次 x60s = 5 小时。
# =============================================================

set -euo pipefail

# ---------- 配置 ----------
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
EVAL_OUT_BASE="${LINGBOT_ROOT}/eval_output"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"

# 训练输出目录（用于兜底清理训练进程）
TRAIN_OUT="/data/local/lingbot/baseline_finetune_lr5e4_wandb"
# step_8000 checkpoint 的 hf_ckpt 路径（训练正常情况下会生成）
CPK8000="${TRAIN_OUT}/checkpoints/global_step_8000/hf_ckpt"

# 评测侧必须的环境（防止落到 GPU0/VLLM）
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct

# 评测并发：GPU1 单卡 4 slot（num_gpus=1, num_per_gpu=4）
NUM_GPUS=1
NUM_PER_GPU=4
NUM_TASKS=50
NUM_EPISODES=100   # 官方要求每任务 100 次

WAIT_SEC=$(( 5 * 3600 ))   # 5 小时

LOG_FILE="${TRAIN_OUT}/post_train_eval_$(date +%Y%m%d_%H%M%S).log"

# ---------- 工具：写日志（同时输出 + 落盘） ----------
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"; }

# =============================================================
# 1) 等待 5 小时
# =============================================================
log "等待 ${WAIT_SEC} 秒（5 小时）..."
sleep "${WAIT_SEC}"
log "等待结束。开始后置处理。"

# =============================================================
# 2) 检查并清理 GPU1 上的训练任务
# =============================================================
log "清理前 GPU1 进程："
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i 1 | tee -a "$LOG_FILE" || true

# 杀死所有 lingbotvla 训练进程（train_lingbotvla.py 及其 torchrun 父进程）
log "终止训练进程 train_lingbotvla.py ..."
pkill -9 -f "train_lingbotvla.py" 2>/dev/null && log "  已 kill train_lingbotvla.py" || log "  无 train_lingbotvla.py 残留"
pkill -9 -f "torchrun.*baseline_finetune_lr5e4" 2>/dev/null && log "  已 kill torchrun" || true
pkill -9 -f "train.sh.*baseline_finetune_lr5e4" 2>/dev/null && log "  已 kill train.sh" || true

# 顺便清理可能残留的旧评测进程，避免干扰
pkill -9 -f "start_robotwin_infer_and_eval.sh" 2>/dev/null || true
pkill -9 -f "deploy.lingbot_vla_v2_policy" 2>/dev/null || true
pkill -9 -f "eval_policy_client_lingbotvla" 2>/dev/null || true

# 等待显存释放（最多 120s）
log "等待显存释放（最多 120s）..."
for i in $(seq 1 24); do
    cur=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null || echo "?")
    # GPU1 训练占用 ~119G；释放后应显著下降（<5G）
    if [ "${cur}" -lt 5000 ] 2>/dev/null; then
        log "  显存已释放：used=${cur} MiB"
        break
    fi
    log "  等待释放中... used=${cur} MiB"
    sleep 5
done

# 若仍有守卫进程，强制再杀一次
log "清理后 GPU1 进程："
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i 1 | tee -a "$LOG_FILE" || true

# 确认 step_8000 ckpt 存在
if [ ! -d "${CPK8000}" ]; then
    log "ERROR: 未找到 step_8000 hf ckpt: ${CPK8000}"
    exit 1
fi
log "step_8000 ckpt 存在: ${CPK8000}"

# =============================================================
# 3) 启动 50 任务 4-slot 并发 clean 评测（每任务 100 次）
# =============================================================
log "启动评测: ${NUM_TASKS} 任务, ${NUM_GPUS} GPU x ${NUM_PER_GPU} slot, ${NUM_EPISODES} 次/任务, clean"

cd "${REPO_DIR}"
nohup bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
    --model_path "${CPK8000}" \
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
log "评测后台启动完成，PID=${EVAL_PID}。"
log "评测日志: ${LOG_FILE}"
log "done."