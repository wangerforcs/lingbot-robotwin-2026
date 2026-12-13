#!/bin/bash
# ============================================================
# LingBot-VLA 2.0 + RoboTwin 评测启动脚本（队列调度，50 任务）
#
# 用法:
#   bash run_eval.sh <HF_CKPT_DIR> <QWEN3VL_DIR>
#     HF_CKPT_DIR : 训练产出的 hf_ckpt 目录
#                   (output/robotwin/checkpoints/global_step_XXXX/hf_ckpt)
#     QWEN3VL_DIR : Qwen3-VL-4B-Instruct 目录
#
# 可选环境变量:
#   GPUS=1              只用 GPU1（默认 0,1）
#   TASKS=50            评测任务数 1~50（默认 50）
#   TASK_CONFIG=demo_clean   或 demo_randomized（默认 demo_clean）
#   USE_FP32=True       复现官方基准用 True（默认）；显存紧张可 False+BF16
#   USE_BF16=False
#   SMOOTH_HORIZON=0    推理端 chunk 边界时序 ensembling 的滑窗（默认 0=关闭；
#                        >0 启用，如 8）。SMOOTH_ALPHA 保留：仅在 chunk_ret=False
#                        （单步释放）时用于逐步 EMA，评测默认 chunk_ret=True 不触发
# ============================================================
set -e
COMP="$(cd "$(dirname "$0")" && pwd)"
REPO="$COMP/lingbot-vla-v2"
ROBOTWIN="$COMP/RoboTwin"

MODEL_PATH="${1:?用法: run_eval.sh <HF_CKPT_DIR> [QWEN3VL_DIR]（QWEN3VL 可省略，自动探测 /data/datasets/models-hf/Qwen3-VL-4B*）}"
QWEN3VL="${2:-}"
if [ -z "$QWEN3VL" ]; then
  if [ -f /data/datasets/models-hf/Qwen3-VL-4B-Instruct/config.json ]; then
    QWEN3VL=/data/datasets/models-hf/Qwen3-VL-4B-Instruct
  else
    for c in /data/datasets/models-hf/Qwen3-VL-4B*; do [ -f "$c/config.json" ] && QWEN3VL="$c" && break; done
  fi
fi
[ -d "$MODEL_PATH" ] || { echo "hf_ckpt 目录不存在: $MODEL_PATH"; exit 1; }
[ -n "$QWEN3VL" ] && [ -d "$QWEN3VL" ] || { echo "Qwen3-VL 目录不存在: ${QWEN3VL:-未找到}"; exit 1; }

export CUDA_VISIBLE_DEVICES="${GPUS:-0,1}"
NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

# 推理端平滑开关（传给 lingbot_vla_v2_policy.py 的 env）
#   SMOOTH_HORIZON: chunk 边界 ensembling 滑窗（0=关）
#   SMOOTH_ALPHA:   单步 EMA 强度（仅 chunk_ret=False 生效）
export ROBOTWIN_SMOOTH_HORIZON="${SMOOTH_HORIZON:-0}"
export ROBOTWIN_SMOOTH_ALPHA="${SMOOTH_ALPHA:-0}"

cd "$REPO"
QWEN3VL_PATH="$QWEN3VL" \
EVAL_WORKDIR="$ROBOTWIN" \
bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path     "$MODEL_PATH" \
  --output_base    "$COMP/eval_output" \
  --conda_sh       "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" \
  --inference_env  lingbotvla \
  --sim_env        RoboTwin \
  --task_config    "${TASK_CONFIG:-demo_clean}" \
  --num_tasks      "${TASKS:-50}" \
  --num_gpus       "$NUM_GPUS" \
  --num_per_gpu    "${NUM_PER_GPU:-1}" \
  --use_fp32       "${USE_FP32:-True}" \
  --use_bf16       "${USE_BF16:-False}"
