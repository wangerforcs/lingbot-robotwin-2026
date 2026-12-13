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
#   USE_FP32=False      提交评测口径（默认 bf16）；复现官方 fp32 release 口径设
#                        USE_FP32=True USE_BF16=False
#   USE_BF16=True       提交 8k 结果所用推理精度
#   USE_COMPILE=True    torch.compile 加速（提交口径默认 True）
# ============================================================
set -e
MAT_ROOT="$(cd "$(dirname "$0")" && pwd)"      # 本脚本目录 = 02_代码材料
PROJECT_ROOT="$(cd "$MAT_ROOT/../.." && pwd)"   # 工作区根
COMP="${COMP:-$PROJECT_ROOT}"
REPO="$COMP/lingbot-vla-v2"
ROBOTWIN="$COMP/RoboTwin"

MODEL_PATH="${1:?用法: run_eval.sh <HF_CKPT_DIR> [QWEN3VL_DIR]（QWEN3VL 可省略，自动探测 MODELS_DIR 或 /data/datasets/models-hf）}"
QWEN3VL="${2:-}"
if [ -z "$QWEN3VL" ]; then
  for d in "$COMP/models" "${MODELS_DIR:-}" "/data/datasets/models-hf" "/data/datasets/models"; do
    [ -n "$d" ] || continue
    if [ -f "$d/Qwen3-VL-4B-Instruct/config.json" ]; then QWEN3VL="$d/Qwen3-VL-4B-Instruct"; break; fi
    for c in "$d"/Qwen3-VL-4B*; do [ -f "$c/config.json" ] && QWEN3VL="$c" && break 2; done
  done
fi
[ -d "$MODEL_PATH" ] || { echo "hf_ckpt 目录不存在: $MODEL_PATH"; exit 1; }
[ -n "$QWEN3VL" ] && [ -d "$QWEN3VL" ] || { echo "Qwen3-VL 目录不存在: ${QWEN3VL:-未找到}"; exit 1; }

export CUDA_VISIBLE_DEVICES="${GPUS:-0,1}"
NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

cd "$REPO"
CONDA_SH="${CONDA_SH:-}"
if [ -z "$CONDA_SH" ]; then
  for c in "$COMP/miniconda3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh" "/opt/miniconda3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
    [ -f "$c" ] && CONDA_SH="$c" && break
  done
fi
QWEN3VL_PATH="$QWEN3VL" \
EVAL_WORKDIR="$ROBOTWIN" \
bash experiment/robotwin/start_robotwin_infer_and_eval.sh \
  --model_path     "$MODEL_PATH" \
  --output_base    "$COMP/eval_output" \
  --conda_sh       "$CONDA_SH" \
  --inference_env  lingbotvla \
  --sim_env        RoboTwin \
  --task_config    "${TASK_CONFIG:-demo_clean}" \
  --num_tasks      "${TASKS:-50}" \
  --num_gpus       "$NUM_GPUS" \
  --num_per_gpu    "${NUM_PER_GPU:-1}" \
  --use_fp32       "${USE_FP32:-False}" \
  --use_bf16       "${USE_BF16:-True}" \
  --use_compile    "${USE_COMPILE:-True}"
