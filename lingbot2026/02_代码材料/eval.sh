#!/bin/bash
# ============================================================
# 灵波2026 初赛 — 一键评测入口
# 加载指定 checkpoint，分别完成 clean 与 randomized 两个 setting 的评测
#（各 50 任务 × 100 次）。
#
# 用法：
#   bash eval.sh --checkpoint <hf_ckpt_dir> [--set clean|randomized]
#
# 说明：调用同目录下的 run_eval.sh（自包含，路径自动探测）。可选环境变量：
#   GPUS=1                 用单卡（默认 0,1）
#   NUM_PER_GPU=4          每卡并发 server 数（并行加速，默认 1）
#   TASKS=50               评测任务数（默认 50）
# ============================================================
set -e
MAT_ROOT="$(cd "$(dirname "$0")" && pwd)"

# 传入参数
CKPT=""
SET=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint) CKPT="$2"; shift 2 ;;
        --set)        SET="$2";  shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

[ -n "$CKPT" ] || { echo "用法: bash eval.sh --checkpoint <hf_ckpt_dir> [--set clean|randomized]"; exit 1; }
[ -n "$SET" ]  || SET="clean"

# 由 run_eval.sh 承接：TASK_CONFIG 区分 clean / randomized
GPUS="${GPUS:-1}" \
TASKS="${TASKS:-50}" \
TASK_CONFIG="${TASK_CONFIG:-demo_${SET}}" \
exec bash "$MAT_ROOT/run_eval.sh" "$CKPT"