#!/bin/bash
# ============================================================
# 灵波2026 初赛 — 一键训练入口
# 使用 RoboTwin 2.0 Aloha-AgileX 50 任务 clean 数据启动 LingBot-VLA 2.0 post-training
#
# 用法:
#   bash train.sh
#
# 说明：调用同目录下的 run_train.sh（自包含，路径自动探测：
#   lingbot-vla-v2、RoboTwin、data 默认位于本目录父级；模型权重可设 MODELS_DIR
#   或放 <父级>/models，否则探测 /data/datasets/models-hf）。
# 默认配置与提交一致：
#   - 50 任务 clean 数据（禁 randomized 训练）
#   - micro_batch=32, global_batch=128, bf16, gradient checkpointing
#   - image_augment=True, 蒸馏权重 depth/future_video=0.01, future_depth=0.004
#   - 16000 步，每 4000 步存一次 checkpoint
# ============================================================
set -e
MAT_ROOT="$(cd "$(dirname "$0")" && pwd)"
echo "[train.sh] 训练入口: $MAT_ROOT/run_train.sh"
exec bash "$MAT_ROOT/run_train.sh"