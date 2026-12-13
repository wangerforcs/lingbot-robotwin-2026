#!/bin/bash
# ============================================================
# LingBot-VLA 2.0 训练启动脚本（RoboTwin 50 任务 clean post-training）
#
# 用法:
#   bash run_train.sh
#   所有路径自动探测 /data/datasets/models-hf/ 与 ./data/
#
# 可选环境变量:
#   GPUS=1            只用 GPU1（默认 0,1；GPU0 若被占用请设为 1）
#   OUTDIR=...        输出目录（默认 output/robotwin）
#   MAX_STEPS=16000   训练步数（默认 16000=阶段 1 提交口径；阶段 2 设 8000）
#   SAVE_STEPS=4000   每 N 步存一次 checkpoint（默认 4000=阶段 1；阶段 2 设 2000）
#   --- 阶段 2 续训（低 lr 微调，默认不启用=阶段 1 全新训练）---
#   LOAD_CKPT=...     续训起点权重目录（global_step_XXXX，含 config.json）
#   ONLY_LOAD_WEIGHTS=True  只载权重，scheduler/dataloader/rng 全部重开（续训必设）
#   LR=5e-5           覆盖学习率起点（默认 config 1e-4）
#   LR_MIN=2e-5       覆盖学习率终点（默认 config 5e-5）
#   DATA_DIR=...      LeRobot 数据集目录（默认 data/RoboTwin_lerobot_v21 官方 clean；
#                     NORM_STATS=... 归一化统计，默认 lingbot-vla-v2/assets/norm_stats/robotwin.json）
#   MOGE_PT=...       MoGe 权重（默认自动探测 /data/datasets/models-hf/moge*/model.pt）
#   MICRO_BSZ=32      每卡 micro batch（默认 32，与提交训练一致，显存不足调小）
#   GLOBAL_BSZ=128    全局 batch（默认 128，自动换算 grad accum）
#   FP32=False        False=bf16 训练（推荐）；True=官方 FP32
#   GC=true           gradient checkpointing（micro 调大时必开）
#   NUM_WORKERS=2     数据 worker 数
#   SAVE_STEPS=2000   每 N 步存一次 checkpoint（只存模型权重，不含 optimizer）
#   IMAGE_AUGMENT=True 训练时图像增强（亮度/对比度/饱和度，映射 random 光照域差；默认 True）
#   depth_loss_weight=0.01            MoGe 深度蒸馏权重（辅助对齐分支）
#   future_depth_loss_weight=0.004    未来深度蒸馏权重（保持官方默认，本次不改）
#   future_video_loss_weight=0.01     未来视频（DINO）蒸馏权重
# ============================================================
set -e

# --- 自包含路径探测：本脚本位于 <提交包>/02_代码材料/ 下 ---
MAT_ROOT="$(cd "$(dirname "$0")" && pwd)"          # 本脚本目录 = 02_代码材料
PROJECT_ROOT="$(cd "$MAT_ROOT/../.." && pwd)"       # 工作区根（lingbot-vla-v2、RoboTwin、data 所在）
REPO="${REPO:-$PROJECT_ROOT/lingbot-vla-v2}"        # LingBot-VLA 2.0 代码目录
cd "$REPO"
# 模型目录：优先 MODELS_DIR env；否则在常见挂载点 / 仓库父级 models 探测
M="${MODELS_DIR:-}"
if [ -z "$M" ]; then
  for d in "$PROJECT_ROOT/models" "/data/datasets/models" "/data/datasets/models-hf"; do
    [ -d "$d" ] && M="$d" && break
  done
  [ -n "$M" ] || M="/data/datasets/models-hf"
fi

# --- 探测模型目录 ---
if [ -z "$MODEL_ROOT" ]; then
  for c in "$M"/lingbot-vla-v2-6b*; do [ -f "$c/config.json" ] && MODEL_ROOT="$c" && break; done || true
fi
if [ -z "$QWEN3VL" ]; then
  if [ -f "$M/Qwen3-VL-4B-Instruct/config.json" ]; then
    QWEN3VL="$M/Qwen3-VL-4B-Instruct"
  else
    for c in "$M"/Qwen3-VL-4B*; do [ -f "$c/config.json" ] && QWEN3VL="$c" && break; done || true
  fi
fi
[ -n "$MODEL_ROOT" ] || { echo "找不到主模型 lingbot-vla-v2-6b"; exit 1; }
[ -n "$QWEN3VL" ]    || { echo "找不到 Qwen3-VL-4B"; exit 1; }
MOGE_PT="${MOGE_PT:-}"
if [ -z "$MOGE_PT" ]; then
  for c in "$M"/moge-2-vitb-normal* "$M"/moge*; do
    [ -f "$c/model.pt" ] && MOGE_PT="$c/model.pt" && break
  done
fi
# 提交模型用官方 clean 数据（v21）+ 官方归一化统计训练；复现默认保持一致。
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/RoboTwin_lerobot_v21}"
NORM_STATS="${NORM_STATS:-$REPO/assets/norm_stats/robotwin.json}"

# --- 校验 ---
for f in config.json model.safetensors.index.json depth/model.pt dino_video/config.yaml dino_video/teacher_step_10000.pth; do
  [ -e "${MODEL_ROOT%/}/$f" ] || { echo "主模型缺少: ${MODEL_ROOT%/}/$f"; exit 1; }
done
[ -f "$MOGE_PT" ] || { echo "缺少 MoGe 权重（${MOGE_PT:-未找到}）"; exit 1; }
[ -d "$QWEN3VL" ] || { echo "Qwen3-VL 目录不存在: $QWEN3VL"; exit 1; }
[ -f "$DATA_DIR/meta/info.json" ] || { echo "LeRobot 数据集不存在: $DATA_DIR"; exit 1; }

# 蒸馏分支权重默认值（可用同名环境变量覆盖）
# future_depth_loss_weight 保持官方默认 0.004（本次不改，仅 depth + future_video 提到 0.01）
export depth_loss_weight="${depth_loss_weight:-0.01}"
export future_depth_loss_weight="${future_depth_loss_weight:-0.004}"
export future_video_loss_weight="${future_video_loss_weight:-0.01}"

# --- 生成修补后的本地配置（align_params 是 dict 字段，CLI 无法覆盖子键）---
CFG_LOCAL="${CFG_LOCAL:-$MAT_ROOT/robotwin_train_config.yaml}"
MOGE_PT="$MOGE_PT" MODEL_ROOT="${MODEL_ROOT%/}" CFG_LOCAL="$CFG_LOCAL" python3 - <<'PY'
import os, yaml
cfg = yaml.safe_load(open('configs/vla/robotwin/robotwin.yaml'))
m = os.environ['MODEL_ROOT']
ap = cfg['train']['align_params']
ap['depth']['moge_path'] = os.environ['MOGE_PT']
ap['depth']['morgbd_path'] = m + '/depth/model.pt'
ap['video']['ckpt_path'] = m + '/dino_video/teacher_step_10000.pth'
ap['video']['config_path'] = m + '/dino_video/config.yaml'
# 蒸馏分支权重（默认 0.01），run_train.sh 顶部已文档化
for _k in ('depth_loss_weight', 'future_depth_loss_weight'):
    _v = os.environ.get(_k)
    if _v:
        ap[_k] = float(_v)
fv = os.environ.get('future_video_loss_weight')
if fv:
    ap['video']['future_video_loss_weight'] = float(fv)
cfg_local = os.environ['CFG_LOCAL']
yaml.safe_dump(cfg, open(cfg_local, 'w'), sort_keys=False)
print('[run_train] 本地配置:', cfg_local)
PY

CONDA_SH="${CONDA_SH:-}"
if [ -z "$CONDA_SH" ]; then
  for c in "$PROJECT_ROOT/miniconda3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh" "/opt/miniconda3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
    [ -f "$c" ] && CONDA_SH="$c" && break
  done
fi
[ -n "$CONDA_SH" ] || { echo "找不到 conda.sh（请设 CONDA_SH）"; exit 1; }
source "$CONDA_SH"
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES="${GPUS:-0,1}"
NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)

# 提交训练口径（robotwin_aug10k 阶段 1）：micro=32, global=128（2 卡 grad_accum=2）
MICRO_BSZ="${MICRO_BSZ:-32}"
GLOBAL_BSZ="${GLOBAL_BSZ:-128}"
# 阶段 1 默认 16000 步 / 4000 步存一次（提交口径）；阶段 2 用 MAX_STEPS=8000 SAVE_STEPS=2000
MAX_STEPS="${MAX_STEPS:-16000}"
SAVE_STEPS="${SAVE_STEPS:-4000}"
NUM_WORKERS="${NUM_WORKERS:-2}"
FP32="${FP32:-False}"          # bf16 训练（官方 FP32 很慢；post-training 用 bf16 足够）
GC="${GC:-true}"                # gradient checkpointing，micro 调大时必开
GACC=$(( GLOBAL_BSZ / (MICRO_BSZ * NUM_GPUS) ))
[ "$GACC" -ge 1 ] || { echo "global_batch($GLOBAL_BSZ) < micro_batch*GPU数，请调小 GLOBAL_BSZ"; exit 1; }

echo "[run_train] MODEL      = $MODEL_ROOT"
echo "[run_train] QWEN3VL    = $QWEN3VL"
echo "[run_train] MOGE_PT    = $MOGE_PT"
echo "[run_train] DATA       = $DATA_DIR"
echo "[run_train] GPU        = $CUDA_VISIBLE_DEVICES (${NUM_GPUS}) micro=${MICRO_BSZ} grad_accum=${GACC} -> global=${GLOBAL_BSZ}"
echo "[run_train] OUTDIR     = ${OUTDIR:-output/robotwin}"

EXTRA=()
EXTRA+=(--train.max_steps "$MAX_STEPS")
EXTRA+=(--train.save_steps "$SAVE_STEPS")
# --- 阶段 2 续训入口（默认不启用=阶段 1 从官方权重全新训练）---
# LOAD_CKPT 指向阶段 1 的 global_step_XXXX（含 config.json 的 ckpt 目录）
if [ -n "$LOAD_CKPT" ]; then
  EXTRA+=(--train.load_checkpoint_path "$LOAD_CKPT")
  EXTRA+=(--train.only_load_weights "${ONLY_LOAD_WEIGHTS:-True}")
fi
[ -n "$LR" ] && EXTRA+=(--train.lr "$LR")
[ -n "$LR_MIN" ] && EXTRA+=(--train.lr_min "$LR_MIN")

bash train.sh tasks/vla/train_lingbotvla.py "$CFG_LOCAL" \
  --model.model_path "$MODEL_ROOT" \
  --model.tokenizer_path "$QWEN3VL" \
  --data.train_path "$DATA_DIR" \
  --data.data_name robotwin \
--data.norm_stats_file "$NORM_STATS" \
   --data.num_workers "$NUM_WORKERS" \
   --data.image_augment "${IMAGE_AUGMENT:-True}" \
  --train.output_dir "${OUTDIR:-output/robotwin}" \
  --train.micro_batch_size "$MICRO_BSZ" \
  --train.gradient_accumulation_steps "$GACC" \
  --train.global_batch_size "$GLOBAL_BSZ" \
  --train.enable_fp32 "$FP32" \
  --train.enable_gradient_checkpointing "$GC" \
  "${EXTRA[@]}"
