#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# ============================================================
# 相对动作 robot config 的 norm stats 重算
#
# 背景：robotwin_rel.yaml 把 arm.position 的 subtract_state 置 True，
#       action 空间变为"相对当前 state 的位移"，分布与绝对 action 不同，
#       因此必须重算 norm stats（bounds_99_woclip 的 99% 分位）。
#       计算走 FeatureTransform.apply 的 delta 分支（utils.py:385-398），
#       即在减掉 state 之后的相对 action 上统计。
#
# 用法：
#   bash scripts/compute_rel_norm.sh
#   GPU=1 bash scripts/compute_rel_norm.sh     # 指定卡（默认 1）
#
# 产物：assets/norm_stats/robotwin_rel.json
#       （robotwin_rel.yaml 的 norm_stats 行指向它，训练时自动读取）
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 DISABLE_TELEMETRY=1

DATA_DIR="${LINGBOT_ROOT}/data/RoboTwin_lerobot_v21"
NORM_OUT="assets/norm_stats/robotwin_rel.json"
ROBOT_NAME="robotwin_rel"

[ -f "$DATA_DIR/meta/info.json" ] || { echo "找不到数据集: $DATA_DIR"; exit 1; }
[ -f "configs/robot_configs/$ROBOT_NAME.yaml" ] || { echo "找不到 robot config: configs/robot_configs/$ROBOT_NAME.yaml"; exit 1; }

echo "[compute_rel_norm] GPU=$CUDA_VISIBLE_DEVICES robot=$ROBOT_NAME out=$NORM_OUT"
echo "[compute_rel_norm] 数据集: $DATA_DIR"

bash train.sh scripts/compute_norm_stats.py ./configs/vla/norm_compute/post_data.yaml \
  --data.data_name "$ROBOT_NAME" \
  --data.train_path "$DATA_DIR" \
  --data.norm_path "$NORM_OUT" \
  --data.num_workers 8 \
  --train.micro_batch_size 32

echo "[compute_rel_norm] 完成: $NORM_OUT"
python3 -c "import json; d=json.load(open('$NORM_OUT')); ks=list(d['norm_stats'].keys()); print('keys:', ks)"
