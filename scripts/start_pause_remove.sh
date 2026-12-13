#!/bin/bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd ${LINGBOT_ROOT}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
exec python scripts/process_pause_remove.py \
  --src ${LINGBOT_ROOT}/data/RoboTwin_lerobot_v21 \
  --dst ${LINGBOT_ROOT}/data/RoboTwin_lerobot_v21_nopause \
  --start 0 --end 2500 \
  --vel-thr 1e-3 --min-run 3 \
  --threads 32