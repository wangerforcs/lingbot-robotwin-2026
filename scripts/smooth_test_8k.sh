#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 平滑动作（EMA）单 slot 对照测试：8k ckpt + ROBOTWIN_SMOOTH_ALPHA，
# 跑 8k randomized 最差的两个任务 lift_pot / rotate_qrcode（各 100 trial，seed 序列与原评测一致）。
# 1 slot / GPU1 / 端口 9390 / bf16+compile，结果写到独立目录，不动原 run。
set -euo pipefail
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CPK="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_8000/hf_ckpt"
OUT_BASE="${LINGBOT_ROOT}/eval_output"
PORT=9390
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.5}"
SMOOTH_HORIZON="${SMOOTH_HORIZON:-1}"
NUM_EPISODES=100
TASKS=("lift_pot" "rotate_qrcode")
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct
export ROBOTWIN_SMOOTH_ALPHA="$SMOOTH_ALPHA"
export ROBOTWIN_SMOOTH_HORIZON="$SMOOTH_HORIZON"

TS=$(date +%Y%m%d_%H%M%S)
RUN_DIR="$OUT_BASE/smoke8k_ema${SMOOTH_ALPHA}_demo_randomized_${TS}"
mkdir -p "$RUN_DIR/inference_logs" "$RUN_DIR/eval_logs"
log_file="$OUT_BASE/smooth_test_${TS}.log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$log_file"; }

log "smooth test: alpha=$SMOOTH_ALPHA horizon=$SMOOTH_HORIZON port=$PORT run=$RUN_DIR"

# 起 1 个带平滑的 server
setsid bash -c "cd ${REPO_DIR} && source ${CONDA_SH} && conda activate lingbotvla && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 ROBOTWIN_SMOOTH_ALPHA='${SMOOTH_ALPHA}' ROBOTWIN_SMOOTH_HORIZON='${SMOOTH_HORIZON}' python -m deploy.lingbot_vla_v2_policy \
    --model_path '${CPK}' --use_length 50 \
    --use_bf16 True --use_fp32 False --use_compile True \
    --port '${PORT}'" > "$RUN_DIR/inference_logs/server_slot0_port${PORT}.log" 2>&1 &
SRV_PID=$!
echo "$SRV_PID" >> "$RUN_DIR/inference_pids.txt"
log "server PID=$SRV_PID (ROBOTWIN_SMOOTH_ALPHA=${SMOOTH_ALPHA})"

cleanup(){ kill "$SRV_PID" 2>/dev/null || true; sleep 3; kill -9 "$SRV_PID" 2>/dev/null || true; }
trap cleanup EXIT

# 等端口就绪
for i in $(seq 1 240); do
    (exec 3<>"/dev/tcp/127.0.0.1/${PORT}") 2>/dev/null && { exec 3>&- 3<&-; break; }
    sleep 15
done
log "server ready"

cd "$ROBOTWIN_DIR"
client="$ROBOTWIN_DIR/script/eval_policy_client_lingbotvla.py"
for t in "${TASKS[@]}"; do
    lf="$RUN_DIR/eval_logs/${t}.log"
    log "  [launch] ${t} -> port $PORT"
    PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 \
    bash -c "source ${CONDA_SH} && conda activate RoboTwin && export PYTHONPATH=\"\$(python -c 'import site;print(site.getsitepackages()[0])')\${PYTHONPATH:+:\$PYTHONPATH}\" && PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -u ${client} --config policy/ACT/deploy_policy.yml \
        --overrides \
        --task_name ${t} \
        --task_config demo_randomized \
        --train_config_name 0 \
        --seed 0 \
        --policy_name ACT \
        --num_episodes ${NUM_EPISODES} \
        --port ${PORT} \
        --robo_name robotwin \
        --video_fps 10 \
        --eval_video_log False \
        --output_dir '${RUN_DIR}/eval_results'" >> "$lf" 2>&1
    r=$(grep -vE '^\s*$' "$RUN_DIR/eval_results/$t/_result.txt" 2>/dev/null | tail -1)
    log "  [done] ${t}: ${r}"
done
log "smooth test finished"
