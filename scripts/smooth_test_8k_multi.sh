#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 平滑动作（EMA）对照测试第二轮：8k ckpt + ROBOTWIN_SMOOTH_ALPHA，
# 4 slot 并行（GPU1 端口 9390-9393），各 100 trial，seed 序列与原 8k randomized 评测一致。
set -euo pipefail
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CPK="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_8000/hf_ckpt"
OUT_BASE="${LINGBOT_ROOT}/eval_output"
NUM_SLOTS=4
START_PORT=9390
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.5}"
SMOOTH_HORIZON="${SMOOTH_HORIZON:-1}"
NUM_EPISODES=100
TASKS=("place_can_basket" "move_can_pot" "hanging_mug" "handover_block")
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct

TS=$(date +%Y%m%d_%H%M%S)
RUN_DIR="$OUT_BASE/smoke8k_ema${SMOOTH_ALPHA}_round2_${TS}"
mkdir -p "$RUN_DIR/inference_logs" "$RUN_DIR/eval_logs"
log_file="$OUT_BASE/smooth_test_r2_${TS}.log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$log_file"; }

log "smooth round2: alpha=$SMOOTH_ALPHA horizon=$SMOOTH_HORIZON run=$RUN_DIR"
log "tasks: ${TASKS[*]}"

# ---- Phase 1: 4 个带平滑的 server ----
declare -a inf_pids=()
for slot in $(seq 0 $((NUM_SLOTS-1))); do
    port=$((START_PORT + slot))
    setsid bash -c "cd ${REPO_DIR} && source ${CONDA_SH} && conda activate lingbotvla && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 ROBOTWIN_SMOOTH_ALPHA='${SMOOTH_ALPHA}' ROBOTWIN_SMOOTH_HORIZON='${SMOOTH_HORIZON}' python -m deploy.lingbot_vla_v2_policy \
        --model_path '${CPK}' --use_length 50 \
        --use_bf16 True --use_fp32 False --use_compile True \
        --port '${port}'" > "$RUN_DIR/inference_logs/server_slot${slot}_port${port}.log" 2>&1 &
    inf_pids[$slot]=$!
    echo "${inf_pids[$slot]}" >> "$RUN_DIR/inference_pids.txt"
    log "server slot $slot port $port PID=${inf_pids[$slot]}"
done

cleanup(){
    for pid in "${inf_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    sleep 5
    for pid in "${inf_pids[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT

log "waiting for servers..."
for i in $(seq 1 240); do
    ok=1
    for slot in $(seq 0 $((NUM_SLOTS-1))); do
        port=$((START_PORT + slot))
        (exec 3<>"/dev/tcp/127.0.0.1/${port}") 2>/dev/null && exec 3>&- 3<&- || ok=0
    done
    [ "$ok" = "1" ] && break
    sleep 15
done
[ "$ok" = "1" ] || { log "servers not ready in 3600s"; exit 1; }
log "all ${NUM_SLOTS} servers ready"

# ---- Phase 2: 4 任务各占 1 slot 并行跑 ----
cd "$ROBOTWIN_DIR"
client="$ROBOTWIN_DIR/script/eval_policy_client_lingbotvla.py"
pids=()
for slot in $(seq 0 $((NUM_SLOTS-1))); do
    t="${TASKS[$slot]}"
    port=$((START_PORT + slot))
    lf="$RUN_DIR/eval_logs/${t}.log"
    log "  [launch] ${t} -> slot $slot port $port"
    PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 \
    bash -c "source ${CONDA_SH} && conda activate RoboTwin && export PYTHONPATH=\"\$(python -c 'import site;print(site.getsitepackages()[0])')\${PYTHONPATH:+:\$PYTHONPATH}\" && PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -u ${client} --config policy/ACT/deploy_policy.yml \
        --overrides \
        --task_name ${t} \
        --task_config demo_randomized \
        --train_config_name 0 \
        --seed 0 \
        --policy_name ACT \
        --num_episodes ${NUM_EPISODES} \
        --port ${port} \
        --robo_name robotwin \
        --video_fps 10 \
        --eval_video_log False \
        --output_dir '${RUN_DIR}/eval_results'" >> "$lf" 2>&1 &
    pids[$slot]=$!
done

for slot in $(seq 0 $((NUM_SLOTS-1))); do
    t="${TASKS[$slot]}"
    wait "${pids[$slot]}"; ec=$?
    r=$(grep -vE '^\s*$' "$RUN_DIR/eval_results/$t/_result.txt" 2>/dev/null | tail -1)
    if [ $ec -eq 0 ]; then log "  [done] ${t}: ${r}"
    else log "  [fail] ${t} exit=$ec（无 _result.txt 或异常，需重跑）"; fi
done
log "smooth round2 finished"
