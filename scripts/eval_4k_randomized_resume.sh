#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 续跑 4k randomized 剩余任务：只跑原 run_dir 中还没有 _result.txt 的任务，
# 结果写回原 run_dir（与已完成的 30 个合并在同一目录，凑满 50）。
# 4 slot（GPU1，端口 9370-9373），bf16+compile，50 trial 口径（num_episodes=100）。
set -euo pipefail
REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
INFERENCE_ENV="lingbotvla"
SIM_ENV="RoboTwin"
CPK="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_4000/hf_ckpt"
RUN_DIR="${LINGBOT_ROOT}/eval_output/baseline_finetune_lr5e4_wandb_4k_demo_randomized_20261009_123957"
NUM_SLOTS=4
START_PORT=9370
NUM_EPISODES=100
TASK_CONFIG="demo_randomized"
export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct

log_file="$RUN_DIR/resume_$(date +%Y%m%d_%H%M%S).log"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$log_file"; }

[ -d "$RUN_DIR" ] || { log "missing $RUN_DIR"; exit 1; }
[ -d "$CPK" ] || { log "missing $CPK"; exit 1; }

# 构建任务队列：缺 _result.txt 的任务
queue=()
for t in "$RUN_DIR"/eval_results/*/; do
    tname=$(basename "$t")
    [ -s "$t/_result.txt" ] || queue+=("$tname")
done
log "剩余任务 ${#queue[@]}/50: ${queue[*]}"
[ "${#queue[@]}" -gt 0 ] || { log "无剩余任务"; exit 0; }

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
log "GPU1 free: ${free_mib} MiB"
[ "$free_mib" -ge 50000 ] || { log "not enough VRAM for 4 slots, abort"; exit 1; }

for p in $(seq $START_PORT $((START_PORT + NUM_SLOTS - 1))); do
    ss -tln | grep -qE ":$p\b" && { log "port $p busy, abort"; exit 1; }
done

# ---- Phase 1: 4 个推理 server ----
cd "$REPO_DIR"
declare -a inf_pids=()
for slot in $(seq 0 $((NUM_SLOTS-1))); do
    port=$((START_PORT + slot))
    lf="$RUN_DIR/inference_logs/resume_slot${slot}_port${port}.log"
    setsid bash -c "source ${CONDA_SH} && conda activate ${INFERENCE_ENV} && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -m deploy.lingbot_vla_v2_policy \
        --model_path '${CPK}' --use_length 50 \
        --use_bf16 True --use_fp32 False --use_compile True \
        --port '${port}'" > "$lf" 2>&1 &
    inf_pids[$slot]=$!
    echo "${inf_pids[$slot]}" >> "$RUN_DIR/inference_pids.txt"
    log "inf slot $slot port $port PID=${inf_pids[$slot]}"
done

cleanup(){
    log "shutting down inference servers..."
    for pid in "${inf_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    sleep 5
    for pid in "${inf_pids[@]}"; do
        kill -9 "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT

# 等 server 就绪（端口可连）
log "waiting for servers to be ready..."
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

# ---- Phase 2: 排队调度 sim tasks ----
cd "$ROBOTWIN_DIR"
client="$ROBOTWIN_DIR/script/eval_policy_client_lingbotvla.py"
queue_idx=0
completed=0
skipped=0
total=${#queue[@]}
max_retries=3
declare -A retries=()
declare -a slot_pid=() slot_task=()
for s in $(seq 0 $((NUM_SLOTS-1))); do slot_pid[$s]=0; slot_task[$s]=""; done

launch(){
    local slot=$1 tname=$2 port=$((START_PORT + slot))
    local lf="$RUN_DIR/eval_logs/${tname}.log"
    {
        echo ""
        echo "================================================================"
        echo "  [resume $(date '+%Y-%m-%d %H:%M:%S')] ${tname} -> slot $slot port $port [attempt $((retries[$tname]+1))/${max_retries}]"
        echo "================================================================"
    } >> "$lf"
    PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 \
    setsid bash -c "source ${CONDA_SH} && conda activate ${SIM_ENV} && export PYTHONPATH=\"\$(python -c 'import site;print(site.getsitepackages()[0])')\${PYTHONPATH:+:\$PYTHONPATH}\" && PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -u ${client} --config policy/ACT/deploy_policy.yml \
        --overrides \
        --task_name ${tname} \
        --task_config ${TASK_CONFIG} \
        --train_config_name 0 \
        --seed 0 \
        --policy_name ACT \
        --num_episodes ${NUM_EPISODES} \
        --port ${port} \
        --robo_name robotwin \
        --video_fps 10 \
        --eval_video_log False \
        --output_dir '${RUN_DIR}/eval_results'" >> "$lf" 2>&1 &
    slot_pid[$slot]=$!
    slot_task[$slot]="$tname"
    log "  [launch] ${tname} -> slot $slot (port $port) PID=$!"
}

for slot in $(seq 0 $((NUM_SLOTS-1))); do
    [ $queue_idx -lt $total ] && { launch $slot "${queue[$queue_idx]}"; queue_idx=$((queue_idx+1)); }
done

has_running(){
    for slot in $(seq 0 $((NUM_SLOTS-1))); do
        [ "${slot_pid[$slot]}" != "0" ] && return 0
    done
    return 1
}

while [ $((completed + skipped)) -lt $total ] && has_running; do
    for slot in $(seq 0 $((NUM_SLOTS-1))); do
        pid=${slot_pid[$slot]}
        [ "$pid" = "0" ] && continue
        if ! kill -0 "$pid" 2>/dev/null; then
            wait "$pid"; ec=$?
            tname="${slot_task[$slot]}"
            if [ $ec -eq 0 ]; then
                completed=$((completed+1))
                log "  [done] ${tname} (${completed}/${total})"
                slot_pid[$slot]=0; slot_task[$slot]=""
                [ $queue_idx -lt $total ] && { launch $slot "${queue[$queue_idx]}"; queue_idx=$((queue_idx+1)); }
            else
                retries[$tname]=$(( ${retries[$tname]:-0} + 1 ))
                if [ "${retries[$tname]}" -lt $max_retries ]; then
                    log "  [fail] ${tname} exit=${ec}, retry ${retries[$tname]}/${max_retries}"
                    launch $slot "$tname"
                else
                    skipped=$((skipped+1))
                    log "  [skip] ${tname} failed ${max_retries} times"
                    slot_pid[$slot]=0; slot_task[$slot]=""
                    [ $queue_idx -lt $total ] && { launch $slot "${queue[$queue_idx]}"; queue_idx=$((queue_idx+1)); }
                fi
            fi
        fi
    done
    sleep 30
done

log "resume finished: ${completed} done, ${skipped} skipped, ${total} total"
for t in "${queue[@]}"; do
    [ -s "$RUN_DIR/eval_results/$t/_result.txt" ] || log "  WARNING: $t 仍无 _result.txt"
done
