#!/usr/bin/env bash
LINGBOT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Rerun click_bell / click_alarmclock on 6k ckpt with FRESH inference servers
# (fresh flow-matching RNG) to test whether the 0.18/0.59 result was a noise draw.
# Isolated output dir, isolated ports 9360/9361. Never touches previous runs.
set -euo pipefail

REPO_DIR="${LINGBOT_ROOT}/lingbot-vla-v2"
ROBOTWIN_DIR="${LINGBOT_ROOT}/RoboTwin"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
CKPT="/data/local/lingbot/baseline_finetune_lr5e4_wandb/checkpoints/global_step_6000/hf_ckpt"
RUN_DIR="${LINGBOT_ROOT}/eval_output/click_rerun_6k_demo_clean_$(date +%Y%m%d_%H%M%S)"
MIN_FREE_MIB=50000
PORT0=9360; PORT1=9361

export CUDA_VISIBLE_DEVICES=1
export QWEN3VL_PATH=/data/datasets/models-hf/Qwen3-VL-4B-Instruct

SERVER_PIDS=()
cleanup() {
  for p in "${SERVER_PIDS[@]:-}"; do
    [ -n "$p" ] && kill -TERM -- -"$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)
echo "GPU1 free: ${free_mib} MiB (need ${MIN_FREE_MIB})"
[ "$free_mib" -lt "$MIN_FREE_MIB" ] && { echo "not enough free VRAM"; exit 1; }

for p in $PORT0 $PORT1; do
  if ss -tln | grep -qE ":$p\b"; then echo "port $p busy - would cross-wire, abort"; exit 1; fi
done

mkdir -p "$RUN_DIR/inference_logs" "$RUN_DIR/eval_logs" "$RUN_DIR/eval_results"
echo "RUN_DIR=$RUN_DIR"

cd "$REPO_DIR"
for port in $PORT0 $PORT1; do
  setsid bash -c "source ${CONDA_SH} && conda activate lingbotvla && SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -m deploy.lingbot_vla_v2_policy \
    --model_path '${CKPT}' --use_length 50 --use_bf16 True --use_fp32 False --use_compile True --port '${port}'" \
    > "$RUN_DIR/inference_logs/qwenpi_port${port}.log" 2>&1 &
  SERVER_PIDS+=($!)
  echo "server port=$port pid=$!"
done

echo "waiting for servers to listen..."
for i in $(seq 1 90); do
  ok=0
  for p in $PORT0 $PORT1; do ss -tln | grep -qE ":$p\b" && ok=$((ok+1)); done
  [ "$ok" -eq 2 ] && break
  sleep 10
done
for p in $PORT0 $PORT1; do
  ss -tln | grep -qE ":$p\b" || { echo "server on $p failed to start"; tail -20 "$RUN_DIR/inference_logs/qwenpi_port$p.log"; exit 1; }
done
echo "both servers up"

CLIENT_PY="$ROBOTWIN_DIR/script/eval_policy_client_lingbotvla.py"
[ -f "$CLIENT_PY" ] || { echo "eval client missing: $CLIENT_PY"; exit 1; }

run_client() {
  local task=$1 port=$2
  PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 \
  setsid bash -c "source ${CONDA_SH} && conda activate RoboTwin && export PYTHONPATH=\"\$(python -c 'import site;print(site.getsitepackages()[0])')\${PYTHONPATH:+:\$PYTHONPATH}\" && PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0 python -u ${CLIENT_PY} --config policy/ACT/deploy_policy.yml \
    --overrides \
    --task_name ${task} \
    --task_config demo_clean \
    --train_config_name 0 \
    --seed 0 \
    --policy_name ACT \
    --num_episodes 100 \
    --port ${port} \
    --robo_name robotwin \
    --video_fps 10 \
    --eval_video_log False \
    --output_dir '${RUN_DIR}/eval_results'" >> "$RUN_DIR/eval_logs/${task}.log" 2>&1 &
  echo "client task=$task port=$port pid=$!"
}

cd "$ROBOTWIN_DIR"
run_client click_bell $PORT0
run_client click_alarmclock $PORT1

# NOTE: clients are launched via `setsid` which may fork, so $! is unreliable.
# Poll for _result.txt (written by client when task completes) instead.
echo "waiting for results (poll every 30s, timeout 6h)..."
deadline=$(( $(date +%s) + 6*3600 ))
done0=0; done1=0
while [ "$(date +%s)" -lt "$deadline" ]; do
  [ -f "$RUN_DIR/eval_results/click_bell/_result.txt" ] && done0=1
  [ -f "$RUN_DIR/eval_results/click_alarmclock/_result.txt" ] && done1=1
  [ "$done0" -eq 1 ] && [ "$done1" -eq 1 ] && break
  # bail early if both clients and servers all dead
  alive=$(pgrep -f "eval_policy_client_lingbotvla.py.*--port ($PORT0|$PORT1)" | wc -l)
  [ "$alive" -eq 0 ] && { [ "$done0" -eq 1 ] && [ "$done1" -eq 1 ] && break; sleep 20; a2=$(pgrep -f "eval_policy_client_lingbotvla.py.*--port ($PORT0|$PORT1)" | wc -l); [ "$a2" -eq 0 ] && { echo "clients died before finishing (done0=$done0 done1=$done1)"; break; }; }
  sleep 30
done

echo "== results =="
for t in click_bell click_alarmclock; do
  f="$RUN_DIR/eval_results/$t/_result.txt"
  if [ -f "$f" ]; then echo "$t: $(grep -E '^0?\.[0-9]+|^1\.0$|^1$' "$f" | tail -1)"; else echo "$t: NO _result.txt (check logs)"; fi
done
