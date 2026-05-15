#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

MODE="${1:-all}"
if [ "$MODE" = "smoke" ]; then
  MODE="all"
  MAX_RECORDS="${MAX_RECORDS:-2}"
else
  MAX_RECORDS="${MAX_RECORDS:-0}"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

EVAL_ROOT="$DATA_ROOT/eval"
RADAR_CAM_DIR="$DATA_ROOT/fine_tune_model/ablation_radar_as_camera"
FULL_DIR="$RESULTS_ROOT/ablation_full_injection_fixed"
SEL_DIR="$RESULTS_ROOT/ablation_selective_injection_fixed"

latest_lerobot_ckpt() {
  local dir="$1"
  find "$dir/checkpoints" -path "*/pretrained_model" -type d 2>/dev/null | sort -V | tail -1
}

latest_radar_ckpt() {
  local dir="$1"
  if [ -f "$dir/final/radar_checkpoint.pt" ]; then
    echo "$dir/final/radar_checkpoint.pt"
  else
    find "$dir" -path "*/radar_checkpoint.pt" -type f 2>/dev/null | sort -V | tail -1
  fi
}

RADAR_CAM_CKPT="${RADAR_CAM_CKPT:-$(latest_lerobot_ckpt "$RADAR_CAM_DIR")}"
FULL_CKPT="${FULL_CKPT:-$(latest_radar_ckpt "$FULL_DIR")}"
SEL_CKPT="${SEL_CKPT:-$(latest_radar_ckpt "$SEL_DIR")}"
EVAL_CONFIG_PATH="${EVAL_CONFIG_PATH:-$RADAR_CAM_CKPT}"

run_one() {
  local name="$1"
  local port="$2"
  local server_args="$3"

  echo "== Evaluating $name on NLOS val split (port $port, max_records=$MAX_RECORDS) =="
  cd "$SIM_DIR"

  conda activate "$LEROBOT_CONDA_ENV"
  export PYTHONPATH="$RADAR_VLA_DIR:$LEROBOT_DIR/src:$SIM_DIR:${PYTHONPATH:-}"
  python "$RADAR_VLA_DIR/scripts/vla_grasp_server_ablation.py" \
    $server_args \
    --zmq-bind "tcp://*:$port" \
    --device cuda:0 > "$EVAL_ROOT/${name}_server.log" 2>&1 &
  local server_pid=$!
  trap 'kill "$server_pid" 2>/dev/null || true' RETURN

  sleep "${SERVER_STARTUP_WAIT:-45}"
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "Server failed for $name. Log:"
    sed -n '1,200p' "$EVAL_ROOT/${name}_server.log"
    return 1
  fi

  local max_args=()
  if [ "$MAX_RECORDS" != "0" ]; then
    max_args=(--max-records "$MAX_RECORDS")
  fi

  conda activate "$MUJOCO_CLIENT_CONDA_ENV"
  export PYTHONPATH="$SIM_DIR:$RADAR_VLA_DIR:$LEROBOT_DIR/src:${PYTHONPATH:-}"
  python vla_grasp_client_radar_piper.py \
    --zmq-addr "tcp://localhost:$port" \
    --scene-dir assets/nlos_object \
    --init-json dataset_sim/random_init_positions_checked.json \
    --split val \
    "${max_args[@]}" \
    --output-root "$EVAL_ROOT" \
    --output-name "$name" \
    --model-name "$name" \
    --overwrite-output \
    --no-save-video

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  trap - RETURN

  python - "$EVAL_ROOT/$name/val/summary.json" <<'PY'
import json, sys
p = sys.argv[1]
with open(p) as f:
    s = json.load(f)
print(f"{s['model_name']}: success_rate={s['success_rate']:.3f}, success={s['total_success']}/{s['total_episodes']}")
PY
}

if { [ "$MODE" = "all" ] || [ "$MODE" = "radar_as_camera" ]; } && [ -n "$RADAR_CAM_CKPT" ]; then
  run_one "ablation_radar_as_camera" 5561 \
    "--model-type radar_as_camera --model-path $RADAR_CAM_CKPT"
fi

if { [ "$MODE" = "all" ] || [ "$MODE" = "full_injection" ]; } && [ -n "$FULL_CKPT" ]; then
  run_one "ablation_full_injection_fixed" 5562 \
    "--model-type full_injection --base-model-path $MODEL_BASE --eval-config-path $EVAL_CONFIG_PATH --radar-checkpoint $FULL_CKPT"
fi

if { [ "$MODE" = "all" ] || [ "$MODE" = "selective" ]; } && [ -n "$SEL_CKPT" ]; then
  run_one "ablation_selective_injection_fixed" 5563 \
    "--model-type selective --base-model-path $MODEL_BASE --eval-config-path $EVAL_CONFIG_PATH --radar-checkpoint $SEL_CKPT"
fi

echo "== Summary table =="
python - "$EVAL_ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
rows = [
    ("Radar replaces/as camera", "ablation_radar_as_camera"),
    ("Full-layer injection fixed", "ablation_full_injection_fixed"),
    ("Selective injection fixed (Ours)", "ablation_selective_injection_fixed"),
]
for label, name in rows:
    p = os.path.join(root, name, "val", "summary.json")
    if not os.path.exists(p):
        print(f"{label}: missing")
        continue
    with open(p) as f:
        s = json.load(f)
    print(f"{label}: {s['success_rate']:.3f} ({s['total_success']}/{s['total_episodes']})")
PY
