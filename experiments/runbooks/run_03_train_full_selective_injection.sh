#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
MODE="${MODE:-all}"

FULL_OUT="$RESULTS_ROOT/ablation_full_injection"
SEL_OUT="$RESULTS_ROOT/ablation_selective_injection"
mkdir -p "$FULL_OUT" "$SEL_OUT"

cd "$RADAR_VLA_DIR"

if [ "$MODE" = "all" ] || [ "$MODE" = "full" ]; then
  echo "== Training full-layer radar injection on NLOS =="
  python scripts/train_radar_injection.py \
    --model_path "$MODEL_BASE" \
    --dataset_path "$NLOS_DATASET" \
    --output_dir "$FULL_OUT" \
    --mode full \
    --steps "${STEPS:-40000}" \
    --batch_size "${BATCH_SIZE:-8}" \
    --lr "${LR:-1e-4}" \
    --warmup_steps "${WARMUP_STEPS:-1000}" \
    --save_freq "${SAVE_FREQ:-10000}" \
    --log_freq "${LOG_FREQ:-200}" \
    --num_workers "${NUM_WORKERS:-8}" \
    --device cuda:0 \
    --radar_key observation.images.radar \
    --save_full_model \
    2>&1 | tee "$FULL_OUT/train.log"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "selective" ]; then
  echo "== Training selective radar injection (Ours: layers 13,11,9) on NLOS =="
  python scripts/train_radar_injection.py \
    --model_path "$MODEL_BASE" \
    --dataset_path "$NLOS_DATASET" \
    --output_dir "$SEL_OUT" \
    --mode selective \
    --selective_layers "${SELECTIVE_LAYERS:-13,11,9}" \
    --steps "${STEPS:-40000}" \
    --batch_size "${BATCH_SIZE:-8}" \
    --lr "${LR:-1e-4}" \
    --warmup_steps "${WARMUP_STEPS:-1000}" \
    --save_freq "${SAVE_FREQ:-10000}" \
    --log_freq "${LOG_FREQ:-200}" \
    --num_workers "${NUM_WORKERS:-8}" \
    --device cuda:0 \
    --radar_key observation.images.radar \
    --save_full_model \
    2>&1 | tee "$SEL_OUT/train.log"
fi

echo "Full injection output: $FULL_OUT"
echo "Selective injection output: $SEL_OUT"
