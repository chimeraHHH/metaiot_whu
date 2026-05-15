#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LIBERO_PATH="${LIBERO_PATH:-$LIBERO_DATASET}"

OUT="$RESULTS_ROOT/layer_sensitivity_libero"
mkdir -p "$OUT"

cd "$RADAR_VLA_DIR"

echo "== SmolVLA layer representation sensitivity on LIBERO dataset =="
python scripts/smolvla_layer_analysis.py \
  --model_path "$LIBERO_POLICY" \
  --dataset_path "$LIBERO_DATASET" \
  --output_dir "$OUT/representation" \
  --num_samples "${NUM_SAMPLES:-50}" \
  --device cuda:0 2>&1 | tee "$OUT/layer_analysis.log"

echo "== PointVLA-style skip-block sensitivity on LIBERO dataset =="
python scripts/skip_block_analysis.py \
  --model_path "$LIBERO_POLICY" \
  --dataset_path "$LIBERO_DATASET" \
  --output_dir "$OUT/skip_block" \
  --num_samples "${SKIP_NUM_SAMPLES:-100}" \
  --device cuda:0 2>&1 | tee "$OUT/skip_block.log"

if [ "${RUN_LIBERO_ROLLOUT:-0}" = "1" ]; then
  echo "== Optional LIBERO rollout using quick_start command =="
  cd "$LEROBOT_DIR"
  lerobot-eval \
    --output_dir="$DATA_ROOT/vla_output/output_smolvla_libero_layer_baseline" \
    --policy.path="$LIBERO_POLICY" \
    --env.type=libero \
    --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
    --eval.batch_size=1 \
    --eval.n_episodes="${LIBERO_EPISODES:-10}" \
    --env.max_parallel_tasks=1 \
    --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
    2>&1 | tee "$OUT/libero_rollout.log"
fi

echo "Layer sensitivity outputs: $OUT"
