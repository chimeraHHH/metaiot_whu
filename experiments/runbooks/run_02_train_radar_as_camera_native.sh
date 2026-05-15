#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common_env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

OUT="$DATA_ROOT/fine_tune_model/ablation_radar_as_camera"
LOG_DIR="$RESULTS_ROOT/logs"
mkdir -p "$LOG_DIR"
if [ -d "$OUT" ] && [ ! -d "$OUT/checkpoints" ]; then
  rm -rf "$OUT"
fi

cd "$LEROBOT_DIR"

echo "== Training radar-as-camera/native SmolVLARadar baseline on NLOS =="
lerobot-train \
  --policy.repo_id=ningw0234/smolvla_mujoco \
  --policy.type=smolvla_radar \
  --policy.pretrained_path="$MODEL_BASE" \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=false \
  --policy.freeze_radar_encoder=false \
  --policy.push_to_hub=false \
  --dataset.repo_id=ningw0234/nlos_single_target_two_types_v2 \
  --dataset.root="$NLOS_DATASET" \
  --batch_size="${BATCH_SIZE:-16}" \
  --num_workers="${NUM_WORKERS:-16}" \
  --steps="${STEPS:-40000}" \
  --save_freq="${SAVE_FREQ:-10000}" \
  --output_dir="$OUT" \
  --job_name=huayiming_smolvla_radar_nlos \
  --policy.device=cuda \
  --wandb.enable="${WANDB_ENABLE:-false}" \
  2>&1 | tee "$LOG_DIR/radar_as_camera_train.log"

echo "Radar-as-camera/native output: $OUT"
