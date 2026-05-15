#!/usr/bin/env bash
set -euo pipefail

export LAB_CODEX="${LAB_CODEX:-$HOME/Workspace/lab_codex}"
export LEROBOT_DIR="${LEROBOT_DIR:-$LAB_CODEX/lerobot}"
export SIM_DIR="${SIM_DIR:-$LAB_CODEX/Radar_VLA_Simulation}"
export RADAR_VLA_DIR="${RADAR_VLA_DIR:-$LAB_CODEX/radar-vla}"
export DATA_ROOT="${DATA_ROOT:-$HOME/data/radarvla}"
export RESULTS_ROOT="${RESULTS_ROOT:-$DATA_ROOT/experiment_results}"

export MODEL_BASE="${MODEL_BASE:-$DATA_ROOT/fine_tune_model/smolvla_base}"
export LIBERO_POLICY="${LIBERO_POLICY:-$DATA_ROOT/smolvla_libero}"
export LIBERO_DATASET="${LIBERO_DATASET:-$DATA_ROOT/fine_tune_dataset/libero}"
export NLOS_DATASET="${NLOS_DATASET:-$DATA_ROOT/fine_tune_dataset/nlos_single_target_two_types_v2}"
export NLOS_DATASET_ALIAS="${NLOS_DATASET_ALIAS:-$DATA_ROOT/fine_tune_dataset/nlos_signle_target_two_types}"

source /home/metaiot_guest/miniconda3/etc/profile.d/conda.sh
export LEROBOT_CONDA_ENV="${LEROBOT_CONDA_ENV:-hym_lab_codex_wn_lerobot}"
export MUJOCO_CLIENT_CONDA_ENV="${MUJOCO_CLIENT_CONDA_ENV:-$LEROBOT_CONDA_ENV}"
conda activate "$LEROBOT_CONDA_ENV"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="$RADAR_VLA_DIR:$LEROBOT_DIR/src:$SIM_DIR:${PYTHONPATH:-}"

if command -v setproxy >/dev/null 2>&1; then
  setproxy || true
fi
if command -v set_hfmirror >/dev/null 2>&1; then
  set_hfmirror || true
fi

mkdir -p "$RESULTS_ROOT" "$DATA_ROOT/fine_tune_model" "$DATA_ROOT/vla_output" "$DATA_ROOT/eval"
