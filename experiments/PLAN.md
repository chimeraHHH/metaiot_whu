# Lab Codex Radar/SmolVLA Experiment Plan

## Goal

Run the full independent Huayiming lab_codex pipeline using Wangning's Lerobot build as the source of truth: LIBERO layer sensitivity, NLOS training, and NLOS grasp-success ablations.

## Constraints

- Use only `/home/huayiming/Workspace/lab_codex` for code and runbooks.
- Use `/home/huayiming/data/radarvla` for datasets, checkpoints, and outputs.
- Do not reuse `/home/huayiming/Workspace/lab` or old `hym_*` environments.
- Wangning material may be read, copied, or linked only as already prepared for this task.

## Environment

- Conda env: `hym_lab_codex_wn_lerobot`
- Lerobot editable source: `/home/huayiming/Workspace/lab_codex/lerobot`
- Simulation source: `/home/huayiming/Workspace/lab_codex/Radar_VLA_Simulation`
- Experiment scripts: `/home/huayiming/Workspace/lab_codex/radar-vla`

## Run Contract

- Layer sensitivity:
  - Model: `/home/huayiming/data/radarvla/smolvla_libero`
  - Dataset: `/home/huayiming/data/radarvla/fine_tune_dataset/libero`
  - Output: `/home/huayiming/data/radarvla/experiment_results/layer_sensitivity_libero`
- Radar-as-camera baseline:
  - Dataset: `/home/huayiming/data/radarvla/fine_tune_dataset/nlos_single_target_two_types_v2`
  - Output: `/home/huayiming/data/radarvla/fine_tune_model/ablation_radar_as_camera`
- Full injection:
  - Base model: `/home/huayiming/data/radarvla/fine_tune_model/smolvla_base`
  - Output: `/home/huayiming/data/radarvla/experiment_results/ablation_full_injection`
- Selective injection:
  - Base model: `/home/huayiming/data/radarvla/fine_tune_model/smolvla_base`
  - Selective layers: `13,11,9`
  - Output: `/home/huayiming/data/radarvla/experiment_results/ablation_selective_injection`
- NLOS evaluation:
  - Scene dir: `assets/nlos_object`
  - Init JSON: `dataset_sim/random_init_positions_checked.json`
  - Split: `val`
  - Metric: `success_rate` from `summary.json`

## Execution

1. Check GPU resources.
2. Start layer sensitivity on a free GPU.
3. Start training jobs on available free GPUs without touching unrelated running jobs.
4. After checkpoints exist, run NLOS smoke evaluation.
5. Run full NLOS ablation evaluation.
6. Summarize success rates and artifact locations.

## Revision Log

- 2026-05-15: Switched layer sensitivity model to `smolvla_libero` to match quick_start LIBERO policy.
