# Huayiming Lab Codex Runbook

Remote root:

```bash
cd /home/huayiming/Workspace/lab_codex
```

Prepared sources:

- `lerobot/`: copied from `wangning:/home/wangning/PublicWorkspace/wangning/lerobot`
- `Radar_VLA_Simulation/`: copied from `wangning:/home/wangning/PublicWorkspace/wangning/Radar_VLA_Simulation`
- `radar-vla/`: local experiment scripts for layer sensitivity, full injection, selective injection, and radar-as-camera baselines

Prepared data/output root:

```bash
/home/huayiming/data/radarvla
```

Prepared independent environment:

```bash
conda activate hym_lab_codex_wn_lerobot
```

This environment was built from `wangning`'s `wn_lerobot` package set and installs `lerobot` editable from `/home/huayiming/Workspace/lab_codex/lerobot`.

Key links:

- `lerobot/fine_tune_dataset -> /home/huayiming/data/radarvla/fine_tune_dataset`
- `lerobot/fine_tune_model -> /home/huayiming/data/radarvla/fine_tune_model`
- `Radar_VLA_Simulation/dataset_sim -> /storage/data/metaiot_data/wangning/radarvla/simulation/dataset_sim`
- `Radar_VLA_Simulation/eval -> /home/huayiming/data/radarvla/eval`

Run order:

1. `bash runbooks/run_01_layer_sensitivity_libero.sh`
2. `bash runbooks/run_02_train_radar_as_camera_native.sh`
3. `bash runbooks/run_03_train_full_selective_injection.sh`
4. `bash runbooks/run_04_eval_nlos_ablation.sh smoke`
5. `bash runbooks/run_04_eval_nlos_ablation.sh all`

Use tmux before long runs.
