# Lab Codex Radar VLA Metrics

Run date: 2026-05-15

Workspace: `/home/huayiming/Workspace/lab_codex`

Data root: `/home/huayiming/data/radarvla`

Evaluation: NLOS `assets/nlos_object`, `dataset_sim/random_init_positions_checked.json`, split `val`, 136 episodes per model, no videos.

| Model | Checkpoint | Success |
| --- | --- | ---: |
| Radar replaces/as camera | `/home/huayiming/data/radarvla/fine_tune_model/ablation_radar_as_camera/checkpoints/040000/pretrained_model` | 70/136 = 0.515 |
| Full-layer injection fixed | `/home/huayiming/data/radarvla/experiment_results/ablation_full_injection_fixed/final/radar_checkpoint.pt` | 103/136 = 0.757 |
| Selective injection fixed (Ours) | `/home/huayiming/data/radarvla/experiment_results/ablation_selective_injection_fixed/final/radar_checkpoint.pt` | 78/136 = 0.574 |

The earlier `0/136` full/selective injection results are invalid. Root cause: the first injection training script kept the 6-DOF base SmolVLA config, so the gripper dimension was silently excluded from the loss, and it bypassed LeRobot normalization while evaluation used normalized pre/postprocessors. The fixed runs patch state/action to 7-DOF before training and use the LeRobot preprocessor with the same rename map used at inference.

Layer sensitivity outputs are under `/home/huayiming/data/radarvla/experiment_results/layer_sensitivity_libero`. Representation/cosine ranked redundant cross-attn layers as `3,13,7,15,9,11,5,1`; skip-block least-critical layers were `[7,9,11]`. The Ours run kept the predefined selective layers `[13,11,9]` for comparability with the planned ablation.
