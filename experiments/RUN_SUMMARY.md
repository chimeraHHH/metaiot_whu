# Lab Codex Radar VLA Run Summary

All work used the independent `huayiming` workspace `/home/huayiming/Workspace/lab_codex`; no old `huayiming` project directories were reused. Source trees and data links were copied or linked from `wangning` material as allowed by the task.

Completed:

- Reproduced `wangning`'s `lerobot` build in conda env `hym_lab_codex_wn_lerobot`.
- Verified editable `lerobot` import resolves to `/home/huayiming/Workspace/lab_codex/lerobot/src/lerobot`.
- Ran SmolVLA layer sensitivity on LIBERO.
- Trained radar-as-camera baseline for 40K steps.
- Trained full-layer radar injection for 40K steps, then invalidated it after finding the 6-DOF/action-normalization bug.
- Trained selective injection (Ours, layers `[13,11,9]`) for 40K steps, then invalidated it for the same reason.
- Fixed injection training to patch 7-DOF state/action before loss computation and use the LeRobot preprocessor/normalizer.
- Retrained fixed full-layer and fixed selective injection for 40K steps each.
- Fixed NLOS MuJoCo XML absolute asset paths in the lab copy from `/home/metaiot/Workspace/wangning/Radar_VLA_Simulation` to `/home/huayiming/Workspace/lab_codex/Radar_VLA_Simulation`.
- Ran smoke evaluation and full NLOS val evaluation.

Final NLOS val success rates after the fix:

- Radar replaces/as camera: 70/136 = 0.515
- Full-layer injection fixed: 103/136 = 0.757
- Selective injection fixed (Ours): 78/136 = 0.574

Key logs:

- `/home/huayiming/Workspace/lab_codex/logs/run_01_layer_sensitivity_libero.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_02_train_radar_as_camera_native.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_03_full_injection.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_03_selective_injection.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_03_full_injection_fixed.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_03_selective_injection_fixed.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_04_eval_partial.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_04_eval_selective.tmux.log`
- `/home/huayiming/Workspace/lab_codex/logs/run_05_eval_fixed_full.tmux.log`
