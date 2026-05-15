# metaiot_whu

Radar-VLA NLOS grasping experiment artifacts for the WHU `lab_codex` run on 2026-05-15.

This repository contains the publishable outputs from the independent `huayiming` workspace:

- SmolVLA layer-sensitivity analysis summary.
- NLOS Radar-VLA training and evaluation runbooks.
- Fixed full-layer and selective radar-injection experiment scripts.
- Aggregated metrics for the three ablation settings.
- LaTeX work report, compiled PDF, plotting script, figures, and summary data.

## Main Results

NLOS validation split: 136 episodes per model, four task types with 34 episodes each.

| Model | Success |
| --- | ---: |
| Radar-as-camera | 70/136 = 51.5% |
| Full-layer injection fixed | 103/136 = 75.7% |
| Selective injection fixed (Ours, layers `[13,11,9]`) | 78/136 = 57.4% |

The earlier `0/136` full/selective injection runs were invalidated. The fixed runs patch state/action to 7-DOF before training and use the LeRobot preprocessor/normalizer consistently with evaluation.

## Layout

```text
experiments/
  README.md
  RUN_SUMMARY.md
  metrics.md
  metrics.json
  train_radar_injection.py
  vla_grasp_server_ablation.py
  runbooks/

reports/radar_vla_work_report_20260515/
  Radar_VLA_NLOS_work_report.pdf
  Radar_VLA_NLOS_工作报告.pdf
  radar_vla_work_report.tex
  make_figures.py
  data/
  figures/
```

## Reproduction Notes

The repository intentionally does not include raw datasets, MuJoCo assets, model checkpoints, virtual environments, or copied upstream source trees. The runbooks record the server paths used during the experiment. A matching WHU environment with the referenced data and LeRobot/Radar-VLA source trees is required for full retraining or evaluation.

For the report figures, run:

```bash
cd reports/radar_vla_work_report_20260515
python make_figures.py
xelatex -interaction=nonstopmode -halt-on-error radar_vla_work_report.tex
xelatex -interaction=nonstopmode -halt-on-error radar_vla_work_report.tex
```

