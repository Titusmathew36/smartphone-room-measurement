# How accurate is 3D measurement from an ordinary phone video?

Code and results for the paper *"How Accurate Is 3D Measurement from an Ordinary Phone Video? Camera-Only Versus Phone-Tracked Feed-Forward Reconstruction"* (Titus Mathew, Christ University, MCA412-2 Research Methodology, 2026).

## What it does
Runs the pretrained MapAnything model (zero-shot) on short clips from ARKitScenes iPad videos under four inputs:
- **A** images only
- **B** images + lens intrinsics
- **C** images + intrinsics + ARKit camera poses
- **D** A aligned to the ARKit poses afterwards

Each output is checked against the iPad's LiDAR depth (AbsRel, delta<1.25, depth scale) and the laser-scan ceiling height.

## Files
- `code/study_cells.py`: the full study, in six cells (setup, room list, functions, rotation self-check, run, results). Run it on a Kaggle GPU notebook (T4) with internet on.
- `results/depth_per_room.csv`: depth error per room (13 rooms).
- `results/height_per_room.csv`: ceiling-height error and model length error per room.
- `results/summary_from_kaggle.txt`: summary tables and statistical tests, as printed by the notebook.

## Setup used
Kaggle, NVIDIA Tesla T4, Python 3.13, PyTorch 2.11.0 (CUDA 13.0), MapAnything commit 3d10cf7, ARKitScenes commit 474aaa8. Seeds: 1 (room sampling), 100-102 (repeats).

## Main result
Median depth AbsRel: 0.293 (A), 0.316 (B), 0.137 (C). Tracking reduced the error in all 13 rooms (Wilcoxon p = 0.0002).

## Data licence
ARKitScenes is Apple's dataset, under its own licence (non-commercial use). It is downloaded by the code, not included here.

## AI use
Claude (Anthropic) helped write and debug this code. See the paper's AI-use disclosure.
