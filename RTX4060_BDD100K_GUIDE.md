# Turnkey Local RTX 4060 BDD100K Reproduction Guide

This guide explains how to reproduce the exact audited 5-stage paired benchmark on your local Windows RTX 4060 machine using your existing BDD100K videos and `mot_labels.csv`.

## 1. Environment Setup (Windows PowerShell)

```powershell
git checkout fix/rigorous-temporal-benchmark
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics opencv-python-headless pandas numpy scipy matplotlib pytest
```

## 2. Verify Unit Tests First

```powershell
pytest -v tests/test_pipeline.py
```

All tests—including the 30 FPS ↔ 5 FPS alignment check and empty-GT `NaN` recall check—must pass before running GPU inference.

## 3. Run the Audited 100-Video Paired BDD100K Benchmark

```powershell
python scripts/run_rtx4060_bdd100k.py `
  --video-dir ".\bdd100k_videos_train_00\bdd100k\videos\train" `
  --mot-csv "D:\College\JU\PCL\2026\mot_labels.csv" `
  --out-dir "results\bdd100k_rtx4060" `
  --models yolov8n yolo26n rtdetr_l `
  --max-videos 100 `
  --mot-frames 150 `
  --device cuda:0
```

### What this script fixes automatically
- Seeks exact 30 FPS video frames corresponding to each 5 FPS `mot_labels.csv` index (`raw_frame = round(mot_idx * video_fps / 5.0)`), eliminating the 6x temporal drift.
- Saves visual GT-vs-prediction verification images in `results\bdd100k_rtx4060\alignment_checks\` so you can confirm green GT boxes surround vehicles at `mot=0, 30, 60, 120`.
- Runs symmetric stateless `model.predict()` inference across `yolov8n`, `yolo26n`, and `rtdetr_l` with GPU warm-up and `torch.cuda.synchronize()` latency timing.
- Logs paired clean + 5-stage corrupted per-frame metrics and per-detection confidence/TP records for direct statistical & calibration analysis.

## 4. Run Statistical Analysis and Publication Figures

```powershell
python scripts/run_analysis_and_figures.py `
  --results-dir "results\bdd100k_rtx4060" `
  --out-dir "paper\figures_bdd100k" `
  --fps 5.0 --t0 30 --t1 35 --t2 65 --t3 70
```
