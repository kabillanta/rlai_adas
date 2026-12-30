# ADAS Temporal Robustness & Confidence Reliability Benchmark (`rlai_adas`)

Reproducible framework for evaluating **paired clean-vs-corrupted vehicle detection degradation, 5-stage temporal restoration, and confidence calibration/divergence** across vision-based automotive perception architectures (`YOLOv8n`, `YOLO26n`, and `RT-DETR-L`).

## Key Fixes Over v1 Scripts
See [`AUDIT_REPORT.md`](AUDIT_REPORT.md) for the complete technical audit. In brief:
- **Timestamp-verified alignment:** Replaces raw 30 FPS-to-5 FPS MOT index joins with verified 1:1 10 FPS KITTI Tracking loading and explicit `map_mot_index_to_video_frame` alignment for BDD100K MOT.
- **Explicit empty-GT handling:** Empty ground-truth frames return `NaN` recall rather than `1.0`.
- **Symmetric stateless inference:** All architectures run identical single-frame `model.predict()` evaluation at `imgsz=640` with warm-up and latency breakdown.
- **5-Stage deterministic perturbation engine:** Baseline, onset, sustained hold, release, and clean restoration across glare, fog, motion blur, and rain at 4 severity amplitudes (`A ∈ {0.25, 0.50, 0.75, 1.00}`), plus persistent, gradual, and instantaneous transition ablations.
- **Statistical & calibration rigor:** Video-level paired bootstrap 95% CIs (`n = 10,000`), paired Wilcoxon & TOST equivalence testing (`±5 pp`), Integrated Detection Deficit (IDD), right-censored sustained recovery latency, detection-level ECE, and selection-bias decomposition of Confidence–Recall Divergence.

## Quick Start

### 1. Run Unit Tests
```bash
pytest -v tests/test_pipeline.py
```

### 2. Run KITTI Tracking Multi-Detector Benchmark
```bash
python scripts/run_kitti_benchmark.py --model yolov8n --stride 1
python scripts/run_kitti_benchmark.py --model yolo26n --stride 1
python scripts/run_kitti_benchmark.py --model rtdetr_l --stride 5 --no-ablations
```

### 3. Compute Statistics, Calibration & Vector Figures
```bash
python scripts/run_analysis_and_figures.py --results-dir results/kitti_v2 --out-dir paper/figures
```

### 4. Local RTX 4060 BDD100K Reproduction
See [`RTX4060_BDD100K_GUIDE.md`](RTX4060_BDD100K_GUIDE.md) and `scripts/run_rtx4060_bdd100k.py`.

### 5. Compile the IEEEtran Manuscript
```bash
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
