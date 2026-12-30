# Phase 1 Technical Audit of Original `kabillanta/rlai_adas` Codebase

This audit documents the verified methodological and implementation defects identified in the original repository scripts prior to building `adas_temporal/`.

## Critical Bugs Identified

1. **30 FPS vs. 5 FPS Temporal Label Drift (`phase1_data_engine.py` + `phase2_recall_benchmark.py` / `phase2.5_benchmark.py` / `yolo11_eval.py`)**
   - `phase1_data_engine.py` extracts consecutive raw 30 FPS frames `frame_id = 0..149` (covering `0.0 s – 5.0 s`).
   - `phase2_recall_benchmark.py`, `phase2.5_benchmark.py`, and `yolo11_eval.py` join `(vid_id, frame_id)` directly against `mot_labels.csv` (`frameIndex = 0..149`), which in BDD100K MOT is annotated at **5 FPS** (`0.0 s – 30.0 s`).
   - Consequently, ground-truth boxes and video frames align only at `t = 0` and diverge by `6x` in time (by shock onset `frame_id = 50`, a `1.67 s` video frame is graded against a `10.0 s` label). This directly explains the anomalous pre-shock recall collapse from `~0.40` down to `~0.12` before frame 50 in the original manuscript's Figures 2–5.
   - **Fix:** `adas_temporal/datasets.py` enforces verified 1:1 timestamp alignment (`load_kitti_tracking_sequences` at exact 10 FPS; `map_mot_index_to_video_frame` / `map_video_frame_to_mot_index` for BDD100K 30 FPS ↔ 5 FPS).

2. **Empty-Ground-Truth Recall Inflation (`phase2_recall_benchmark.py`, `phase2.5_benchmark.py`, `yolo11_eval.py`)**
   - All three scripts set `recall = 1.0` whenever `len(gt_boxes) == 0` (including frames or videos absent from `mot_labels.csv`).
   - **Fix:** `adas_temporal/matching.py` strictly returns `recall = np.nan` when `n_gt == 0` and `precision = np.nan`, `mean_conf = np.nan` when `n_pred == 0`.

3. **Asymmetric Detector Evaluation & Unreset Tracker State (`phase2_benchmark.py`, `phase2.5_benchmark.py` vs. `yolo11_eval.py`)**
   - YOLOv8n (`phase2.5_benchmark.py`) called `model.track(img_path, persist=True)` without resetting tracker state across videos or weather conditions, while YOLO26n (`yolo11_eval.py`) called stateless `model(img)`.
   - `phase2_benchmark.py` averaged confidence across *all* COCO classes rather than vehicle classes and coerced empty detections to `0.0`.
   - **Fix:** `adas_temporal/detectors.py` enforces symmetric, strictly stateless `model.predict()` inference across YOLOv8n, YOLO26n, and RT-DETR-L on identical vehicle classes with explicit empty-output tracking.

4. **Missing Disturbance Release & Missing Paired Clean Counterfactual (`phase1_data_engine.py`, `phase3_recall_analysis.py`)**
   - `get_exponential_intensity` implements a **quadratic** ramp (`((t - t_start)/(t_peak - t_start))^2`, not exponential) and clamps `S(t) = 1.0` permanently after `t_peak`, making post-disturbance recovery impossible to observe.
   - No clean counterfactual inference was run for `t >= T_START`.
   - **Fix:** `adas_temporal/perturbations.py` implements a deterministic 5-stage lifecycle (baseline, onset, sustained peak, release, restoration) plus static, instantaneous, and persistent ablations, always paired against clean inference on identical frames.

5. **Unsorted Class-Agnostic Matching & Unseeded Per-Frame Stochastic Corruptions**
   - Original IoU matching iterated in arbitrary GT order rather than confidence-sorted COCO/VOC order, and `Albumentations` random augmentations were freshly resampled unseeded per frame (with `RandomRain` parameters largely invariant to `intensity`).
   - **Fix:** Confidence-sorted one-to-one IoU matching supporting both vehicle-grouped and class-strict modes (`matching.py`), and fully parameterized, seeded, temporally coherent OpenCV/NumPy corruptions with bit-exact zero-severity identity (`perturbations.py`).

6. **Frame-Count Accounting**
   - Original `60,000` frames represented `100 videos x 150 raw frames x 4 corruptions` (15,000 unique raw frames repeated 4 times), not 60,000 unique human-annotated frames.
   - **Fix:** Every dataset manifest explicitly separates unique annotated frames, corrupted frame evaluations, and total detector forward passes.
