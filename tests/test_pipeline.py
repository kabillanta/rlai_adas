"""Comprehensive unit tests for the audited ADAS temporal robustness pipeline."""

from __future__ import annotations

import math
import numpy as np
import pytest

from adas_temporal.datasets import (
    GroundTruthBox,
    map_mot_index_to_video_frame,
    map_video_frame_to_mot_index,
)
from adas_temporal.matching import PredictedBox, compute_iou_matrix, match_detections
from adas_temporal.metrics import (
    compute_confidence_recall_divergence,
    compute_detection_ece,
    compute_failure_duration_s,
    compute_integrated_detection_deficit,
    compute_paired_degradation,
    compute_recovery_latency,
    compute_spearman_conf_recall,
)
from adas_temporal.perturbations import (
    TemporalSchedule,
    apply_perturbation,
    measure_image_diagnostics,
)
from adas_temporal.stats import paired_model_comparison, video_level_bootstrap_ci


# ---------------------------------------------------------------------------
# 1. Matching & Empty-GT Handling Tests
# ---------------------------------------------------------------------------
def test_matching_perfect_and_missed():
    gt = [GroundTruthBox(10, 10, 110, 110, "car", "Car")]
    pred = [PredictedBox(10, 10, 110, 110, 0.9, "car", 2)]
    res = match_detections(pred, gt, iou_threshold=0.50, conf_threshold=0.25)
    assert res.tp == 1 and res.fp == 0 and res.fn == 0
    assert res.recall == pytest.approx(1.0)
    assert res.precision == pytest.approx(1.0)
    assert res.mean_conf_tp == pytest.approx(0.9)
    assert math.isnan(res.mean_conf_fp)

    res_empty_pred = match_detections([], gt, iou_threshold=0.50, conf_threshold=0.25)
    assert res_empty_pred.tp == 0 and res_empty_pred.fn == 1
    assert res_empty_pred.recall == pytest.approx(0.0)
    assert math.isnan(res_empty_pred.precision)
    assert math.isnan(res_empty_pred.mean_conf_all)


def test_matching_duplicate_predictions_and_confidence_sorting():
    gt = [GroundTruthBox(0, 0, 100, 100, "car", "Car")]
    preds = [
        PredictedBox(0, 0, 100, 100, 0.55, "car", 2),
        PredictedBox(0, 0, 100, 100, 0.92, "car", 2),
    ]
    res = match_detections(preds, gt, iou_threshold=0.50, conf_threshold=0.25)
    assert res.tp == 1 and res.fp == 1
    assert res.recall == pytest.approx(1.0)
    assert res.precision == pytest.approx(0.5)
    # Higher confidence box must win the match
    assert res.tp_confs == (0.92,)
    assert res.fp_confs == (0.55,)


def test_matching_empty_gt_is_nan_never_one():
    preds = [PredictedBox(0, 0, 50, 50, 0.80, "car", 2)]
    res = match_detections(preds, [], iou_threshold=0.50, conf_threshold=0.25)
    assert res.n_gt == 0 and res.fp == 1
    assert math.isnan(res.recall), "Empty GT frame must return NaN recall, never 1.0"
    assert res.precision == pytest.approx(0.0)


def test_matching_class_aware_vs_grouped_and_iou_boundary():
    gt = [GroundTruthBox(0, 0, 100, 100, "truck", "Truck")]
    pred_wrong_cls = [PredictedBox(0, 0, 100, 100, 0.85, "car", 2)]

    strict = match_detections(pred_wrong_cls, gt, iou_threshold=0.50, class_aware=True)
    grouped = match_detections(pred_wrong_cls, gt, iou_threshold=0.50, class_aware=False)
    assert strict.tp == 0 and strict.fp == 1
    assert grouped.tp == 1 and grouped.fp == 0

    # IoU just below 0.50 -> 0 TP
    pred_low_iou = [PredictedBox(35, 0, 135, 100, 0.9, "truck", 7)]
    iou = compute_iou_matrix(pred_low_iou, gt)[0, 0]
    assert iou < 0.50
    res_low = match_detections(pred_low_iou, gt, iou_threshold=0.50, class_aware=True)
    assert res_low.tp == 0


# ---------------------------------------------------------------------------
# 2. BDD100K 30 FPS <-> 5 FPS Alignment Tests
# ---------------------------------------------------------------------------
def test_bdd100k_fps_alignment():
    assert map_mot_index_to_video_frame(0, video_fps=30.0, mot_fps=5.0) == 0
    assert map_mot_index_to_video_frame(1, video_fps=30.0, mot_fps=5.0) == 6
    assert map_mot_index_to_video_frame(50, video_fps=30.0, mot_fps=5.0) == 300
    assert map_video_frame_to_mot_index(300, video_fps=30.0, mot_fps=5.0) == 50
    assert map_video_frame_to_mot_index(301, video_fps=30.0, mot_fps=5.0) is None


# ---------------------------------------------------------------------------
# 3. 5-Stage Perturbation Engine Tests
# ---------------------------------------------------------------------------
def test_temporal_schedule_five_stages():
    sched = TemporalSchedule(t0=20, t1=30, t2=60, t3=70, amplitude=0.8, p_onset=2.0, q_release=2.0)
    assert sched.intensity(0) == 0.0 and sched.stage_label(0) == "baseline"
    assert sched.intensity(19) == 0.0
    assert sched.intensity(25) == pytest.approx(0.8 * 0.25) and sched.stage_label(25) == "onset"
    assert sched.intensity(30) == pytest.approx(0.8) and sched.stage_label(30) == "sustained"
    assert sched.intensity(59) == pytest.approx(0.8)
    assert sched.intensity(65) == pytest.approx(0.8 * 0.25) and sched.stage_label(65) == "release"
    assert sched.intensity(70) == 0.0 and sched.stage_label(70) == "restored"
    assert sched.intensity(99) == 0.0

    # Zero-division safety for instantaneous and persistent schedules
    inst = TemporalSchedule(t0=20, t1=20, t2=60, t3=60, amplitude=1.0, mode="instantaneous")
    assert inst.intensity(19) == 0.0 and inst.intensity(20) == 1.0 and inst.intensity(60) == 0.0

    pers = TemporalSchedule(t0=20, t1=30, t2=60, t3=70, amplitude=1.0, mode="persistent")
    assert pers.intensity(99) == 1.0


@pytest.mark.parametrize("condition", ["glare", "fog", "blur", "rain"])
def test_perturbation_zero_identity_and_determinism(condition):
    rng = np.random.default_rng(123)
    img = rng.integers(20, 200, size=(120, 240, 3), dtype=np.uint8)

    # Bit-exact identity at severity = 0
    clean_out = apply_perturbation(img, condition, severity=0.0, frame_idx=10, seq_id="0001")
    assert np.array_equal(clean_out, img), f"{condition} modified clean image at severity=0!"

    # Deterministic repeatability
    out1 = apply_perturbation(img, condition, severity=0.75, frame_idx=35, seq_id="0001", base_seed=2026)
    out2 = apply_perturbation(img, condition, severity=0.75, frame_idx=35, seq_id="0001", base_seed=2026)
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, img)

    diag = measure_image_diagnostics(out1)
    assert 0.0 <= diag["pct_saturated"] <= 100.0
    assert diag["rms_contrast"] >= 0.0


# ---------------------------------------------------------------------------
# 4. Recovery Latency, IDD, ECE & Confidence-Recall Divergence Tests
# ---------------------------------------------------------------------------
def test_recovery_latency_sustained_and_censored():
    r_clean = np.full(100, 0.80)
    # Transient drop during 25..64, brief 1-frame flicker at 65, sustained recovery starting at 68
    r_corrupt = np.full(100, 0.80)
    r_corrupt[25:68] = 0.20
    r_corrupt[65] = 0.75  # 1-frame spike must NOT count for sustain_k=3

    out = compute_recovery_latency(
        r_clean, r_corrupt, t_onset=20, t_reference=60, dt_s=0.1, tau=0.80, sustain_k=3, t_disturb_end=70
    )
    assert out.degraded and out.recovered and not out.censored
    assert out.latency_frames == 8
    assert out.latency_s == pytest.approx(0.8)

    # Persistent failure -> strictly right-censored, never inf
    r_pers = np.full(100, 0.80)
    r_pers[25:] = 0.10
    out_c = compute_recovery_latency(
        r_clean, r_pers, t_onset=20, t_reference=60, dt_s=0.1, tau=0.80, sustain_k=3
    )
    assert out_c.degraded and not out_c.recovered and out_c.censored
    assert out_c.latency_s is None
    assert out_c.observed_window_s == pytest.approx(4.0)

    # No degradation -> degraded=False (no bogus 0-frame recovery)
    out_no_drop = compute_recovery_latency(
        r_clean, r_clean.copy(), t_onset=20, t_reference=60, dt_s=0.1, tau=0.80, sustain_k=3
    )
    assert not out_no_drop.degraded and out_no_drop.latency_frames is None


def test_idd_failure_duration_and_confidence_divergence():
    r_clean = np.array([0.80, 0.80, 0.80, 0.80, 0.80])
    r_corrupt = np.array([0.80, 0.30, 0.30, 0.80, 0.80])
    idd, signed = compute_integrated_detection_deficit(r_clean, r_corrupt, dt_s=0.1)
    assert idd == pytest.approx(0.10)  # 2 frames * 0.50 * 0.1s
    assert signed == pytest.approx(0.20)
    assert compute_failure_duration_s(r_clean, r_corrupt, dt_s=0.1, tau=0.80) == pytest.approx(0.2)

    deg = compute_paired_degradation(r_clean, r_corrupt)
    assert deg["relative_drop_pct"][1] == pytest.approx(62.5)

    # Selection-bias Confidence-Recall Divergence scenario: recall drops 0.80->0.20, conf stays 0.85->0.88
    c_clean = np.array([0.85, 0.85, 0.85, 0.85])
    c_corrupt = np.array([0.88, 0.88, np.nan, 0.85])
    rc = np.array([0.80, 0.80, 0.80, 0.80])
    rk = np.array([0.20, 0.20, 0.00, 0.80])
    n_pred = np.array([2, 2, 0, 8])

    div = compute_confidence_recall_divergence(c_clean, c_corrupt, rc, rk, n_pred, alpha_conf=0.90, beta_recall=0.50)
    assert div["empty_pred_rate"] == pytest.approx(0.25)
    assert div["p_div_nonempty"] == pytest.approx(2 / 3)
    assert div["missed_warning_rate"] == pytest.approx(1.0)

    # ECE check: 100% confident predictions that are 50% correct -> ECE = 0.5
    ece_res = compute_detection_ece([0.95, 0.95], [True, False], n_bins=10)
    assert ece_res["ece"] == pytest.approx(0.45)

    rho, pval, n = compute_spearman_conf_recall(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.2, 0.4, 0.6, 0.8]))
    assert rho == pytest.approx(1.0) and n == 4


# ---------------------------------------------------------------------------
# 5. Statistical Validation Tests
# ---------------------------------------------------------------------------
def test_bootstrap_and_tost_equivalence():
    vals = [0.20, 0.22, 0.24, 0.21, 0.23, 0.25, 0.19, 0.22, 0.21, 0.23]
    ci = video_level_bootstrap_ci(vals, n_boot=2000, seed=42)
    assert ci["ci_lo"] < ci["mean"] < ci["ci_hi"]

    a = np.array([0.40, 0.42, 0.39, 0.41, 0.43, 0.38, 0.40, 0.41, 0.39, 0.42])
    b = a - 0.005  # 0.5 percentage point difference -> equivalent within ±5 pp
    cmp_eq = paired_model_comparison(a, b, equivalence_margin=0.05, n_boot=2000, seed=42)
    assert cmp_eq["equivalent_at_margin"] is True

    c = a - 0.15  # 15 percentage point difference -> NOT equivalent within ±5 pp
    cmp_neq = paired_model_comparison(a, c, equivalence_margin=0.05, n_boot=2000, seed=42)
    assert cmp_neq["equivalent_at_margin"] is False


# ---------------------------------------------------------------------------
# 6. Turnkey Local RTX 4060 BDD100K Runner Integration Test (Mock Detector)
# ---------------------------------------------------------------------------
def test_rtx4060_bdd100k_runner_end_to_end(tmp_path, monkeypatch):
    import cv2
    import pandas as pd
    from adas_temporal import rtx4060_bdd100k as rtx_mod
    from adas_temporal.detectors import DetectionOutput

    # Create a synthetic 30 FPS 1-second video (30 frames -> 5 MOT frames at 5 FPS)
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    vid_path = vid_dir / "demo001.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for i in range(30):
        frame = np.full((120, 160, 3), 80 + i, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    # Create 5 FPS MOT CSV with aligned boxes at mot_idx 0..4
    mot_csv = tmp_path / "mot_labels.csv"
    pd.DataFrame([
        {"videoName": "demo001", "frameIndex": m, "category": "car",
         "box2d.x1": 20, "box2d.y1": 20, "box2d.x2": 80, "box2d.y2": 80}
        for m in range(5)
    ]).to_csv(mot_csv, index=False)

    class _DummyDet:
        def __init__(self, model_key, device="cpu"):
            self.model_key = model_key
        def predict(self, img_rgb):
            return DetectionOutput(
                predictions=(PredictedBox(20, 20, 80, 80, 0.88, "car", 2),),
                preprocess_ms=0.5, inference_ms=2.0, postprocess_ms=0.2, end_to_end_ms=2.7,
            )

    monkeypatch.setattr(rtx_mod, "StatelessVehicleDetector", _DummyDet)
    out_dir = tmp_path / "out"
    rtx_mod.run_bdd100k_rtx_benchmark(
        video_dir=vid_dir,
        mot_labels_csv=mot_csv,
        output_dir=out_dir,
        models=("yolov8n",),
        conditions=("glare",),
        severities=(1.0,),
        max_videos=1,
        mot_window_length=5,
        device="cpu",
    )
    assert (out_dir / "manifest.json").exists()
    df_out = pd.read_csv(out_dir / "bdd100k_frames_yolov8n.csv")
    assert len(df_out) == 10  # 5 clean + 5 transient glare
    assert (df_out["recall"] == 1.0).all()
    assert (out_dir / "alignment_checks" / "demo001_mot000.jpg").exists()

