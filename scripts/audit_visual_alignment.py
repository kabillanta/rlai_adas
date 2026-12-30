#!/usr/bin/env python3
"""Visual verification of KITTI 1:1 GT alignment and multi-severity perturbation grid (Milestone 1 / c6)."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adas_temporal.datasets import KITTI_DEFAULT_WINDOWS, load_kitti_tracking_sequences
from adas_temporal.detectors import StatelessVehicleDetector
from adas_temporal.matching import match_detections
from adas_temporal.perturbations import apply_perturbation, measure_image_diagnostics


def main() -> None:
    kitti_root = Path(__file__).resolve().parents[2] / "data" / "kitti"
    out_dir = Path(__file__).resolve().parents[1] / "results" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs = load_kitti_tracking_sequences(kitti_root, KITTI_DEFAULT_WINDOWS, window_length=100, fps=10.0)
    total_frames = sum(len(v) for v in seqs.values())
    total_boxes = sum(len(f.gt_boxes) for v in seqs.values() for f in v)
    empty_frames = sum(1 for v in seqs.values() for f in v if len(f.gt_boxes) == 0)
    print(f"Verified KITTI dataset: {len(seqs)} sequences, {total_frames} frames, {total_boxes} vehicle GT boxes, {empty_frames} empty-GT frames.")

    # 1. Visual alignment check with YOLOv8n across 4 diverse sequences at steps 0, 45, 90
    det = StatelessVehicleDetector("yolov8n", device="cpu", imgsz=640)
    sample_seqs = ["0000", "0001", "0009", "0020"]
    sample_steps = [0, 45, 90]

    fig, axes = plt.subplots(len(sample_seqs), len(sample_steps), figsize=(15, 7.5))
    for r, sid in enumerate(sample_seqs):
        for c, step in enumerate(sample_steps):
            fr = seqs[sid][step]
            bgr = cv2.imread(str(fr.image_path))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            out = det.predict(rgb)
            m = match_detections(out.predictions, fr.gt_boxes, iou_threshold=0.50, conf_threshold=0.25)

            vis = rgb.copy()
            for g in fr.gt_boxes:
                cv2.rectangle(vis, (int(g.x1), int(g.y1)), (int(g.x2), int(g.y2)), (0, 220, 0), 2)
            for p in out.predictions:
                if p.confidence >= 0.25:
                    cv2.rectangle(vis, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (230, 30, 30), 2)

            ax = axes[r, c]
            ax.imshow(vis)
            ax.set_title(f"Seq {sid} | t={step} ({fr.timestamp_s:.1f}s) | GT={m.n_gt} TP={m.tp} R={m.recall:.2f}", fontsize=8)
            ax.axis("off")

    fig.suptitle("Phase 1 Visual Alignment Audit: Green = KITTI Human GT, Red = YOLOv8n Predictions (10 FPS, 1:1 Aligned)", fontsize=11)
    plt.tight_layout()
    align_path = out_dir / "kitti_alignment_audit.png"
    fig.savefig(align_path, dpi=180)
    plt.close(fig)
    print(f"Saved visual alignment audit: {align_path}")

    # 2. Multi-severity visual perturbation grid on a single representative frame (Seq 0020, step 45)
    ref_frame = seqs["0020"][45]
    ref_rgb = cv2.cvtColor(cv2.imread(str(ref_frame.image_path)), cv2.COLOR_BGR2RGB)
    conditions = ["glare", "fog", "blur", "rain"]
    sevs = [0.0, 0.25, 0.50, 0.75, 1.00]

    fig2, axes2 = plt.subplots(len(conditions), len(sevs), figsize=(16, 6.2))
    for r, cond in enumerate(conditions):
        for c, s in enumerate(sevs):
            img_s = apply_perturbation(ref_rgb, cond, s, frame_idx=45, seq_id="0020")
            diag = measure_image_diagnostics(img_s)
            ax = axes2[r, c]
            ax.imshow(img_s)
            if r == 0:
                ax.set_title(f"Severity A = {s:.2f}", fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(cond.capitalize(), fontsize=9, fontweight="bold")
            ax.set_xlabel(f"sat={diag['pct_saturated']:.1f}% | ctr={diag['rms_contrast']:.0f}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])

    fig2.suptitle("5-Level Deterministic Perturbation Calibration on Identical Driving Frame (KITTI Seq 0020, t=4.5s)", fontsize=11)
    plt.tight_layout()
    grid_path = out_dir / "perturbation_severity_grid.png"
    fig2.savefig(grid_path, dpi=180)
    plt.close(fig2)
    print(f"Saved perturbation severity grid: {grid_path}")

    # 3. Real-frame latency check for yolo26n and rtdetr_l
    del det
    for mk in ("yolo26n", "rtdetr_l"):
        d = StatelessVehicleDetector(mk, device="cpu", imgsz=640, warmup_iters=2)
        ts = []
        for k in range(5):
            o = d.predict(ref_rgb)
            ts.append(o.end_to_end_ms)
        m = match_detections(o.predictions, ref_frame.gt_boxes, iou_threshold=0.50, conf_threshold=0.25)
        print(f"Real KITTI frame | {mk:10s} | mean_e2e={np.mean(ts):.1f}ms | GT={m.n_gt} TP={m.tp} FP={m.fp} R={m.recall:.2f} P={m.precision:.2f}")
        del d


if __name__ == "__main__":
    main()
