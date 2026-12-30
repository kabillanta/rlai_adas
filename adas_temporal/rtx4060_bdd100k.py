"""Turnkey local RTX 4060 BDD100K MOT runner with strict 30 FPS <-> 5 FPS timestamp alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json
import cv2
import numpy as np
import pandas as pd
import torch

from .datasets import (
    GroundTruthBox,
    load_bdd100k_mot_labels,
    map_mot_index_to_video_frame,
)
from .detectors import StatelessVehicleDetector
from .matching import match_detections
from .perturbations import ConditionName, TemporalSchedule, apply_perturbation, measure_image_diagnostics


def run_bdd100k_rtx_benchmark(
    video_dir: str | Path,
    mot_labels_csv: str | Path,
    output_dir: str | Path,
    models: Sequence[str] = ("yolov8n", "yolo26n", "rtdetr_l"),
    conditions: Sequence[ConditionName] = ("glare", "fog", "blur", "rain"),
    severities: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    max_videos: int = 100,
    mot_window_length: int = 150,
    video_fps: float = 30.0,
    mot_fps: float = 5.0,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    device: Optional[str] = None,
    seed: int = 2026,
    save_alignment_checks: int = 5,
) -> Path:
    """Execute the audited paired 5-stage benchmark on local BDD100K videos + 5 FPS MOT labels.

    Key fix over original scripts: iterates over 5 FPS MOT frameIndex (0..mot_window_length-1)
    and seeks the exact aligned 30 FPS raw video frame `round(mot_idx * video_fps / mot_fps)`.
    """
    vid_root = Path(video_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    align_dir = out_root / "alignment_checks"
    align_dir.mkdir(exist_ok=True)

    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    gt_index = load_bdd100k_mot_labels(mot_labels_csv)
    gt_videos = sorted({vid for (vid, _) in gt_index.keys()})

    # Find local video files that actually exist in BOTH video_dir and mot_labels.csv
    available_videos: List[tuple[str, Path]] = []
    for vid in gt_videos:
        for ext in (".mov", ".mp4"):
            cand = vid_root / f"{vid}{ext}"
            if cand.exists():
                available_videos.append((vid, cand))
                break
        if len(available_videos) >= max_videos:
            break

    if not available_videos:
        raise FileNotFoundError(
            f"No overlapping BDD100K videos found between {vid_root} and {mot_labels_csv}."
        )

    # 5-stage schedule at 5 FPS (150 frames = 30.0 s):
    # baseline 0..29 (6s), onset 30..34 (1s), hold 35..64 (6s), release 65..69 (1s), restored 70..149 (16s)
    manifest = {
        "n_videos": len(available_videos),
        "mot_window_length": mot_window_length,
        "video_fps": video_fps,
        "mot_fps": mot_fps,
        "device": dev,
        "models": list(models),
        "conditions": list(conditions),
        "severities": list(severities),
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "seed": seed,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    for model_key in models:
        det = StatelessVehicleDetector(model_key=model_key, device=dev)
        frame_rows = []
        det_rows = []

        for v_idx, (vid_id, vid_path) in enumerate(available_videos):
            cap = cv2.VideoCapture(str(vid_path))
            actual_fps = cap.get(cv2.CAP_PROP_FPS) or video_fps
            frames_rgb: Dict[int, np.ndarray] = {}

            for mot_idx in range(mot_window_length):
                raw_frame_idx = map_mot_index_to_video_frame(mot_idx, video_fps=actual_fps, mot_fps=mot_fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, raw_frame_idx)
                ok, bgr = cap.read()
                if not ok:
                    break
                frames_rgb[mot_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cap.release()

            # 1. Clean control stream
            for mot_idx, img_rgb in frames_rgb.items():
                gts = gt_index.get((vid_id, mot_idx), [])
                out = det.predict(img_rgb)
                m = match_detections(out.predictions, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold)
                frame_rows.append({
                    "model": model_key, "video_id": vid_id, "condition": "clean",
                    "severity_amp": 0.0, "mode": "clean", "seq_step": mot_idx,
                    "timestamp_s": mot_idx / mot_fps, "intensity": 0.0, "stage": "clean",
                    "n_gt": m.n_gt, "n_pred": m.n_pred, "tp": m.tp, "fp": m.fp, "fn": m.fn,
                    "recall": m.recall, "precision": m.precision,
                    "mean_conf_all": m.mean_conf_all, "mean_conf_tp": m.mean_conf_tp, "mean_conf_fp": m.mean_conf_fp,
                    "inference_ms": out.inference_ms, "end_to_end_ms": out.end_to_end_ms,
                })
                for p, ok_tp in zip(
                    sorted([x for x in out.predictions if x.confidence >= conf_threshold], key=lambda x: x.confidence, reverse=True),
                    m.pred_is_tp,
                ):
                    det_rows.append({
                        "model": model_key, "video_id": vid_id, "condition": "clean",
                        "severity_amp": 0.0, "seq_step": mot_idx, "stage": "clean",
                        "confidence": p.confidence, "is_tp": int(ok_tp),
                    })

                if v_idx < save_alignment_checks and model_key == models[0] and mot_idx in (0, 30, 60, 120):
                    vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                    for g in gts:
                        cv2.rectangle(vis, (int(g.x1), int(g.y1)), (int(g.x2), int(g.y2)), (0, 220, 0), 2)
                    for p in out.predictions:
                        if p.confidence >= conf_threshold:
                            cv2.rectangle(vis, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (0, 0, 230), 2)
                    cv2.imwrite(str(align_dir / f"{vid_id}_mot{mot_idx:03d}.jpg"), vis)

            # 2. Corrupted 5-stage streams
            for cond in conditions:
                for amp in severities:
                    sched = TemporalSchedule(t0=30, t1=35, t2=65, t3=70, amplitude=amp, mode="transient")
                    for mot_idx, img_rgb in frames_rgb.items():
                        s = sched.intensity(mot_idx)
                        if s <= 0.0 and amp < 1.0:
                            continue  # Full baseline/restoration verified at amp=1.0; reuse paired clean for lower amps
                        corrupt = apply_perturbation(img_rgb, cond, s, frame_idx=mot_idx, seq_id=vid_id, base_seed=seed)
                        gts = gt_index.get((vid_id, mot_idx), [])
                        out = det.predict(corrupt)
                        m = match_detections(out.predictions, gts, iou_threshold=iou_threshold, conf_threshold=conf_threshold)
                        diag = measure_image_diagnostics(corrupt) if mot_idx == 45 else {}
                        frame_rows.append({
                            "model": model_key, "video_id": vid_id, "condition": cond,
                            "severity_amp": amp, "mode": "transient", "seq_step": mot_idx,
                            "timestamp_s": mot_idx / mot_fps, "intensity": s, "stage": sched.stage_label(mot_idx),
                            "n_gt": m.n_gt, "n_pred": m.n_pred, "tp": m.tp, "fp": m.fp, "fn": m.fn,
                            "recall": m.recall, "precision": m.precision,
                            "mean_conf_all": m.mean_conf_all, "mean_conf_tp": m.mean_conf_tp, "mean_conf_fp": m.mean_conf_fp,
                            "inference_ms": out.inference_ms, "end_to_end_ms": out.end_to_end_ms,
                            "pct_saturated": diag.get("pct_saturated", np.nan),
                        })
                        for p, ok_tp in zip(
                            sorted([x for x in out.predictions if x.confidence >= conf_threshold], key=lambda x: x.confidence, reverse=True),
                            m.pred_is_tp,
                        ):
                            det_rows.append({
                                "model": model_key, "video_id": vid_id, "condition": cond,
                                "severity_amp": amp, "seq_step": mot_idx, "stage": sched.stage_label(mot_idx),
                                "confidence": p.confidence, "is_tp": int(ok_tp),
                            })

        pd.DataFrame(frame_rows).to_csv(out_root / f"bdd100k_frames_{model_key}.csv", index=False)
        pd.DataFrame(det_rows).to_csv(out_root / f"bdd100k_detections_{model_key}.csv", index=False)

    return out_root
