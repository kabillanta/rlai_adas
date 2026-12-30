#!/usr/bin/env python3
"""Run paired clean + 5-stage corrupted multi-detector experiments on KITTI Tracking (Milestone 2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import gzip
import json
import sys
import time
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adas_temporal.datasets import KITTI_DEFAULT_WINDOWS, load_kitti_tracking_sequences
from adas_temporal.detectors import StatelessVehicleDetector
from adas_temporal.matching import match_detections
from adas_temporal.perturbations import (
    ConditionName,
    TemporalSchedule,
    apply_perturbation,
    measure_image_diagnostics,
)


CONDITIONS: tuple[ConditionName, ...] = ("glare", "fog", "blur", "rain")


def run_single_model(
    model_key: str,
    kitti_root: Path,
    out_dir: Path,
    stride: int = 1,
    run_ablations: bool = True,
    device: str = "cpu",
    imgsz: int = 640,
    conf_primary: float = 0.25,
    iou_primary: float = 0.50,
    seed: int = 2026,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_csv = out_dir / f"kitti_frames_{model_key}.csv"
    det_csv = out_dir / f"kitti_detections_{model_key}.csv.gz"
    meta_json = out_dir / f"kitti_meta_{model_key}.json"

    t_start = time.perf_counter()
    seqs = load_kitti_tracking_sequences(kitti_root, KITTI_DEFAULT_WINDOWS, window_length=100, fps=10.0)
    det = StatelessVehicleDetector(model_key=model_key, device=device, imgsz=imgsz, min_conf_store=0.05)

    frame_rows = []
    det_rows = []

    def record_eval(
        vid_id: str,
        step: int,
        src_frame: int,
        ts: float,
        exp_group: str,
        condition: str,
        severity_amp: float,
        mode: str,
        intensity: float,
        stage: str,
        img_rgb: np.ndarray,
        gts,
        compute_diag: bool = False,
    ) -> None:
        out = det.predict(img_rgb)
        m_grp = match_detections(out.predictions, gts, iou_threshold=iou_primary, conf_threshold=conf_primary, class_aware=False)
        m_cls = match_detections(out.predictions, gts, iou_threshold=iou_primary, conf_threshold=conf_primary, class_aware=True)
        diag = measure_image_diagnostics(img_rgb) if compute_diag else {}

        frame_rows.append({
            "model": model_key,
            "video_id": vid_id,
            "seq_step": step,
            "source_frame_id": src_frame,
            "timestamp_s": round(ts, 3),
            "exp_group": exp_group,
            "condition": condition,
            "severity_amp": severity_amp,
            "mode": mode,
            "intensity": round(intensity, 5),
            "stage": stage,
            "n_gt": m_grp.n_gt,
            "n_pred": m_grp.n_pred,
            "tp": m_grp.tp,
            "fp": m_grp.fp,
            "fn": m_grp.fn,
            "recall": m_grp.recall,
            "precision": m_grp.precision,
            "recall_class_strict": m_cls.recall,
            "precision_class_strict": m_cls.precision,
            "mean_conf_all": m_grp.mean_conf_all,
            "mean_conf_tp": m_grp.mean_conf_tp,
            "mean_conf_fp": m_grp.mean_conf_fp,
            "tp_small": m_grp.size_stats["small"][0],
            "gt_small": m_grp.size_stats["small"][1],
            "tp_medium": m_grp.size_stats["medium"][0],
            "gt_medium": m_grp.size_stats["medium"][1],
            "tp_large": m_grp.size_stats["large"][0],
            "gt_large": m_grp.size_stats["large"][1],
            "tp_occ0": m_grp.occlusion_stats.get(0, (0, 0))[0],
            "gt_occ0": m_grp.occlusion_stats.get(0, (0, 0))[1],
            "tp_occ1": m_grp.occlusion_stats.get(1, (0, 0))[0],
            "gt_occ1": m_grp.occlusion_stats.get(1, (0, 0))[1],
            "tp_occ2": m_grp.occlusion_stats.get(2, (0, 0))[0],
            "gt_occ2": m_grp.occlusion_stats.get(2, (0, 0))[1],
            "preprocess_ms": round(out.preprocess_ms, 3),
            "inference_ms": round(out.inference_ms, 3),
            "postprocess_ms": round(out.postprocess_ms, 3),
            "end_to_end_ms": round(out.end_to_end_ms, 3),
            "pct_saturated": diag.get("pct_saturated", np.nan),
            "rms_contrast": diag.get("rms_contrast", np.nan),
            "laplacian_var": diag.get("laplacian_var", np.nan),
        })

        # Store ALL detections down to conf=0.05 for post-hoc threshold ablation & calibration ECE
        m_low = match_detections(out.predictions, gts, iou_threshold=iou_primary, conf_threshold=0.05, class_aware=False)
        sorted_preds = sorted([p for p in out.predictions if p.confidence >= 0.05], key=lambda x: x.confidence, reverse=True)
        for p, ok_tp in zip(sorted_preds, m_low.pred_is_tp):
            det_rows.append((
                model_key, vid_id, step, exp_group, condition, severity_amp, stage,
                round(p.confidence, 4), int(ok_tp), p.category,
            ))

    eval_steps = list(range(0, 100, stride))
    print(f"[{model_key}] Starting benchmark on {len(seqs)} sequences, stride={stride} ({len(eval_steps)} steps/seq), ablations={run_ablations}", flush=True)

    for s_idx, (vid_id, frames) in enumerate(seqs.items(), 1):
        # Load only evaluated RGB frames for this video into memory (<=100 frames)
        rgb_cache = {}
        for st in eval_steps:
            bgr = cv2.imread(str(frames[st].image_path))
            rgb_cache[st] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # 1. Clean paired control stream
        for st in eval_steps:
            fr = frames[st]
            record_eval(
                vid_id, st, fr.source_frame_id, fr.timestamp_s,
                exp_group="clean", condition="clean", severity_amp=0.0, mode="clean",
                intensity=0.0, stage="clean", img_rgb=rgb_cache[st], gts=fr.gt_boxes,
                compute_diag=(st in (10, 45, 85)),
            )

        # 2. Primary 5-stage transient lifecycle (A = 1.0)
        # For stride==1 (YOLO models), evaluate ALL 100 frames to verify baseline & post-restoration identity empirically.
        # For stride>1 (RT-DETR), evaluate active transition + immediate restoration [20..75] (12 steps) to verify restoration empirically.
        sched_primary = TemporalSchedule(t0=20, t1=30, t2=60, t3=70, amplitude=1.0, p_onset=2.0, q_release=2.0, mode="transient")
        primary_steps = eval_steps if stride == 1 else [st for st in eval_steps if 20 <= st <= 75]
        for cond in CONDITIONS:
            for st in primary_steps:
                fr = frames[st]
                inten = sched_primary.intensity(st)
                img_c = apply_perturbation(rgb_cache[st], cond, inten, frame_idx=st, seq_id=vid_id, base_seed=seed)
                record_eval(
                    vid_id, st, fr.source_frame_id, fr.timestamp_s,
                    exp_group="transient_primary", condition=cond, severity_amp=1.0, mode="transient",
                    intensity=inten, stage=sched_primary.stage_label(st),
                    img_rgb=img_c, gts=fr.gt_boxes, compute_diag=(st == 45),
                )

        # 3. Multi-severity sweep (A in {0.25, 0.50, 0.75})
        # For stride==1, evaluate full active transition [20..69]; for stride>1, evaluate sustained peak steps [35, 40, 45, 50].
        sev_steps = [st for st in eval_steps if 20 <= st < 70] if stride == 1 else [st for st in eval_steps if 35 <= st <= 50]
        for cond in CONDITIONS:
            for amp in (0.25, 0.50, 0.75):
                sched_s = TemporalSchedule(t0=20, t1=30, t2=60, t3=70, amplitude=amp, p_onset=2.0, q_release=2.0, mode="transient")
                for st in sev_steps:
                    fr = frames[st]
                    inten = sched_s.intensity(st)
                    img_c = apply_perturbation(rgb_cache[st], cond, inten, frame_idx=st, seq_id=vid_id, base_seed=seed)
                    record_eval(
                        vid_id, st, fr.source_frame_id, fr.timestamp_s,
                        exp_group="severity_sweep", condition=cond, severity_amp=amp, mode="transient",
                        intensity=inten, stage=sched_s.stage_label(st),
                        img_rgb=img_c, gts=fr.gt_boxes, compute_diag=(st == 45),
                    )

        # 4. Transition-profile ablations (persistent, gradual 3s ramp, instantaneous step) on glare & fog
        if run_ablations and stride == 1:
            ablation_specs = [
                ("ablation_persistent", "persistent", TemporalSchedule(t0=20, t1=30, t2=60, t3=70, amplitude=1.0, mode="persistent"), list(range(60, 100))),
                ("ablation_gradual", "transient", TemporalSchedule(t0=20, t1=50, t2=60, t3=90, amplitude=1.0, p_onset=1.0, q_release=1.0, mode="transient"), list(range(20, 90))),
                ("ablation_instantaneous", "instantaneous", TemporalSchedule(t0=20, t1=20, t2=60, t3=60, amplitude=1.0, mode="instantaneous"), list(range(20, 30))),
            ]
            for grp_name, mode_name, sched_a, steps_a in ablation_specs:
                for cond in ("glare", "fog"):
                    for st in steps_a:
                        fr = frames[st]
                        inten = sched_a.intensity(st)
                        img_c = apply_perturbation(rgb_cache[st], cond, inten, frame_idx=st, seq_id=vid_id, base_seed=seed)
                        record_eval(
                            vid_id, st, fr.source_frame_id, fr.timestamp_s,
                            exp_group=grp_name, condition=cond, severity_amp=1.0, mode=mode_name,
                            intensity=inten, stage=sched_a.stage_label(st),
                            img_rgb=img_c, gts=fr.gt_boxes, compute_diag=False,
                        )

        del rgb_cache
        elapsed = time.perf_counter() - t_start
        print(f"[{model_key}] Completed video {s_idx:2d}/{len(seqs)} ({vid_id}) | frame_rows={len(frame_rows)} | elapsed={elapsed:.1f}s", flush=True)

    pd.DataFrame(frame_rows).to_csv(frame_csv, index=False)
    det_df = pd.DataFrame(
        det_rows,
        columns=["model", "video_id", "seq_step", "exp_group", "condition", "severity_amp", "stage", "confidence", "is_tp", "category"],
    )
    with gzip.open(det_csv, "wt", encoding="utf-8") as gz:
        det_df.to_csv(gz, index=False)

    meta = {
        "model": model_key,
        "weights": det.weights,
        "device": device,
        "imgsz": imgsz,
        "stride": stride,
        "n_sequences": len(seqs),
        "n_frame_rows": len(frame_rows),
        "n_detection_rows": len(det_rows),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "conf_primary": conf_primary,
        "iou_primary": iou_primary,
        "seed": seed,
    }
    meta_json.write_text(json.dumps(meta, indent=2))
    print(f"[{model_key}] FINISHED! Saved {len(frame_rows)} frame rows & {len(det_rows)} detection rows in {meta['elapsed_s']}s.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["yolov8n", "yolo26n", "rtdetr_l"])
    ap.add_argument("--kitti-root", default="../data/kitti")
    ap.add_argument("--out-dir", default="results/kitti_v2")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    run_single_model(
        model_key=args.model,
        kitti_root=Path(args.kitti_root),
        out_dir=Path(args.out_dir),
        stride=args.stride,
        run_ablations=not args.no_ablations,
        device=args.device,
    )


if __name__ == "__main__":
    main()
