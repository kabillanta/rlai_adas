"""Standard confidence-sorted one-to-one IoU matching with explicit empty-GT handling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .datasets import GroundTruthBox


@dataclass(frozen=True)
class PredictedBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    category: str          # normalized class: "car", "bus", "truck"
    raw_class_id: int = -1


@dataclass(frozen=True)
class FrameMatchResult:
    n_gt: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    recall: float          # np.nan when n_gt == 0 (NEVER 1.0!)
    precision: float       # np.nan when n_pred == 0
    mean_conf_all: float   # np.nan when n_pred == 0
    mean_conf_tp: float    # np.nan when tp == 0
    mean_conf_fp: float    # np.nan when fp == 0
    tp_confs: Tuple[float, ...]
    fp_confs: Tuple[float, ...]
    all_confs: Tuple[float, ...]
    pred_is_tp: Tuple[bool, ...]
    gt_matched: Tuple[bool, ...]
    size_stats: Dict[str, Tuple[int, int]]       # bucket -> (tp, total_gt)
    occlusion_stats: Dict[int, Tuple[int, int]]  # occ_level -> (tp, total_gt)


def compute_iou_matrix(
    preds: Sequence[PredictedBox],
    gts: Sequence[GroundTruthBox],
) -> np.ndarray:
    """Compute vectorized [len(preds), len(gts)] IoU matrix."""
    if not preds or not gts:
        return np.zeros((len(preds), len(gts)), dtype=np.float64)

    p = np.array([[b.x1, b.y1, b.x2, b.y2] for b in preds], dtype=np.float64)
    g = np.array([[b.x1, b.y1, b.x2, b.y2] for b in gts], dtype=np.float64)

    x1 = np.maximum(p[:, None, 0], g[None, :, 0])
    y1 = np.maximum(p[:, None, 1], g[None, :, 1])
    x2 = np.minimum(p[:, None, 2], g[None, :, 2])
    y2 = np.minimum(p[:, None, 3], g[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_p = np.maximum(0.0, p[:, 2] - p[:, 0]) * np.maximum(0.0, p[:, 3] - p[:, 1])
    area_g = np.maximum(0.0, g[:, 2] - g[:, 0]) * np.maximum(0.0, g[:, 3] - g[:, 1])
    union = area_p[:, None] + area_g[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def match_detections(
    preds: Sequence[PredictedBox],
    gts: Sequence[GroundTruthBox],
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
    class_aware: bool = False,
) -> FrameMatchResult:
    """Match predicted boxes to ground-truth boxes using confidence-sorted one-to-one IoU matching.

    - Predictions below conf_threshold are filtered out prior to matching.
    - Predictions are sorted by descending confidence (COCO/VOC standard).
    - When n_gt == 0, recall is strictly np.nan (never 1.0).
    - When n_pred == 0, precision and mean_conf_all are strictly np.nan.
    """
    filtered = sorted(
        [p for p in preds if p.confidence >= conf_threshold],
        key=lambda b: b.confidence,
        reverse=True,
    )
    n_gt = len(gts)
    n_pred = len(filtered)

    iou_mat = compute_iou_matrix(filtered, gts)
    gt_matched = [False] * n_gt
    pred_is_tp = [False] * n_pred

    for pi, pred in enumerate(filtered):
        best_iou = 0.0
        best_gi = -1
        for gi, gt in enumerate(gts):
            if gt_matched[gi]:
                continue
            if class_aware and pred.category != gt.category:
                continue
            val = float(iou_mat[pi, gi])
            if val >= iou_threshold and val > best_iou:
                best_iou = val
                best_gi = gi
        if best_gi >= 0:
            gt_matched[best_gi] = True
            pred_is_tp[pi] = True

    tp_confs = tuple(p.confidence for p, ok in zip(filtered, pred_is_tp) if ok)
    fp_confs = tuple(p.confidence for p, ok in zip(filtered, pred_is_tp) if not ok)
    all_confs = tuple(p.confidence for p in filtered)

    tp = len(tp_confs)
    fp = len(fp_confs)
    fn = n_gt - tp

    recall = (tp / n_gt) if n_gt > 0 else float("nan")
    precision = (tp / n_pred) if n_pred > 0 else float("nan")
    mean_conf_all = float(np.mean(all_confs)) if n_pred > 0 else float("nan")
    mean_conf_tp = float(np.mean(tp_confs)) if tp > 0 else float("nan")
    mean_conf_fp = float(np.mean(fp_confs)) if fp > 0 else float("nan")

    size_stats: Dict[str, List[int]] = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    occ_stats: Dict[int, List[int]] = {}
    for gt, matched in zip(gts, gt_matched):
        sb = gt.size_bucket
        size_stats[sb][1] += 1
        if matched:
            size_stats[sb][0] += 1
        occ = gt.occlusion
        if occ not in occ_stats:
            occ_stats[occ] = [0, 0]
        occ_stats[occ][1] += 1
        if matched:
            occ_stats[occ][0] += 1

    return FrameMatchResult(
        n_gt=n_gt,
        n_pred=n_pred,
        tp=tp,
        fp=fp,
        fn=fn,
        recall=recall,
        precision=precision,
        mean_conf_all=mean_conf_all,
        mean_conf_tp=mean_conf_tp,
        mean_conf_fp=mean_conf_fp,
        tp_confs=tp_confs,
        fp_confs=fp_confs,
        all_confs=all_confs,
        pred_is_tp=tuple(pred_is_tp),
        gt_matched=tuple(gt_matched),
        size_stats={k: (v[0], v[1]) for k, v in size_stats.items()},
        occlusion_stats={k: (v[0], v[1]) for k, v in occ_stats.items()},
    )
