"""Rigorous paired temporal degradation, right-censored recovery, calibration, and divergence metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class RecoveryOutcome:
    degraded: bool                  # True iff a genuine degradation event occurred during disturbance
    recovered: bool                 # True iff sustained restoration occurred within observation window
    censored: bool                  # True iff degraded=True and not recovered within finite window
    latency_frames: Optional[int]   # elapsed frames from reference_step, or None if not degraded / censored
    latency_s: Optional[float]      # elapsed seconds from reference_step, or None if censored
    observed_window_s: float        # finite post-reference observation duration


def compute_paired_degradation(
    r_clean: np.ndarray,
    r_corrupt: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute paired recall degradation D(t) = R_clean(t) - R_corrupt(t) and relative drop (%)."""
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    diff = rc - rk
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_pct = np.where((rc > 0.0) & np.isfinite(rc) & np.isfinite(rk), 100.0 * diff / rc, np.nan)
    return {"paired_diff": diff, "relative_drop_pct": rel_pct}


def compute_integrated_detection_deficit(
    r_clean: np.ndarray,
    r_corrupt: np.ndarray,
    dt_s: float,
) -> Tuple[float, float]:
    """Return (IDD in recall-seconds, signed mean paired degradation) over valid frames.

    IDD = sum(max(0, R_clean(t) - R_corrupt(t)) * dt) on frames where both recalls are finite.
    """
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    valid = np.isfinite(rc) & np.isfinite(rk)
    if not np.any(valid):
        return float("nan"), float("nan")
    diff = rc[valid] - rk[valid]
    idd = float(np.sum(np.maximum(0.0, diff)) * dt_s)
    signed_mean = float(np.mean(diff))
    return idd, signed_mean


def compute_failure_duration_s(
    r_clean: np.ndarray,
    r_corrupt: np.ndarray,
    dt_s: float,
    tau: float = 0.80,
) -> float:
    """Total time (seconds) where R_corrupt(t) < tau * R_clean(t) on valid frames with R_clean(t) > 0."""
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    valid = np.isfinite(rc) & np.isfinite(rk) & (rc > 0.0)
    if not np.any(valid):
        return float("nan")
    failed = rk[valid] < (tau * rc[valid])
    return float(np.sum(failed) * dt_s)


def compute_recovery_latency(
    r_clean: np.ndarray,
    r_corrupt: np.ndarray,
    t_onset: int,
    t_reference: int,
    dt_s: float,
    tau: float = 0.80,
    sustain_k: int = 3,
    t_disturb_end: Optional[int] = None,
) -> RecoveryOutcome:
    """Compute right-censored sustained recovery latency after a verified preceding degradation event.

    - A degradation event requires at least one valid frame in [t_onset, check_end) with R_clean > 0
      and R_corrupt < tau * R_clean.
    - Recovery requires `sustain_k` consecutive valid frames (ignoring NaN empty-GT frames) starting at
      some frame t >= t_reference where R_corrupt(u) >= tau * R_clean(u).
    - Finite non-recovery is explicitly flagged `censored=True`, NEVER reported as infinity.
    """
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    n = len(rc)
    check_end = t_disturb_end if t_disturb_end is not None else n
    obs_window_s = max(0, n - t_reference) * dt_s

    # 1. Verify a genuine degradation event actually occurred during disturbance
    degraded = False
    for t in range(max(0, t_onset), min(n, check_end)):
        if np.isfinite(rc[t]) and np.isfinite(rk[t]) and rc[t] > 0.0:
            if rk[t] < tau * rc[t]:
                degraded = True
                break

    if not degraded:
        return RecoveryOutcome(
            degraded=False,
            recovered=True,
            censored=False,
            latency_frames=None,
            latency_s=None,
            observed_window_s=obs_window_s,
        )

    # 2. Find earliest t >= t_reference achieving sustain_k consecutive valid restored frames
    valid_post = [
        t for t in range(max(0, t_reference), n)
        if np.isfinite(rc[t]) and np.isfinite(rk[t]) and rc[t] > 0.0
    ]
    if len(valid_post) < sustain_k:
        return RecoveryOutcome(
            degraded=True,
            recovered=False,
            censored=True,
            latency_frames=None,
            latency_s=None,
            observed_window_s=obs_window_s,
        )

    for idx in range(len(valid_post) - sustain_k + 1):
        window = valid_post[idx : idx + sustain_k]
        if all(rk[u] >= tau * rc[u] for u in window):
            first_t = window[0]
            delta_f = first_t - t_reference
            return RecoveryOutcome(
                degraded=True,
                recovered=True,
                censored=False,
                latency_frames=delta_f,
                latency_s=delta_f * dt_s,
                observed_window_s=obs_window_s,
            )

    return RecoveryOutcome(
        degraded=True,
        recovered=False,
        censored=True,
        latency_frames=None,
        latency_s=None,
        observed_window_s=obs_window_s,
    )


def compute_detection_ece(
    confidences: Sequence[float],
    is_tp: Sequence[bool],
    n_bins: int = 10,
) -> Dict[str, object]:
    """Compute detection-level Expected Calibration Error (ECE) and reliability-diagram bins."""
    confs = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(is_tp, dtype=np.float64)
    n = len(confs)
    if n == 0:
        return {"ece": float("nan"), "n_detections": 0, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_c = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_c)
            bins_info.append({
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": cnt,
                "mean_conf": avg_c,
                "precision": avg_acc,
            })
        else:
            bins_info.append({
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": 0,
                "mean_conf": float("nan"),
                "precision": float("nan"),
            })
    return {"ece": float(ece), "n_detections": n, "bins": bins_info}


def compute_confidence_recall_divergence(
    c_clean: np.ndarray,
    c_corrupt: np.ndarray,
    r_clean: np.ndarray,
    r_corrupt: np.ndarray,
    n_pred_corrupt: np.ndarray,
    alpha_conf: float = 0.90,
    beta_recall: float = 0.50,
) -> Dict[str, float]:
    """Operational Confidence-Recall Divergence rate P_div + empty-output rate.

    A divergence event occurs on an eligible frame (finite clean/corrupt recall, R_clean > 0,
    n_pred_corrupt > 0, finite confidences) when:
        C_corrupt(t) >= alpha_conf * C_clean(t)  AND  R_corrupt(t) <= beta_recall * R_clean(t).
    """
    cc = np.asarray(c_clean, dtype=np.float64)
    ck = np.asarray(c_corrupt, dtype=np.float64)
    rc = np.asarray(r_clean, dtype=np.float64)
    rk = np.asarray(r_corrupt, dtype=np.float64)
    npk = np.asarray(n_pred_corrupt, dtype=np.int64)

    gt_valid = np.isfinite(rc) & np.isfinite(rk) & (rc > 0.0)
    n_gt_valid = int(np.sum(gt_valid))
    if n_gt_valid == 0:
        return {
            "n_gt_valid": 0,
            "n_eligible_nonempty": 0,
            "empty_pred_rate": float("nan"),
            "p_div_nonempty": float("nan"),
            "p_div_all_valid": float("nan"),
            "severe_recall_drop_rate": float("nan"),
            "missed_warning_rate": float("nan"),
        }

    empty_rate = float(np.mean(npk[gt_valid] == 0))
    severe_drop = gt_valid & (rk <= beta_recall * rc)
    eligible = gt_valid & (npk > 0) & np.isfinite(cc) & np.isfinite(ck) & (cc > 0.0)
    div_events = eligible & (ck >= alpha_conf * cc) & (rk <= beta_recall * rc)

    n_elig = int(np.sum(eligible))
    n_sev = int(np.sum(severe_drop))
    n_div = int(np.sum(div_events))

    # Among frames with severe recall collapse that still returned predictions, how often did mean confidence fail to drop?
    sev_nonempty = severe_drop & eligible
    n_sev_nonempty = int(np.sum(sev_nonempty))

    return {
        "n_gt_valid": n_gt_valid,
        "n_eligible_nonempty": n_elig,
        "empty_pred_rate": empty_rate,
        "p_div_nonempty": (n_div / n_elig) if n_elig > 0 else float("nan"),
        "p_div_all_valid": n_div / n_gt_valid,
        "severe_recall_drop_rate": n_sev / n_gt_valid,
        "missed_warning_rate": (n_div / n_sev_nonempty) if n_sev_nonempty > 0 else float("nan"),
    }


def compute_spearman_conf_recall(
    confs: np.ndarray,
    recalls: np.ndarray,
) -> Tuple[float, float, int]:
    """Compute Spearman rank correlation between frame confidence and recall on valid finite pairs."""
    c = np.asarray(confs, dtype=np.float64)
    r = np.asarray(recalls, dtype=np.float64)
    mask = np.isfinite(c) & np.isfinite(r)
    n = int(np.sum(mask))
    if n < 3 or np.std(c[mask]) == 0.0 or np.std(r[mask]) == 0.0:
        return float("nan"), float("nan"), n
    res = spearmanr(c[mask], r[mask])
    return float(res.statistic), float(res.pvalue), n
