"""Video-level paired bootstrap confidence intervals, Wilcoxon/t tests, and TOST equivalence tests."""

from __future__ import annotations

from typing import Dict, Sequence
import numpy as np
from scipy.stats import t as student_t, wilcoxon


def video_level_bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute mean, median, SD, IQR, and percentile bootstrap CI across independent video units."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "sd": float("nan"),
                "iqr": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    if n == 1:
        v = float(arr[0])
        return {"n": 1, "mean": v, "median": v, "sd": 0.0, "iqr": 0.0, "ci_lo": v, "ci_hi": v}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    return {
        "n": int(n),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "sd": float(np.std(arr, ddof=1)),
        "iqr": float(q75 - q25),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def paired_model_comparison(
    model_a_vals: Sequence[float],
    model_b_vals: Sequence[float],
    equivalence_margin: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired video-level comparison of (model_a - model_b) with bootstrap 95% CI, Wilcoxon, and TOST.

    `equivalence_margin` is in the same units as inputs (e.g., 0.05 = ±5 percentage points for recall drop).
    """
    a = np.asarray(model_a_vals, dtype=np.float64)
    b = np.asarray(model_b_vals, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = len(diff)
    if n < 2:
        return {
            "n": int(n),
            "mean_diff": float(np.mean(diff)) if n == 1 else float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "ci90_lo": float("nan"),
            "ci90_hi": float("nan"),
            "p_wilcoxon": float("nan"),
            "p_tost": float("nan"),
            "equivalent_at_margin": False,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = diff[idx].mean(axis=1)
    ci95_lo, ci95_hi = np.quantile(boot, [0.025, 0.975])
    ci90_lo, ci90_hi = np.quantile(boot, [0.05, 0.95])

    if np.allclose(diff, 0.0):
        p_wilc = 1.0
    else:
        try:
            p_wilc = float(wilcoxon(diff, zero_method="wilcox").pvalue)
        except ValueError:
            p_wilc = 1.0

    # Paired parametric TOST (Two One-Sided Tests) around [-margin, +margin]
    mean_d = float(np.mean(diff))
    se_d = float(np.std(diff, ddof=1) / np.sqrt(n))
    if se_d == 0.0:
        p_tost = 0.0 if abs(mean_d) < equivalence_margin else 1.0
    else:
        t_low = (mean_d - (-equivalence_margin)) / se_d
        t_high = (mean_d - equivalence_margin) / se_d
        p1 = float(1.0 - student_t.cdf(t_low, df=n - 1))
        p2 = float(student_t.cdf(t_high, df=n - 1))
        p_tost = max(p1, p2)

    equiv = bool((p_tost < 0.05) and (ci90_lo > -equivalence_margin) and (ci90_hi < equivalence_margin))
    return {
        "n": int(n),
        "mean_diff": mean_d,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "p_wilcoxon": p_wilc,
        "p_tost": p_tost,
        "equivalent_at_margin": equiv,
    }
