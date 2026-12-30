#!/usr/bin/env python3
"""Compute all video-level statistics, paired bootstrap CIs, TOST, ECE, divergence, ablations, and vector figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import gzip
import json
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adas_temporal.datasets import KITTI_DEFAULT_WINDOWS, load_kitti_tracking_sequences
from adas_temporal.metrics import (
    compute_confidence_recall_divergence,
    compute_detection_ece,
    compute_failure_duration_s,
    compute_integrated_detection_deficit,
    compute_recovery_latency,
    compute_spearman_conf_recall,
)
from adas_temporal.perturbations import TemporalSchedule, apply_perturbation, measure_image_diagnostics
from adas_temporal.stats import paired_model_comparison, video_level_bootstrap_ci


CONDITIONS = ("glare", "fog", "blur", "rain")
COND_LABELS = {"glare": "Glare", "fog": "Fog", "blur": "Motion Blur", "rain": "Rain"}
MODEL_LABELS = {"yolov8n": "YOLOv8n (2023)", "yolo26n": "YOLO26n (2026)", "rtdetr_l": "RT-DETR-L (ViT)"}
MODEL_COLORS = {"yolov8n": "#D62728", "yolo26n": "#1F77B4", "rtdetr_l": "#009E73"}


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_all_results(results_dir: Path, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_dfs, d_dfs = [], []
    for m in models:
        fp = results_dir / f"kitti_frames_{m}.csv"
        dp = results_dir / f"kitti_detections_{m}.csv.gz"
        if not fp.exists():
            raise FileNotFoundError(f"Missing frame log: {fp}")
        f_dfs.append(pd.read_csv(fp, dtype={"video_id": str}))
        if dp.exists():
            with gzip.open(dp, "rt", encoding="utf-8") as gz:
                d_dfs.append(pd.read_csv(gz, dtype={"video_id": str}))
    return pd.concat(f_dfs, ignore_index=True), (pd.concat(d_dfs, ignore_index=True) if d_dfs else pd.DataFrame())


def build_paired_table(frames_df: pd.DataFrame) -> pd.DataFrame:
    """Join every corrupted frame evaluation to its exact paired clean control on (model, video_id, seq_step)."""
    clean = frames_df[frames_df["exp_group"] == "clean"].copy()
    corrupt = frames_df[frames_df["exp_group"] != "clean"].copy()

    clean_cols = [
        "model", "video_id", "seq_step", "recall", "precision",
        "recall_class_strict", "mean_conf_all", "mean_conf_tp", "mean_conf_fp", "n_pred", "tp", "n_gt",
    ]
    merged = corrupt.merge(
        clean[clean_cols],
        on=["model", "video_id", "seq_step"],
        suffixes=("", "_clean"),
        how="left",
    )
    merged["paired_diff"] = merged["recall_clean"] - merged["recall"]
    with np.errstate(divide="ignore", invalid="ignore"):
        merged["rel_drop_pct"] = np.where(
            (merged["recall_clean"] > 0.0) & np.isfinite(merged["recall_clean"]) & np.isfinite(merged["recall"]),
            100.0 * merged["paired_diff"] / merged["recall_clean"],
            np.nan,
        )
    return merged


def make_fig1_framework(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F4F6F9", ec="#2C3E50"):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                      facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1A252F")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.6, color="#34495E")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#2C3E50", lw=1.1, shrinkA=2, shrinkB=2))

    box(0.15, 1.10, 1.65, 1.05, "Aligned Driving\nVideo Corpus", "KITTI 10 FPS (1:1 GT)\nBDD100K 5 FPS Kit", fc="#EBF5FB", ec="#2980B9")
    box(2.20, 1.90, 1.95, 0.95, "Clean Counterfactual", "Bit-exact $S(t)=0$\nMatched frames", fc="#EAFAF1", ec="#27AE60")
    box(2.20, 0.35, 1.95, 1.10, "5-Stage Perturbation", "Onset/Hold/Release\nGlare, Fog, Blur, Rain", fc="#FDEDEC", ec="#C0392B")
    box(4.60, 1.05, 1.80, 1.15, "Symmetric Stateless\nDetectors", "YOLOv8n | YOLO26n\nRT-DETR-L (imgsz 640)", fc="#FEF9E7", ec="#B7950B")
    box(6.85, 1.85, 2.95, 1.00, "Paired Degradation & Recovery", "$D(t)$, IDD, $T_{\\mathrm{fail}}$, Censored $L_{\\mathrm{rec}}$\nVideo-level 95% Bootstrap & TOST", fc="#F4ECF7", ec="#7D3C98")
    box(6.85, 0.35, 2.95, 1.10, "Confidence Reliability Audit", "TP/FP/All Conf, Empty Rate,\nDetection ECE, Divergence $P_{\\mathrm{div}}$", fc="#EBF5FB", ec="#2471A3")

    arrow(1.82, 1.85, 2.18, 2.35)
    arrow(1.82, 1.35, 2.18, 0.90)
    arrow(4.17, 2.35, 4.58, 1.85)
    arrow(4.17, 0.90, 4.58, 1.40)
    arrow(6.42, 1.85, 6.83, 2.32)
    arrow(6.42, 1.40, 6.83, 0.92)

    plt.tight_layout(pad=0.2)
    fig.savefig(out_dir / "fig1_framework.pdf")
    fig.savefig(out_dir / "fig1_framework.png", dpi=220)
    plt.close(fig)


def make_fig2_schedule_and_grid(kitti_root: Path, out_dir: Path) -> None:
    seqs = load_kitti_tracking_sequences(kitti_root, {"0020": 0}, window_length=100, fps=10.0)
    ref_rgb = cv2.cvtColor(cv2.imread(str(seqs["0020"][45].image_path)), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(7.2, 5.15))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.65], hspace=0.52)

    # Panel (a): Schedule profiles
    ax0 = fig.add_subplot(gs[0])
    t = np.arange(100)
    ts = t / 10.0
    s_trans = [TemporalSchedule(20, 30, 60, 70, 1.0, 2.0, 2.0, "transient").intensity(i) for i in t]
    s_grad = [TemporalSchedule(20, 50, 60, 90, 1.0, 1.0, 1.0, "transient").intensity(i) for i in t]
    s_inst = [TemporalSchedule(20, 20, 60, 60, 1.0, 1.0, 1.0, "instantaneous").intensity(i) for i in t]
    s_pers = [TemporalSchedule(20, 30, 60, 70, 1.0, 2.0, 2.0, "persistent").intensity(i) for i in t]

    ax0.axvspan(0, 2.0, color="#27AE60", alpha=0.07)
    ax0.axvspan(2.0, 3.0, color="#F39C12", alpha=0.10)
    ax0.axvspan(3.0, 6.0, color="#E74C3C", alpha=0.10)
    ax0.axvspan(6.0, 7.0, color="#3498DB", alpha=0.10)
    ax0.axvspan(7.0, 10.0, color="#27AE60", alpha=0.07)

    ax0.plot(ts, s_trans, color="#C0392B", lw=2.0, label="5-Stage Transient (1s quad onset/release)")
    ax0.plot(ts, s_grad, color="#2980B9", lw=1.5, ls="--", label="Gradual Ramp (3s linear)")
    ax0.plot(ts, s_inst, color="#8E44AD", lw=1.3, ls=":", label="Instantaneous Step")
    ax0.plot(ts, s_pers, color="#555555", lw=1.3, ls="-.", label="Persistent (prior-work baseline)")

    for x, lbl in [(1.0, "1. Baseline"), (2.5, "2. Onset"), (4.5, "3. Sustained Peak"), (6.5, "4. Release"), (8.5, "5. Restored")]:
        ax0.text(x, 1.06, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#2C3E50")

    ax0.set_xlim(0, 9.9)
    ax0.set_ylim(-0.04, 1.22)
    ax0.set_xlabel("Sequence Time (s) at 10 FPS", labelpad=3)
    ax0.set_ylabel("Normalized $S(t)$")
    ax0.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92)
    ax0.set_title("(a) Five-Stage Temporal Perturbation Schedule and Ablation Profiles", loc="left", fontsize=8.8, fontweight="bold")

    # Panel (b): 4x5 visual grid
    sub_gs = gs[1].subgridspec(4, 5, wspace=0.06, hspace=0.16)
    sevs = [0.0, 0.25, 0.50, 0.75, 1.00]
    for r, cond in enumerate(CONDITIONS):
        for c, s in enumerate(sevs):
            ax = fig.add_subplot(sub_gs[r, c])
            img_c = apply_perturbation(ref_rgb, cond, s, frame_idx=45, seq_id="0020")
            ax.imshow(img_c)
            if r == 0:
                ax.set_title(f"$A = {s:.2f}$", fontsize=7.5, pad=3)
            if c == 0:
                ax.set_ylabel(COND_LABELS[cond], fontsize=7.3, fontweight="bold", labelpad=3)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.text(0.07, 0.535, "(b) Deterministic Perturbation Calibration on Identical Frame (KITTI Seq. 0020, $t = 4.5$ s)",
             fontsize=8.8, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.02)
    fig.savefig(out_dir / "fig2_schedule_and_grid.pdf")
    fig.savefig(out_dir / "fig2_schedule_and_grid.png", dpi=220)
    plt.close(fig)


def make_fig3_paired_trajectories(frames_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7), sharex=True, sharey=True)
    axes = axes.ravel()

    # Clean curve averaged across videos for YOLOv8n & YOLO26n (show both or model-paired curves)
    for ax, cond in zip(axes, CONDITIONS):
        ax.axvspan(2.0, 3.0, color="#F39C12", alpha=0.10)
        ax.axvspan(3.0, 6.0, color="#E74C3C", alpha=0.10)
        ax.axvspan(6.0, 7.0, color="#3498DB", alpha=0.10)
        for xv in (2.0, 3.0, 6.0, 7.0):
            ax.axvline(xv, color="#555555", ls=":", lw=0.8, alpha=0.7)

        # Clean reference (YOLO26n clean as dashed reference + RT-DETR clean dotted)
        for mk, ls_clean, alpha_c in [("yolov8n", "--", 0.55), ("rtdetr_l", ":", 0.65)]:
            cdf = frames_df[(frames_df["model"] == mk) & (frames_df["exp_group"] == "clean")]
            if cdf.empty:
                continue
            grp = cdf.groupby("timestamp_s")["recall"].mean().reset_index()
            lbl = f"{MODEL_LABELS[mk].split()[0]} Clean" if cond == "glare" else None
            ax.plot(grp["timestamp_s"], grp["recall"], color=MODEL_COLORS[mk], ls=ls_clean, lw=1.1, alpha=alpha_c, label=lbl)

        for mk in ("yolov8n", "yolo26n", "rtdetr_l"):
            sub = frames_df[
                (frames_df["model"] == mk)
                & (frames_df["exp_group"] == "transient_primary")
                & (frames_df["condition"] == cond)
            ]
            if sub.empty:
                continue
            if mk == "rtdetr_l":
                # Stitch bit-exact S(t)=0 clean frames outside [2.0, 7.5]s for continuous visual comparison
                clean_ext = frames_df[
                    (frames_df["model"] == mk)
                    & (frames_df["exp_group"] == "clean")
                    & ((frames_df["timestamp_s"] < 2.0) | (frames_df["timestamp_s"] > 7.5))
                ]
                sub = pd.concat([sub, clean_ext], ignore_index=True)
            # Per-step mean + bootstrap 95% CI across videos
            steps = sorted(sub["timestamp_s"].unique())
            means, los, his = [], [], []
            for ts in steps:
                vals = sub[sub["timestamp_s"] == ts]["recall"].dropna().values
                ci = video_level_bootstrap_ci(vals, n_boot=1000, seed=2026)
                means.append(ci["mean"])
                los.append(ci["ci_lo"])
                his.append(ci["ci_hi"])
            lbl = MODEL_LABELS[mk] if cond == "glare" else None
            if mk == "rtdetr_l":
                ax.plot(steps, means, color=MODEL_COLORS[mk], lw=1.6, marker="o", ms=3.0, label=lbl)
            else:
                ax.plot(steps, means, color=MODEL_COLORS[mk], lw=1.7, label=lbl)
            ax.fill_between(steps, los, his, color=MODEL_COLORS[mk], alpha=0.14)

        ax.set_title(COND_LABELS[cond], fontweight="bold")
        ax.set_ylim(0.0, 0.98)
        ax.set_xlim(0.0, 9.9)

    axes[0].set_ylabel("Vehicle Detection Recall")
    axes[2].set_ylabel("Vehicle Detection Recall")
    axes[2].set_xlabel("Time (s)")
    axes[3].set_xlabel("Time (s)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig3_paired_trajectories.pdf")
    fig.savefig(out_dir / "fig3_paired_trajectories.png", dpi=220)
    plt.close(fig)


def make_fig4_severity_and_comparison(paired_df: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Severity-response curves averaged across 4 corruptions (or per corruption for YOLO26n + all models)
    sevs = [0.0, 0.25, 0.50, 0.75, 1.00]
    markers = {"glare": "o", "fog": "s", "blur": "^", "rain": "D"}
    for mk in ("yolov8n", "yolo26n", "rtdetr_l"):
        ys, los, his = [], [], []
        for s in sevs:
            if s == 0.0:
                ys.append(0.0); los.append(0.0); his.append(0.0)
                continue
            grp_name = "transient_primary" if s == 1.0 else "severity_sweep"
            sub = paired_df[
                (paired_df["model"] == mk)
                & (paired_df["exp_group"] == grp_name)
                & (paired_df["severity_amp"] == s)
                & (paired_df["stage"] == "sustained")
            ]
            # Average paired recall drop (pp) per video across all 4 conditions
            v_means = sub.groupby("video_id")["paired_diff"].mean().dropna().values * 100.0
            ci = video_level_bootstrap_ci(v_means, n_boot=3000, seed=2026)
            ys.append(ci["mean"]); los.append(ci["ci_lo"]); his.append(ci["ci_hi"])
        ax0.plot(sevs, ys, color=MODEL_COLORS[mk], lw=1.8, marker="o", ms=4.0, label=MODEL_LABELS[mk])
        ax0.fill_between(sevs, los, his, color=MODEL_COLORS[mk], alpha=0.14)

    ax0.set_xlabel("Perturbation Severity Amplitude A")
    ax0.set_ylabel("Paired Recall Drop D (percentage points)")
    ax0.set_title("(a) Mean Severity-Response Across 4 Corruptions", loc="left", fontsize=8.6, fontweight="bold")
    ax0.legend(loc="upper left", frameon=True)
    ax0.set_xticks(sevs)

    # Panel (b): Forest plot of paired video-level model differences (pp) at peak A=1.0 with ±5pp TOST band
    ax1.axvspan(-5.0, 5.0, color="#27AE60", alpha=0.12, label="±5 pp TOST band")
    ax1.axvline(0.0, color="#2C3E50", lw=1.0, ls="--")

    y_pos = np.arange(len(CONDITIONS))
    offsets = [0.16, -0.16]
    pairs = [
        ("yolov8n_vs_yolo26n", "YOLOv8n − YOLO26n", "#D62728", "o"),
        ("yolo26n_vs_rtdetr_l", "YOLO26n − RT-DETR-L", "#009E73", "s"),
    ]
    for (pkey, plbl, col, mk_sym), off in zip(pairs, offsets):
        means, lo_err, hi_err = [], [], []
        for cond in CONDITIONS:
            rec = summary["paired_comparisons"][pkey][cond]
            m_pp = rec["mean_diff"] * 100.0
            means.append(m_pp)
            lo_err.append(m_pp - rec["ci95_lo"] * 100.0)
            hi_err.append(rec["ci95_hi"] * 100.0 - m_pp)
        ax1.errorbar(means, y_pos + off, xerr=[lo_err, hi_err], fmt=mk_sym, color=col,
                     capsize=3, lw=1.4, ms=4.5, label=plbl)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([COND_LABELS[c] for c in CONDITIONS])
    ax1.set_xlabel("Paired Difference in Recall Drop (pp, 95% CI)")
    ax1.set_title("(b) Cross-Architecture Differences", loc="left", fontsize=8.4, fontweight="bold")
    ax1.legend(loc="best", fontsize=6.8, frameon=True)

    plt.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig4_severity_and_comparison.pdf")
    fig.savefig(out_dir / "fig4_severity_and_comparison.png", dpi=220)
    plt.close(fig)


def make_fig5_confidence_divergence(frames_df: pd.DataFrame, out_dir: Path) -> None:
    """Aligned 3-row confidence-recall decomposition for Glare and Fog (YOLO26n) exposing selection bias."""
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.2), sharex=True)
    clean = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "clean")]
    c_grp = clean.groupby("timestamp_s").agg(
        recall=("recall", "mean"),
        conf_all=("mean_conf_all", "mean"),
        n_pred=("n_pred", "mean"),
    ).reset_index()

    for col_idx, cond in enumerate(("glare", "fog")):
        sub = frames_df[
            (frames_df["model"] == "yolo26n")
            & (frames_df["exp_group"] == "transient_primary")
            & (frames_df["condition"] == cond)
        ]
        grp = sub.groupby("timestamp_s").agg(
            recall=("recall", "mean"),
            conf_all=("mean_conf_all", "mean"),
            conf_tp=("mean_conf_tp", "mean"),
            conf_fp=("mean_conf_fp", "mean"),
            n_pred=("n_pred", "mean"),
            empty_rate=("n_pred", lambda s: float(np.mean(s == 0)) * 100.0),
        ).reset_index()

        for row_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.axvspan(2.0, 3.0, color="#F39C12", alpha=0.10)
            ax.axvspan(3.0, 6.0, color="#E74C3C", alpha=0.10)
            ax.axvspan(6.0, 7.0, color="#3498DB", alpha=0.10)

        # Row 0: Recall
        ax = axes[0, col_idx]
        ax.plot(c_grp["timestamp_s"], c_grp["recall"], color="#555555", ls="--", lw=1.2, label="Clean Recall")
        ax.plot(grp["timestamp_s"], grp["recall"], color="#D62728", lw=1.8, label="Corrupted Recall")
        ax.set_ylim(0.0, 0.90)
        ax.set_title(f"YOLO26n under 5-Stage {COND_LABELS[cond]} (A = 1.0)", fontweight="bold")
        if col_idx == 0:
            ax.set_ylabel("Detection Recall")
            ax.legend(loc="lower left", fontsize=7.0)

        # Row 1: Confidence decomposed into All / TP / FP vs Clean
        ax = axes[1, col_idx]
        ax.plot(c_grp["timestamp_s"], c_grp["conf_all"], color="#555555", ls="--", lw=1.2, label="Clean Mean Conf")
        ax.plot(grp["timestamp_s"], grp["conf_all"], color="#1F77B4", lw=1.8, label="Corrupt All Detections")
        ax.plot(grp["timestamp_s"], grp["conf_tp"], color="#27AE60", lw=1.3, ls="-.", label="Corrupt TPs Only")
        ax.plot(grp["timestamp_s"], grp["conf_fp"], color="#E67E22", lw=1.2, ls=":", label="Corrupt FPs Only")
        ax.set_ylim(0.20, 0.88)
        if col_idx == 0:
            ax.set_ylabel("Mean Confidence")
            ax.legend(loc="upper right", ncol=2, fontsize=6.3, framealpha=0.92)

        # Row 2: Detection count + Empty-frame rate
        ax = axes[2, col_idx]
        ax.plot(c_grp["timestamp_s"], c_grp["n_pred"], color="#555555", ls="--", lw=1.2, label="Clean Pred Count")
        ax.plot(grp["timestamp_s"], grp["n_pred"], color="#8E44AD", lw=1.7, label="Corrupt Pred Count")
        ax.set_ylim(0.0, 5.8)
        ax_r = ax.twinx()
        ax_r.fill_between(grp["timestamp_s"], 0, grp["empty_rate"], color="#E74C3C", alpha=0.18, label="Empty-Output %")
        ax_r.set_ylim(0, 100)
        if col_idx == 1:
            ax_r.set_ylabel("Empty Output (%)", color="#C0392B")
        else:
            ax_r.set_yticklabels([])
            ax.set_ylabel("Detections / Frame")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_r.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.3, framealpha=0.92)
        ax.set_xlabel("Time (s)")

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_confidence_divergence.pdf")
    fig.savefig(out_dir / "fig5_confidence_divergence.png", dpi=220)
    plt.close(fig)


def make_fig6_calibration_and_ablations(frames_df: pd.DataFrame, dets_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.2, 3.15))

    # Panel (a): Reliability diagram (Clean vs Peak Shock A=1.0 across all 4 corruptions, conf >= 0.25)
    ax0.plot([0.25, 1.0], [0.25, 1.0], color="#444444", ls="--", lw=1.0, label="Perfect calibration")
    for mk in ("yolov8n", "yolo26n", "rtdetr_l"):
        for grp_name, ls, suffix in [("clean", ":", "Clean"), ("transient_primary", "-", "Peak")]:
            sub = dets_df[
                (dets_df["model"] == mk)
                & (dets_df["exp_group"] == grp_name)
                & (dets_df["confidence"] >= 0.25)
            ]
            if grp_name == "transient_primary":
                sub = sub[sub["stage"] == "sustained"]
            ece_info = compute_detection_ece(sub["confidence"].values, sub["is_tp"].values, n_bins=10)
            xs = [b["mean_conf"] for b in ece_info["bins"] if b["count"] >= 10]
            ys = [b["precision"] for b in ece_info["bins"] if b["count"] >= 10]
            lbl = f"{MODEL_LABELS[mk].split()[0]} {suffix} (ECE={ece_info['ece']:.3f})"
            ax0.plot(xs, ys, color=MODEL_COLORS[mk], ls=ls, lw=1.5 if suffix == "Peak" else 1.1,
                     marker="o" if suffix == "Peak" else None, ms=3.5, label=lbl)

    ax0.set_xlim(0.25, 1.0)
    ax0.set_ylim(0.20, 1.02)
    ax0.set_xlabel("Predicted Confidence Bin Mean")
    ax0.set_ylabel("Empirical Precision (TP Fraction)")
    ax0.set_title("(a) Detection-Level Reliability Diagram", loc="left", fontsize=8.6, fontweight="bold")
    ax0.legend(loc="lower right", fontsize=6.4, frameon=True)

    # Panel (b): Transition-profile ablation on Fog (YOLO26n)
    clean = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "clean")].groupby("timestamp_s")["recall"].mean()
    trans = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "transient_primary") & (frames_df["condition"] == "fog")].groupby("timestamp_s")["recall"].mean()
    pers_tail = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "ablation_persistent") & (frames_df["condition"] == "fog")].groupby("timestamp_s")["recall"].mean()
    grad_mid = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "ablation_gradual") & (frames_df["condition"] == "fog")].groupby("timestamp_s")["recall"].mean()
    inst_mid = frames_df[(frames_df["model"] == "yolo26n") & (frames_df["exp_group"] == "ablation_instantaneous") & (frames_df["condition"] == "fog")].groupby("timestamp_s")["recall"].mean()

    pers_full = pd.concat([trans[trans.index < 6.0], pers_tail])
    grad_full = pd.concat([clean[clean.index < 2.0], grad_mid, clean[clean.index >= 9.0]])
    inst_full = pd.concat([clean[clean.index < 2.0], inst_mid, trans[(trans.index >= 3.0) & (trans.index < 6.0)], clean[clean.index >= 6.0]])

    ax1.plot(clean.index, clean.values, color="#555555", ls="--", lw=1.2, label="Clean Control")
    ax1.plot(trans.index, trans.values, color="#1F77B4", lw=1.8, label="5-Stage Transient (1s ramp)")
    ax1.plot(grad_full.index, grad_full.values, color="#27AE60", lw=1.5, ls="-.", label="Gradual (3s linear ramp)")
    ax1.plot(inst_full.index, inst_full.values, color="#8E44AD", lw=1.3, ls=":", label="Instantaneous Step")
    ax1.plot(pers_full.index, pers_full.values, color="#D62728", lw=1.6, label="Persistent (no release)")

    ax1.set_xlim(0.0, 9.9)
    ax1.set_ylim(0.0, 0.85)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Vehicle Detection Recall")
    ax1.set_title("(b) Transition Ablation (YOLO26n, Fog)", loc="left", fontsize=8.4, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=6.5, frameon=True)

    plt.tight_layout(pad=0.6)
    fig.savefig(out_dir / "fig6_calibration_and_ablations.pdf")
    fig.savefig(out_dir / "fig6_calibration_and_ablations.png", dpi=220)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/kitti_v2")
    ap.add_argument("--kitti-root", default="../data/kitti")
    ap.add_argument("--out-dir", default="paper/figures")
    ap.add_argument("--models", nargs="+", default=["yolov8n", "yolo26n", "rtdetr_l"])
    args = ap.parse_args()

    set_pub_style()
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_df, dets_df = load_all_results(results_dir, args.models)
    paired_df = build_paired_table(frames_df)

    summary: dict = {
        "dataset": {},
        "clean_baseline": {},
        "corruption_peak": {},
        "severity_response": {},
        "recovery_and_idd": {},
        "paired_comparisons": {},
        "confidence_reliability": {},
        "threshold_sensitivity": {},
        "transition_ablations": {},
        "latency": {},
    }

    # Dataset stats from yolov8n clean
    c0 = frames_df[(frames_df["model"] == "yolov8n") & (frames_df["exp_group"] == "clean")]
    summary["dataset"] = {
        "n_videos": int(c0["video_id"].nunique()),
        "n_unique_frames": int(len(c0)),
        "n_gt_boxes": int(c0["n_gt"].sum()),
        "n_empty_gt_frames": int((c0["n_gt"] == 0).sum()),
        "total_frame_evaluations": int(len(frames_df)),
        "total_detection_rows": int(len(dets_df)),
    }

    # 1. Clean baseline performance + size/occlusion breakdown + latency
    for mk in args.models:
        sub = frames_df[(frames_df["model"] == mk) & (frames_df["exp_group"] == "clean")]
        v_rec = sub.groupby("video_id")["recall"].mean().values
        v_prec = sub.groupby("video_id")["precision"].mean().values
        v_rec_cls = sub.groupby("video_id")["recall_class_strict"].mean().values
        v_conf = sub.groupby("video_id")["mean_conf_all"].mean().values

        summary["clean_baseline"][mk] = {
            "recall": video_level_bootstrap_ci(v_rec),
            "precision": video_level_bootstrap_ci(v_prec),
            "recall_class_strict": video_level_bootstrap_ci(v_rec_cls),
            "mean_conf": video_level_bootstrap_ci(v_conf),
            "size_recall": {
                sz: float(sub[f"tp_{sz}"].sum() / max(1, sub[f"gt_{sz}"].sum()))
                for sz in ("small", "medium", "large")
            },
            "occlusion_recall": {
                f"occ{k}": float(sub[f"tp_occ{k}"].sum() / max(1, sub[f"gt_occ{k}"].sum()))
                for k in (0, 1, 2)
            },
        }
        all_m = frames_df[frames_df["model"] == mk]
        summary["latency"][mk] = {
            "n_evals": int(len(all_m)),
            "preprocess_median_ms": float(all_m["preprocess_ms"].median()),
            "inference_median_ms": float(all_m["inference_ms"].median()),
            "inference_p95_ms": float(all_m["inference_ms"].quantile(0.95)),
            "postprocess_median_ms": float(all_m["postprocess_ms"].median()),
            "e2e_median_ms": float(all_m["end_to_end_ms"].median()),
            "e2e_p95_ms": float(all_m["end_to_end_ms"].quantile(0.95)),
        }

    # 2. Peak corruption performance (A=1.0, sustained stage) + severity response
    for mk in args.models:
        summary["corruption_peak"][mk] = {}
        summary["severity_response"][mk] = {}
        for cond in CONDITIONS:
            sub = paired_df[
                (paired_df["model"] == mk)
                & (paired_df["exp_group"] == "transient_primary")
                & (paired_df["condition"] == cond)
                & (paired_df["stage"] == "sustained")
            ]
            v_clean = sub.groupby("video_id")["recall_clean"].mean()
            v_corr = sub.groupby("video_id")["recall"].mean()
            v_diff = (v_clean - v_corr).values
            v_rel = (100.0 * (v_clean - v_corr) / v_clean.replace(0, np.nan)).values
            v_prec = sub.groupby("video_id")["precision"].mean().values
            summary["corruption_peak"][mk][cond] = {
                "clean_recall": video_level_bootstrap_ci(v_clean.values),
                "corrupt_recall": video_level_bootstrap_ci(v_corr.values),
                "paired_drop": video_level_bootstrap_ci(v_diff),
                "relative_drop_pct": video_level_bootstrap_ci(v_rel),
                "corrupt_precision": video_level_bootstrap_ci(v_prec),
                "pct_saturated_mean": float(sub["pct_saturated"].dropna().mean()) if not sub["pct_saturated"].dropna().empty else float("nan"),
                "rms_contrast_mean": float(sub["rms_contrast"].dropna().mean()) if not sub["rms_contrast"].dropna().empty else float("nan"),
            }

            summary["severity_response"][mk][cond] = {}
            for amp in (0.25, 0.50, 0.75, 1.0):
                grp = "transient_primary" if amp == 1.0 else "severity_sweep"
                s_sub = paired_df[
                    (paired_df["model"] == mk)
                    & (paired_df["exp_group"] == grp)
                    & (paired_df["condition"] == cond)
                    & (paired_df["severity_amp"] == amp)
                    & (paired_df["stage"] == "sustained")
                ]
                vd = s_sub.groupby("video_id")["paired_diff"].mean().values
                summary["severity_response"][mk][cond][f"{amp:.2f}"] = video_level_bootstrap_ci(vd)

    # 3. Recovery latency (release & post-restoration), IDD, failure duration (for stride=1 models & restoration check for rtdetr_l)
    for mk in args.models:
        summary["recovery_and_idd"][mk] = {}
        dt_s = 0.1 if mk != "rtdetr_l" else 0.5
        for cond in CONDITIONS:
            sub = paired_df[
                (paired_df["model"] == mk)
                & (paired_df["exp_group"] == "transient_primary")
                & (paired_df["condition"] == cond)
            ].sort_values(["video_id", "seq_step"])

            idds, signeds, tfails, l_rels, l_posts = [], [], [], [], []
            n_deg, n_rec_rel, n_cens_rel, n_rec_post = 0, 0, 0, 0
            max_post_diff = 0.0

            for vid, g in sub.groupby("video_id"):
                rc = g["recall_clean"].values
                rk = g["recall"].values
                steps = g["seq_step"].values
                idd, sgn = compute_integrated_detection_deficit(rc, rk, dt_s=dt_s)
                tfail = compute_failure_duration_s(rc, rk, dt_s=dt_s, tau=0.80)
                idds.append(idd); signeds.append(sgn); tfails.append(tfail)

                # Verify post-restoration agreement (steps >= 70)
                post_mask = (steps >= 70) & np.isfinite(rc) & np.isfinite(rk)
                if np.any(post_mask):
                    max_post_diff = max(max_post_diff, float(np.max(np.abs(rc[post_mask] - rk[post_mask]))))

                if mk != "rtdetr_l":
                    out_rel = compute_recovery_latency(rc, rk, t_onset=20, t_reference=60, dt_s=0.1, tau=0.80, sustain_k=3, t_disturb_end=70)
                    out_post = compute_recovery_latency(rc, rk, t_onset=20, t_reference=70, dt_s=0.1, tau=0.80, sustain_k=3, t_disturb_end=70)
                    if out_rel.degraded:
                        n_deg += 1
                        if out_rel.recovered:
                            n_rec_rel += 1
                            l_rels.append(out_rel.latency_s)
                        if out_rel.censored:
                            n_cens_rel += 1
                    if out_post.degraded and out_post.recovered:
                        n_rec_post += 1
                        l_posts.append(out_post.latency_s)

            summary["recovery_and_idd"][mk][cond] = {
                "idd_recall_s": video_level_bootstrap_ci(idds),
                "signed_mean_diff": video_level_bootstrap_ci(signeds),
                "t_fail_s": video_level_bootstrap_ci(tfails),
                "n_degraded_videos": n_deg,
                "n_recovered_from_release": n_rec_rel,
                "n_censored_from_release": n_cens_rel,
                "l_release_s": video_level_bootstrap_ci(l_rels),
                "l_post_s": video_level_bootstrap_ci(l_posts),
                "max_abs_post_restoration_diff": max_post_diff,
            }

        # Persistent-shock censoring comparison for YOLO models
        if mk != "rtdetr_l":
            summary["transition_ablations"][mk] = {}
            for cond in ("glare", "fog"):
                # Persistent censorship check
                p_tail = paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "ablation_persistent") & (paired_df["condition"] == cond)]
                t_head = paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "transient_primary") & (paired_df["condition"] == cond) & (paired_df["seq_step"] < 60)]
                pers_df = pd.concat([t_head, p_tail], ignore_index=True).sort_values(["video_id", "seq_step"])
                n_pers_deg, n_pers_cens = 0, 0
                for vid, g in pers_df.groupby("video_id"):
                    o = compute_recovery_latency(g["recall_clean"].values, g["recall"].values, t_onset=20, t_reference=60, dt_s=0.1, tau=0.80, sustain_k=3)
                    if o.degraded:
                        n_pers_deg += 1
                        if o.censored:
                            n_pers_cens += 1

                # Matched-severity onset speed check: compare frame 50..59 (S(t)=1.0 in gradual, transient, instantaneous!)
                g_sub = paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "ablation_gradual") & (paired_df["condition"] == cond) & (paired_df["seq_step"].between(50, 59))]
                t_sub = paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "transient_primary") & (paired_df["condition"] == cond) & (paired_df["seq_step"].between(50, 59))]
                m_cmp = g_sub.merge(t_sub[["video_id", "seq_step", "recall"]], on=["video_id", "seq_step"], suffixes=("_grad", "_trans"))
                max_matched_diff = float(np.nanmax(np.abs(m_cmp["recall_grad"] - m_cmp["recall_trans"]))) if not m_cmp.empty else float("nan")

                # Gradual total IDD (over full 0..99)
                summary["transition_ablations"][mk][cond] = {
                    "persistent_n_degraded": n_pers_deg,
                    "persistent_n_right_censored": n_pers_cens,
                    "matched_peak_max_abs_diff_grad_vs_trans": max_matched_diff,
                    "gradual_ramp_mean_drop_20_49": float(
                        paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "ablation_gradual") & (paired_df["condition"] == cond) & (paired_df["seq_step"].between(20, 49))]["paired_diff"].mean()
                    ),
                    "instantaneous_mean_drop_20_29": float(
                        paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "ablation_instantaneous") & (paired_df["condition"] == cond)]["paired_diff"].mean()
                    ),
                    "transient_ramp_mean_drop_20_29": float(
                        paired_df[(paired_df["model"] == mk) & (paired_df["exp_group"] == "transient_primary") & (paired_df["condition"] == cond) & (paired_df["seq_step"].between(20, 29))]["paired_diff"].mean()
                    ),
                }

    # 4. Cross-architecture paired video-level comparisons (with ±5pp TOST equivalence test)
    for pair_key, ma, mb in [
        ("yolov8n_vs_yolo26n", "yolov8n", "yolo26n"),
        ("yolo26n_vs_rtdetr_l", "yolo26n", "rtdetr_l"),
        ("yolov8n_vs_rtdetr_l", "yolov8n", "rtdetr_l"),
    ]:
        summary["paired_comparisons"][pair_key] = {}
        for cond in CONDITIONS:
            # Restrict to common evaluated steps so comparison is strictly paired on identical frames!
            sa = paired_df[(paired_df["model"] == ma) & (paired_df["exp_group"] == "transient_primary") & (paired_df["condition"] == cond) & (paired_df["stage"] == "sustained")]
            sb = paired_df[(paired_df["model"] == mb) & (paired_df["exp_group"] == "transient_primary") & (paired_df["condition"] == cond) & (paired_df["stage"] == "sustained")]
            common_steps = sorted(set(sa["seq_step"]).intersection(set(sb["seq_step"])))
            va = sa[sa["seq_step"].isin(common_steps)].groupby("video_id")["paired_diff"].mean()
            vb = sb[sb["seq_step"].isin(common_steps)].groupby("video_id")["paired_diff"].mean()
            vids = sorted(set(va.index).intersection(set(vb.index)))
            summary["paired_comparisons"][pair_key][cond] = paired_model_comparison(
                [va[v] for v in vids], [vb[v] for v in vids], equivalence_margin=0.05, n_boot=10_000, seed=2026
            )

    # 5. Confidence reliability, selection bias, ECE, Spearman, and operational Divergence P_div
    for mk in args.models:
        summary["confidence_reliability"][mk] = {}
        # Clean ECE
        d_clean = dets_df[(dets_df["model"] == mk) & (dets_df["exp_group"] == "clean") & (dets_df["confidence"] >= 0.25)]
        clean_ece = compute_detection_ece(d_clean["confidence"].values, d_clean["is_tp"].values, n_bins=10)

        # Clean Spearman across videos
        c_sub = frames_df[(frames_df["model"] == mk) & (frames_df["exp_group"] == "clean")]
        rhos_clean = [compute_spearman_conf_recall(g["mean_conf_all"].values, g["recall"].values)[0] for _, g in c_sub.groupby("video_id")]

        summary["confidence_reliability"][mk]["clean"] = {
            "ece": clean_ece["ece"],
            "n_detections": clean_ece["n_detections"],
            "spearman_rho": video_level_bootstrap_ci(rhos_clean),
            "mean_conf_all": float(c_sub["mean_conf_all"].mean()),
            "mean_conf_tp": float(c_sub["mean_conf_tp"].mean()),
            "mean_conf_fp": float(c_sub["mean_conf_fp"].mean()),
        }

        for cond in CONDITIONS:
            sub = paired_df[
                (paired_df["model"] == mk)
                & (paired_df["exp_group"] == "transient_primary")
                & (paired_df["condition"] == cond)
                & (paired_df["stage"] == "sustained")
            ]
            d_sub = dets_df[
                (dets_df["model"] == mk)
                & (dets_df["exp_group"] == "transient_primary")
                & (dets_df["condition"] == cond)
                & (dets_df["stage"] == "sustained")
                & (dets_df["confidence"] >= 0.25)
            ]
            ece_c = compute_detection_ece(d_sub["confidence"].values, d_sub["is_tp"].values, n_bins=10)
            div = compute_confidence_recall_divergence(
                sub["mean_conf_all_clean"].values, sub["mean_conf_all"].values,
                sub["recall_clean"].values, sub["recall"].values, sub["n_pred"].values,
                alpha_conf=0.90, beta_recall=0.50,
            )
            # Video-level divergence CI
            v_pdiv = []
            v_mwarn = []
            v_empty = []
            v_rhos = []
            for vid, g in sub.groupby("video_id"):
                dv = compute_confidence_recall_divergence(
                    g["mean_conf_all_clean"].values, g["mean_conf_all"].values,
                    g["recall_clean"].values, g["recall"].values, g["n_pred"].values,
                )
                v_pdiv.append(dv["p_div_nonempty"])
                v_mwarn.append(dv["missed_warning_rate"])
                v_empty.append(dv["empty_pred_rate"])
                v_rhos.append(compute_spearman_conf_recall(g["mean_conf_all"].values, g["recall"].values)[0])

            # High-confidence FP count (conf >= 0.50 and is_tp == 0)
            hc_fp_rate = float(np.mean((d_sub["confidence"] >= 0.50) & (d_sub["is_tp"] == 0))) if len(d_sub) > 0 else float("nan")

            summary["confidence_reliability"][mk][cond] = {
                "ece": ece_c["ece"],
                "n_detections": ece_c["n_detections"],
                "high_conf_fp_fraction": hc_fp_rate,
                "mean_conf_all_clean": float(sub["mean_conf_all_clean"].mean()),
                "mean_conf_all_corrupt": float(sub["mean_conf_all"].mean()),
                "mean_conf_tp_corrupt": float(sub["mean_conf_tp"].mean()),
                "mean_conf_fp_corrupt": float(sub["mean_conf_fp"].mean()),
                "mean_n_pred_clean": float(sub["n_pred_clean"].mean()),
                "mean_n_pred_corrupt": float(sub["n_pred"].mean()),
                "pooled_divergence": div,
                "video_p_div_nonempty": video_level_bootstrap_ci(v_pdiv),
                "video_missed_warning_rate": video_level_bootstrap_ci(v_mwarn),
                "video_empty_rate": video_level_bootstrap_ci(v_empty),
                "spearman_rho": video_level_bootstrap_ci(v_rhos),
            }

    # 6. Post-hoc confidence-threshold sensitivity (conf in {0.10, 0.25, 0.50}) on YOLO26n & YOLOv8n
    for mk in ("yolov8n", "yolo26n"):
        summary["threshold_sensitivity"][mk] = {}
        d_m = dets_df[dets_df["model"] == mk]
        f_clean_gt = frames_df[(frames_df["model"] == mk) & (frames_df["exp_group"] == "clean")][["video_id", "seq_step", "n_gt"]]
        for c_thr in (0.10, 0.25, 0.50):
            # Pooled recall on clean & peak fog/glare from saved detections
            dc = d_m[(d_m["exp_group"] == "clean") & (d_m["confidence"] >= c_thr)]
            total_gt = float(f_clean_gt["n_gt"].sum())
            clean_tp = float(dc["is_tp"].sum())
            clean_r = clean_tp / max(1.0, total_gt)
            thr_rec = {"clean_pooled_recall": clean_r}
            for cond in CONDITIONS:
                dp = d_m[(d_m["exp_group"] == "transient_primary") & (d_m["condition"] == cond) & (d_m["stage"] == "sustained") & (d_m["confidence"] >= c_thr)]
                peak_gt = float(f_clean_gt[f_clean_gt["seq_step"].between(30, 59)]["n_gt"].sum())
                clean_peak_tp = float(d_m[(d_m["exp_group"] == "clean") & (d_m["seq_step"].between(30, 59)) & (d_m["confidence"] >= c_thr)]["is_tp"].sum())
                rc_p = clean_peak_tp / max(1.0, peak_gt)
                rk_p = float(dp["is_tp"].sum()) / max(1.0, peak_gt)
                thr_rec[cond] = {"clean_r": rc_p, "corrupt_r": rk_p, "drop_pp": (rc_p - rk_p) * 100.0}
            summary["threshold_sensitivity"][mk][f"{c_thr:.2f}"] = thr_rec

    out_json = results_dir / "analysis_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved complete statistical summary to {out_json}")

    # Generate all 6 publication vector figures
    make_fig1_framework(out_dir)
    make_fig2_schedule_and_grid(Path(args.kitti_root), out_dir)
    make_fig3_paired_trajectories(frames_df, out_dir)
    make_fig4_severity_and_comparison(paired_df, summary, out_dir)
    make_fig5_confidence_divergence(frames_df, out_dir)
    make_fig6_calibration_and_ablations(frames_df, dets_df, out_dir)
    print(f"Saved all 6 vector PDF/PNG figures to {out_dir}")


if __name__ == "__main__":
    main()
