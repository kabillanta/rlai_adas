#!/usr/bin/env python3
"""One-command CLI to execute the audited 5-stage BDD100K MOT benchmark on a local RTX 4060."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adas_temporal.rtx4060_bdd100k import run_bdd100k_rtx_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description="Run audited paired 5-stage BDD100K MOT benchmark on local GPU.")
    ap.add_argument("--video-dir", required=True, help="Path to BDD100K video folder (e.g. bdd100k/videos/train)")
    ap.add_argument("--mot-csv", required=True, help="Path to BDD100K 5 FPS mot_labels.csv")
    ap.add_argument("--out-dir", default="results/bdd100k_rtx4060", help="Output directory for logs & alignment checks")
    ap.add_argument("--models", nargs="+", default=["yolov8n", "yolo26n", "rtdetr_l"])
    ap.add_argument("--max-videos", type=int, default=100)
    ap.add_argument("--mot-frames", type=int, default=150, help="Annotated 5 FPS frames per video (150 = 30.0 s)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--device", default=None, help="cuda:0 or cpu (auto-detected if omitted)")
    args = ap.parse_args()

    out = run_bdd100k_rtx_benchmark(
        video_dir=args.video_dir,
        mot_labels_csv=args.mot_csv,
        output_dir=args.out_dir,
        models=args.models,
        max_videos=args.max_videos,
        mot_window_length=args.mot_frames,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )
    print(f"Completed BDD100K benchmark. Logs and visual alignment checks saved in: {out}")


if __name__ == "__main__":
    main()
