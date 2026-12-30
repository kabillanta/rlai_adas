"""Dataset loaders with verified frame-to-annotation alignment for KITTI Tracking and BDD100K MOT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd


# 18 KITTI Tracking 2D sequences with >= 100 frames and vehicle presence across baseline, peak, and restoration.
# Sequence 0018 starts at frame 60 because frames 0..19 contain zero annotated vehicles.
KITTI_DEFAULT_WINDOWS: Dict[str, int] = {
    "0000": 0,
    "0001": 0,
    "0002": 0,
    "0003": 0,
    "0004": 0,
    "0005": 0,
    "0006": 0,
    "0007": 0,
    "0008": 0,
    "0009": 0,
    "0010": 0,
    "0011": 0,
    "0014": 0,
    "0015": 0,
    "0016": 0,
    "0018": 60,
    "0019": 0,
    "0020": 0,
}

KITTI_VEHICLE_MAP: Dict[str, str] = {
    "Car": "car",
    "Van": "car",      # COCO has no separate Van class; standard KITTI->COCO mapping groups Van with car
    "Truck": "truck",
}

COCO_VEHICLE_CLASS_MAP: Dict[int, str] = {
    2: "car",
    5: "bus",
    7: "truck",
}


@dataclass(frozen=True)
class GroundTruthBox:
    x1: float
    y1: float
    x2: float
    y2: float
    category: str          # normalized class: "car", "bus", "truck"
    raw_category: str      # dataset raw label, e.g., "Car", "Van", "Truck"
    track_id: int = -1
    truncation: float = 0.0
    occlusion: int = -1    # KITTI: 0=visible, 1=partly, 2=largely, 3=unknown

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def size_bucket(self) -> str:
        a = self.area
        if a < 32.0 * 32.0:
            return "small"
        if a < 96.0 * 96.0:
            return "medium"
        return "large"


@dataclass(frozen=True)
class AnnotatedFrame:
    video_id: str
    seq_step: int          # 0..N-1 within the evaluation window
    source_frame_id: int   # exact frame index in the source dataset
    timestamp_s: float
    image_path: Path
    gt_boxes: Tuple[GroundTruthBox, ...]
    dontcare_boxes: Tuple[Tuple[float, float, float, float], ...] = ()


def load_kitti_tracking_sequences(
    kitti_root: str | Path,
    seq_windows: Optional[Dict[str, int]] = None,
    window_length: int = 100,
    fps: float = 10.0,
    min_box_height_px: float = 0.0,
) -> Dict[str, List[AnnotatedFrame]]:
    """Load 1:1 human-annotated KITTI Tracking 2D sequences with strict path & frame verification."""
    root = Path(kitti_root)
    windows = seq_windows if seq_windows is not None else KITTI_DEFAULT_WINDOWS
    sequences: Dict[str, List[AnnotatedFrame]] = {}

    for seq_id, start_frame in windows.items():
        label_file = root / "training" / "label_02" / f"{seq_id}.txt"
        img_dir = root / "training" / "image_02" / seq_id
        if not label_file.exists():
            raise FileNotFoundError(f"Missing KITTI label file: {label_file}")

        gt_by_frame: Dict[int, List[GroundTruthBox]] = {}
        dc_by_frame: Dict[int, List[Tuple[float, float, float, float]]] = {}

        for line in label_file.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 10:
                continue
            frame_idx = int(parts[0])
            if frame_idx < start_frame or frame_idx >= start_frame + window_length:
                continue
            track_id = int(parts[1])
            raw_cat = parts[2]
            trunc = float(parts[3])
            occ = int(parts[4])
            x1, y1, x2, y2 = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])

            if raw_cat == "DontCare":
                dc_by_frame.setdefault(frame_idx, []).append((x1, y1, x2, y2))
                continue
            if raw_cat not in KITTI_VEHICLE_MAP:
                continue
            if (y2 - y1) < min_box_height_px:
                continue
            gt_by_frame.setdefault(frame_idx, []).append(
                GroundTruthBox(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    category=KITTI_VEHICLE_MAP[raw_cat],
                    raw_category=raw_cat,
                    track_id=track_id,
                    truncation=trunc,
                    occlusion=occ,
                )
            )

        frames: List[AnnotatedFrame] = []
        for step in range(window_length):
            src_idx = start_frame + step
            img_path = img_dir / f"{src_idx:06d}.png"
            if not img_path.exists():
                raise FileNotFoundError(f"Missing KITTI frame image: {img_path}")
            frames.append(
                AnnotatedFrame(
                    video_id=seq_id,
                    seq_step=step,
                    source_frame_id=src_idx,
                    timestamp_s=step / fps,
                    image_path=img_path,
                    gt_boxes=tuple(gt_by_frame.get(src_idx, [])),
                    dontcare_boxes=tuple(dc_by_frame.get(src_idx, [])),
                )
            )
        sequences[seq_id] = frames

    return sequences


def map_mot_index_to_video_frame(
    mot_frame_index: int,
    video_fps: float = 30.0,
    mot_fps: float = 5.0,
) -> int:
    """Correctly align a 5 FPS BDD100K MOT annotation index to its corresponding 30 FPS raw video frame.

    Fixes the 6x temporal drift bug in original phase1_data_engine.py + phase2_recall_benchmark.py,
    where raw 30 FPS frame_id (0..149 = 0..5s) was joined directly against 5 FPS MOT frameIndex (0..149 = 0..30s).
    """
    if mot_frame_index < 0:
        raise ValueError("mot_frame_index must be non-negative")
    if video_fps <= 0 or mot_fps <= 0:
        raise ValueError("FPS values must be positive")
    ratio = video_fps / mot_fps
    return int(round(mot_frame_index * ratio))


def map_video_frame_to_mot_index(
    video_frame_idx: int,
    video_fps: float = 30.0,
    mot_fps: float = 5.0,
    tolerance_s: float = 0.02,
) -> Optional[int]:
    """Return the exact matching MOT annotation index for a raw video frame, or None if unannotated."""
    if video_frame_idx < 0:
        raise ValueError("video_frame_idx must be non-negative")
    t_video = video_frame_idx / video_fps
    nearest_mot = int(round(t_video * mot_fps))
    t_mot = nearest_mot / mot_fps
    if abs(t_video - t_mot) <= tolerance_s:
        return nearest_mot
    return None


def load_bdd100k_mot_labels(
    mot_csv_path: str | Path,
    allowed_categories: Tuple[str, ...] = ("car", "bus", "truck"),
) -> Dict[Tuple[str, int], List[GroundTruthBox]]:
    """Load BDD100K MOT CSV labels indexed strictly by (videoName, mot_frameIndex)."""
    df = pd.read_csv(mot_csv_path)
    required_cols = {"videoName", "frameIndex", "category", "box2d.x1", "box2d.y1", "box2d.x2", "box2d.y2"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"BDD100K MOT CSV missing required columns: {sorted(missing)}")

    df = df[df["category"].isin(allowed_categories)].copy()
    df["frameIndex"] = df["frameIndex"].astype(int)

    c_vid = df.columns.get_loc("videoName")
    c_fidx = df.columns.get_loc("frameIndex")
    c_cat = df.columns.get_loc("category")
    c_x1 = df.columns.get_loc("box2d.x1")
    c_y1 = df.columns.get_loc("box2d.y1")
    c_x2 = df.columns.get_loc("box2d.x2")
    c_y2 = df.columns.get_loc("box2d.y2")
    c_id = df.columns.get_loc("id") if "id" in df.columns else None

    index: Dict[Tuple[str, int], List[GroundTruthBox]] = {}
    for row in df.itertuples(index=False, name=None):
        key = (str(row[c_vid]), int(row[c_fidx]))
        box = GroundTruthBox(
            x1=float(row[c_x1]),
            y1=float(row[c_y1]),
            x2=float(row[c_x2]),
            y2=float(row[c_y2]),
            category=str(row[c_cat]),
            raw_category=str(row[c_cat]),
            track_id=int(row[c_id]) if c_id is not None and pd.notna(row[c_id]) else -1,
        )
        index.setdefault(key, []).append(box)
    return index
