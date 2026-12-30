"""Unified, strictly stateless multi-family detector wrapper (YOLOv8n, YOLO26n, RT-DETR-L)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import time
import numpy as np
import torch
from ultralytics import YOLO, RTDETR

from .datasets import COCO_VEHICLE_CLASS_MAP
from .matching import PredictedBox


MODEL_REGISTRY: Dict[str, Tuple[str, str]] = {
    "yolov8n": ("yolo", "yolov8n.pt"),
    "yolo26n": ("yolo", "yolo26n.pt"),
    "rtdetr_l": ("rtdetr", "rtdetr-l.pt"),
}


@dataclass(frozen=True)
class DetectionOutput:
    predictions: Tuple[PredictedBox, ...]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    end_to_end_ms: float


class StatelessVehicleDetector:
    """Strictly single-frame stateless wrapper ensuring symmetric evaluation across architectures."""

    def __init__(
        self,
        model_key: str,
        device: str = "cpu",
        imgsz: int = 640,
        min_conf_store: float = 0.05,
        iou_nms: float = 0.70,
        warmup_iters: int = 3,
    ) -> None:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model_key {model_key!r}; expected one of {list(MODEL_REGISTRY)}")
        family, weights = MODEL_REGISTRY[model_key]
        self.model_key = model_key
        self.family = family
        self.weights = weights
        self.device = device
        self.imgsz = imgsz
        self.min_conf_store = min_conf_store
        self.iou_nms = iou_nms

        self.model = RTDETR(weights) if family == "rtdetr" else YOLO(weights)

        # Warm-up passes for stable latency profiling
        dummy = np.zeros((375, 1242, 3), dtype=np.uint8)
        for _ in range(warmup_iters):
            self.predict(dummy)

    def predict(self, image_rgb: np.ndarray) -> DetectionOutput:
        """Run strictly stateless single-frame inference on an RGB uint8 image."""
        # Ultralytics expects BGR numpy arrays when passed directly as OpenCV ndarray
        img_bgr = image_rgb[:, :, ::-1]
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = self.model.predict(
            img_bgr,
            imgsz=self.imgsz,
            conf=self.min_conf_store,
            iou=self.iou_nms,
            device=self.device,
            verbose=False,
        )[0]

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        preds: List[PredictedBox] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.detach().cpu().numpy()
            confs = res.boxes.conf.detach().cpu().numpy()
            clss = res.boxes.cls.detach().cpu().numpy()
            for box, conf, cls_id in zip(xyxy, confs, clss):
                cid = int(cls_id)
                if cid in COCO_VEHICLE_CLASS_MAP:
                    preds.append(
                        PredictedBox(
                            x1=float(box[0]),
                            y1=float(box[1]),
                            x2=float(box[2]),
                            y2=float(box[3]),
                            confidence=float(conf),
                            category=COCO_VEHICLE_CLASS_MAP[cid],
                            raw_class_id=cid,
                        )
                    )

        speed = getattr(res, "speed", {}) or {}
        return DetectionOutput(
            predictions=tuple(preds),
            preprocess_ms=float(speed.get("preprocess", 0.0)),
            inference_ms=float(speed.get("inference", e2e_ms)),
            postprocess_ms=float(speed.get("postprocess", 0.0)),
            end_to_end_ms=float(e2e_ms),
        )
