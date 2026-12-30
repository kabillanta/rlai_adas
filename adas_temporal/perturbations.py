"""Deterministic, seeded 5-stage temporal perturbation engine for ADAS vision evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal
import hashlib
import cv2
import numpy as np


ConditionName = Literal["glare", "fog", "blur", "rain"]
ScheduleMode = Literal["transient", "persistent", "instantaneous", "static"]


@dataclass(frozen=True)
class TemporalSchedule:
    """5-stage temporal disturbance schedule S(t) in [0, amplitude].

    Stages for mode='transient':
      1. Clean baseline:        t < t0                   -> 0
      2. Onset ramp:            t0 <= t < t1             -> A * ((t - t0)/(t1 - t0))^p_onset
      3. Sustained peak hold:   t1 <= t < t2             -> A
      4. Release ramp:          t2 <= t < t3             -> A * ((t3 - t)/(t3 - t2))^q_release
      5. Post-shock clean:      t >= t3                  -> 0
    """
    t0: int = 20
    t1: int = 30
    t2: int = 60
    t3: int = 70
    amplitude: float = 1.0
    p_onset: float = 2.0
    q_release: float = 2.0
    mode: ScheduleMode = "transient"

    def intensity(self, t: int) -> float:
        a = float(self.amplitude)
        if a <= 0.0:
            return 0.0
        if self.mode == "static":
            return a
        if self.mode == "instantaneous":
            return a if self.t0 <= t < self.t2 else 0.0
        if self.mode == "persistent":
            if t < self.t0:
                return 0.0
            if t < self.t1:
                if self.t1 == self.t0:
                    return a
                frac = (t - self.t0) / float(self.t1 - self.t0)
                return a * (frac ** self.p_onset)
            return a
        # Default: 5-stage transient lifecycle
        if t < self.t0:
            return 0.0
        if t < self.t1:
            if self.t1 == self.t0:
                return a
            frac = (t - self.t0) / float(self.t1 - self.t0)
            return a * (frac ** self.p_onset)
        if t < self.t2:
            return a
        if t < self.t3:
            if self.t3 == self.t2:
                return 0.0
            frac = (self.t3 - t) / float(self.t3 - self.t2)
            return a * (frac ** self.q_release)
        return 0.0

    def stage_label(self, t: int) -> str:
        if self.mode == "static":
            return "sustained"
        if t < self.t0:
            return "baseline"
        if self.mode == "instantaneous":
            return "sustained" if t < self.t2 else "restored"
        if t < self.t1:
            return "onset"
        if self.mode == "persistent":
            return "sustained"
        if t < self.t2:
            return "sustained"
        if t < self.t3:
            return "release"
        return "restored"


def _stable_seed(base_seed: int, seq_id: str, condition: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{seq_id}:{condition}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _apply_glare(image_rgb: np.ndarray, s: float) -> np.ndarray:
    """Physically motivated overexposure + horizon solar bloom with progressive pixel clipping."""
    img = image_rgb.astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Solar bloom centered near upper-center road horizon (tunnel-exit forward sun geometry)
    cx, cy = 0.52 * w, 0.30 * h
    sx, sy = 0.34 * w, 0.30 * h
    bloom = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))

    gain = 1.0 + 1.15 * s
    global_offset = 65.0 * s
    bloom_offset = 155.0 * s * bloom[..., None]
    out = img * gain + global_offset + bloom_offset
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_fog(image_rgb: np.ndarray, s: float) -> np.ndarray:
    """Koschmieder-inspired depth-proxy atmospheric contrast attenuation.

    Strictly preserves the clean image when s == 0 (transmission tau == 1.0).
    """
    img = image_rgb.astype(np.float32)
    h, w = img.shape[:2]
    # Depth proxy peaks near the road horizon (y ~ 0.42 * h) and decreases toward the near hood/bottom.
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    d_proxy = 0.45 + 0.55 * np.exp(-((y_norm - 0.42) / 0.35) ** 2)
    beta = 2.65 * s
    tau = np.exp(-beta * d_proxy)[..., None]
    airlight = 232.0
    out = img * tau + (1.0 - tau) * airlight
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_motion_blur(image_rgb: np.ndarray, s: float, angle_deg: float = 0.0) -> np.ndarray:
    """Deterministic linear directional motion blur with odd kernel size k(s) = 2*round(12*s) + 1."""
    k = 2 * int(round(12.0 * s)) + 1
    if k <= 1:
        return image_rgb.copy()
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    if angle_deg != 0.0:
        center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
        rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel_sum = float(kernel.sum())
    if kernel_sum > 0:
        kernel /= kernel_sum
    return cv2.filter2D(image_rgb, -1, kernel, borderType=cv2.BORDER_REFLECT_101)


def _apply_rain(
    image_rgb: np.ndarray,
    s: float,
    frame_idx: int,
    seed: int,
) -> np.ndarray:
    """Deterministic, temporally coherent slanted rain streaks + atmospheric mist + slight darkening."""
    img = image_rgb.astype(np.float32)
    h, w = img.shape[:2]

    # Mild atmospheric mist and overcast darkening proportional to severity
    if s > 0.05:
        sigma = 1.15 * s
        ksize = 2 * max(1, int(round(2 * sigma))) + 1
        mist = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)
        img = (1.0 - 0.35 * s) * img + (0.35 * s) * mist
        img = img * (1.0 - 0.16 * s) + (20.0 * s)

    # Temporally coherent advected rain streaks seeded per sequence
    rng = np.random.default_rng(seed)
    max_drops = 1800
    n_drops = max(1, int(round(max_drops * s)))
    x0 = rng.uniform(0, w, size=max_drops)
    y0 = rng.uniform(0, h, size=max_drops)
    speeds = rng.uniform(28.0, 48.0, size=max_drops)
    slant_dx = -0.22  # ~-12.4 degrees consistent slant

    streak_len = 10.0 + 18.0 * s
    thickness = 2 if s >= 0.70 else 1

    overlay = np.zeros((h, w), dtype=np.float32)
    ys = (y0[:n_drops] + speeds[:n_drops] * frame_idx) % h
    xs = (x0[:n_drops] + slant_dx * speeds[:n_drops] * frame_idx) % w

    for xi, yi in zip(xs, ys):
        x1, y1 = int(xi), int(yi)
        x2 = int(xi + slant_dx * streak_len)
        y2 = int(yi + streak_len)
        cv2.line(overlay, (x1, y1), (x2, y2), color=1.0, thickness=thickness, lineType=cv2.LINE_AA)

    alpha = 0.42 * s
    rain_color = 225.0
    mask = (overlay * alpha)[..., None]
    out = img * (1.0 - mask) + rain_color * mask
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_perturbation(
    image_rgb: np.ndarray,
    condition: ConditionName,
    severity: float,
    frame_idx: int = 0,
    seq_id: str = "seq0",
    base_seed: int = 2026,
) -> np.ndarray:
    """Apply a reproducible photometric perturbation; strictly identity at severity <= 0."""
    s = float(np.clip(severity, 0.0, 1.0))
    if s <= 0.0:
        return image_rgb.copy()

    if condition == "glare":
        return _apply_glare(image_rgb, s)
    if condition == "fog":
        return _apply_fog(image_rgb, s)
    if condition == "blur":
        return _apply_motion_blur(image_rgb, s)
    if condition == "rain":
        return _apply_rain(image_rgb, s, frame_idx=frame_idx, seed=_stable_seed(base_seed, seq_id, condition))
    raise ValueError(f"Unknown condition: {condition}")


def measure_image_diagnostics(image_rgb: np.ndarray) -> Dict[str, float]:
    """Quantify objective physical image statistics (saturation, luminance, RMS contrast, sharpness)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    pct_saturated = float(np.mean(np.max(image_rgb, axis=2) >= 250)) * 100.0
    mean_luma = float(np.mean(gray))
    rms_contrast = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return {
        "pct_saturated": round(pct_saturated, 3),
        "mean_luma": round(mean_luma, 3),
        "rms_contrast": round(rms_contrast, 3),
        "laplacian_var": round(lap_var, 3),
    }
