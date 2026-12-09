"""Bounded, straight-alpha transparency operations. No model imports."""
from __future__ import annotations

import cv2
import numpy as np

MAX_PIXELS = 4_194_304
MAX_TEMPORAL_BATCH_PIXELS = 4 * MAX_PIXELS


def stabilize_opacity(rgb: np.ndarray, alpha: np.ndarray, radius: int = 3,
                      strength: float = .75, threshold: float = .12) -> tuple[np.ndarray, dict]:
    """Blend uncertain pixels with the previous raw matte, aligned to the current frame."""
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or alpha.shape != rgb.shape[:-1]:
        raise ValueError("Expected sequential BHWC RGB and matching BHW foreground opacity")
    if not 0 < alpha.size <= MAX_TEMPORAL_BATCH_PIXELS:
        raise ValueError("Use consecutive batches of at most 16 Mi pixels with one overlapping frame")
    if not 0 <= strength <= 1 or not 0 <= threshold <= 1 or type(radius) is not int or not 1 <= radius <= 16:
        raise ValueError("Invalid temporal refinement parameters")
    height, width = alpha.shape[1:]
    y, x = np.indices((height, width), dtype=np.float32)
    result = alpha.copy()
    previous = None
    changed = 0
    rejected = 0
    for i, (frame, opacity) in enumerate(zip(rgb, alpha)):
        validate(frame, opacity)
        gray = np.rint(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
        if previous is not None and strength > 0:
            flow = cv2.calcOpticalFlowFarneback(gray, previous, None, .5, 3, 15, 3, 5, 1.2, 0)
            mx, my = x + flow[..., 0], y + flow[..., 1]
            warped = cv2.remap(previous, mx, my, cv2.INTER_LINEAR)
            residual = np.abs(gray.astype(np.float32) - warped) / 255
            if float(np.mean(residual)) > .16:
                rejected += 1
            else:
                prior = cv2.remap(alpha[i - 1], mx, my, cv2.INTER_LINEAR)
                valid = ((mx >= 0) & (mx <= width - 1) & (my >= 0) & (my <= height - 1)
                         & (residual <= threshold) & (np.abs(prior - opacity) <= .4))
                # Certain foreground/background stay as supplied, including newly uncovered areas.
                edge = (trimap_from_alpha(opacity, radius) == 128) & (opacity > .01) & (opacity < .99)
                use = valid & edge
                result[i, use] += strength * (prior[use] - opacity[use])
                changed += int(np.count_nonzero(result[i] != opacity))
        previous = gray
    return result, {"frames": len(alpha), "changed_opacity_pixels": changed,
                    "rejected_frame_pairs": rejected, "source_rgb_preserved": True,
                    "method": "motion-aligned previous raw opacity; uncertain pixels only"}


def validate(rgb: np.ndarray, alpha: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or alpha.shape != rgb.shape[:2]:
        raise ValueError("Expected HWC RGB and matching HW opacity")
    if not 0 < alpha.size <= MAX_PIXELS:
        raise ValueError("Process one image at a time, at most 4 Mi pixels")
    for value in (rgb, alpha):
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Expected finite float32 image and opacity")
        if value.min() < 0 or value.max() > 1:
            raise ValueError("RGB and opacity must be in [0, 1]")


def trimap_from_alpha(alpha: np.ndarray, radius: int = 3) -> np.ndarray:
    """Unknown band includes every partial-opacity pixel and hard boundaries."""
    if alpha.ndim != 2 or not 0 < alpha.size <= MAX_PIXELS:
        raise ValueError("Invalid opacity geometry")
    if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("Invalid opacity values")
    if type(radius) is not int or not 1 <= radius <= 16:
        raise ValueError("Trimap radius must be 1..16")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    fg = cv2.erode((alpha >= .99).astype(np.uint8), kernel)
    bg = cv2.erode((alpha <= .01).astype(np.uint8), kernel)
    tri = np.full(alpha.shape, 128, np.uint8)
    tri[fg != 0] = 255
    tri[bg != 0] = 0
    return tri


def refine_edges(rgb: np.ndarray, alpha: np.ndarray, radius: int = 3,
                 strength: float = .75, threshold: float = .12,
                 repair: bool = True) -> tuple[np.ndarray, dict]:
    """Advisory local colour discrepancy and optional correction.

    Alpha is never modified. Only partial-opacity pixels near opaque interior
    are eligible. A colour discrepancy is not proof of background spill;
    review textured and translucent subjects before accepting.
    """
    validate(rgb, alpha)
    if type(radius) is not int or not 1 <= radius <= 16:
        raise ValueError("Edge radius must be 1..16")
    if not 0 <= strength <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid edge correction parameters")
    core = (alpha >= .99).astype(np.float32)
    partial = (alpha > .01) & (alpha < .99)
    k = (2 * radius + 1,) * 2
    weights = cv2.boxFilter(core, -1, k, normalize=False)
    eligible = partial & (weights > 0)
    count = int(np.count_nonzero(eligible))
    report = {"partial_pixels": int(np.count_nonzero(partial)),
              "eligible_pixels": count, "suspect_pixels": 0,
              "changed_pixels": 0, "alpha_preserved": True,
              "method": "local opaque-neighbour colour discrepancy; heuristic"}
    if not count:
        return rgb, report
    # Only store reference RGB for candidate pixels; channel scratch is reused.
    refs = np.empty((count, 3), np.float32)
    denom = weights[eligible]
    for channel in range(3):
        summed = cv2.boxFilter(rgb[..., channel] * core, -1, k, normalize=False)
        refs[:, channel] = summed[eligible] / denom
    current = rgb[eligible]
    delta = np.max(np.abs(current - refs), axis=1)
    suspect = delta > threshold
    report["suspect_pixels"] = int(np.count_nonzero(suspect))
    report["mean_discrepancy"] = float(delta.mean())
    if not repair or strength == 0 or not suspect.any():
        return rgb, report
    result = rgb.copy()
    # Conservative: attenuate the correction as opacity approaches one.
    weight = strength * (1 - alpha[eligible][suspect, None])
    current[suspect] += (refs[suspect] - current[suspect]) * weight
    result[eligible] = current
    report["changed_pixels"] = int(np.count_nonzero(suspect))
    return result, report
