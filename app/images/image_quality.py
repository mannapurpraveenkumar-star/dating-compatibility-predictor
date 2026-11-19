"""Image quality: brightness, contrast and sharpness, and the warnings shown for them.

Sharpness is the VARIANCE OF THE LAPLACIAN, a standard blur measure: the
Laplacian filter responds to edges, so a sharp image has many strong edge
values (high variance) and a blurry one has few (low variance). The region is
resized to 128 px wide first, so large and small faces give comparable values.
"""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face


def grey_stats(bgr: np.ndarray) -> dict[str, float]:
    """Brightness, contrast and sharpness of an image region.

    Sharpness is the variance of the Laplacian measured after resizing to a
    fixed width (128 px), so values are comparable between large and small faces.
    """
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if grey.shape[1] != 128:
        new_h = max(1, round(grey.shape[0] * 128 / grey.shape[1]))
        grey = cv2.resize(grey, (128, new_h), interpolation=cv2.INTER_AREA)
    return {
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "sharpness": float(cv2.Laplacian(grey, cv2.CV_64F).var()),
    }


def quality_flags(stats: dict[str, float], *, face: Face | None = None) -> list[str]:
    flags: list[str] = []
    if stats["brightness"] < config.DARK_MEAN:
        flags.append("Dark")
    elif stats["brightness"] > config.BRIGHT_MEAN:
        flags.append("Over-exposed")
    if stats["contrast"] < config.LOW_CONTRAST_STD:
        flags.append("Low contrast")
    if stats["sharpness"] < config.BLUR_LAPLACIAN_VAR:
        flags.append("Possibly blurred")
    if face is not None:
        if min(face.w, face.h) < config.MIN_FACE_SIDE_FOR_QUALITY:
            flags.append("Small face")
        if face.score < config.LOW_CONFIDENCE:
            flags.append("Low detection confidence")
    return flags
