"""Cut a face out of a photo, for the models and for the website's thumbnails."""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face


def face_region(image: np.ndarray, face: Face) -> np.ndarray:
    """Exactly the detector's box, no margin."""
    return image[face.y : face.y + face.h, face.x : face.x + face.w]


def crop_face(image: np.ndarray, face: Face, size: int = config.CROP_SIZE, margin: float | None = None) -> np.ndarray:
    """Square crop around the face with a margin, padded if it runs off the edge."""
    margin = config.CROP_MARGIN if margin is None else margin
    side = max(face.w, face.h) * (1 + 2 * margin)
    half = side / 2
    x0, y0 = int(round(face.cx - half)), int(round(face.cy - half))
    x1, y1 = int(round(face.cx + half)), int(round(face.cy + half))
    h, w = image.shape[:2]
    pad = (max(0, -y0), max(0, y1 - h), max(0, -x0), max(0, x1 - w))
    region = image[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if any(pad):
        region = cv2.copyMakeBorder(region, *pad, cv2.BORDER_CONSTANT, value=(40, 30, 35))
    return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA)


def square_crop(image: np.ndarray, face: Face, size: int, scale: float) -> np.ndarray:
    """Square crop centred on the face, ``scale`` times the face size, resized to ``size``."""
    side = max(face.w, face.h) * scale
    k = size / side
    m = np.float32([[k, 0, size / 2 - face.cx * k], [0, k, size / 2 - face.cy * k]])
    return cv2.warpAffine(image, m, (size, size), borderValue=0)
