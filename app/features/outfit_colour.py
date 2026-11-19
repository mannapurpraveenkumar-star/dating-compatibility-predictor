"""Outfit colour: the main colour of each person's clothes. NO machine learning here.

HOW IT WORKS (classic algorithms, written by us)
  1. Take a box just below the face, where the chest usually is: 1.3 to 2.1
     face-heights below the top of the face, 1.4 face-widths wide. If less than
     OUTFIT_MIN_VISIBLE of that box is inside the photo, the outfit is "not visible".
  2. Convert its pixels to CIELAB colour space. CIELAB is designed so that equal
     distances look equally different to the human eye (unlike RGB).
  3. K-MEANS CLUSTERING (k = 3) groups the pixels into 3 colours; the biggest
     group is the outfit colour. This ignores patterns, shadows and bits of
     background.
  4. Name it in plain English (red, navy, beige ...) from its hue, saturation
     and brightness.

Two outfits are compared by COLOUR DIFFERENCE, Delta E (CIE76): the straight-line
distance between the two CIELAB colours. About 2.3 is just noticeable; 18+ is
clearly different. Skin colour is never measured or used.
"""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face


def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR pixels (N x 3) -> true CIELAB floats (L 0-100, a/b about -128..127)."""
    px = (np.asarray(bgr, dtype=np.float32).reshape(-1, 1, 3)) / 255.0
    return cv2.cvtColor(px, cv2.COLOR_BGR2Lab).reshape(-1, 3)


def lab_to_bgr(lab) -> tuple[int, int, int]:
    px = np.asarray(lab, dtype=np.float32).reshape(1, 1, 3)
    bgr = cv2.cvtColor(px, cv2.COLOR_Lab2BGR).reshape(3)
    return tuple(int(round(v)) for v in np.clip(bgr * 255.0, 0, 255))


def bgr_hex(bgr) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def delta_e(lab1, lab2) -> float:
    """CIE76 colour difference. About 2.3 is just noticeable; 18+ is clearly different."""
    return float(np.linalg.norm(np.asarray(lab1, float) - np.asarray(lab2, float)))


def colour_name(bgr) -> str:
    """Plain-English name for a colour, from its hue, saturation and value."""
    px = np.uint8([[list(bgr)]])
    h, s, v = cv2.cvtColor(px, cv2.COLOR_BGR2HSV_FULL)[0, 0].astype(float)
    hue, sat, val = h * 360 / 256, s / 255, v / 255
    if val < 0.2:
        return "black"
    if sat < 0.15:
        return "white" if val > 0.85 else "grey"
    if (hue < 15 or hue >= 345):
        return "pink" if sat < 0.45 and val > 0.7 else ("maroon" if val < 0.45 else "red")
    if hue < 45:
        if sat < 0.35 and val > 0.6:
            return "beige"
        return "brown" if val < 0.6 else "orange"
    if hue < 70:
        return "olive" if val < 0.5 else ("beige" if sat < 0.35 else "yellow")
    if hue < 170:
        return "green"
    if hue < 200:
        return "teal"
    if hue < 255:
        return "navy" if val < 0.45 else "blue"
    if hue < 290:
        return "purple"
    return "pink"


def dominant_colour(pixels_bgr: np.ndarray, k: int = 3) -> np.ndarray:
    """Lab centre of the largest k-means cluster (robust to patterns and shadows)."""
    lab = bgr_to_lab(pixels_bgr)
    if len(lab) > 4000:
        lab = lab[np.random.default_rng(0).choice(len(lab), 4000, replace=False)]
    k = min(k, len(lab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, labels, centres = cv2.kmeans(lab.astype(np.float32), k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    return centres[int(counts.argmax())]


def outfit_region(face: Face, width: int, height: int) -> tuple[int, int, int, int, float]:
    """Box below the chin where the upper body usually is, plus how much of it is in frame."""
    x0 = face.cx - 0.7 * face.w
    x1 = face.cx + 0.7 * face.w
    y0 = face.y + 1.3 * face.h
    y1 = face.y + 2.1 * face.h
    wanted = (x1 - x0) * (y1 - y0)
    cx0, cy0 = max(0, int(x0)), max(0, int(y0))
    cx1, cy1 = min(width, int(x1)), min(height, int(y1))
    got = max(0, cx1 - cx0) * max(0, cy1 - cy0)
    return cx0, cy0, cx1, cy1, (got / wanted if wanted else 0.0)


def measure_outfit(image: np.ndarray, face: Face) -> dict:
    h, w = image.shape[:2]
    x0, y0, x1, y1, visible = outfit_region(face, w, h)
    if visible < config.OUTFIT_MIN_VISIBLE or (x1 - x0) * (y1 - y0) < 150:
        return {"visible": False}
    centre = dominant_colour(image[y0:y1, x0:x1].reshape(-1, 3))
    bgr = lab_to_bgr(centre)
    return {"visible": True, "name": colour_name(bgr), "hex": bgr_hex(bgr),
            "lab": [round(float(c), 1) for c in centre], "box": [x0, y0, x1 - x0, y1 - y0]}
