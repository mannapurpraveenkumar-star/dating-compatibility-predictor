"""Geometry of two faces in the same photo: how far apart, how big, side by side.

Used by the height factor and the (off by default) proximity factors, and by
app/research.py. Pairs from DIFFERENT photos have no shared geometry (None).
"""

from __future__ import annotations

import itertools

import numpy as np

from app.faces.face import Face

# Numeric features per pair, in a fixed order, shared with research.py.
PAIR_FEATURE_NAMES = [
    "centre_distance_face_widths",
    "size_ratio",
    "vertical_offset_face_heights",
    "adjacent_in_row",
    "box_overlap_iou",
]


def pair_count(n: int) -> int:
    """Number of unique unordered pairs among n people: n(n-1)/2."""
    if n < 0:
        raise ValueError("n must be non-negative")
    return n * (n - 1) // 2


def unique_pairs(items: list) -> list[tuple]:
    """Every unordered pair exactly once, in a stable order (A-B, A-C, ..., B-C, ...)."""
    return list(itertools.combinations(items, 2))


def iou(a: Face, b: Face) -> float:
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union else 0.0


def pair_features(a: Face, b: Face) -> dict[str, float]:
    """Measurable geometry of two detected faces within the frame."""
    mean_w = (a.w + b.w) / 2
    mean_h = (a.h + b.h) / 2
    dist = float(np.hypot(a.cx - b.cx, a.cy - b.cy))
    return {
        "centre_distance_px": round(dist, 1),
        "centre_distance_face_widths": round(dist / mean_w, 2),
        "size_ratio": round(min(a.area, b.area) / max(a.area, b.area), 3),
        "vertical_offset_face_heights": round(abs(a.cy - b.cy) / mean_h, 2),
        "adjacent_in_row": int(abs(a.index - b.index) == 1),
        "box_overlap_iou": round(iou(a, b), 3),
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features[k]) for k in PAIR_FEATURE_NAMES]
