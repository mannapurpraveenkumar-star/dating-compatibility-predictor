"""Draw the result: boxes, labels and a line joining each predicted couple."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from app import config
from app.faces.face import Face
from app.images.upload_checks import DetectionError

# BGR colours, chosen to stay distinguishable on photos and to each other.
BOX_COLOURS = [
    (110, 64, 230),   # rose
    (199, 141, 46),   # teal-blue
    (49, 166, 245),   # amber
    (164, 96, 152),   # plum
    (90, 170, 80),    # green
    (60, 100, 200),   # coral
    (200, 120, 120),  # slate blue
    (40, 140, 180),   # ochre
]


def box_colour(index: int) -> tuple[int, int, int]:
    return BOX_COLOURS[index % len(BOX_COLOURS)]


def colour_hex(index: int) -> str:
    b, g, r = box_colour(index)
    return f"#{r:02x}{g:02x}{b:02x}"


MATCH_COLOUR = (79, 32, 179)     # BGR rose, for the predicted pair
OTHER_COLOUR = (150, 140, 150)   # BGR muted grey, for everyone else when a pair is shown


def annotate(image: np.ndarray, faces: list[Face], max_side: int = config.DISPLAY_MAX_SIDE,
             highlight: list[list[str]] | None = None) -> np.ndarray:
    """Return a (possibly downscaled) copy with labelled boxes.

    With ``highlight`` (a list of label pairs), each pair is drawn in rose and
    joined by a line; everyone else is drawn in grey.
    """
    h, w = image.shape[:2]
    # Small photos are enlarged for display only (never for analysis) so labels stay readable.
    s = min(max_side / max(h, w), max(1.0, 960 / max(h, w)))
    if s == 1.0:
        out = image.copy()
    else:
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        out = cv2.resize(image, (round(w * s), round(h * s)), interpolation=interp)
    oh, ow = out.shape[:2]
    thickness = max(2, round(max(oh, ow) / 450))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, max(oh, ow) / 1500)

    matched = {label for pair in (highlight or []) for label in pair}
    for labels in highlight or []:
        pair = [f for f in faces if f.label in labels]
        if len(pair) == 2:
            left, right = sorted(pair, key=lambda f: f.cx)
            p0 = (round((left.x + left.w) * s), round(left.cy * s))   # edge to edge, not across faces
            p1 = (round(right.x * s), round(right.cy * s))
            cv2.line(out, p0, p1, MATCH_COLOUR, thickness + 1, cv2.LINE_AA)

    for f in faces:
        if highlight:
            c = MATCH_COLOUR if f.label in matched else OTHER_COLOUR
        else:
            c = box_colour(f.index)
        x0, y0 = round(f.x * s), round(f.y * s)
        x1, y1 = round((f.x + f.w) * s), round((f.y + f.h) * s)
        cv2.rectangle(out, (x0, y0), (x1, y1), c, thickness, cv2.LINE_AA)

        text = f.label
        (tw, th), base = cv2.getTextSize(text, font, font_scale, max(1, thickness - 1))
        if tw > (x1 - x0) * 1.4:      # crowded faces: just the letter, so labels don't overlap
            text = f.letter
            (tw, th), base = cv2.getTextSize(text, font, font_scale, max(1, thickness - 1))
        pad = max(3, thickness * 2)
        ly1 = y0 - thickness if y0 - th - 2 * pad - thickness >= 0 else min(oh, y1 + th + 2 * pad + thickness)
        ly0 = ly1 - th - 2 * pad
        lx0 = min(max(0, x0 - thickness // 2), max(0, ow - tw - 2 * pad))
        cv2.rectangle(out, (lx0, ly0), (lx0 + tw + 2 * pad, ly1), c, -1)
        cv2.putText(out, text, (lx0 + pad, ly1 - pad), font, font_scale, (255, 255, 255),
                    max(1, thickness - 1), cv2.LINE_AA)
    return out


def to_data_url(image: np.ndarray, fmt: str = "png", quality: int = 90) -> str:
    if fmt == "jpeg":
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", image)
        mime = "image/png"
    if not ok:
        raise DetectionError("Could not encode the result image.")
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")
