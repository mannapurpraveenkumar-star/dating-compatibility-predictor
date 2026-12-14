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
             highlight: list[list[str]] | None = None, scale: float | None = None) -> np.ndarray:
    """Return a (possibly downscaled) copy with labelled boxes.

    With ``highlight`` (a list of label pairs), each pair is drawn in rose and
    joined by a line; everyone else is drawn in grey. ``scale`` fixes the display
    size (used by couples_montage); otherwise it is worked out from ``max_side``.
    """
    h, w = image.shape[:2]
    # Small photos are enlarged for display only (never for analysis) so labels stay readable.
    s = scale if scale is not None else min(max_side / max(h, w), max(1.0, 960 / max(h, w)))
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


MONTAGE_HEIGHT = 520     # px, each photo's height in the combined picture
MONTAGE_GAP = 24         # px between photos
LANE = 40                # px between the bracket lines above the photos


def couples_montage(images: list[np.ndarray], faces: list[Face], pairs: list[dict]) -> np.ndarray:
    """All photos side by side in one picture, with a line joining each predicted couple.

    Used when there is more than one photo, so a couple whose two people are in
    different photos is still joined (each photo on its own can't show that).
    A couple inside one photo is joined across the photo as usual; a couple across
    two photos is joined by a bracket drawn ABOVE the photos, one lane per couple,
    so the line never crosses anyone's face. Each bracket carries the match score.
    ``pairs`` are prediction entries: {"pair": [label_a, label_b], "match_score": n}.
    """
    highlight = [p["pair"] for p in pairs]
    by_label = {f.label: f for f in faces}
    cross = [p for p in pairs if all(x in by_label for x in p["pair"])
             and by_label[p["pair"][0]].photo != by_label[p["pair"][1]].photo]

    tiles, scales = [], []
    for i, img in enumerate(images):
        s = MONTAGE_HEIGHT / img.shape[0]
        tiles.append(annotate(img, [f for f in faces if f.photo == i], highlight=highlight, scale=s))
        scales.append(s)

    band = (LANE * len(cross) + 30) if cross else 0
    width = sum(t.shape[1] for t in tiles) + MONTAGE_GAP * (len(tiles) - 1)
    canvas = np.full((band + MONTAGE_HEIGHT, width, 3), 250, np.uint8)
    offset, x = {}, 0
    for i, t in enumerate(tiles):
        canvas[band:band + t.shape[0], x:x + t.shape[1]] = t
        offset[i] = x
        x += t.shape[1] + MONTAGE_GAP

    def top_of(f: Face) -> tuple[int, int]:
        """Just above the face's name label (the same sizes annotate() uses), so the line never hides it."""
        s = scales[f.photo]
        th_, tw_ = tiles[f.photo].shape[:2]
        t = max(2, round(max(th_, tw_) / 450))
        (_, text_h), _ = cv2.getTextSize("P", cv2.FONT_HERSHEY_SIMPLEX, max(0.45, max(th_, tw_) / 1500), max(1, t - 1))
        y = round(f.y * s)
        label_h = text_h + 2 * max(3, t * 2) + t
        if y - label_h >= 0:          # label is drawn above the box
            y -= label_h
        return round(offset[f.photo] + f.cx * s), band + y

    thickness = 4
    font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, 0.7
    # Short brackets nearest the photos, long ones above them, so they cross as little as possible.
    cross.sort(key=lambda p: abs(top_of(by_label[p["pair"][0]])[0] - top_of(by_label[p["pair"][1]])[0]))
    for lane, p in enumerate(cross):
        (x0, y0), (x1, y1) = (top_of(by_label[x]) for x in p["pair"])
        ly = band - 22 - LANE * lane
        path = np.array([(x0, y0), (x0, ly), (x1, ly), (x1, y1)], np.int32)
        cv2.polylines(canvas, [path], False, (255, 255, 255), thickness + 4, cv2.LINE_AA)  # white edge: visible on any photo
        cv2.polylines(canvas, [path], False, MATCH_COLOUR, thickness, cv2.LINE_AA)
        for q in ((x0, y0), (x1, y1)):
            cv2.circle(canvas, q, thickness + 3, MATCH_COLOUR, -1, cv2.LINE_AA)
        text = f"{p['pair'][0].replace('Person ', '')} & {p['pair'][1].replace('Person ', '')}  {p['match_score']}"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 2)
        mx, pad = (x0 + x1) // 2, 7
        cv2.rectangle(canvas, (mx - tw // 2 - pad, ly - th // 2 - pad), (mx + tw // 2 + pad, ly + th // 2 + pad),
                      MATCH_COLOUR, -1, cv2.LINE_AA)
        cv2.putText(canvas, text, (mx - tw // 2, ly + th // 2), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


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
