"""Step 2: find every face in a photo, with YuNet.

YuNet is a small PRE-TRAINED neural network (a CNN) from the OpenCV Model Zoo,
run by OpenCV's built-in ``cv2.FaceDetectorYN``. We did not train it.

For each face it returns:
  * a box (x, y, width, height),
  * 5 landmarks: both eyes, the nose tip and both mouth corners,
  * a confidence score from 0 to 1.

Faces below SCORE_THRESHOLD (config.py) are dropped, and overlapping boxes for
the same face are merged by non-maximum suppression (NMS_THRESHOLD). Big photos
are scaled down to DETECTION_MAX_SIDE first, for speed and memory.
Faces are then sorted left to right and labelled Person A, B, C ...
"""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app import config
from app.faces.face import Face, person_letter
from app.images.upload_checks import DetectionError, DetectorUnavailableError

log = logging.getLogger(__name__)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FaceDetector:
    """Thread-safe lazy wrapper around ``cv2.FaceDetectorYN``."""

    def __init__(self, model_path: Path = config.YUNET_MODEL_PATH):
        self.model_path = Path(model_path)
        self._detector = None
        self._lock = threading.Lock()

    def check(self) -> None:
        """Raise DetectorUnavailableError with a clear fix if anything is missing."""
        if not hasattr(cv2, "FaceDetectorYN"):
            raise DetectorUnavailableError(
                f"This OpenCV build ({cv2.__version__}, {cv2.__file__}) has no FaceDetectorYN. "
                "Reinstall a single OpenCV package: see README 'Troubleshooting OpenCV'."
            )
        if not self.model_path.is_file():
            raise DetectorUnavailableError(
                f"Face model not found at {self.model_path}. Run: "
                r".\.venv\Scripts\python.exe scripts\download_model.py"
            )

    def _load(self):
        self.check()
        try:
            det = cv2.FaceDetectorYN.create(
                str(self.model_path), "", (320, 320),
                config.SCORE_THRESHOLD, config.NMS_THRESHOLD, config.TOP_K,
            )
        except cv2.error as exc:
            raise DetectorUnavailableError(
                f"OpenCV could not load the face model ({exc.err if hasattr(exc, 'err') else exc}). "
                "The file may be corrupted: run scripts\\download_model.py again."
            ) from exc
        log.info("YuNet face detector loaded (OpenCV %s)", cv2.__version__)
        return det

    def release(self) -> None:
        """Free the model and its working memory; it reloads on the next call."""
        with self._lock:
            self._detector = None

    def detect(self, image: np.ndarray) -> "Detection":
        """Detect faces, returning them sorted left-to-right with labels."""
        h, w = image.shape[:2]
        scale = min(1.0, config.DETECTION_MAX_SIDE / max(h, w))
        if config.DETECTION_MAX_PIXELS:
            scale = min(scale, (config.DETECTION_MAX_PIXELS / (h * w)) ** 0.5)
        work = image if scale == 1.0 else cv2.resize(
            image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
        wh, ww = work.shape[:2]

        with self._lock:  # YuNet keeps internal state (input size), so serialise calls
            if self._detector is None:
                self._detector = self._load()
            try:
                self._detector.setInputSize((ww, wh))
                _, raw = self._detector.detect(work)
            except cv2.error as exc:
                raise DetectionError("The face detector failed on this image. Please try another photo.") from exc

        return self._to_faces(raw, scale, w, h)

    @staticmethod
    def _to_faces(raw, scale: float, w: int, h: int) -> "Detection":
        if raw is None or len(raw) == 0:
            return Detection([], 0)
        faces: list[Face] = []
        for row in np.asarray(raw, dtype=np.float64):
            x, y, bw, bh = (row[:4] / scale).tolist()
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue  # degenerate box after clipping
            pts = [(float(row[4 + 2 * k] / scale), float(row[5 + 2 * k] / scale)) for k in range(5)]
            faces.append(Face(0, "", "", x0, y0, x1 - x0, y1 - y0, float(row[14]), pts))

        total = len(faces)
        if len(faces) > config.MAX_FACES:
            faces.sort(key=lambda f: f.score, reverse=True)
            faces = faces[: config.MAX_FACES]

        # Left-to-right by box centre; ties (same column) broken top-to-bottom.
        faces.sort(key=lambda f: (round(f.cx), round(f.cy)))
        for i, f in enumerate(faces):
            f.index, f.letter = i, person_letter(i)
            f.label = f"Person {f.letter}"
        return Detection(faces, total)


@dataclass
class Detection:
    faces: list[Face]
    total_detected: int          # before the MAX_FACES cap

    @property
    def capped(self) -> bool:
        return self.total_detected > len(self.faces)


_default_detector: FaceDetector | None = None


def get_detector() -> FaceDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = FaceDetector()
    return _default_detector
