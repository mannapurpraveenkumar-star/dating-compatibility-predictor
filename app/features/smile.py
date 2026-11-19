"""Smile (facial expression). Only saved in the log: it is NEVER used in a score.

PRE-TRAINED MODEL: Microsoft's FER+ emotion model (ONNX Model Zoo). Input: a
64 x 64 grey face. Output: raw scores for 8 expressions; SOFTMAX turns them
into probabilities, and the "happiness" probability is the smile score.

Switched off on Render (SMILE_CHECK=0) to save about 70 MB of memory.
"""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face
from app.features.onnx_model import OnnxModel, softmax
from app.images.face_crops import face_region

ferplus_model = OnnxModel(config.EXPRESSION_MODEL_PATH, "FER+ expression")

EXPRESSIONS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]


def detect_smile(image: np.ndarray, face: Face) -> dict | None:
    if not config.SMILE_CHECK_ENABLED or not ferplus_model.available:
        return None
    grey = cv2.cvtColor(face_region(image, face), cv2.COLOR_BGR2GRAY)
    blob = cv2.resize(grey, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)[None, None]
    out = ferplus_model.forward(blob)
    if out is None or out.size != len(EXPRESSIONS):
        return None
    p = softmax(out)
    score = float(p[1])
    return {"smiling": score >= config.SMILE_THRESHOLD, "score": round(score, 2),
            "expression": EXPRESSIONS[int(p.argmax())]}
