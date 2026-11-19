"""Attractiveness rating from 1 to 5, for each person.

PRE-TRAINED MODEL (made by others, not trained by us)
  ResNet-18 trained on the SCUT-FBP5500 dataset (Liang et al., ICPR 2018):
  5,500 face photos, each rated 1-5 by 60 volunteers. The model learned to
  predict the AVERAGE of those 60 ratings. The weights are converted to ONNX
  once with scripts/convert_attractiveness_model.py, which builds the colour
  normalisation into the file, so it takes plain 0-255 RGB pixels.

HOW WE USE IT
  * Crop as in the dataset's paper: a square face crop resized to 256, then
    the centre 224 x 224 kept.
  * Test-time augmentation: the face and its mirror image are both rated, and
    the MEAN of the two is used.
  * The result is clipped to the 1-5 scale.
  * "reliable" is False for faces smaller than MIN_FACE_FOR_AGE, where the
    model sees too little detail.

LIMITS: the rating reflects the taste of the dataset's 60 raters, on mostly
East Asian (73%) and white (27%) faces. It is not a fact about anyone.
If the model file is not installed, the rating is "not available" and the
"Similar attractiveness" factor is skipped for every pair.
"""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face
from app.features.onnx_model import OnnxModel
from app.images.face_crops import crop_face

attractiveness_model = OnnxModel(config.ATTRACTIVENESS_MODEL_PATH, "Attractiveness (SCUT-FBP5500)")

SCALE_MIN, SCALE_MAX = 1.0, 5.0


def estimate_attractiveness(image: np.ndarray, face: Face) -> dict | None:
    if not attractiveness_model.available:
        return None
    crop = crop_face(image, face, 256, margin=0.35)[16:240, 16:240]
    ratings = []
    for view in (crop, cv2.flip(crop, 1)):
        out = attractiveness_model.forward(cv2.dnn.blobFromImage(view, 1.0, (224, 224), (0, 0, 0), swapRB=True))
        if out is None or out.size != 1:
            return None
        ratings.append(float(out[0]))
    score = float(np.clip(np.mean(ratings), SCALE_MIN, SCALE_MAX))
    return {"score": round(score, 2), "scale": "1-5",
            "reliable": min(face.w, face.h) >= config.MIN_FACE_FOR_AGE}
