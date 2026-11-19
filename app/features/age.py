"""Estimated age, and the adult check that decides who may be paired.

TWO PRE-TRAINED MODELS (made by others, not trained by us)
  1. InsightFace "genderage" (genderage.onnx). Input: a 96 x 96 face.
     Output: age / 100 as a number, plus two gender scores (see gender.py).
  2. Adience age model (age_googlenet.onnx). Input: a 224 x 224 face.
     Output: the probability of each of 8 age groups: 0-2, 4-6, 8-12, 15-20,
     25-32, 38-43, 48-53, 60+.

OUR STATISTICS ON TOP
  * Test-time augmentation: each model looks at the face several times
    (different crop sizes, and mirrored), because one crop can be misleading.
  * InsightFace age = the MEDIAN of its 6 views (the middle value, so one odd
    view can't pull it far).
  * Adience age = its EXPECTED VALUE: each group's middle age times its
    probability, added up. Median over its 4 views.
  * Final age = the AVERAGE (mean) of the two models. They fail in opposite
    directions: in testing InsightFace read young children as 23-26, and
    Adience read adults 10-20 years too young.
  * Child chance = the probability of the three child groups (0-12), averaged
    (mean) over the views.

THE ADULT CHECK (threshold rules, all must pass; values in config.py)
  face at least MIN_FACE_FOR_AGE px  AND  sharp enough (MIN_SHARPNESS_FOR_AGE)
  AND final age at least ADULT_MIN_AGE  AND  child chance below CHILD_SIGNAL_LIMIT.
  Anyone who fails is never paired. The user can override with "Check ages".
"""

from __future__ import annotations

import cv2
import numpy as np

from app import config
from app.faces.face import Face
from app.features.onnx_model import OnnxModel, softmax
from app.images.face_crops import crop_face, face_region, square_crop
from app.images.image_quality import grey_stats

insightface_model = OnnxModel(config.AGE_REGRESSOR_PATH, "InsightFace age and gender")
adience_model = OnnxModel(config.AGE_MODEL_PATH, "Adience age groups")

AGE_GROUPS = ["0–2", "4–6", "8–12", "15–20", "25–32", "38–43", "48–53", "60+"]
AGE_GROUP_MIDDLES = np.array([1, 5, 10, 17.5, 28.5, 40.5, 50.5, 65.0])
CHILD_GROUPS = 3                      # the first three groups: 0-2, 4-6, 8-12


def read_insightface(image: np.ndarray, face: Face) -> dict | None:
    """Run InsightFace on 6 views (3 crop sizes x normal/mirrored).

    Returns every view's age and its probability of "male"; gender.py reads the latter.
    """
    ages, male_probs = [], []
    for scale in (1.3, 1.5, 1.7):
        crop = square_crop(image, face, 96, scale)
        for view in (crop, cv2.flip(crop, 1)):
            out = insightface_model.forward(cv2.dnn.blobFromImage(view, 1.0, (96, 96), (0, 0, 0), swapRB=True))
            if out is None or out.size != 3:
                return None
            ages.append(float(out[2]) * 100)                 # output 3 is age / 100
            male_probs.append(float(softmax(out[:2])[1]))    # outputs 1-2: female / male scores
    return {"ages": ages, "male_probs": male_probs}


def insightface_age(views: dict) -> dict:
    ages = views["ages"]
    return {"years": int(round(float(np.median(ages)))), "low": int(min(ages)), "high": int(round(max(ages)))}


def read_adience(image: np.ndarray, face: Face) -> dict | None:
    """Run Adience on 4 views (2 margins x normal/mirrored): expected age and child chance."""
    expected, child = [], []
    for margin in (0.25, 0.4):
        crop = crop_face(image, face, 224, margin=margin)
        for view in (crop, cv2.flip(crop, 1)):
            probs = adience_model.forward(cv2.dnn.blobFromImage(view, 1.0, (224, 224), (104, 117, 123), swapRB=False))
            if probs is None or probs.size != len(AGE_GROUPS):
                return None
            expected.append(float(probs @ AGE_GROUP_MIDDLES))    # outputs are already probabilities
            child.append(float(probs[:CHILD_GROUPS].sum()))
    return {"years": float(np.median(expected)), "child_signal": float(np.mean(child)),
            "child_views": [round(c, 2) for c in child]}


def estimate_age(image: np.ndarray, face: Face, insightface_views: dict | None = None) -> dict:
    """Final age (average of both models) and whether this person counts as an adult."""
    face_px = min(face.w, face.h)
    sharpness = round(grey_stats(face_region(image, face))["sharpness"])
    if insightface_views is None and insightface_model.available:
        insightface_views = read_insightface(image, face)
    adience = read_adience(image, face) if adience_model.available else None
    if insightface_views is None or adience is None:
        return {"years": None, "adult": False, "reason": "age could not be checked",
                "face_px": face_px, "sharpness": sharpness}

    insight = insightface_age(insightface_views)
    years = int(round((insight["years"] + adience["years"]) / 2))
    detail = {"years": years,
              "regressor_years": insight["years"], "regressor_range": [insight["low"], insight["high"]],
              "band_years": round(adience["years"]), "child_signal": round(adience["child_signal"], 2),
              "child_views": adience["child_views"], "face_px": face_px, "sharpness": sharpness}
    return {**detail, **adult_check(years, adience["child_signal"], face_px, sharpness)}


def adult_check(years: int, child_signal: float, face_px: int, sharpness: float) -> dict:
    """Threshold rules. Small or blurry faces are never trusted to be adults:
    in testing a boy in a 239 px photo read as 23-25, and an enlarged thumbnail
    passes the size check without adding any detail (the sharpness check catches it)."""
    if face_px < config.MIN_FACE_FOR_AGE:
        return {"adult": False, "reason": "face too small to check age"}
    if sharpness < config.MIN_SHARPNESS_FOR_AGE:
        return {"adult": False, "reason": "face too blurry to check age"}
    if years < config.ADULT_MIN_AGE or child_signal >= config.CHILD_SIGNAL_LIMIT:
        return {"adult": False, "reason": "may be under 18"}
    return {"adult": True, "reason": None}


def apply_age_answers(age: dict, answer: str | None) -> dict:
    """The user's own answer ("Check ages") always wins over the models.

    A person marked "child" is never matched; a person marked "adult" is matched
    using the models' estimated age for comparison.
    """
    if answer == "adult":
        return {**age, "adult": True, "reason": None, "confirmed_by_user": True}
    if answer == "child":
        return {**age, "adult": False, "reason": "marked as under 18 by you", "confirmed_by_user": True}
    return age
