"""Step 3: read every feature of one person.

The result keeps the same shape the website, report and log already use:

    {"age":            {... "years", "adult", "reason", "gender": {...}},   # age.py + gender.py
     "smile":          {...} or None,                                       # smile.py (log only)
     "outfit":         {"visible", "name", "hex", "lab", ...},              # outfit_colour.py
     "attractiveness": {"score", "scale", "reliable"} or None}              # attractiveness.py

To add a new per-person feature: write it in its own file in this folder, call
it here, then use it in a factor in app/matching/factors.py.
"""

from __future__ import annotations

import numpy as np

from app.faces.face import Face
from app.features import age as age_feature
from app.features import attractiveness as attractiveness_feature
from app.features import smile as smile_feature
from app.features.gender import estimate_gender
from app.features.outfit_colour import measure_outfit


def describe_person(image: np.ndarray, face: Face, with_attractiveness: bool = True) -> dict:
    """All features of one person. ``with_attractiveness=False`` lets low-memory
    mode rate attractiveness in a separate pass, after the age models are freed."""
    # InsightFace gives age AND gender, so it runs once and both read its output.
    insightface_views = (age_feature.read_insightface(image, face)
                         if age_feature.insightface_model.available else None)
    age = age_feature.estimate_age(image, face, insightface_views)
    gender = estimate_gender(insightface_views)
    if gender and age.get("years") is not None:
        age = {**age, "gender": gender}
    return {
        "age": age,
        "smile": smile_feature.detect_smile(image, face),
        "outfit": measure_outfit(image, face),
        "attractiveness": (attractiveness_feature.estimate_attractiveness(image, face)
                           if with_attractiveness else None),
    }


def release_models() -> None:
    """Low-memory mode: free every per-person model before the next step."""
    for model in (age_feature.insightface_model, age_feature.adience_model,
                  smile_feature.ferplus_model, attractiveness_feature.attractiveness_model):
        model.release()
