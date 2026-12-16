"""Apparent gender, used only for the man-woman pairing rule.

PRE-TRAINED MODEL: the same InsightFace "genderage" model as the age (see
age.py), so the face is read once for both. Besides age it outputs two raw
scores, one for female and one for male. We do NOT train it.

OUR STATISTICS ON TOP
  * SOFTMAX turns the two scores into probabilities (P(male) + P(female) = 1).
  * MEAN of P(male) over the 6 views (3 crop sizes x normal/mirrored).
  * Apparent gender = male if the mean is 0.5 or more, otherwise female.
  * Confidence = the larger of P(male) and P(female), e.g. 0.93.

The pairing rule (matching/rules.py) blocks two people as "same gender" when
the chance they look the same gender, worked out from both P(male) values, is
above 0.5. Small faces are often read wrongly, so a near-50% reading rarely
blocks anything. This is how a face looks, not the person's identity.
"""

from __future__ import annotations

import numpy as np


def estimate_gender(insightface_views: dict | None) -> dict | None:
    if not insightface_views:
        return None
    p_male = float(np.mean(insightface_views["male_probs"]))
    return {"apparent": "male" if p_male >= 0.5 else "female",
            "confidence": round(max(p_male, 1 - p_male), 2)}
