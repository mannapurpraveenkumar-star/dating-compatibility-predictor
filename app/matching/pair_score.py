"""Step 5: one match score out of 100 for a pair, from its factor ratings.

WEIGHTED AVERAGE of the factor ratings (matching/factors.py):

    score = 100 x sum(weight x rating) / sum(weight)

counting only factors that could be measured for this pair AND have a weight
above 0. So a factor that can't be measured (e.g. height across two photos) is
skipped instead of counting as zero, and each factor's "points" always add up
to the score. Example with the defaults, attractiveness not measurable:

    age 40 x 0.90 = 36,  outfit 10 x 0.50 = 5,  height 5 x 0.80 = 4
    score = 100 x (36 + 5 + 4) / (40 + 10 + 5) = 82
"""

from __future__ import annotations

from app.faces.face import Face
from app.matching.factors import DEFAULT_WEIGHTS, FACTORS, PairContext
from app.matching.rules import same_apparent_gender


def score_pair(a: Face, b: Face, pa: dict, pb: dict, geometry: dict | None,
               weights: dict[str, int] | None = None, gender_rule: bool | None = None) -> dict:
    weights = weights or DEFAULT_WEIGHTS
    pair = PairContext(a, b, pa, pb, geometry)
    ratings = {f.key: f.rate(pair) for f in FACTORS}
    used = {k: v for k, v in ratings.items() if v is not None and weights.get(k, 0) > 0}
    total_weight = sum(weights[k] for k in used)
    points = {k: (100.0 * weights[k] * v / total_weight if total_weight else 0.0) for k, v in used.items()}
    score = sum(points.values())

    breakdown = []
    for f in sorted(FACTORS, key=lambda f: -points.get(f.key, -1)):
        v = ratings[f.key]
        entry = {"feature": f.key, "name": f.name, "group": f.group,
                 "rating": None if v is None else round(v, 2), "weight": weights.get(f.key, 0)}
        if f.key in used:
            entry.update(points=round(points[f.key], 1), max_points=round(100.0 * weights[f.key] / total_weight, 1))
        else:
            entry.update(points=None, max_points=None,
                         status="off" if weights.get(f.key, 0) == 0 else "not measurable")
        breakdown.append(entry)
    reasons = [f"{e['name'].lower()} (+{round(e['points'])})" for e in breakdown if e["points"]][:3]
    return {
        "a": a.label, "b": b.label,
        "same_photo": geometry is not None,
        "blocked": "same apparent gender" if same_apparent_gender(pa, pb, gender_rule) else None,
        "match_score": round(score),
        "components": {k: (None if v is None else round(v, 2)) for k, v in ratings.items()},
        "breakdown": breakdown,
        "reasons": reasons,
    }


def match_level(score: int) -> str:
    if score >= 75:
        return "Strong match"
    if score >= 60:
        return "Good match"
    if score >= 50:
        return "Possible match"
    return "Weak match"
