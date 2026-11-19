"""The factors a pair is rated on, and their importance (weights).

EACH FACTOR gives a pair a RATING from 0 to 1 (1 = as alike / as close as
possible), or None when it can't be measured for that pair. Most use
NORMALISED SIMILARITY:

    rating = max(0, 1 - difference / scale)

so equal values give 1, and a difference of ``scale`` or more gives 0.

    Factor                    difference used                     scale     default weight
    Similar age               years between the two estimates     20 years  40
    Similar attractiveness    points between the two 1-5 ratings  1.5       30
    Similar outfit colour     Delta E between outfit colours      50        10
    Similar height in photo   head-top offset / mean face height  1         5
    Standing close            distance in face-widths             1.2 -> 4  0 (off)
    Next to each other        neighbours among the adults         yes/no    0 (off)
    Leaning in                head tilt towards the other person  14 deg    0 (off)

The weights are a documented starting point chosen for this project, not
learned from data (age weighs most: partners' ages are strongly correlated).
Users can change them with the sliders; app/research.py can test them.

ADDING OR REMOVING A FACTOR
  1. Write ``def rate_my_factor(pair: PairContext) -> float | None`` below.
  2. Add a Factor(...) line to FACTORS with a key, name, group ("similarity"
     or "proximity"), default weight and a one-line description.
  The website, sliders, tables, report and log pick it up automatically.
  To switch one off, set its default weight to 0; to remove it, delete its line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from app import config
from app.faces.face import Face, roll_angle
from app.features.outfit_colour import delta_e

MAX_WEIGHT = 100


@dataclass
class PairContext:
    """Everything a rating function may look at for one pair."""
    a: Face                 # the two faces (a is left of b when in the same photo)
    b: Face
    pa: dict                # person features from features/person.py
    pb: dict
    geometry: dict | None   # matching/pair_geometry.py; None when in different photos


@dataclass(frozen=True)
class Factor:
    key: str
    name: str
    group: str              # "similarity" (who they are) or "proximity" (how they stand)
    default_weight: int
    rate: Callable[[PairContext], float | None]
    description: str


def similarity(difference: float, scale: float) -> float:
    """Normalised similarity: 1 when equal, 0 when ``scale`` or more apart."""
    return max(0.0, 1.0 - difference / scale)


# ---------------------------------------------------------------------------
# Rating functions: each returns 0-1, or None when it can't be measured
# ---------------------------------------------------------------------------
def rate_age(pair: PairContext) -> float | None:
    ya, yb = (pair.pa.get("age") or {}).get("years"), (pair.pb.get("age") or {}).get("years")
    if ya is None or yb is None:
        return None
    return similarity(abs(ya - yb), 20.0)


def rate_attractiveness(pair: PairContext) -> float | None:
    ra = (pair.pa.get("attractiveness") or {}).get("score")
    rb = (pair.pb.get("attractiveness") or {}).get("score")
    if ra is None or rb is None:
        return None
    return similarity(abs(ra - rb), 1.5)


def rate_outfit(pair: PairContext) -> float | None:
    oa, ob = pair.pa.get("outfit") or {}, pair.pb.get("outfit") or {}
    if not oa.get("visible") or not ob.get("visible"):
        return None
    return similarity(delta_e(oa["lab"], ob["lab"]), 50.0)


def rate_height(pair: PairContext) -> float | None:
    g = pair.geometry
    if g is None or g["size_ratio"] < config.HEIGHT_COMPARABLE_SIZE_RATIO:
        return None  # different photos, or different distances from the camera
    offset = abs(pair.b.y - pair.a.y) / ((pair.a.h + pair.b.h) / 2)
    return similarity(offset, 1.0)


def rate_closeness(pair: PairContext) -> float | None:
    if pair.geometry is None:
        return None
    d = pair.geometry["centre_distance_face_widths"]
    return float(min(1.0, max(0.0, (4.0 - d) / (4.0 - 1.2))))


def rate_side_by_side(pair: PairContext) -> float | None:
    return None if pair.geometry is None else float(pair.geometry["adjacent_in_row"])


def rate_leaning_in(pair: PairContext) -> float | None:
    if pair.geometry is None:
        return None
    ra, rb = roll_angle(pair.a), roll_angle(pair.b)       # a is left of b
    if ra is None or rb is None:
        return None
    # Positive roll tilts towards image-right (towards b for the left person).
    lean = max(0.0, ra) + max(0.0, -rb)
    return min(1.0, lean / (2 * config.LEAN_DEGREES))


# ---------------------------------------------------------------------------
# THE FACTOR LIST. Defaults: similarity only; proximity starts at 0 (off),
# because in this project's use case where people stand is not relevant.
# ---------------------------------------------------------------------------
FACTORS: list[Factor] = [
    Factor("age", "Similar age", "similarity", 40, rate_age,
           "Estimated ages: same age = full rating, 20+ years apart = zero."),
    Factor("attractiveness", "Similar attractiveness", "similarity", 30, rate_attractiveness,
           "Model rating on a 1-5 scale (SCUT-FBP5500); same rating = full, 1.5+ apart = zero."),
    Factor("outfit", "Similar outfit colour", "similarity", 10, rate_outfit,
           "Main colour of the chest area, compared by CIELAB colour distance."),
    Factor("height", "Similar height in photo", "similarity", 5, rate_height,
           "Whose head is higher; same photo and similar camera distance only."),
    Factor("closeness", "Standing close", "proximity", 0, rate_closeness,
           "Distance between faces: full at 1.2 face-widths or closer, zero at 4."),
    Factor("side_by_side", "Next to each other", "proximity", 0, rate_side_by_side,
           "Neighbours in the left-to-right order, counting adults only."),
    Factor("leaning_in", "Leaning in", "proximity", 0, rate_leaning_in,
           "Head tilted towards the other person, from the angle between the eyes."),
]
FACTOR_KEYS = [f.key for f in FACTORS]
DEFAULT_WEIGHTS = {f.key: f.default_weight for f in FACTORS}


def factor_catalogue() -> list[dict]:
    """The factor list as plain data, for the website's sliders and the report."""
    return [{"key": f.key, "name": f.name, "group": f.group,
             "default_weight": f.default_weight, "description": f.description} for f in FACTORS]


def parse_weights(raw: dict | None) -> dict[str, int]:
    """Defaults, overridden by any known key in ``raw`` (clamped to 0-MAX_WEIGHT)."""
    weights = dict(DEFAULT_WEIGHTS)
    for key, value in (raw or {}).items():
        if key in weights:
            try:
                weights[key] = int(min(MAX_WEIGHT, max(0, round(float(value)))))
            except (TypeError, ValueError):
                pass
    return weights
