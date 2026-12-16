"""The whole analysis, step by step. Each step lives in its own file:

  1. Check and open each photo ........... images/upload_checks.py   (called from main.py)
  2. Find the faces ...................... faces/face_detector.py   (called from main.py)
  3. Read each person's features ......... features/person.py  (age, gender, attractiveness, outfit)
  4. Count the same person once .......... faces/same_person.py     (several photos only)
  5. Score every pair out of 100 ......... matching/pair_score.py   (factors in matching/factors.py)
  6. Choose the couples .................. matching/choose_couples.py (rules in matching/rules.py)

All per-person ratings and per-pair ratings are returned, so the website can
show the ratings themselves, not only the matches.
"""

from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict

from datetime import datetime, timezone

import cv2

from app import __version__, config
from app.faces.face import label_across_photos
from app.faces.face_detector import Detection
from app.faces.same_person import same_people
from app.features.age import apply_age_answers
from app.features.attractiveness import estimate_attractiveness
from app.features.person import describe_person, release_models
from app.images.drawing import colour_hex
from app.images.face_crops import face_region
from app.images.image_quality import grey_stats, quality_flags
from app.images.upload_checks import DecodedImage
from app.matching.choose_couples import MIN_MATCH_SCORE, predict
from app.matching.factors import factor_catalogue, parse_weights
from app.matching.pair_geometry import pair_count, pair_features, unique_pairs
from app.matching.pair_score import score_pair
from app.matching.rules import is_eligible
from app.memory import release_memory

RESEARCH_QUESTION = "Can a Machine Learning Model predict whether two people are meant to be together?"

METHOD = (
    "Each person's estimated age, apparent gender, attractiveness rating and outfit colour are read from "
    "the image. Every possible man-woman pair is rated on each factor (how similar the two people are, "
    "and optionally how close they stand), the ratings are combined using adjustable weights, and the "
    "best set of pairs is the prediction. Faces can come from one photo or several; the same person "
    "appearing in more than one photo is counted once."
)

LIMITATIONS = [
    "This is an experimental prediction. It has not yet been tested against real couples, "
    "so its accuracy is unknown.",
    "Friends, family and colleagues can look alike or pose close together, so a high score does not prove "
    "two people are dating.",
    "Estimated age is often several years out, and height in the photo is not real height.",
    "The attractiveness rating comes from a model trained on 5,500 faces (73% East Asian, 27% white) "
    "rated by 60 volunteers. It reflects their taste, not a fact, and is unreliable for other groups.",
    "Skin colour is never used. People who may be under 18, or whose faces are too small to check, are never matched.",
    "By default pairs are limited to one man and one woman by apparent gender, so same-sex couples are not "
    "predicted unless \"Only pair a man and a woman\" is switched off. Gender read from a face can be wrong, "
    "especially for small or distant faces, so a man may occasionally be read as a woman or the other way round.",
    "With several photos, faces are compared with each other to spot the same person twice "
    "(SFace face matching). This only works within one upload: no names, no database, nothing stored. "
    "Look-alikes such as twins can be merged by mistake, and a very different angle can be missed.",
]

# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------
def analyse(decoded: DecodedImage, detection: Detection, age_answers: dict[str, str] | None = None,
            weights: dict | None = None, targets: list[str] | None = None,
            gender_rule: bool | None = None) -> dict:
    """Analyse one photo. See analyse_photos for the details."""
    return analyse_photos([(decoded, detection)], age_answers, weights, targets, gender_rule)


# ---------------------------------------------------------------------------
# Measurements are cached, so "Recalculate", "Find their matches" and age answers
# (which only change the matching) don't run the models again for the same photos.
# The cache holds numbers only (no photos), for the last few uploads.
# ---------------------------------------------------------------------------
_MEASURE_CACHE: OrderedDict[str, dict] = OrderedDict()
MEASURE_CACHE_SIZE = 4


def _photos_key(photos: list[tuple[DecodedImage, Detection]]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for decoded, det in photos:
        h.update(str(decoded.image.shape).encode())
        h.update(decoded.image.tobytes())
        h.update(repr([(f.x, f.y, f.w, f.h) for f in det.faces]).encode())
    h.update(f"{config.LOW_MEMORY}{config.SMILE_CHECK_ENABLED}".encode())
    return h.hexdigest()


def clear_measure_cache() -> None:
    _MEASURE_CACHE.clear()


def _measure(photos: list[tuple[DecodedImage, Detection]], faces: list) -> tuple[dict, bool]:
    """Run the models once per set of photos: each person's features, face quality, same-person groups."""
    key = _photos_key(photos)
    if key in _MEASURE_CACHE:
        _MEASURE_CACHE.move_to_end(key)
        return copy.deepcopy(_MEASURE_CACHE[key]), True

    people, quality = {}, {}
    for f in faces:
        img = photos[f.photo][0].image
        people[f.label] = describe_person(img, f, with_attractiveness=not config.LOW_MEMORY)
        quality[f.label] = quality_flags(grey_stats(face_region(img, f)), face=f)

    if config.LOW_MEMORY:
        # Free the age models, then rate attractiveness in its own pass, then free it
        # too before the same-person model loads: only one stage's models at a time.
        release_models()
        release_memory()
        for f in faces:
            people[f.label]["attractiveness"] = estimate_attractiveness(photos[f.photo][0].image, f)
        release_models()
        release_memory()

    # The same person in two photos is one person: keep the largest face, mark the rest.
    same = same_people([d.image for d, _ in photos], faces)
    for label, keep in same["duplicate_of"].items():
        people[label]["duplicate_of"] = keep
        people[label]["same_person_similarity"] = same["similarity"].get(label)
    for group in same["groups"]:
        people[group[0]]["also_in"] = [{"label": x, "photo": next(f.photo for f in faces if f.label == x) + 1}
                                       for x in group[1:]]

    measured = {"people": people, "quality": quality, "same": same}
    _MEASURE_CACHE[key] = copy.deepcopy(measured)
    while len(_MEASURE_CACHE) > MEASURE_CACHE_SIZE:
        _MEASURE_CACHE.popitem(last=False)
    return measured, False


def analyse_photos(photos: list[tuple[DecodedImage, Detection]],
                   age_answers: dict[str, str] | None = None,
                   weights: dict | None = None,
                   targets: list[str] | None = None,
                   gender_rule: bool | None = None) -> dict:
    """Build the structured, JSON-serialisable analysis result for one or more photos.

    * Faces from all photos form ONE group, labelled Person A, B, ... photo by photo.
    * Pairs from the same photo are rated on every factor; pairs from different
      photos have no shared geometry, so proximity factors are skipped for them.
    * ``age_answers`` maps a label to "adult" or "child", as confirmed by the user.
    * ``weights`` maps factor keys to 0-100 (missing keys use the defaults).
    * ``targets`` (optional) lists the people to find matches for, e.g. ["Person C"].
    * ``gender_rule`` False lets any two adults be paired; None uses config.GENDER_RULE_ENABLED.
    """
    gender_rule = config.GENDER_RULE_ENABLED if gender_rule is None else gender_rule
    age_answers = age_answers or {}
    weights = parse_weights(weights)
    faces = label_across_photos([det.faces for _, det in photos])
    n = len(faces)

    images = []
    for p, (decoded, det) in enumerate(photos):
        img = decoded.image
        h, w = img.shape[:2]
        s = min(1.0, 1024 / max(h, w))
        small = img if s == 1.0 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        images.append({"photo": p + 1, "width": decoded.width, "height": decoded.height,
                       "format": decoded.fmt.upper(), "quality_flags": quality_flags(grey_stats(small)),
                       "face_count": len(det.faces)})

    # Steps 3-4: read each person's features and spot the same person twice (cached per set of photos)
    measured, reused = _measure(photos, faces)
    people, same = measured["people"], measured["same"]
    face_rows = []
    for f in faces:
        person = people[f.label]
        person["age"] = apply_age_answers(person["age"], age_answers.get(f.label))
        face_rows.append({
            "index": f.index,
            "label": f.label,
            "letter": f.letter,
            "photo": f.photo + 1,
            "colour": colour_hex(f.index),
            "box": {"x": f.x, "y": f.y, "w": f.w, "h": f.h},
            "confidence": round(f.score, 3),
            "quality_flags": measured["quality"][f.label],
            "features": person,
        })

    # Step 5: score every pair. "Side by side" is judged among the adults of the same photo only, so a child
    # standing between two parents does not count against them.
    adult_order = {p: [f.label for f in faces if f.photo == p and is_eligible(people[f.label])]
                   for p in range(len(photos))}
    scored = []
    for a, b in unique_pairs(faces):
        if a.photo == b.photo:
            feat = pair_features(a, b)
            order = adult_order[a.photo]
            adjacent = (a.label in order and b.label in order
                        and abs(order.index(a.label) - order.index(b.label)) == 1)
            geometry = {**feat, "adjacent_in_row": int(adjacent)}
        else:
            feat, geometry = None, None
        row = score_pair(a, b, people[a.label], people[b.label], geometry, weights, gender_rule)
        row["geometry"] = feat
        scored.append(row)
    assert len(scored) == pair_count(n)

    # Step 6: choose the couples
    prediction = predict(scored, people, n, targets)

    return {
        "app_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "research_question": RESEARCH_QUESTION,
        "method": METHOD,
        "photo_count": len(photos),
        "image": images[0] if images else None,
        "images": images,
        "detector": {
            "name": "YuNet (OpenCV FaceDetectorYN)",
            "opencv_version": cv2.__version__,
            "total_detected": sum(det.total_detected for _, det in photos),
            "capped_at": config.MAX_FACES if any(det.capped for _, det in photos) else None,
        },
        "face_count": n,
        "people_count": n - len(same["duplicate_of"]),
        "same_person": {"checked": same.get("checked", False), "groups": same["groups"],
                        "threshold": config.SAME_PERSON_COSINE},
        "pair_count": pair_count(n),
        "weights": weights,
        "gender_rule": gender_rule,
        "measurements_reused": reused,
        "min_match_score": MIN_MATCH_SCORE,
        "factors": factor_catalogue(),
        "prediction": prediction,
        "age_answers_used": {k: v for k, v in age_answers.items() if k in people},
        "faces": face_rows,
        "pair_scores": sorted(scored, key=lambda p: (-p["match_score"], p["a"], p["b"])),
        "limitations": LIMITATIONS,
    }
