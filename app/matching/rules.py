"""Who may be paired at all. Rules, not machine learning.

1. ADULTS ONLY: a person is matched only if the age check (features/age.py)
   marked them an adult, or the user did under "Check ages".
2. COUNTED ONCE: a repeat of someone already counted (same person in two
   photos, faces/same_person.py) is never matched.
3. ONE MAN AND ONE WOMAN: a pair is blocked as "same apparent gender" when the
   gender model (features/gender.py) says the two more likely look the same
   gender than not: P(same) = pA*pB + (1-pA)*(1-pB) > GENDER_SAME_LIMIT (0.5),
   with p = P(male) for each person. Unsure readings (near 0.5) rarely block.
   Users can untick "Only pair a man and a woman"; the default is in config.py.
"""

from __future__ import annotations

from app import config


def is_eligible(person: dict) -> bool:
    if person.get("duplicate_of"):
        return False
    age = person.get("age") or {}
    return bool(age.get("adult"))


def exclusion_reason(person: dict) -> str:
    if person.get("duplicate_of"):
        return f"same person as {person['duplicate_of']}"
    age = person.get("age") or {}
    return age.get("reason") or "age could not be checked"


def p_male(gender: dict) -> float:
    """The model's probability that a face looks male, from its reading."""
    c = float(gender["confidence"])
    return c if gender["apparent"] == "male" else 1.0 - c


def same_gender_chance(ga: dict, gb: dict) -> float:
    """Chance two faces look the same gender: both male or both female."""
    a, b = p_male(ga), p_male(gb)
    return a * b + (1 - a) * (1 - b)


def same_apparent_gender(pa: dict, pb: dict, enabled: bool | None = None) -> bool:
    """True when the two people more likely look the same gender than not.

    ``enabled`` lets one analysis switch the rule off (the user's "Only pair a man and
    a woman" tick box); None means the setting in config.py.
    """
    ga = (pa.get("age") or {}).get("gender")
    gb = (pb.get("age") or {}).get("gender")
    enabled = config.GENDER_RULE_ENABLED if enabled is None else enabled
    if not enabled or not ga or not gb:
        return False
    return same_gender_chance(ga, gb) > config.GENDER_SAME_LIMIT
