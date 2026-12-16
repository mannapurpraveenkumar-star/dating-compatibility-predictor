"""Who may be paired at all. Rules, not machine learning.

1. ADULTS ONLY: a person is matched only if the age check (features/age.py)
   marked them an adult, or the user did under "Check ages".
2. COUNTED ONCE: a repeat of someone already counted (same person in two
   photos, faces/same_person.py) is never matched.
3. ONE MAN AND ONE WOMAN: a pair is blocked as "same apparent gender" only when
   the gender model is at least GENDER_CONFIDENT sure about BOTH people
   (features/gender.py). Switch off with GENDER_RULE_ENABLED in config.py.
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


def same_apparent_gender(pa: dict, pb: dict, enabled: bool | None = None) -> bool:
    """True only when the model is confident both people have the same apparent gender.

    ``enabled`` lets one analysis switch the rule off (the user's "Only pair a man and
    a woman" tick box); None means the setting in config.py.
    """
    ga = (pa.get("age") or {}).get("gender")
    gb = (pb.get("age") or {}).get("gender")
    enabled = config.GENDER_RULE_ENABLED if enabled is None else enabled
    if not enabled or not ga or not gb:
        return False
    confident = min(ga["confidence"], gb["confidence"]) >= config.GENDER_CONFIDENT
    return confident and ga["apparent"] == gb["apparent"]
