"""Keep photos ONLY when the user agrees, so they can help train and test the model.

The upload form has an optional tick box, unticked by default. Only when it is
ticked are the photos and their results saved, each upload in its own folder:

    data/consented/<reference>/photo_1.jpg, photo_2.png, ...
    data/consented/<reference>/record.json   what the app found, and the consent given

The user is shown the reference, so the upload can be found and deleted if they
ask. Nothing is saved without consent, and saving never stops an analysis.
Switch collection off with the environment variable CONSENT_COLLECTION=0.

Before using collected photos to train anything, get your supervisor's and the
university's ethics approval. These photos show real people.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from datetime import datetime, timezone

from app import __version__, config
from app.images.upload_checks import sniff_format

log = logging.getLogger(__name__)

CONSENT_VERSION = 1
CONSENT_TEXT = (
    "I agree that these photos and their results may be kept and used to train and test the model. "
    "I have permission from everyone in the photos, and from a parent or guardian for anyone under 18."
)
EXTENSIONS = {"jpeg": "jpg", "png": "png", "webp": "webp"}


def _record(result: dict, files: list[str], reference: str) -> dict:
    people = []
    for f in result.get("faces", []):
        feats = f.get("features", {})
        age = feats.get("age") or {}
        gender = age.get("gender") or {}
        people.append({
            "label": f["label"], "photo": f.get("photo", 1), "box": f["box"],
            "age": age.get("years"), "adult": age.get("adult"), "age_reason": age.get("reason"),
            "confirmed_by_user": age.get("confirmed_by_user", False),
            "apparent_gender": gender.get("apparent"),
            "attractiveness": (feats.get("attractiveness") or {}).get("score"),
            "outfit": (feats.get("outfit") or {}).get("name"),
            "same_person_as": feats.get("duplicate_of"),
        })
    return {
        "reference": reference,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "app_version": __version__,
        "consent": {"version": CONSENT_VERSION, "text": CONSENT_TEXT, "given": True},
        "photos": files,
        "people": people,
        "predicted_couples": [{"pair": p["pair"], "score": p["match_score"]}
                              for p in result.get("prediction", {}).get("pairs", [])],
        "weights": result.get("weights"),
    }


def save(datas: list[bytes], result: dict) -> dict:
    """Save one consented upload. Returns {"saved": bool, "reference": str | None}."""
    if not config.CONSENT_COLLECTION_ENABLED:
        return {"saved": False, "reference": None}
    reference = uuid.uuid4().hex[:8]
    folder = config.CONSENT_DIR / reference
    try:
        folder.mkdir(parents=True, exist_ok=False)
        files = []
        for i, data in enumerate(datas, 1):
            name = f"photo_{i}.{EXTENSIONS.get(sniff_format(data), 'bin')}"
            (folder / name).write_bytes(data)
            files.append(name)
        (folder / "record.json").write_text(json.dumps(_record(result, files, reference), indent=2), encoding="utf-8")
        log.info("Saved consented upload %s (%d photos)", reference, len(files))
        return {"saved": True, "reference": reference}
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save consented upload: %s", type(exc).__name__)
        shutil.rmtree(folder, ignore_errors=True)
        return {"saved": False, "reference": None}


def count() -> int:
    """How many consented uploads are stored (for the developer page)."""
    if not config.CONSENT_DIR.is_dir():
        return 0
    return sum(1 for p in config.CONSENT_DIR.iterdir() if (p / "record.json").is_file())
