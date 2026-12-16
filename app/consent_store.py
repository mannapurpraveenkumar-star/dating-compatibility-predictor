"""Keep photos ONLY when the user agrees, so they can help train and test the model.

The upload form has an optional tick box, unticked by default. Only when it is
ticked are the photos and their results saved, each upload in its own folder:

    consented/<reference>/photo_1.jpg, photo_2.png, ...
    consented/<reference>/record.json   what the app found, and the consent given

WHERE THEY ARE KEPT
  * GitHub (for the live site): when CONSENT_GITHUB_REPO and CONSENT_GITHUB_TOKEN
    are set, every file goes into that PRIVATE repository through GitHub's API.
    Use a separate repository, never the code repository: pushing to the code
    repository would redeploy the site, and it may be public.
  * This computer (default): data/consented/ inside the project. data/ is in
    .gitignore, so these photos are never pushed with the code.

The user is shown the reference, so the upload can be found and deleted if they
ask. Nothing is saved without consent, and saving never stops an analysis.
Switch collection off with the environment variable CONSENT_COLLECTION=0.
The developer page lists the uploads (password-protected when stored on GitHub).

Before using collected photos to train anything, get your supervisor's and the
university's ethics approval. These photos show real people.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import shutil
import time
import urllib.error
import urllib.request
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
REFERENCE_RE = re.compile(r"^[0-9a-f]{8}$")
FILE_RE = re.compile(r"^(photo_\d{1,2}\.(jpg|png|webp)|record\.json)$")
CONTENT_TYPES = {"jpg": "image/jpeg", "png": "image/png", "webp": "image/webp", "json": "application/json"}
_CACHE_SECONDS = 60
_cache: dict[str, tuple[float, object]] = {}


def storage() -> str:
    """'github' when a private repository is configured, otherwise 'local'."""
    return "github" if config.CONSENT_GITHUB_REPO and config.CONSENT_GITHUB_TOKEN else "local"


# ---------------------------------------------------------------------------
# GitHub contents API (no extra packages: urllib from the standard library)
# ---------------------------------------------------------------------------
def _github(method: str, path: str, body: dict | None = None, raw: bool = False):
    url = f"https://api.github.com/repos/{config.CONSENT_GITHUB_REPO}/contents/{path}"
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body else None, headers={
        "Authorization": f"Bearer {config.CONSENT_GITHUB_TOKEN}",
        "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "the-dating-game",
    })
    with urllib.request.urlopen(req, timeout=20) as res:
        data = res.read()
    return data if raw else json.loads(data or b"null")


def _cached(key: str, make):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < _CACHE_SECONDS:
        return hit[1]
    value = make()
    _cache[key] = (time.time(), value)
    return value


def _forget_cache() -> None:
    _cache.clear()


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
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
    names = [f"photo_{i}.{EXTENSIONS.get(sniff_format(d), 'bin')}" for i, d in enumerate(datas, 1)]
    record = json.dumps(_record(result, names, reference), indent=2).encode("utf-8")
    files = list(zip(names, datas)) + [("record.json", record)]
    if storage() == "github":
        return _save_github(reference, files)
    return _save_local(reference, files)


def _save_local(reference: str, files: list[tuple[str, bytes]]) -> dict:
    folder = config.CONSENT_DIR / reference
    try:
        folder.mkdir(parents=True, exist_ok=False)
        for name, data in files:
            (folder / name).write_bytes(data)
        log.info("Saved consented upload %s (%d files)", reference, len(files))
        return {"saved": True, "reference": reference}
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save consented upload: %s", type(exc).__name__)
        shutil.rmtree(folder, ignore_errors=True)
        return {"saved": False, "reference": None}


def _save_github(reference: str, files: list[tuple[str, bytes]]) -> dict:
    try:
        for name, data in files:
            _github("PUT", f"{config.CONSENT_GITHUB_FOLDER}/{reference}/{name}", {
                "message": f"Shared photos {reference}: {name}",
                "content": base64.b64encode(data).decode("ascii"),
            })
        _forget_cache()
        log.info("Saved consented upload %s to GitHub (%d files)", reference, len(files))
        return {"saved": True, "reference": reference}
    except Exception as exc:  # noqa: BLE001  (network, token, repo name...)
        detail = f" {exc.code}" if isinstance(exc, urllib.error.HTTPError) else ""
        log.warning("Could not save consented upload to GitHub: %s%s", type(exc).__name__, detail)
        return {"saved": False, "reference": None}


# ---------------------------------------------------------------------------
# Reading back (developer page)
# ---------------------------------------------------------------------------
def _references() -> list[str]:
    if storage() == "github":
        def listing():
            try:
                items = _github("GET", config.CONSENT_GITHUB_FOLDER)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:          # nothing saved yet
                    return []
                raise
            return [i["name"] for i in items if i.get("type") == "dir" and REFERENCE_RE.match(i["name"])]
        return _cached("refs", listing)
    if not config.CONSENT_DIR.is_dir():
        return []
    return [p.name for p in config.CONSENT_DIR.iterdir()
            if REFERENCE_RE.match(p.name) and (p / "record.json").is_file()]


def count() -> int | None:
    """How many consented uploads are stored, or None if the storage can't be reached."""
    try:
        return len(_references())
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not count consented uploads: %s", type(exc).__name__)
        return None


def read_file(reference: str, name: str) -> tuple[bytes, str]:
    """One file of one upload. Raises KeyError if the names aren't valid or it doesn't exist."""
    if not REFERENCE_RE.match(reference) or not FILE_RE.match(name):
        raise KeyError(name)
    kind = CONTENT_TYPES[name.rsplit(".", 1)[1]]
    if storage() == "github":
        try:
            return _github("GET", f"{config.CONSENT_GITHUB_FOLDER}/{reference}/{name}", raw=True), kind
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise KeyError(name) from exc
            raise
    path = config.CONSENT_DIR / reference / name
    if not path.is_file():
        raise KeyError(name)
    return path.read_bytes(), kind


def list_uploads(limit: int = 50) -> list[dict]:
    """The newest uploads with a short summary each (reads every record.json)."""
    def summary(ref: str) -> dict:
        record = json.loads(read_file(ref, "record.json")[0])
        return {"reference": ref, "saved_at": record.get("saved_at"), "photos": record.get("photos", []),
                "people": len(record.get("people", [])), "couples": record.get("predicted_couples", []),
                "app_version": record.get("app_version")}
    out = []
    for ref in _references():
        try:
            out.append(_cached(f"rec:{ref}", lambda ref=ref: summary(ref)))
        except Exception as exc:  # noqa: BLE001  one broken upload shouldn't hide the rest
            log.warning("Could not read consented upload %s: %s", ref, type(exc).__name__)
    out.sort(key=lambda u: u.get("saved_at") or "", reverse=True)
    return out[:limit]
