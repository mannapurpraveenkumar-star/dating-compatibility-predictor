"""Photos are kept only when the user ticks the consent box (app/consent_store.py)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app import config, main
from tests.conftest import load

client = TestClient(main.app)


@pytest.fixture
def store(tmp_path, monkeypatch):
    folder = tmp_path / "consented"
    monkeypatch.setattr(config, "CONSENT_DIR", folder)
    monkeypatch.setattr(config, "CONSENT_COLLECTION_ENABLED", True)
    return folder


def post(consent: bool, *names):
    files = [("photo", (f"{i}.jpg", load(n), "image/jpeg")) for i, n in enumerate(names or ("group_four.jpg",))]
    data = {"consent": "yes"} if consent else {}
    return client.post("/api/analyse", files=files, data=data)


def test_nothing_is_saved_without_consent(store):
    body = post(False).json()
    assert body["consent"] == {"saved": False, "reference": None}
    assert not store.exists() or not any(store.iterdir())


def test_photos_and_results_saved_with_consent(store):
    body = post(True, "group_four.jpg", "single_face.jpg").json()
    ref = body["consent"]["reference"]
    assert body["consent"]["saved"] is True and len(ref) == 8
    folder = store / ref
    assert sorted(p.name for p in folder.iterdir()) == ["photo_1.jpg", "photo_2.jpg", "record.json"]
    assert (folder / "photo_1.jpg").read_bytes() == load("group_four.jpg")
    record = json.loads((folder / "record.json").read_text())
    assert record["consent"]["given"] is True and "permission from everyone" in record["consent"]["text"]
    assert record["reference"] == ref and len(record["people"]) == body["face_count"]
    assert {"age", "attractiveness", "apparent_gender", "photo", "box"} <= set(record["people"][0])


def test_collection_can_be_switched_off(store, monkeypatch):
    monkeypatch.setattr(config, "CONSENT_COLLECTION_ENABLED", False)
    body = post(True).json()
    assert body["consent"]["saved"] is False and not store.exists()


def test_a_failed_save_never_breaks_the_analysis(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")                                  # a file where the folder should go
    monkeypatch.setattr(config, "CONSENT_DIR", blocker / "consented")
    monkeypatch.setattr(config, "CONSENT_COLLECTION_ENABLED", True)
    res = post(True)
    assert res.status_code == 200 and res.json()["consent"]["saved"] is False


def test_health_reports_collection(store):
    post(True)
    h = client.get("/api/health").json()
    assert h["consent_collection"] is True and h["consented_uploads"] == 1


# ---- keeping shared photos in a private GitHub repository ------------------------------
import base64
import urllib.error

from app import consent_store


class FakeGitHub:
    """Stands in for GitHub's contents API: a dict of path -> bytes."""

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def __call__(self, method, path, body=None, raw=False):
        if method == "PUT":
            self.files[path] = base64.b64decode(body["content"])
            return {"content": {"path": path}}
        if path in self.files:
            return self.files[path] if raw else {"type": "file"}
        children = {p[len(path) + 1:].split("/")[0] for p in self.files if p.startswith(path + "/")}
        if not children:
            raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
        return [{"name": c, "type": "dir" if any(p.startswith(f"{path}/{c}/") for p in self.files) else "file"}
                for c in sorted(children)]


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(consent_store, "_github", fake)
    monkeypatch.setattr(config, "CONSENT_GITHUB_REPO", "someone/shared-photos")
    monkeypatch.setattr(config, "CONSENT_GITHUB_TOKEN", "token")
    monkeypatch.setattr(config, "CONSENT_COLLECTION_ENABLED", True)
    consent_store._forget_cache()
    yield fake
    consent_store._forget_cache()


def test_github_storage_saves_lists_and_serves_photos(github, monkeypatch):
    body = post(True, "group_four.jpg", "single_face.jpg").json()
    ref = body["consent"]["reference"]
    assert body["consent"]["saved"] is True
    assert sorted(github.files) == [f"consented/{ref}/{n}" for n in ("photo_1.jpg", "photo_2.jpg", "record.json")]
    assert github.files[f"consented/{ref}/photo_1.jpg"] == load("group_four.jpg")

    # no developer password: shared photos stay locked
    assert client.get("/api/developer/shared").json()["detail"]["code"] == "password_required"
    monkeypatch.setattr(config, "DEVELOPER_PASSWORD", "pw")
    assert client.get("/api/developer/shared").status_code == 401
    h = {"X-Developer-Password": "pw"}
    listing = client.get("/api/developer/shared", headers=h).json()
    assert listing["storage"] == "github" and [u["reference"] for u in listing["uploads"]] == [ref]
    assert listing["uploads"][0]["photos"] == ["photo_1.jpg", "photo_2.jpg"]
    photo = client.get(f"/api/developer/shared/{ref}/photo_1.jpg", headers=h)
    assert photo.status_code == 200 and photo.content == load("group_four.jpg") and photo.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/developer/shared/{ref}/../../secret", headers=h).status_code == 404
    assert client.get("/api/health").json()["consented_uploads"] == 1


def test_github_failure_never_breaks_the_analysis(github, monkeypatch):
    def broken(*a, **k):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(consent_store, "_github", broken)
    res = post(True)
    assert res.status_code == 200 and res.json()["consent"]["saved"] is False


def test_local_shared_photos_listed_without_password(store):
    ref = post(True).json()["consent"]["reference"]
    listing = client.get("/api/developer/shared").json()
    assert listing["storage"] == "local" and listing["uploads"][0]["reference"] == ref
    assert client.get(f"/api/developer/shared/{ref}/photo_1.jpg").content == load("group_four.jpg")
