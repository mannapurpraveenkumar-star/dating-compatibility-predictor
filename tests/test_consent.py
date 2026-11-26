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
