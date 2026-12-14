from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import config, main
from tests.conftest import load

client = TestClient(main.app)


def post(data: bytes, name: str = "photo.jpg", mime: str = "image/jpeg"):
    return client.post("/api/analyse", files={"photo": (name, data, mime)})


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["detector_ready"] is True
    assert body["age_model"] is True and body["expression_model"] is True
    assert body["limits"]["formats"] == ["jpeg", "png", "webp"]


def test_index_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "THE DATING GAME" in r.text
    assert client.get("/static/script.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


@pytest.mark.parametrize("name,mime", [
    ("group_four.jpg", "image/jpeg"), ("group_four.png", "image/png"), ("group_four.webp", "image/webp"),
])
def test_analyse_group_photo(name, mime, no_gender_rule):
    r = post(load(name), name, mime)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["face_count"] == 4 and body["pair_count"] == 6
    pair = body["prediction"]["pair"]
    assert pair and len(pair) == 2
    matched = sorted(label for x in body["prediction"]["pairs"] for label in x["pair"])
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")
    assert len(body["crops"]) == 4
    assert sorted(c["label"] for c in body["crops"] if c["in_pair"]) == matched
    assert all(c["image"].startswith("data:image/png;base64,") for c in body["crops"])
    assert body["report_markdown"].startswith("# THE DATING GAME")
    assert body["report_html"].startswith("<!doctype html>")
    assert r.headers["cache-control"] == "no-store"


def test_analyse_single_face():
    body = post(load("single_face.jpg")).json()
    assert body["face_count"] == 1 and body["pair_count"] == 0
    assert body["prediction"]["pair"] is None


def test_analyse_no_faces_is_not_an_error():
    r = post(load("no_face.jpg"))
    assert r.status_code == 200
    assert r.json()["face_count"] == 0


def test_unsupported_format():
    r = post(b"GIF89a" + b"\x00" * 200, "a.gif", "image/gif")
    assert r.status_code == 415
    assert r.json()["detail"]["code"] == "unsupported_format"


def test_filename_and_mime_are_not_trusted():
    # A text file pretending to be a JPEG is still rejected.
    r = post(b"not an image at all" * 20, "fake.jpg", "image/jpeg")
    assert r.status_code == 415


def test_corrupted_image():
    r = post(load("group_four.jpg")[:400])
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "corrupted_image"


def test_empty_file():
    r = post(b"")
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "empty_file"


def test_missing_photo_field():
    r = client.post("/api/analyse", files={"other": ("a.jpg", b"123", "image/jpeg")})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "missing_file"


def test_not_multipart():
    r = client.post("/api/analyse", json={"photo": "x"})
    assert r.status_code == 400


def test_file_too_large(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10_000)
    r = post(load("group_four.jpg"))       # ~80 KB
    assert r.status_code == 413
    assert r.json()["detail"]["code"] == "file_too_large"


def test_unexpected_error_returns_500_without_crashing(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated bug")

    monkeypatch.setattr(main, "analyse_photos", boom)
    r = post(load("group_four.jpg"))
    assert r.status_code == 500
    assert r.json()["detail"]["code"] == "internal_error"
    assert client.get("/api/health").status_code == 200   # server still alive


def test_age_answers_override_the_models(no_gender_rule):
    # Mark everyone in the test photo as under 18: nobody may be paired.
    labels = ",".join(f"Person {c}" for c in "ABCD")
    r = client.post("/api/analyse", files={"photo": ("g.jpg", load("group_four.jpg"), "image/jpeg")},
                    data={"children": labels})
    body = r.json()
    assert r.status_code == 200 and body["prediction"]["pairs"] == []
    assert all(f["features"]["age"]["reason"] == "marked as under 18 by you" for f in body["faces"])


def test_age_answers_let_small_faces_be_paired(no_gender_rule):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(load("group_four.jpg"), np.uint8), cv2.IMREAD_COLOR)
    small = cv2.resize(img, (420, 170), interpolation=cv2.INTER_AREA)       # faces about 30 px
    data = cv2.imencode(".png", small)[1].tobytes()
    first = post(data, "s.png", "image/png").json()
    assert first["prediction"]["pairs"] == [] and first["prediction"].get("needs_age_check")
    labels = ",".join(f["label"] for f in first["faces"])
    second = client.post("/api/analyse", files={"photo": ("s.png", data, "image/png")},
                         data={"adults": labels}).json()
    assert second["prediction"]["pairs"], second["prediction"]["message"]
    assert all(f["features"]["age"]["confirmed_by_user"] for f in second["faces"])


def test_bad_age_labels_are_ignored():
    from app.main import parse_age_answers
    assert parse_age_answers("Person A, nonsense,<script>", "Person B,Person A") == {
        "Person A": "child", "Person B": "child"}


def test_factors_endpoint():
    body = client.get("/api/factors").json()
    keys = [f["key"] for f in body["factors"]]
    assert keys[:2] == ["age", "attractiveness"] and "closeness" in keys
    assert body["min_match_score"] == 35


def test_weights_are_applied(no_gender_rule):
    import json
    data = {"weights": json.dumps({"closeness": 50, "age": 0})}
    body = client.post("/api/analyse", files={"photo": ("g.jpg", load("group_four.jpg"), "image/jpeg")},
                       data=data).json()
    assert body["weights"]["closeness"] == 50 and body["weights"]["age"] == 0
    first = body["pair_scores"][0]["breakdown"]
    assert any(b["feature"] == "closeness" and b["points"] for b in first)


def test_bad_weights_fall_back_to_defaults():
    body = client.post("/api/analyse", files={"photo": ("g.jpg", load("group_four.jpg"), "image/jpeg")},
                       data={"weights": "not json"}).json()
    from app.matching.factors import DEFAULT_WEIGHTS
    assert body["weights"] == DEFAULT_WEIGHTS


def test_two_photos_form_one_group(no_gender_rule):
    files = [("photo", ("a.jpg", load("group_four.jpg"), "image/jpeg")),
             ("photo", ("b.jpg", load("single_face.jpg"), "image/jpeg"))]
    body = client.post("/api/analyse", files=files).json()
    assert body["photo_count"] == 2 and body["face_count"] == 5 and body["pair_count"] == 10
    assert len(body["annotated_images"]) == 2
    assert [f["photo"] for f in body["faces"]] == [1, 1, 1, 1, 2]
    assert body["faces"][4]["label"] == "Person E"
    cross = [p for p in body["pair_scores"] if "Person E" in (p["a"], p["b"])]
    assert len(cross) == 4 and all(p["same_photo"] is False for p in cross)


def test_too_many_photos():
    files = [("photo", (f"{i}.jpg", load("single_face.jpg"), "image/jpeg")) for i in range(6)]
    r = client.post("/api/analyse", files=files)
    assert r.status_code == 400 and r.json()["detail"]["code"] == "too_many_photos"


def test_bad_second_photo_is_named():
    files = [("photo", ("a.jpg", load("single_face.jpg"), "image/jpeg")),
             ("photo", ("b.jpg", b"not an image" * 20, "image/jpeg"))]
    r = client.post("/api/analyse", files=files)
    assert r.status_code == 415 and r.json()["detail"]["message"].startswith("Photo 2:")


def test_targets_field_and_combined_picture_for_several_photos():
    from tests.conftest import load
    files = [("photo", ("a.jpg", load("group_four.jpg"), "image/jpeg")),
             ("photo", ("b.jpg", load("single_face.jpg"), "image/jpeg"))]
    body = client.post("/api/analyse", files=files, data={"targets": "Person B, not-a-label"}).json()
    assert body["prediction"]["targets"] == ["Person B"]
    assert "couples_image" in body          # None here (no couple: same gender), a picture when couples exist


def test_couples_montage_joins_a_couple_across_photos():
    import numpy as np
    from app.faces.face import Face
    from app.images.drawing import couples_montage
    a = Face(0, "Person A", "A", 40, 60, 60, 60, 0.9, photo=0)
    b = Face(1, "Person B", "B", 50, 70, 60, 60, 0.9, photo=1)
    imgs = [np.full((200, 160, 3), 120, np.uint8), np.full((240, 200, 3), 120, np.uint8)]
    out = couples_montage(imgs, [a, b], [{"pair": ["Person A", "Person B"], "match_score": 81}])
    assert out.shape[0] > 520                # a band above the photos holds the bracket
    assert (out[:out.shape[0] - 520] != 250).any()   # something (the bracket) was drawn in it
