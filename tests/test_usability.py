"""Usability fixes: reused measurements, gender-rule option, busy server, developer password,
better matching for large groups."""

from __future__ import annotations

import threading

from fastapi.testclient import TestClient

from app import config, main
from app.matching.choose_couples import improve_by_swapping
from tests.conftest import load

client = TestClient(main.app)


def post(data=None, name="group_four.jpg"):
    return client.post("/api/analyse", files=[("photo", ("a.jpg", load(name), "image/jpeg"))], data=data or {})


def test_recalculating_reuses_the_measurements():
    first = post().json()
    again = post({"weights": '{"age": 0, "attractiveness": 30, "outfit": 100, "height": 5}'}).json()
    assert first["measurements_reused"] is False and again["measurements_reused"] is True
    ages = lambda r: [f["features"]["age"]["years"] for f in r["faces"]]
    assert ages(first) == ages(again)                       # same measurements, new weights
    assert again["weights"]["outfit"] == 100


def test_gender_rule_can_be_switched_off_per_analysis():
    on = post().json()
    off = post({"gender_rule": "off"}).json()
    assert on["gender_rule"] is True and on["prediction"]["pairs"] == []
    assert off["gender_rule"] is False and len(off["prediction"]["pairs"]) == 2


def test_busy_server_answers_503_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(config, "ANALYSIS_WAIT_SECONDS", 0)
    main._analysis_lock.acquire()
    try:
        res = post()
    finally:
        main._analysis_lock.release()
    assert res.status_code == 503 and res.json()["detail"]["code"] == "busy"


def test_developer_password(monkeypatch):
    assert client.post("/api/developer/check").status_code == 200          # no password set
    monkeypatch.setattr(config, "DEVELOPER_PASSWORD", "s3cret")
    assert client.get("/api/health").json()["developer_password"] is True
    assert client.get("/api/evaluation").status_code == 401
    assert client.post("/api/developer/check", headers={"X-Developer-Password": "nope"}).status_code == 401
    assert client.post("/api/developer/check", headers={"X-Developer-Password": "s3cret"}).status_code == 200
    assert client.get("/api/evaluation", headers={"X-Developer-Password": "s3cret"}).status_code == 200


def _p(a, b, s):
    return {"a": a, "b": b, "match_score": s}


def test_swapping_fixes_a_bad_best_first_choice():
    cands = [_p("A", "B", 90), _p("A", "C", 85), _p("B", "D", 85), _p("C", "D", 36)]
    greedy = [cands[0], cands[3]]                           # A-B then C-D: total gain 55 + 1
    better = improve_by_swapping(greedy, cands)
    assert {frozenset((p["a"], p["b"])) for p in better} == {frozenset("AC"), frozenset("BD")}   # 50 + 50
