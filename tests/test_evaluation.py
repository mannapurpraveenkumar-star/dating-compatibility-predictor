"""Attractiveness evaluation: ordinal measures and rater agreement.

Expected values were checked against scikit-learn, SciPy, pingouin and the
krippendorff package; the app itself needs none of them.
"""

from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from app.evaluation import ordinal_metrics as om
from app.evaluation import rater_agreement as ra

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"

# The worked example from the brief: true [5,2,4,3,1], predicted [4,2,1,4,1]
ACTUAL, PREDICTED = [5, 2, 4, 3, 1], [4, 2, 1, 4, 1]


def test_brief_example():
    assert om.exact_accuracy(ACTUAL, PREDICTED) == pytest.approx(0.4)
    assert om.within_one_accuracy(ACTUAL, PREDICTED) == pytest.approx(0.8)
    assert om.mae(ACTUAL, PREDICTED) == pytest.approx(1.0)
    assert om.rmse(ACTUAL, PREDICTED) == pytest.approx(1.4832, abs=1e-4)
    assert om.quadratic_weighted_kappa(ACTUAL, PREDICTED) == pytest.approx(10 / 21)
    assert om.macro_f1(ACTUAL, PREDICTED) == pytest.approx(1 / 3)
    assert om.spearman(ACTUAL, PREDICTED) == pytest.approx(0.4743416490, abs=1e-9)


def test_quadratic_kappa_matches_reference():
    assert om.quadratic_weighted_kappa([1, 2, 3, 4, 5, 3], [1, 3, 3, 5, 4, 2]) == pytest.approx(0.8)


def test_perfect_and_constant_predictions():
    assert om.quadratic_weighted_kappa([1, 3, 5], [1, 3, 5]) == pytest.approx(1.0)
    assert om.mae([2.5, 3.1], [2.5, 3.1]) == 0
    assert math.isnan(om.pearson([1, 2, 3], [3, 3, 3]))      # no spread: correlation undefined


def test_rounding_to_levels():
    assert om.to_levels([0.2, 1.49, 2.5, 3.51, 5.7]).tolist() == [1, 1, 3, 4, 5]


def test_confusion_matrix_counts_every_face():
    m = om.confusion_matrix(ACTUAL, PREDICTED)
    assert m.sum() == 5 and m[4, 3] == 1 and m[1, 1] == 1        # 5 read as 4; 2 read as 2


def test_spearman_handles_ties():
    assert om.spearman([1, 2, 2, 3], [10, 20, 20, 30]) == pytest.approx(1.0)


def test_evaluate_returns_every_measure():
    out = om.evaluate([3.2, 2.1, 4.4, 1.8], [3.0, 2.4, 4.1, 2.2])
    for key in ("mae", "rmse", "pearson", "spearman", "exact_accuracy", "within_one_accuracy",
                "quadratic_kappa", "macro_f1", "confusion_matrix"):
        assert key in out
    assert out["n"] == 4 and out["within_one_accuracy"] == 1.0


RATERS = np.array([[1, 2, 1], [2, 2, 3], [3, 4, 3], [4, 4, 5], [5, 5, 4], [2, 3, 2]], float)


def test_icc_matches_reference():
    out = ra.icc(RATERS)
    assert out["icc_2_1"] == pytest.approx(0.8235294118)
    assert out["icc_2_k"] == pytest.approx(0.9333333333)
    assert ra.interpret_icc(out["icc_2_1"]) == "good"


def test_krippendorff_alpha_with_missing_ratings():
    m = np.array([[1, 2, np.nan], [2, 2, 3], [3, np.nan, 3], [4, 4, 5], [5, 5, 4], [np.nan, 3, 2]])
    assert ra.krippendorff_alpha_ordinal(m) == pytest.approx(0.8026315789)


def test_perfect_rater_agreement():
    same = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5], [2, 2, 2]], float)
    assert ra.icc(same)["icc_2_1"] == pytest.approx(1.0)
    assert ra.krippendorff_alpha_ordinal(same) == pytest.approx(1.0)


# ---- the script -------------------------------------------------------------------------
spec = importlib.util.spec_from_file_location("evaluate_attractiveness", ROOT / "scripts" / "evaluate_attractiveness.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_reads_labels_and_ratings(tmp_path):
    (tmp_path / "test.txt").write_text("AF1.jpg 2.5\nCM7.jpg 3.75\n\n")
    assert script.read_labels(tmp_path / "test.txt") == {"AF1.jpg": 2.5, "CM7.jpg": 3.75}
    with (tmp_path / "r.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([("Rater", "Filename", "Rating"), (1, "AF1.jpg", 2), (2, "AF1.jpg", 3), (1, "CM7.jpg", 4)])
    rows = script.read_ratings(tmp_path / "r.csv")
    m = script.ratings_matrix(rows, ["AF1.jpg", "CM7.jpg"])
    assert m.shape == (2, 2) and m[0].tolist() == [2, 3] and m[1, 0] == 4 and np.isnan(m[1, 1])


def test_script_end_to_end(tmp_path, monkeypatch):
    from app.features.attractiveness import attractiveness_model
    if not attractiveness_model.available:
        pytest.skip("attractiveness model not installed")
    images = tmp_path / "Images"
    images.mkdir()
    lines = []
    for i, name in enumerate(["AF1.jpg", "AM1.jpg", "CF1.jpg", "CM1.jpg"]):
        (images / name).write_bytes((FIXTURES / "single_face.jpg").read_bytes())
        lines.append(f"{name} {2 + i * 0.5}")
    (tmp_path / "test.txt").write_text("\n".join(lines))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["x", "--images", str(images), "--labels", str(tmp_path / "test.txt"),
                                     "--out", str(out)])
    assert script.main() == 0
    report = (out / "report.md").read_text()
    assert "| All faces | 4 |" in report and "Confusion matrix" in report
    rows = list(csv.DictReader((out / "predictions.csv").open()))
    assert len(rows) == 4 and all(1 <= float(r["model_score"]) <= 5 for r in rows)


def test_developer_page_gets_the_evaluation_report(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import config, main
    client = TestClient(main.app)
    monkeypatch.setattr(config, "EVALUATION_REPORT_PATH", tmp_path / "report.md")
    assert client.get("/api/evaluation").json()["available"] is False
    (tmp_path / "report.md").write_text("# Attractiveness model evaluation\n")
    body = client.get("/api/evaluation").json()
    assert body["available"] is True and body["report_markdown"].startswith("# Attractiveness")
