"""Evaluate the attractiveness model against the human ratings of SCUT-FBP5500.

The question it answers is not "can the model judge attractiveness?" (there is
no single right answer) but "how closely does it reproduce the ratings given by
this particular group of 60 raters?".

WHAT YOU NEED
  The SCUT-FBP5500 dataset (non-commercial research use), from
  https://github.com/HCIILAB/SCUT-FBP5500-Database-Release . Unzip it; it holds:
    Images/                      5,500 face photos (AF..., AM..., CF..., CM...)
    train_test_files/split_of_60%training and 40%testing/test.txt
                                 one line per test face: "<file name> <average rating>"
    All_Ratings.xlsx             every rater's score for every face

RUN (Windows, from the project folder)
  .\\.venv\\Scripts\\python.exe scripts\\evaluate_attractiveness.py `
      --images "D:\\SCUT-FBP5500_v2\\Images" `
      --labels "D:\\SCUT-FBP5500_v2\\train_test_files\\split_of_60%training and 40%testing\\test.txt" `
      --ratings "D:\\SCUT-FBP5500_v2\\All_Ratings.xlsx"

  --ratings is optional (it adds rater agreement). Reading .xlsx needs
  `pip install openpyxl`; or save the sheet as CSV and pass the .csv instead.
  --limit 200 runs on the first 200 faces only, for a quick check.

WHAT YOU GET (in reports/attractiveness_evaluation/ by default)
  report.md        all measures, overall and per group, the confusion matrix and rater agreement
  results.json     the same numbers, which the website's developer page shows as tables
  predictions.csv  one row per face: human average, model score, error, group

Use the TEST list, not all 5,500 faces: if the released model was trained on
some of the faces you test on, its results look better than they really are.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluation.ordinal_metrics import LEVELS, evaluate  # noqa: E402
from app.evaluation.rater_agreement import icc, interpret_icc, krippendorff_alpha_ordinal  # noqa: E402

GROUPS = {"AF": "Asian women", "AM": "Asian men", "CF": "White women", "CM": "White men"}


# ---- reading the dataset -------------------------------------------------------
def read_labels(path: Path) -> dict[str, float]:
    """test.txt / train.txt: '<file name> <average rating>' per line."""
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            labels[parts[0]] = float(parts[1])
    return labels


def read_ratings(path: Path) -> list[tuple[str, str, float]]:
    """(rater, file name, rating) rows from All_Ratings.xlsx or a CSV with the same columns."""
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl
        except ImportError:
            sys.exit("Reading .xlsx needs openpyxl:  .\\.venv\\Scripts\\python.exe -m pip install openpyxl\n"
                     "Or open the file in Excel, save it as CSV, and pass the .csv instead.")
        sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
        rows = sheet.iter_rows(values_only=True)
    else:
        rows = csv.reader(path.open(encoding="utf-8-sig"))
    header = [str(h).strip().lower() if h is not None else "" for h in next(rows)]
    try:
        r_col, f_col, s_col = header.index("rater"), header.index("filename"), header.index("rating")
    except ValueError:
        sys.exit(f"{path.name} needs columns named Rater, Filename and Rating; found {header}")
    out = []
    for row in rows:
        if row and row[f_col] not in (None, ""):
            out.append((str(row[r_col]), str(row[f_col]).strip(), float(row[s_col])))
    return out


def ratings_matrix(rows, faces: list[str]) -> np.ndarray:
    """Faces x raters, NaN where a rater didn't rate a face."""
    raters = sorted({r for r, _, _ in rows})
    fi = {f: i for i, f in enumerate(faces)}
    ri = {r: j for j, r in enumerate(raters)}
    m = np.full((len(faces), len(raters)), np.nan)
    for r, f, s in rows:
        if f in fi:
            m[fi[f], ri[r]] = s
    return m


# ---- running our model ------------------------------------------------------------
def model_scores(image_dir: Path, names: list[str]) -> list[dict]:
    """Rate each face exactly as the website does: find the face, then rate it."""
    from app.faces.face import Face
    from app.faces.face_detector import get_detector
    from app.features.attractiveness import attractiveness_model, estimate_attractiveness
    from app.images.upload_checks import decode_image

    if not attractiveness_model.available:
        sys.exit("The attractiveness model isn't installed (models/attractiveness_resnet18.onnx).")
    detector = get_detector()
    results = []
    for i, name in enumerate(names, 1):
        path = image_dir / name
        row = {"file": name, "score": None, "face_found": False}
        if path.is_file():
            decoded = decode_image(path.read_bytes())
            faces = detector.detect(decoded.image).faces
            if faces:
                face = max(faces, key=lambda f: f.area)
                row["face_found"] = True
            else:   # dataset photos are already face crops: use the whole picture
                h, w = decoded.image.shape[:2]
                face = Face(0, "Person A", "A", 0, 0, w, h, 1.0, [], 0)
            rated = estimate_attractiveness(decoded.image, face)
            row["score"] = rated["score"] if rated else None
        results.append(row)
        if i % 100 == 0 or i == len(names):
            print(f"  rated {i}/{len(names)} faces")
    return results


# ---- the report -----------------------------------------------------------------------
def fmt(v, digits=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def metrics_table(rows: list[tuple[str, dict]]) -> list[str]:
    out = ["| Group | Faces | MAE | RMSE | Pearson | Spearman | Exact | Within one | QWK | Macro F1 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows:
        out.append(f"| {name} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['pearson'])} | "
                   f"{fmt(m['spearman'])} | {m['exact_accuracy']:.1%} | {m['within_one_accuracy']:.1%} | "
                   f"{fmt(m['quadratic_kappa'])} | {fmt(m['macro_f1'])} |")
    return out


def build_report(overall, by_group, agreement, skipped, n_found, n_total, args) -> str:
    cm = overall["confusion_matrix"]
    lines = [
        "# Attractiveness model evaluation",
        "",
        f"Generated {datetime.now():%d %B %Y %H:%M}. Images: `{args.images}`. Labels: `{args.labels}`.",
        "",
        "The model predicts the **average rating of 60 raters** on a 1-5 scale. These results show how closely it",
        "reproduces that group's ratings, not whether anyone \"is\" attractive.",
        "",
        "## Results",
        "",
        *metrics_table([("All faces", overall)] + by_group),
        "",
        "- **MAE / RMSE:** average distance from the raters' average, in rating points (lower is better).",
        "- **Pearson / Spearman:** how well the model follows / orders the faces like the raters (1 = perfectly).",
        "- **Exact / Within one / QWK / Macro F1:** after rounding both to whole levels 1-5.",
        "",
        "## Confusion matrix (rows = raters' level, columns = model's level)",
        "",
        "| | " + " | ".join(f"Model {l}" for l in LEVELS) + " |",
        "|---|" + "---|" * len(LEVELS),
        *[f"| Raters {l} | " + " | ".join(str(v) for v in row) + " |" for l, row in zip(LEVELS, cm)],
        "",
    ]
    if agreement:
        lines += [
            "## How much the raters agree with each other",
            "",
            f"- **ICC(2,1)**, one rater against another: **{fmt(agreement['icc_2_1'])}** "
            f"({interpret_icc(agreement['icc_2_1'])}).",
            f"- **ICC(2,k)**, the average of all {agreement['raters']} raters: **{fmt(agreement['icc_2_k'])}** "
            f"({interpret_icc(agreement['icc_2_k'])}). This average is the label the model learned.",
            f"- **Krippendorff's alpha (ordinal):** **{fmt(agreement['alpha'])}**.",
            "",
            "If single raters agree only moderately, no model can match every individual's taste; the fair target",
            "is the group average.",
            "",
        ]
    lines += [
        "## Notes",
        "",
        f"- A face was detected in {n_found} of {n_total} images; for the rest the whole picture was used.",
    ]
    if skipped:
        lines.append(f"- {len(skipped)} faces could not be rated (missing file or model error) and are left out.")
    lines += [
        "- Groups come from the file names: AF/AM = Asian women/men, CF/CM = white women/men.",
        "  Differences between groups show where the model is less reliable.",
        "- Use the test list of a split. If the released weights saw some of these faces in training, the",
        "  results are optimistic.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="the dataset's Images folder")
    ap.add_argument("--labels", type=Path, required=True, help="test.txt: '<file> <average rating>' per line")
    ap.add_argument("--ratings", type=Path, help="All_Ratings.xlsx or .csv (adds rater agreement)")
    ap.add_argument("--limit", type=int, help="only the first N faces, for a quick check")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "attractiveness_evaluation")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    names = sorted(labels)[: args.limit] if args.limit else sorted(labels)
    if not names:
        sys.exit(f"No labels found in {args.labels}")
    print(f"Rating {len(names)} faces with the model…")
    rated = model_scores(args.images, names)
    ok = [r for r in rated if r["score"] is not None]
    skipped = [r["file"] for r in rated if r["score"] is None]
    if len(ok) < 2:
        sys.exit("Fewer than two faces could be rated; check the --images folder.")

    actual = np.array([labels[r["file"]] for r in ok])
    predicted = np.array([r["score"] for r in ok])
    overall = evaluate(actual, predicted)
    by_group = []
    for prefix, name in GROUPS.items():
        idx = [i for i, r in enumerate(ok) if r["file"].upper().startswith(prefix)]
        if len(idx) >= 2:
            by_group.append((name, evaluate(actual[idx], predicted[idx])))

    agreement = None
    if args.ratings:
        print("Measuring how much the raters agree…")
        matrix = ratings_matrix(read_ratings(args.ratings), [r["file"] for r in ok])
        agreement = {**icc(matrix), "alpha": krippendorff_alpha_ordinal(matrix)}

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "group", "raters_average", "model_score", "absolute_error", "face_detected"])
        for r in rated:
            group = GROUPS.get(r["file"][:2].upper(), "")
            if r["score"] is None:
                w.writerow([r["file"], group, labels[r["file"]], "", "", r["face_found"]])
            else:
                w.writerow([r["file"], group, labels[r["file"]], r["score"],
                            round(abs(labels[r["file"]] - r["score"]), 3), r["face_found"]])
    report = build_report(overall, by_group, agreement, skipped, sum(r["face_found"] for r in rated), len(rated), args)
    (args.out / "report.md").write_text(report, encoding="utf-8")
    results = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "faces_rated": len(ok), "faces_total": len(rated), "faces_detected": sum(r["face_found"] for r in rated),
        "skipped": len(skipped),
        "overall": overall,
        "by_group": [{"group": name, **m} for name, m in by_group],
        "rater_agreement": agreement,
        "levels": LEVELS.tolist(),
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nMAE {overall['mae']:.3f} · Pearson {overall['pearson']:.3f} · Spearman {overall['spearman']:.3f} · "
          f"QWK {overall['quadratic_kappa']:.3f} · within one {overall['within_one_accuracy']:.1%}")
    if agreement:
        print(f"Raters: ICC(2,1) {agreement['icc_2_1']:.3f} · ICC(2,k) {agreement['icc_2_k']:.3f} · "
              f"alpha {agreement['alpha']:.3f}")
    print(f"Report: {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
