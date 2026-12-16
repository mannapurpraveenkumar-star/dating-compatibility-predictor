# THE DATING GAME v2.0
*Beauty Is in the Eye of the Beholder*

An academic machine learning project. Upload one group photo, or up to 5 photos, and the app:

1. validates each image (JPEG, PNG or WebP, up to 10 MB and 16 megapixels each),
2. detects every face with the pretrained **YuNet** CNN detector; faces from all
   photos form **one group**, labelled Person A, B, C… photo by photo,
3. reads each person's features in the background: estimated age, apparent
   gender, an **attractiveness rating** (when its model is installed), outfit
   colour, and position in the photo,
4. **rates every pair**, n × (n − 1) / 2 of them, from 0 to 100 on each factor,
5. combines the ratings into a score using **adjustable weights** (sliders on the
   page), and predicts the likely couples, using nobody twice,
6. shows the pairs, **all the ratings** (every person, every pair) and a
   downloadable report.

## How the match score works

Each factor gives a pair a rating from 0 (as different / as far apart as
possible) to 1 (as alike / as close as possible). The score is the weighted
average of the ratings that can be measured. All factors are defined in one
list, `FACTORS` in `app/matching/factors.py`.

| Factor | Group | Default weight | Rating |
|---|---|---|---|
| Similar age | similarity | 40 | Same age = 1, 20+ years apart = 0 |
| Similar attractiveness | similarity | 30 | SCUT-FBP5500 rating, 1–5 scale: same = 1, 1.5+ apart = 0 |
| Similar outfit colour | similarity | 10 | CIELAB colour distance of the chest area |
| Similar height in photo | similarity | 5 | Same photo and similar camera distance only |
| Standing close | proximity | 0 (off) | Full at 1.2 face-widths or closer, zero at 4 |
| Next to each other | proximity | 0 (off) | Neighbours among the adults (children in between don't count) |
| Leaning in | proximity | 0 (off) | Head tilted towards the other person |

**Defaults are similarity only**: proximity starts at 0 because in this
project's use case where people stand is not relevant. Turn it on with the
"Include position in photo" button or the sliders. A factor at weight 0 is still
rated and shown in the tables, just not scored. Pairs from **different photos**
have no shared position, so proximity and height are skipped for them.

The API takes the weights as an optional form field, JSON:
`weights={"age": 40, "attractiveness": 30, "closeness": 20}`. Missing keys use the
defaults; values are clamped to 0–100. `GET /api/factors` lists the factors.

### Adding or removing a factor
1. Write a rating function in `app/matching/factors.py`: `def rate_my_factor(pair: PairContext) -> float | None`,
   returning 0–1, or `None` when it can't be measured for that pair.
   `pair.pa` / `pair.pb` are the two people's features, `pair.geometry` their positions
   (`None` when they're in different photos).
2. Add `Factor("my_factor", "Display name", "similarity", 10, rate_my_factor, "One-line description")` to `FACTORS`.
3. If it needs a new per-person measurement, write it in its own file in `app/features/`
   and call it from `describe_person` in `app/features/person.py`.

The sliders, the ratings tables, the report and the log pick it up
automatically. To switch a factor off by default, set its weight to 0; to
remove it, delete its line.

### Attractiveness rating (optional model)
The rating comes from a ResNet-18 trained on the SCUT-FBP5500 research dataset
(5,500 faces, 73% East Asian and 27% white, rated 1–5 by 60 volunteers;
non-commercial research use only). It reflects those raters' taste and is
unreliable for other groups, so the app uses it only as **similarity** between
two people (the *matching hypothesis*) and shows each rating with that warning.
The weights are published in PyTorch format, so convert them **once** (no PyTorch needed):

1. Download `resnet18_py3.pth` (89.5 MB) in your browser:
   https://huggingface.co/Gustrd/SCUT-FBP5500-PyTorch-Model/resolve/main/resnet18_py3.pth?download=true
2. `.\.venv\Scripts\python.exe -m pip install onnx`
3. `.\.venv\Scripts\python.exe scripts\convert_attractiveness_model.py "%USERPROFILE%\Downloads\resnet18_py3.pth"`

This writes `models\attractiveness_resnet18.onnx` (44.7 MB). Restart the app.
To use it on Render, commit that file and push. Without it, the factor is skipped and the page says "not installed".

**Measuring how well it agrees with people.** Attractiveness levels are ordered
(1 < 2 < … < 5), so `scripts\evaluate_attractiveness.py` reports measures made
for ordered ratings, overall and separately for Asian and white women and men:
MAE, RMSE, Pearson and Spearman correlation on the scores; exact and
within-one accuracy, quadratic weighted kappa, macro F1 and a confusion matrix
on whole levels; and how much the 60 human raters agree with each other
(ICC and Krippendorff's alpha). Download the SCUT-FBP5500 dataset from
https://github.com/HCIILAB/SCUT-FBP5500-Database-Release , then run it on the
test list (see the top of the script for the command). The report is written to
`reports\attractiveness_evaluation\`. The question it answers is how closely the
model reproduces **this group of raters'** ratings, not whether anyone "is" attractive.

Age carries the most weight because partners' ages are strongly correlated in
population studies (around r ≈ 0.8), far more than height (around r ≈ 0.2).
Smiles are measured and logged but **not scored**: almost everyone smiles in a
posed photo, so how big a smile is says nothing about a relationship.

**Man–woman rule.** Pairs must be one man and one woman by *apparent* gender
(from the InsightFace model). Testing showed why: without it, two young women in
matching white tops were paired over the real couples next to them. The rule
uses the model's probabilities: from each person's chance of looking male it works out the chance that the two
look the **same** gender, and blocks the pair when that is above 50% (`GENDER_SAME_LIMIT` in `app\config.py`).
An earlier version only blocked when the model was 85% sure about both people, but in a crowd photo many small
faces were read at 60–70% and two women were paired. The trade-off: a man read as "70% female" (it happened with
one grandfather) is now blocked from pairing with a woman. Raise `GENDER_SAME_LIMIT` to 0.7 to be more lenient.
Users can untick **Only pair a man and a woman** to allow any pairing.

The score is the weighted average of the features that could be measured. If a
feature can't be measured (e.g. no outfit visible), it is skipped and the other
weights are rescaled. Pairs are then chosen **jointly**: the set of
non-overlapping pairs with the highest total of (score − cut-off) wins. Choosing
jointly matters in family photos, where grabbing the single best pair first
can leave the others wrongly paired, and subtracting the cut-off means a strong pair is
never broken up to make two weak ones. Only pairs at or above the cut-off count; if
none do, the app reports "No likely pair found".

The cut-off is **35**. Levels: 75+ Strong, 60–74 Good, 50–59 Possible, 35–49 Weak.
It was 50 until the man–woman rule removed the main source of false matches.

The similarity idea comes from *assortative mating*: partners tend to resemble
each other in traits such as age and height. The weights are a documented
starting point, **not learned from data**. `app/research.py` and
`research/README.md` show how to test them against consented, labelled photos.

### Check ages (your answers override the models)
Under the result there's a **Check ages** panel with every face and an
**Adult / Under 18** choice. Your answers always win: anyone you mark under 18 is
never matched, and anyone you mark adult is matched using their estimated age.
When faces are too small for the models (under 40 px or blurry), the panel
opens automatically and the app asks you instead of guessing. In testing,
enhancing a 239 px photo (4× upscale, denoise, sharpen) still rated a young boy
as 25, so enhancement can't replace this check. The API takes the same answers as
optional form fields: `adults=Person A,Person C` and `children=Person B`.

### Safeguards
- **Skin colour is never measured or used.** Matching on it would amount to matching by ethnicity.
- **People who may be under 18 are never matched.** Someone counts as an adult only if (1) their face is at least 40 px wide and sharp enough to read, (2) their combined age estimate (average of the InsightFace regressor and the age-band model) is 21 or more, **and** (3) the age-band model's average chance of "age 12 or under" across 4 views is below 35%. Otherwise they're left out. Testing showed why two models are needed: the regressor read young children as 23–28, and the band model read adults 10–20 years too young. Each catches the other's mistakes. Faces under 40 px are refused outright, and so are faces too blurry to read (sharpness under 90). This also stops someone enlarging a small thumbnail to get past the size check.
- **Same person in several photos is counted once.** When you upload more than one photo, the SFace model compares faces from *different* photos (never two faces in the same photo). If two faces match closely enough (cosine similarity 0.40 or more), they are treated as one person: the larger face is kept and the other is shown as "Same person as Person X" and never paired. Faces are compared only with each other within one upload: no names, no database, nothing stored. Turn it off with the environment variable `SAME_PERSON_CHECK=0`, or change `SAME_PERSON_COSINE` in `app\config.py`.
- **No identification.** Nobody is named or looked up; there is no database of faces.
- **Honest output.** The result is labelled as an experimental prediction, not proof of a relationship.

---

## 1. Setup on Windows (PowerShell, no execution-policy change needed)

All commands run from the project folder and call the venv's Python directly,
so `Activate.ps1` is never used.

```powershell
cd F:\THE_DATING_GAME

# Only if .venv does not exist yet:
py -3.11 -m venv .venv

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Check the environment
```powershell
.\.venv\Scripts\python.exe scripts\diagnose_env.py
```
Expected ending: `Everything looks good.` If it reports problems, it prints
the exact commands to fix them.

### Troubleshooting OpenCV (`module 'cv2' has no attribute 'CascadeClassifier'`)
That error almost always has one of these causes. `diagnose_env.py` checks all of them.

| Cause | Fix |
|---|---|
| Two or more OpenCV packages installed (`opencv-python`, `opencv-contrib-python`, `opencv-python-headless`) overwrite each other's `cv2` folder | Uninstall all of them, then reinstall one (below) |
| OpenCV **5.x** is installed: `CascadeClassifier` moved to the contrib modules and Haar XML files are no longer bundled | Use the pinned 4.10 package (below). This app doesn't use cascades anyway |
| A file or folder named `cv2.py` / `cv2` in your project hides the real package | Rename it |

Clean reinstall:
```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless opencv-contrib-python-headless
.\.venv\Scripts\python.exe -m pip install --no-cache-dir opencv-python-headless==4.10.0.84
.\.venv\Scripts\python.exe -c "import cv2; print(cv2.__version__, cv2.__file__, hasattr(cv2, 'FaceDetectorYN'))"
```
Expected: `4.10.0 F:\THE_DATING_GAME\.venv\Lib\site-packages\cv2\__init__.py True`

## 2. Run the website

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```
Open **http://127.0.0.1:8000** in your browser. Stop the server with `Ctrl+C`.

Health check: http://127.0.0.1:8000/api/health should show `"status": "ok"` and `"detector_ready": true`.
API docs (from FastAPI): http://127.0.0.1:8000/docs

**The three pages**

| Address | Who it's for | What it shows |
|---|---|---|
| `/` | Users | Small square photos, the predicted couples and their scores, **Everyone's ratings** (age, apparent gender, attractiveness 1–5 and outfit for each person; nobody who may be under 18 is rated), and the **Importance of each factor** sliders with Recalculate. "Help us check ages" appears only when some faces are too small to judge. |
| `/#/pairs` | Users, via **See other pairs** | Every other pair's score and a short reason it wasn't matched |
| `/#/developer` | You (not linked anywhere) | Every person's and every pair's full ratings, statuses, report downloads, model status and the attractiveness evaluation |

Open the developer page in the same browser tab after analysing photos, so it has the results to show. It isn't
linked anywhere. To protect it with a password, set the environment variable `DEVELOPER_PASSWORD` (on Render:
Environment → Add). The page then asks for it, and the evaluation results are only sent with the right password.

**Using the site**

- **Uploading:** add photos one at a time or several at once, up to 5. Photos over 16 megapixels or 10 MB are made
  smaller in the browser before upload. iPhone HEIC photos are converted where the browser can open them
  (otherwise a message explains how to get a JPEG).
- **Several photos:** a combined picture shows all photos side by side, with each couple joined by a line, even
  across photos (`couples_image` in the API result).
- **Find a match for someone:** choose one or more people; only pairs that include them are considered, and each
  gets their top 5 options.
- **Only pair a man and a woman:** on by default; untick it (under the sliders) to let any two adults be paired.
- **Recalculate is fast:** each person's measurements are kept in memory for the last 4 sets of photos (numbers
  only, no photos), so changing weights, chosen people, age answers or the gender option skips the models.
- **Waiting:** the page shows the seconds passed, says when the free server is waking up, and stops after 3 minutes
  with a clear message. If another analysis is running for more than `ANALYSIS_WAIT_SECONDS` (default 90), the
  server answers "busy, try again".
- **Reloading the page** keeps the last results in that browser tab; choose the photos again to change settings.
- **Large groups:** over 16 adults, couples are chosen best-first and then improved by swapping partners between
  couples while that raises the total. Over 40 faces, only the 40 clearest are used and the page says so.

## 3. Testing

### Automatic
```powershell
.\.venv\Scripts\python.exe -m pytest
```
142 tests covering valid group photos in all three formats, multiple photos, adjustable weights, invalid and corrupted
files, unsupported formats, empty uploads, no faces, one face, many faces,
left-to-right ordering, pair counts, duplicate-pair prevention, file-size and
pixel limits (including a decompression-bomb header), detector failures, API
error handling, report generation, feature reading, pair scoring, the under-18
safeguard and the research harness.

### Manual (browser)
1. Open the site. The upload box should say "JPEG, PNG or WebP, up to 10 MB".
2. Drag `tests\fixtures\group_four.jpg` onto the box (or press it and choose the file). A preview appears.
3. Press **Analyse Photo**. Expect "4 faces found, 6 pairs compared" and **Person B & Person C, 74/100, Good match**, highlighted in pink on the photo.
4. Press **Download report**. Open the `.html` file. It shows the predicted pair, the photo and the limitations.
5. Press **Upload another photo**, choose `tests\fixtures\single_face.jpg`. Expect "No pair predicted".
6. Rename any `.txt` file to `.jpg` and upload it. Expect a red message about an unsupported file type.
7. Try a real group photo of people who agreed to it.
8. Press Tab through the page to check every control can be reached and shows a blue focus ring.
9. Narrow the window to phone width. The layout stacks.

## 4. Project structure

```
THE_DATING_GAME/
├── app/
│   ├── __init__.py              version
│   ├── config.py                all limits and thresholds in one place
│   ├── main.py                  website and API: /, /api/health, /api/factors, /api/analyse
│   ├── pipeline.py              runs the steps below in order and builds the result
│   ├── images/
│   │   ├── upload_checks.py     step 1: check the file type and size, open the photo
│   │   ├── face_crops.py        cut faces out for the models and the thumbnails
│   │   ├── image_quality.py     brightness, contrast, sharpness (blur) and warnings
│   │   └── drawing.py           boxes, labels and the line joining each couple
│   ├── faces/
│   │   ├── face.py              one detected face; labels Person A, B, C ...
│   │   ├── face_detector.py     step 2: find faces (YuNet model)
│   │   └── same_person.py       step 4: same person in two photos (SFace model)
│   ├── features/                step 3: one file per thing we read about a person
│   │   ├── onnx_model.py        loads and runs any pre-trained ONNX model
│   │   ├── age.py               age (InsightFace + Adience) and the adult check
│   │   ├── gender.py            apparent gender (InsightFace)
│   │   ├── attractiveness.py    1-5 rating (SCUT-FBP5500 ResNet-18)
│   │   ├── outfit_colour.py     clothing colour (k-means, CIELAB), no ML
│   │   ├── smile.py             expression (FER+), logged only, never scored
│   │   └── person.py            reads all of the above for one person
│   ├── matching/
│   │   ├── rules.py             who may be paired: adults, counted once, man-woman
│   │   ├── pair_geometry.py     distance, size and position of two faces
│   │   ├── factors.py           THE FACTOR LIST, each factor's 0-1 rating, the weights
│   │   ├── pair_score.py        step 5: weighted average -> match score out of 100
│   │   └── choose_couples.py    step 6: best set of couples (dynamic programming)
│   ├── report.py                Markdown and self-contained HTML report (incl. all ratings)
│   ├── debug_log.py             background log of measurements (never images)
│   ├── memory.py                keeps memory low on Render
│   ├── research.py              offline experiment harness (not used by the website)
│   └── evaluation/              offline: how well attractiveness agrees with people
│       ├── ordinal_metrics.py   MAE, RMSE, correlations, within-one, QWK, F1, confusion matrix
│       └── rater_agreement.py   ICC and Krippendorff's alpha between human raters
├── models/              YuNet, age, gender and expression ONNX models + notes
├── research/            protocol and CSV template for consented data
├── scripts/
│   ├── diagnose_env.py  environment and OpenCV diagnostics
│   ├── download_model.py
│   ├── convert_attractiveness_model.py   one-off .pth -> ONNX conversion (no PyTorch needed)
│   ├── evaluate_attractiveness.py        measures the attractiveness model on SCUT-FBP5500
│   └── show_log.py      read the measurement log
├── render.yaml          Render deployment settings
├── static/              index.html, style.css, script.js, favicon.svg
├── tests/               pytest suite + fixtures
├── pytest.ini
├── requirements.txt
└── README.md
```
Changes from the suggested structure, and why:
- **config.py**: limits used by the code and tests live in one place.
- **report.py**: keeps report formatting separate from analysis so each can be tested on its own.
- **research.py + research/**: the ML research component the brief asks for, kept out of the website.
- **models/**: the detector needs a model file. It ships with the project, so no download step is needed.
- **scripts/**: diagnostics for the OpenCV error you hit.
- Extra test files (`test_api.py`, `test_report.py`, `test_research.py`) cover each module separately.

## 5. API

`POST /api/analyse`: multipart form with a field named `photo` (repeat it for up to 5 photos). Optional fields:
`weights` (JSON, factor key → 0–100), `adults` / `children` (comma-separated labels from "Help us check ages"),
`targets` (comma-separated labels to find matches for), `gender_rule` (`on` or `off`) and `consent` (`yes`).

`POST /api/developer/check` and `GET /api/evaluation` need the header `X-Developer-Password` when
`DEVELOPER_PASSWORD` is set.

| Status | Code | Meaning |
|---|---|---|
| 200 | | Analysis result (also for zero faces) |
| 400 | `empty_file`, `missing_file`, `bad_request` | Nothing usable was sent |
| 413 | `file_too_large`, `too_many_pixels` | Over 10 MB or 16 MP (per photo) |
| 400 | `too_many_photos` | More than 5 photos |
| 415 | `unsupported_format` | Not JPEG/PNG/WebP (checked from file bytes, not the name) |
| 422 | `corrupted_image`, `image_too_small` | Can't be decoded, or under 64 px |
| 500 | `internal_error`, `detection_failed` | Unexpected failure; the server keeps running |
| 503 | `detector_unavailable` | Model file or OpenCV feature missing |
| 503 | `busy` | Another analysis held the server for longer than `ANALYSIS_WAIT_SECONDS` |

Errors look like `{"detail": {"code": "...", "message": "..."}}`.

The JSON result includes `prediction` (the predicted `pair`, `match_score`,
`level`, `reasons`, `message`, `excluded_people`), `faces` (with the features
read for each person), `pair_scores` (every pair's score and components, for
research), `limitations`, `annotated_image` and `crops` (base64 data URLs),
`report_markdown` and `report_html`. The website shows only the prediction.

## 6. How the measurements work

| Measurement | Method |
|---|---|
| Face boxes, 5 landmarks, confidence | YuNet via `cv2.FaceDetectorYN`, threshold 0.6, NMS 0.3 |
| Head tilt | Angle of the line between the two eye landmarks |
| Sharpness | Variance of the Laplacian after resizing the face to 128 px wide; below 60 is flagged |
| Brightness / contrast | Mean / standard deviation of grey levels; under 50 or over 210 flagged, contrast under 25 flagged |
| Small face | Shorter side under 40 px |
| Pair distance | Distance between face centres divided by the average face width |
| Size ratio | Smaller face area ÷ larger face area (mostly reflects distance from the camera) |
| Estimated age | Average of `genderage.onnx` (InsightFace; median of 6 views) and `age_googlenet.onnx` (Adience bands; median expected age over 4 views) |
| Child check | `age_googlenet.onnx`: average probability of age 0–12 across 4 views (2 crop sizes, mirrored) |
| Expression | `emotion-ferplus-8.onnx` (FER+): "happiness" share of 8 expressions. Logged only, not scored |
| Apparent gender | `genderage.onnx` (InsightFace) gender output, averaged over 6 views; used only for the man–woman rule (blocks a pair when they more likely look the same gender than not) |
| Outfit colour | Dominant k-means colour (CIELAB) of the area 1.3 to 2.1 face-heights below the top of the face |
| Height in photo | Difference in face-top position, in face-heights; compared only when face sizes are within 70% of each other |

These thresholds are simple, documented heuristics, not validated measures.
Detection runs on a copy scaled to at most 1600 px; boxes are mapped back to the original.
At most 40 faces (780 pairs) are analysed. If more are found, the most confident 40 are kept and the report says so.

## 7. Privacy

- Uploads are decoded from memory and **never written to disk**, unless the user ticks
  **"Help improve the model"** (below). The multipart form is closed straight after reading,
  so no temporary file remains.
- Nothing else is stored between requests; responses are sent with `Cache-Control: no-store`.
- **Photos shared for training (opt-in only).** Under the upload there is an optional tick box,
  unticked by default: *"I agree that these photos and their results may be kept and used to
  train and test the model. I have permission from everyone in the photos, and from a parent or
  guardian for anyone under 18."* Only when it is ticked, `app\consent_store.py` saves the photos
  and a `record.json` (what the app found, plus the consent text) in `data\consented\<reference>\`.
  The user is shown the 8-character reference so the upload can be deleted on request: delete that
  folder. Recalculating never saves again. `data\` is in `.gitignore`, so these photos are never
  pushed. Turn collection off with the environment variable `CONSENT_COLLECTION=0`.
  **Get your supervisor's and the university's ethics approval before collecting photos from the
  public or training on them.** On Render's free plan the disk is wiped on every deploy and restart,
  so photos shared on the live site do not last; collect locally, or add a persistent disk.
- Server logs contain only counts, sizes, timings and error codes. They never contain filenames or image data.
- **Debug log:** each analysis appends its measurements to `logs\analysis_log.jsonl` on this computer: face boxes, age estimates from both models, child signal, smile score, outfit colour, every pair's score breakdown and the result. It never stores the photo, face crops or the filename. Read it with `scripts\show_log.py` (add `--last 5`, or `--csv people.csv` to open it in Excel). Turn it off with `DEBUG_LOG_ENABLED = False` in `app\config.py`.
- No identification: no database, no names. Face matching (SFace) is used only in multi-photo mode, to spot the same person in two of your photos; the face "fingerprints" exist only while the request runs and are never stored or logged.
- Skin colour and ethnicity are never inferred. Apparent gender and (if installed) an attractiveness rating are estimated, as described above.
- The page loads two fonts from Google Fonts. Without internet access it falls back to system fonts. Your photo is never sent anywhere except this local server.


### Keeping shared photos from the live site (private GitHub repository)

Render's free disk is wiped on every restart, so photos shared on the live site are lost unless they are kept
elsewhere. The app can save them into a **separate private GitHub repository** (never the code repository: a push
there would redeploy the site, and it may be public):

1. GitHub → **New repository** → name e.g. `dating-game-shared-photos` → **Private** → tick **Add a README file** → Create.
2. GitHub → Settings → Developer settings → **Personal access tokens → Fine-grained tokens → Generate new token**:
   Repository access **Only select repositories** → that repository; Permissions → **Contents: Read and write**. Copy the token.
3. Render → your service → **Environment** → add `CONSENT_COLLECTION` = `1`, `CONSENT_GITHUB_REPO` =
   `your-name/dating-game-shared-photos`, `CONSENT_GITHUB_TOKEN` = the token, `DEVELOPER_PASSWORD` = a password.
4. Developer page (`/#/developer`) → **Shared photos** → enter the password → **Show shared photos**.

Shared photos can only be viewed on the developer page when `DEVELOPER_PASSWORD` is set. Get ethics approval
before collecting photos of real people.

## 8. Limitations

- Faces that are small, in profile, covered, blurred or in poor light may be missed. Occasional false detections are possible.
- The quality thresholds are heuristics chosen for this project.
- The match score is an untested prediction: its weights were chosen, not learned, and it has not been compared with real couples yet.
- Friends, family and colleagues often pose close together, so a high score is not proof of a relationship.
- The age model is often several years out and less accurate for some groups. "Height in the photo" is not real height.
- Couples who stand apart in a photo (e.g. parents at opposite ends of a family portrait) are usually missed: nothing in the photo links them except their ages. Check `scripts\show_log.py` to see why any pair was or wasn't predicted.
- The test "group" photo is a composite of one public-domain portrait (four copies of the same person), so similarity ties and pose decides. Real-world accuracy has not been measured.

## 9. Final checklist

- [ ] `scripts\diagnose_env.py` ends with "Everything looks good."
- [ ] `python -m pytest` passes
- [ ] Website opens at http://127.0.0.1:8000
- [ ] Group photo: one predicted pair with a score, highlighted on the photo
- [ ] Report downloads as HTML and Markdown
- [ ] No-face, invalid and oversized files show clear messages
- [ ] "Upload another photo" resets the page
- [ ] Keyboard navigation and phone-width layout work
